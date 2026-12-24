"""Training on complete forecasts of 96 h from random hours.

The loss is the squared error at the stations in use, scaled by the error of persistence at the same lead time. Far from the stations the scaled reanalysis
guides the model every three hours. The gradient passes through all hours; it is computed one hour at a time from the last hour back, so that only the
states between the hours are kept. Other truths can take the place of the stations, as in the paired experiment of the paper."""
import copy
import math
from dataclasses import replace

import numpy as np
import torch

from .forecast import advance, at_stations, begin, surface
from .inputs import scale

TRUTHS = ("stations",  # stations, and the scaled reanalysis far from them
          "stations only",  # no reanalysis
          "reanalysis",  # the reanalysis in every cell
          "reanalysis at stations",  # its values at the places and hours of the stations, and in the cells far from them
          "scaled reanalysis")  # the reanalysis at the 30-day level of the stations in every cell


def rate(step, steps, highest=2e-3, warm=100, lowest=2e-5):
    """learning rate: linear rise over the first steps, then half a cosine."""
    if step < warm:
        return highest * (step + 1) / warm
    return lowest + 0.5 * (highest - lowest) * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


class Trainer:
    def __init__(self, model, stations, error, top, far, truth="stations", hours=96, steps=1500):
        """error [hours, 5]: RMSE of persistence at the stations by lead time; top [4]: 99.9th percentile of the station values; far [4, cells]: weight of the
        far term (prepare.py); steps: length of the schedule."""
        assert truth in TRUTHS, truth
        self.model, self.stations, self.truth, self.hours, self.steps, self.count = model, stations, truth, hours, steps, 0
        d = model.grid.device
        self.error, self.top, self.far = (torch.as_tensor(np.asarray(v, np.float32), device=d) for v in (error, top, far))
        self.area = model.grid.area / model.grid.area.sum()
        # the scalars of the regions (strength of the emission, exchange, ratios) learn ten times faster than the networks
        scalars = {"strength", "entrain", "detrain", "mix", "mix_sinking", "ratio_residual", "ratio_top", "inlet"}
        groups = [[p for k, p in model.named_parameters() if (k in scalars) == fast] for fast in (False, True)]
        self.adam = torch.optim.Adam([{"params": groups[0], "factor": 1.0, "lowest": 2e-5}, {"params": groups[1], "factor": 10.0, "lowest": 2e-4}], lr=2e-3)
        self.mean = copy.deepcopy(model).requires_grad_(False)  # running mean of the parameters, used for forecasts

    def far_term(self, field, hour, lead, reanalysis, ratio):
        """normalised squared difference from the reanalysis, weighted by area; reanalysis(hour) -> fields and their dust on the cells."""
        with torch.no_grad():
            truth, dust = reanalysis(hour)
            if self.truth in ("stations", "scaled reanalysis"):
                truth = scale(truth, dust, ratio)
            error = self.error[lead - 1, :4, None] * torch.clamp(truth / self.top[:, None], min=1.0)
            weight = self.area if self.truth in ("reanalysis", "scaled reanalysis") else self.far * self.area
        return (((field - truth) / error) ** 2 * weight).sum() / 4

    def gradient(self, start, weather, hour, observed, reanalysis=None):
        """loss (stations, far) of the forecast from hour and its gradient, added to the parameters. start: inputs.Start; observed [hours, 5, stations]."""
        m, used = self.model, self.stations.in_use
        pattern, target = start.pattern[1:], observed[:, :, used]
        with torch.no_grad():
            if self.truth == "reanalysis at stations":
                target = target.clone()
                for i in range(self.hours):
                    v = self.stations.read(reanalysis(hour + i + 1)[0])[:, used]
                    target[i, :4] = torch.where(torch.isfinite(target[i, :4]), v, torch.nan)
                target[:, 4] = torch.nan
            state, states = begin(m, start, weather, hour), []
            for _ in range(self.hours):
                states.append(state)
                state = advance(m, state, weather, pattern)
        adjoint, sums, thirds = None, [0.0, 0.0], max(1, self.hours // 3)
        for i in reversed(range(self.hours)):
            before = states.pop()
            layers = before.layers.detach().requires_grad_(True)
            after = advance(m, replace(before, layers=layers), weather, pattern)
            field = surface(m, after, weather)
            seen = torch.isfinite(target[i])
            squared = (at_stations(m, self.stations, field)[:, used] - torch.nan_to_num(target[i])) ** 2 * seen
            near = (squared.sum(-1) / seen.sum(-1).clamp(min=1) / self.error[i] ** 2).mean() / self.hours
            loss = near * (0.0 if self.truth in ("reanalysis", "scaled reanalysis") else 1.0)
            sums[0] += float(near.detach())
            if self.truth != "stations only" and (hour + i + 1) % 3 == 0:
                far = self.far_term(field, hour + i + 1, i + 1, reanalysis, start.ratio) / thirds
                loss = loss + far
                sums[1] += float(far.detach())
            if adjoint is not None:
                loss = loss + (after.layers * adjoint).sum()
            loss.backward()
            adjoint = layers.grad
        (begin(m, start, weather, hour).layers * adjoint).sum().backward()  # parameters of the start
        return sums

    def step(self, *args, **kwargs):
        """one training step on the arguments of gradient."""
        for g in self.adam.param_groups:
            g["lr"] = rate(self.count, self.steps, lowest=g["lowest"]) * g["factor"]
        self.adam.zero_grad(set_to_none=True)
        loss = self.gradient(*args, **kwargs)
        size = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0))
        if math.isfinite(sum(loss)) and math.isfinite(size):
            self.adam.step()
        self.follow()
        self.count += 1
        return loss

    @torch.no_grad()
    def follow(self):
        keep = min(0.999, (1 + self.count) / (10 + self.count))
        for a, b in zip(self.mean.parameters(), self.model.parameters()):
            a.mul_(keep).add_(b, alpha=1 - keep)
