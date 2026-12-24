import copy

import numpy as np
import torch
from world import HOUR, Record, World

from solace_globe.cycle import Cycle
from solace_globe.fires import Fires
from solace_globe.forecast import advance, at_stations, begin, run, surface
from solace_globe.inputs import from_reanalysis, from_stations, observe, without_reanalysis
from solace_globe.train import Trainer


def trainer(w, truth, hours):
    return Trainer(w.model, w.stations, np.full((hours, 5), 10.0), np.full(4, 80.0), 1 - w.stations.far.cpu().numpy(), truth, hours, 200)


def test_forecast_from_every_kind_of_start():
    w = World()
    o = observe(Record(w), HOUR, w.lon)
    assert torch.isfinite(o.mean).all() and torch.isfinite(o.afternoon).float().mean() > 0.8
    for start in (from_stations(w.stations, o, w.background), without_reanalysis(w.stations, o, w.grid.land), from_reanalysis(w.background)):
        values, fields = run(w.model, w.stations, begin(w.model, start, w.weather, HOUR), w.weather, start.pattern[1:], 12, keep=(0, 12))
        assert values.shape == (12, 5, len(w.lon)) and torch.isfinite(values).all() and float(values.min()) >= 0
        assert torch.isfinite(fields[12]).all() and not torch.equal(fields[0], fields[12])


def test_gradient_hour_by_hour_equals_the_whole_graph():
    w, hours = World(), 6
    start = from_stations(w.stations, observe(Record(w), HOUR, w.lon), w.background)
    with torch.no_grad():
        for p in w.model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    reanalysis = lambda hour: (w.background.now, w.background.now_dust)
    for truth in ("stations", "reanalysis"):
        t = trainer(w, truth, hours)
        w.model.zero_grad(set_to_none=True)
        t.gradient(start, w.weather, HOUR, w.observed(1, hours), reanalysis)
        by_hour = [p.grad.clone() for p in w.model.parameters()]
        w.model.zero_grad(set_to_none=True)
        state, loss, target = begin(w.model, start, w.weather, HOUR), 0.0, w.observed(1, hours)[:, :, w.stations.in_use]
        for i in range(hours):
            state = advance(w.model, state, w.weather, start.pattern[1:])
            field, seen = surface(w.model, state, w.weather), torch.isfinite(target[i])
            if truth == "stations":
                squared = (at_stations(w.model, w.stations, field)[:, w.stations.in_use] - torch.nan_to_num(target[i])) ** 2 * seen
                loss = loss + (squared.sum(-1) / seen.sum(-1).clamp(min=1) / 100.0).mean() / hours
            if (HOUR + i + 1) % 3 == 0:
                loss = loss + t.far_term(field, HOUR + i + 1, i + 1, reanalysis, start.ratio) / max(1, hours // 3)
        loss.backward()
        grad = [torch.zeros_like(p) if p.grad is None else p.grad for p in w.model.parameters()]
        size = sum(float((g ** 2).sum()) for g in grad) ** 0.5
        off = sum(float(((a - g) ** 2).sum()) for a, g in zip(by_hour, grad)) ** 0.5
        assert size > 0 and off / size < 1e-4, (truth, off / size)


def test_training_lowers_the_loss():
    w, hours = World(), 6
    start = from_stations(w.stations, observe(Record(w), HOUR, w.lon), w.background)
    t = trainer(w, "stations only", hours)
    before = copy.deepcopy(w.model.state_dict())
    loss = [t.step(start, w.weather, HOUR, w.observed(1, hours))[0] for _ in range(12)]
    assert loss[-1] < loss[0] and any(not torch.equal(v, w.model.state_dict()[k]) for k, v in before.items())


def test_cycle_goes_to_the_stations():
    w = World()
    n, rng = w.grid.size, np.random.default_rng(1)
    w.model.set_vegetation(torch.as_tensor(rng.random((6, n)).astype(np.float32)))
    fires = Fires(w.grid, rng.integers(HOUR - 30, HOUR + 20, 400), rng.integers(0, n, 400), rng.uniform(5, 500, 400), 2)
    w.model.set_fires(fires.last_day(HOUR), HOUR)
    start = from_stations(w.stations, observe(Record(w), HOUR, w.lon), w.background, far_from_pattern=True)
    state, cycle = begin(w.model, start, w.weather, HOUR), Cycle(w.model, w.stations, fires)
    assert state.layers.shape[1] == 7
    before, after = [], []
    for i in range(6):
        y = w.observed(i + 1, 1)[0]
        state, b, a = cycle.hour(state, w.weather, start.pattern[1:], y)
        ok = torch.isfinite(y) & w.stations.in_use
        before.append(float((b - y)[ok].abs().mean()))
        after.append(float((a - y)[ok].abs().mean()))
    assert sum(after) < 0.8 * sum(before), (before, after)
    assert float(state.layers[0, 6].max()) > 0
    again = cycle.forecast_start(state, observe(Record(w), state.hour, w.lon), w.weather)
    assert float(again.layers[:, 4:].abs().max()) == 0
    values, _ = run(w.model, w.stations, again, w.weather, start.pattern[1:], 6)
    assert torch.isfinite(values).all()
