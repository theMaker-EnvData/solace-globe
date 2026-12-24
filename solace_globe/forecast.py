"""Forecast from a starting state: hourly steps and the values at the stations."""
import math
from dataclasses import dataclass

import torch


@dataclass
class State:
    layers: torch.Tensor  # [3, species, cells], see model.py
    depth: torch.Tensor  # [cells] boundary layer of the hour before, m
    rain: torch.Tensor  # [cells] precipitation, fading with 24 h, mm
    hour: int


def begin(model, start, weather, hour):
    """state of the model from the fields of inputs.Start."""
    met = weather.at(hour)
    return State(model.start(start.surface, start.afternoon, met["radiation"], met["t2m"]), met["h"], torch.zeros_like(met["h"]), hour)


def advance(model, state, weather, pattern):
    """state one hour later; pattern [3, cells]: NO2, PM2.5 and PM10 of Start.pattern."""
    met = weather.at(state.hour)
    met["rain24"] = state.rain * math.exp(-1 / 24) + met["rain"]
    return State(model.step(state.layers, state.hour, met, state.depth, pattern), met["h"], met["rain24"], state.hour + 1)


def surface(model, state, weather):
    """surface O3, NO2 (ppb), PM2.5 and PM10 (ug m-3) [4, cells]."""
    return model.surface(state.layers, *weather.surface(state.hour))


def at_stations(model, stations, field):
    """[5, stations]: the four species and the SPM of the Japanese monitors, PM2.5 plus a learned share of the coarser particles."""
    v = stations.read(field)
    return torch.cat([v, v[2:3] + torch.sigmoid(model.inlet) * (v[3:4] - v[2:3])])


@torch.no_grad()
def run(model, stations, state, weather, pattern, hours, keep=()):
    """values at the stations [hours, 5, stations] and the surface fields {lead: [4, cells]} at the leads of keep."""
    values, fields = [], {}
    if 0 in keep:
        fields[0] = surface(model, state, weather).cpu()
    for lead in range(1, hours + 1):
        state = advance(model, state, weather, pattern)
        field = surface(model, state, weather)
        values.append(at_stations(model, stations, field).cpu())
        if lead in keep:
            fields[lead] = field.cpu()
    return torch.stack(values), fields
