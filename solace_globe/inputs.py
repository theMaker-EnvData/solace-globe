"""Emission pattern and starting fields of a forecast: interpolated stations near them, the reanalysis or a clean value far from them."""
from dataclasses import dataclass

import numpy as np
import torch

from .stations import NEGLIGIBLE

HISTORY = 30  # days of the emission pattern
MIN_HOURS = 240  # a station needs this many hours of them
AFTERNOON = 16  # the afternoon Ox is the mean of the hours 13-16 local solar time
LEVEL_KM, LEVEL_PRIOR = 100.0, 1.0  # scaling of the reanalysis: distance of the weights and weight of the global ratio
FADE_KM = 500.0  # without the reanalysis the stations fade with this length to the clean value


@dataclass
class Observed:
    """what the stations give at the start of a forecast; arrays over all stations, NaN where missing."""
    mean: torch.Tensor  # [4, stations] mean of the 30 days before the day of the start
    now: torch.Tensor  # [4, stations] hour of the start
    afternoon: torch.Tensor  # [stations] Ox of the last completed afternoon


@dataclass
class Background:
    """reanalysis on the cells."""
    mean: torch.Tensor  # [4, cells] mean of the same 30 days, one hour a day, hours of the day in turn
    mean_dust: torch.Tensor  # [4, cells] its dust (0 for the gases)
    now: torch.Tensor  # [4, cells] hour of the start
    now_dust: torch.Tensor
    afternoon: torch.Tensor  # [cells] Ox at 14 h local solar time of the last completed afternoon


@dataclass
class Start:
    pattern: torch.Tensor  # [4, cells] 30-day mean concentration
    surface: torch.Tensor  # [4, cells]
    afternoon: torch.Tensor  # [cells] Ox
    ratio: dict  # {species: [cells]} by which the reanalysis was scaled


def last_afternoon(hour, lon):
    """label of the last hour of the last completed afternoon at longitudes lon (degrees)."""
    return hour - (hour - (AFTERNOON - np.round(np.asarray(lon, np.float32) / 15).astype(int))) % 24


def observe(record, hour, lon, device="cpu"):
    """record [hours since EPOCH, species, stations] -> Observed at an hour."""
    day = hour // 24
    y = np.asarray(record[max(0, day - HISTORY) * 24:day * 24, :4], np.float32)
    n = np.isfinite(y).sum(0)
    mean = np.where(n >= MIN_HOURS, np.nansum(y, 0) / np.maximum(n, 1), np.nan)
    first = max(0, hour - 30)
    rows = np.asarray(record[first:hour + 1, :2], np.float32).sum(1)
    k = last_afternoon(hour, lon)[None] - np.arange(4)[:, None] - first
    ox = np.where(k >= 0, np.take_along_axis(rows, np.maximum(k, 0), 0), np.nan)
    n = np.isfinite(ox).sum(0)
    ox = np.where(n >= 2, np.nansum(ox, 0) / np.maximum(n, 1), np.nan)
    return Observed(*(torch.as_tensor(np.asarray(v, np.float32), device=device) for v in (mean, record[hour, :4], ox)))


def scale(field, dust, ratio):
    """particles of the reanalysis without their dust times the ratio of the stations."""
    out = field.clone()
    for k, r in ratio.items():
        d = torch.minimum(dust[k], field[k])
        out[k] = (field[k] - d) * r + d
    return out


def station_ratio(stations, observed, background):
    """{species: [cells]}: level of the stations over that of the reanalysis for PM2.5 and PM10 without dust, between 0.2 and 1; weights exp(-r / 100 km)
    around every cell, going over to the mean ratio of all stations far from them."""
    g = stations.grid
    clean = stations.read(background.mean - torch.minimum(background.mean_dust, background.mean))
    y = torch.maximum(observed.mean - stations.read(background.mean_dust), 0.1 * observed.mean)
    used = torch.isfinite(y) & stations.in_use
    total = stations.sums(torch.cat([torch.where(used, v, 0.0)[2:] for v in (y, clean)]).T, LEVEL_KM)
    ratio = {}
    for k in (2, 3):
        if int(used[k].sum()) < 10:
            ratio[k] = torch.ones(g.size, device=g.device)
            continue
        overall = float(y[k][used[k]].mean() / clean[k][used[k]].mean().clamp(min=1e-3))
        ratio[k] = ((total[k - 2] + LEVEL_PRIOR * overall) / (total[k] + LEVEL_PRIOR)).clamp(0.2, 1.0)
    return ratio


def sets(observed):
    """station values that are interpolated with the covariance of each species [sets, stations]: 30-day mean and hour of the start, for O3 also the
    Ox of the afternoon."""
    return [torch.stack([observed.mean[k], observed.now[k], *([observed.afternoon] if k == 0 else [])]) for k in range(4)]


def emission_pattern(stations, observed, background):
    """30-day mean concentration [4, cells] from the stations, with the scaled reanalysis far from them, and the ratio of the scaling."""
    ratio = station_ratio(stations, observed, background)
    far = scale(background.mean, background.mean_dust, ratio)
    return torch.stack([stations.join(stations.fields(observed.mean[k:k + 1], k)[0], k, far[k]) for k in range(4)]), ratio


def from_stations(stations, observed, background, far_from_pattern=False):
    """Start from the stations, with the scaled reanalysis far from them; far_from_pattern takes the 30-day pattern there for the surface as well."""
    ratio = station_ratio(stations, observed, background)
    fields = [stations.fields(v, k) for k, v in enumerate(sets(observed))]
    far = scale(background.mean, background.mean_dust, ratio)
    pattern = torch.stack([stations.join(fields[k][0], k, far[k]) for k in range(4)])
    far = pattern if far_from_pattern else scale(background.now, background.now_dust, ratio)
    surface = torch.stack([stations.join(fields[k][1], k, far[k]) for k in range(4)])
    return Start(pattern, surface, stations.join(fields[0][2], 0, background.afternoon), ratio)


def from_reanalysis(background):
    """Start without any station."""
    one = torch.ones_like(background.afternoon)
    return Start(background.mean, background.now, background.afternoon, {2: one, 3: one})


def without_reanalysis(stations, observed, land):
    """Start from the stations alone. Far from them, over land, the interpolated field fades with the distance to the nearest station to one clean value
    for the globe, which also holds over the sea: the 5th percentile of the station means for particles, 0 for NO2, the median for O3 and Ox."""
    keep, clean = [], []
    for k in range(4):
        used = torch.isfinite(observed.mean[k]) & stations.in_use
        keep.append((1 - stations.far_weight(torch.isfinite(observed.mean[k]), FADE_KM)) * land)
        clean.append(observed.mean.new_zeros(()) if k == 1 else torch.quantile(observed.mean[k][used], 0.5 if k == 0 else 0.05))

    def fill(field, k, value):
        return value.expand(stations.grid.size) if field is None else stations.join(field, k, keep[k] * field + (1 - keep[k]) * value)
    fields = [stations.fields(v, k, 1 - stations.far[k] + keep[k] > NEGLIGIBLE) for k, v in enumerate(sets(observed))]
    pattern, surface = (torch.stack([fill(fields[k][j], k, clean[k]) for k in range(4)]) for j in range(2))
    used = torch.isfinite(observed.afternoon) & stations.in_use
    afternoon = fill(fields[0][2], 0, torch.quantile(observed.afternoon[used], 0.5))
    one = torch.ones_like(afternoon)
    return Start(pattern, surface, afternoon, {2: one, 3: one})


def starting_fields(kind, stations, record, hour, archive=None, land=None):
    """Start of a forecast. kind: "stations" (with the scaled reanalysis far from them), "reanalysis" (no station) or "stations only" (no reanalysis)."""
    if kind == "reanalysis":
        return from_reanalysis(archive.background(stations.grid, hour))
    observed = observe(record, hour, stations.lon, stations.grid.device)
    if kind == "stations only":
        return without_reanalysis(stations, observed, land)
    return from_stations(stations, observed, archive.background(stations.grid, hour))
