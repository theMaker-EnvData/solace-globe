"""A small invented world for the tests: coarse grid, regions, weather, stations and a reanalysis."""
import numpy as np
import torch

from solace_globe.constants import N_SEA, hour_of
from solace_globe.grid import Grid
from solace_globe.inputs import Background
from solace_globe.model import Model
from solace_globe.prepare import far_weight
from solace_globe.stations import Stations
from solace_globe.weather import PRESSURE, SURFACE, Weather

HOUR = hour_of("2024-05-04T06")


def waves(rng, *shape):
    """smooth global fields between -1 and 1 on a regular grid that includes both poles."""
    rows, columns = shape[-2:]
    lat, lon = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, rows), np.arange(columns) * 2 * np.pi / columns, indexing="ij")
    out = np.empty(shape, np.float32)
    for k in np.ndindex(shape[:-2]):
        a, b = rng.uniform(0, 2 * np.pi, 2)
        out[k] = 0.5 * np.cos(lat) * np.sin(2 * lon + a) + 0.5 * np.sin(3 * lat + b)
    return out


def weather_fields(rng, hours, slots, rows=37, columns=72):
    s = {v: waves(rng, hours, rows, columns) for v in SURFACE}
    s = {"u10": 8 * s["u10"], "v10": 5 * s["v10"], "t2m": 12 + 15 * s["t2m"], "d2m": 5 + 10 * s["d2m"], "blh": 700 + 600 * s["blh"], "tcc": 0.5 + 0.5 * s["tcc"],
         "tp": np.maximum(s["tp"], 0), "ssrd": 500 * np.maximum(s["ssrd"], 0)}
    p = {v: waves(rng, slots, 3, rows, columns) for v in PRESSURE}
    base = np.array([5.0, 0.0, -10.0], np.float32)[None, :, None, None]
    return {**s, "u": 15 * p["u"], "v": 8 * p["v"], "t": base + 15 * p["t"], "r": 50 + 45 * p["r"], "w": 0.3 * p["w"]}


class World:
    def __init__(self, n=16, stations=60, hours=30, seed=0, device="cpu"):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.grid = g = Grid(n, device)
        lon, lat = g.lon.cpu().numpy(), g.lat.cpu().numpy()
        land = np.sin(np.radians(2 * lon)) * np.cos(np.radians(lat)) > 0.2
        kinds = np.where(land, (lon // 90).astype(int) % 4, 4 + ((lon + 180) // 36).astype(int).clip(0, N_SEA - 1))
        g.set_regions(np.unique(kinds, return_inverse=True)[1].ravel(), chunk=256, batch=8)
        self.model = Model(g).to(device)
        at = rng.choice(np.nonzero(land)[0], stations, replace=False)
        self.lon, self.lat = lon[at] + rng.uniform(-1, 1, stations), lat[at] + rng.uniform(-1, 1, stations)
        in_use = rng.random(stations) > 0.15
        far = far_weight(g, self.lon, self.lat, np.broadcast_to(in_use, (4, stations)))
        self.stations = Stations(g, self.lon, self.lat, in_use, far)
        self.weather = Weather(g, weather_fields(rng, hours + 2, hours // 6 + 4), HOUR, HOUR // 6, np.zeros(10), np.ones(10))
        level = np.array([35, 12, 14, 30, 24], np.float32)[None, :, None]
        wave = 1 + 0.4 * np.sin(np.arange(-31 * 24, hours + 2) * 2 * np.pi / 24)[:, None, None]
        self.record = (level * wave * rng.lognormal(0, 0.3, (31 * 24 + hours + 2, 5, stations))).astype(np.float32)
        self.record[rng.random(self.record.shape) < 0.1] = np.nan
        self.first = HOUR - 31 * 24
        field = lambda: torch.as_tensor(level[0, :4] * rng.lognormal(0, 0.3, (4, g.size)).astype(np.float32), device=device)
        a, b = field(), field()
        a[3], b[3] = torch.maximum(a[3], a[2] + 1), torch.maximum(b[3], b[2] + 1)
        self.background = Background(a, 0.1 * a * torch.tensor([0, 0, 1, 1.0], device=device)[:, None], b, 0.1 * b * torch.tensor([0, 0, 1, 1.0], device=device)[:, None], b[0] + b[1])

    def observed(self, first, count):
        a = HOUR + first - self.first
        return torch.as_tensor(self.record[a:a + count], device=self.grid.device)


class Record:
    """the record of a world under hours since EPOCH, as inputs.observe reads it."""

    def __init__(self, world):
        self.world = world

    def __getitem__(self, key):
        hours, rest = (key, ()) if not isinstance(key, tuple) else (key[0], key[1:])
        move = lambda h: h - self.world.first
        hours = slice(move(hours.start), move(hours.stop)) if isinstance(hours, slice) else move(hours)
        return self.world.record[(hours, *rest)]
