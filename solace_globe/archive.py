"""Monthly files of weather and reanalysis under one folder, float16 or float32 .npy, one file per variable:

weather/surface/<YYYYMM>/<name>.npy       [hours of the month, 721, 1440], names in weather.SURFACE
weather/pressure/<YYYYMM>/<name>.npy      [6-hourly, 3 levels, 721, 1440], names in weather.PRESSURE
forecasts/<YYYYMMDDHH>/surface, pressure  the same by lead time, for a weather forecast that starts in this hour
analyses/<YYYYMMDDHH>/surface, pressure   runs every six hours, of which the first six hours and the first pressure fields are read
reanalysis/<YYYYMM>/<name>.npy            [3-hourly, 241, 480] o3, no2 (ppb), pm25, pm10, dust_pm25, dust_pm10 (ug m-3)

Latitudes ascend from -90, longitudes from -180; any equal spacing works."""
from pathlib import Path

import numpy as np
import torch

from .constants import calendar, time_of
from .inputs import HISTORY, Background, last_afternoon
from .weather import PRESSURE, SURFACE, RegularGrid, Weather

GASES_AND_PARTICLES, DUST = ("o3", "no2", "pm25", "pm10"), ("dust_pm25", "dust_pm10")


def month(hour):
    """(YYYYMM, hours since the start of the month)."""
    t = time_of(hour)
    m = t.astype("datetime64[M]")
    return str(m).replace("-", ""), int((t - m) / np.timedelta64(1, "h"))


def run_name(hour):
    return str(time_of(hour)).replace("-", "").replace("T", "").replace(":", "")[:10]


class Archive:
    def __init__(self, folder, read=None, years_back=0):
        """read(path, first, count): rows of a file below the folder, for other kinds of storage. years_back: take the reanalysis of the same date that
        many years earlier, for years which it does not cover yet."""
        self.folder, self.years_back, self.files = Path(folder), years_back, {}
        self.read = read or self._read

    def _read(self, path, first, count):
        if path not in self.files:
            self.files[path] = np.load(self.folder / path, mmap_mode="r")
        return np.asarray(self.files[path][first:first + count])

    # ---------------------------------------------------------------- weather
    def fields(self, first, count, source="weather", start=None):
        """fields of the hours first .. first + count - 1. source: "weather" (monthly files), "analyses", or "forecasts" with the start of the run."""
        surface, pressure = {}, {}
        slots = range(first // 6, (first + count) // 6 + 2)
        for v in SURFACE:
            rows = []
            for h in range(first, first + count):
                if source == "forecasts":
                    rows.append((f"forecasts/{run_name(start)}/surface/{v}.npy", h - start))
                elif source == "analyses":
                    rows.append((f"analyses/{run_name(h // 6 * 6)}/surface/{v}.npy", h % 6))
                else:
                    rows.append((f"weather/surface/{month(h)[0]}/{v}.npy", month(h)[1]))
            surface[v] = rows
        for v in PRESSURE:
            rows = []
            for s in slots:
                if source == "forecasts":
                    rows.append((f"forecasts/{run_name(start)}/pressure/{v}.npy", (6 * s - start) // 6))
                elif source == "analyses":
                    rows.append((f"analyses/{run_name(6 * s)}/pressure/{v}.npy", 0))
                else:
                    rows.append((f"weather/pressure/{month(6 * s)[0]}/{v}.npy", month(6 * s)[1] // 6))
            pressure[v] = rows
        return {v: np.concatenate(self.many(rows)) for v, rows in {**surface, **pressure}.items()}

    def many(self, rows):
        return [self.read(path, k, 1) for path, k in rows]

    def weather(self, grid, first, count, mean, sd, raised=None, source="weather", start=None):
        return Weather(grid, self.fields(first, count, source, start), first, first // 6, mean, sd, raised)

    # ---------------------------------------------------------------- reanalysis
    def _slot(self, slot, names):
        """3-hourly fields of the reanalysis [names, latitude, longitude]."""
        t = time_of(3 * slot)
        if self.years_back:
            day = t.astype("datetime64[D]")
            m = day.astype("datetime64[M]")
            leap = calendar(3 * slot)[1] == 60 and m.astype(int) % 12 == 1  # 29 February becomes 28 February
            t = (m - 12 * self.years_back).astype("datetime64[D]") + (day - m - (1 if leap else 0)) + (t - day)
        m = t.astype("datetime64[M]")
        k = int((t - m) / np.timedelta64(3, "h"))
        return np.stack([self.read(f"reanalysis/{str(m).replace('-', '')}/{n}.npy", k, 1)[0].astype(np.float32) for n in names])

    def reanalysis(self, hour, names=GASES_AND_PARTICLES):
        """fields of an hour, linear between the 3-hourly fields."""
        a, f = self._slot(hour // 3, names), hour / 3 - hour // 3
        return a if f == 0 else (1 - f) * a + f * self._slot(hour // 3 + 1, names)

    def mean(self, hour, names=GASES_AND_PARTICLES):
        """mean of the 30 days before the day of an hour from one 3-hourly field a day, the hours of the day in turn."""
        last = hour // 24
        first = max(0, last - HISTORY)
        slots = [8 * (first + i) + i % 8 for i in range(max(1, last - first))]
        return sum(self._slot(s, names) for s in slots) / len(slots)

    def on_cells(self, grid):
        """hour -> (fields, their dust) of the reanalysis on the cells, for the training."""
        to_cells = None

        def cells(hour):
            nonlocal to_cells
            f, dust = (torch.as_tensor(self.reanalysis(hour, names), device=grid.device).float() for names in (GASES_AND_PARTICLES, DUST))
            to_cells = to_cells or RegularGrid(grid, 360 / f.shape[-1])
            f, dust = to_cells(f), to_cells(dust)
            return f, torch.cat([torch.zeros_like(dust), dust])
        return cells

    def spring_dust(self, years):
        """mean PM10 dust of March to May, from which prepare.dust_source maps the sources."""
        months = [f"{y}{m:02d}" for y in years for m in (3, 4, 5)]
        return sum(self.read(f"reanalysis/{m}/dust_pm10.npy", 0, 248).astype(np.float32).mean(0) for m in months) / len(months)

    def background(self, grid, hour):
        """Background of a forecast start."""
        ox = lambda h: self.reanalysis(h, ("o3", "no2")).sum(0)
        return background(grid, hour, self.mean(hour), self.mean(hour, DUST), self.reanalysis(hour), self.reanalysis(hour, DUST), ox)


def background(grid, hour, mean, mean_dust, now, now_dust, ox):
    """Background from fields on the grid of the reanalysis: four species, two sizes of dust, and ox(hour) for the Ox of any hour."""
    to_cells = RegularGrid(grid, 360 / np.shape(mean)[-1])
    cells = lambda f: to_cells(torch.as_tensor(np.asarray(f), device=grid.device).float())
    dust = lambda f: torch.cat([torch.zeros(2, grid.size, device=grid.device), cells(f)])
    last = torch.as_tensor(last_afternoon(hour, grid.lon.cpu().numpy()), device=grid.device)
    afternoon = torch.empty(grid.size, device=grid.device)
    for h in torch.unique(last).tolist():
        here = last == h
        afternoon[here] = cells(ox(max(0, h - 2)))[here]
    return Background(cells(mean), dust(mean_dust), cells(now), dust(now_dust), afternoon)
