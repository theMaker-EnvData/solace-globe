"""Fire radiative power of satellite detections on the cells (NASA FIRMS archives of MODIS and VIIRS)."""
from pathlib import Path

import numpy as np
import torch

from .constants import EPOCH
from .grid import locate, unit_vectors


class Fires:
    def __init__(self, grid, hour, cell, power, satellites):
        """one row per detection or sum of detections: hour since EPOCH, cell, MW; satellites: number of satellites in the record."""
        order = np.argsort(hour, kind="stable")
        self.hour, self.cell, self.power = (np.asarray(v)[order] for v in (hour, cell, power))
        overpasses = 2.0 / torch.cos(torch.deg2rad(grid.lat)).clamp(min=1 / 6)  # a day and satellite, more often towards the poles
        self.grid, self.looks = grid, overpasses.cpu().numpy() * max(satellites, 1)

    def last_day(self, hour):
        """mean power of the 24 h before an hour, MW per cell."""
        a, b = np.searchsorted(self.hour, [hour - 24, hour])
        total = np.zeros(self.grid.size)
        np.add.at(total, self.cell[a:b], self.power[a:b].astype(np.float64))
        return torch.as_tensor((total / self.looks).astype(np.float32), device=self.grid.device)


def read_firms(grid, files):
    """Fires from the CSV files of the FIRMS archives: vegetation fires (type 0) with a confidence of at least 30 % (MODIS) or nominal and high (VIIRS)."""
    import pandas as pd
    parts, satellites = [], set()
    for f in map(Path, files):
        d = pd.read_csv(f, dtype={"acq_time": str, "confidence": str, "satellite": str})
        if "type" in d:
            d = d[d["type"] == 0]
        number = pd.to_numeric(d["confidence"], errors="coerce")
        d = d[np.where(number.notna(), number >= 30, d["confidence"].str.lower().str[0].isin(["n", "h"]))]
        time = pd.to_datetime(d["acq_date"]) + pd.to_timedelta(d["acq_time"].str.zfill(4).str[:2].astype(int), unit="h")
        hour = ((time.to_numpy("datetime64[h]") - EPOCH) / np.timedelta64(1, "h")).astype(np.int64)
        parts.append((hour, cell_of(grid.n, d["longitude"], d["latitude"]), d["frp"].to_numpy(np.float32)))
        satellites |= set(d["satellite"])
    return Fires(grid, *(np.concatenate(v) for v in zip(*parts)), len(satellites))


def cell_of(n, lon, lat):
    """cell that holds a point."""
    face, i, j = locate(unit_vectors(lon, lat), n)
    i, j = (torch.floor(k + 0.5).long().clamp(0, n - 1) for k in (i, j))
    return ((face * n + j) * n + i).numpy()
