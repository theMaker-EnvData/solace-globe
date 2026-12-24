"""The packaged case: a forecast from one evaluation start, with weather on a grid of 1 degree."""
import time
from pathlib import Path

import numpy as np
import torch

from .archive import background
from .constants import OBSERVED, SPECIES, time_of
from .folder import Folder
from .forecast import begin, run
from .inputs import Observed, from_stations, without_reanalysis as stations_only
from .weather import PRESSURE, SURFACE, Weather


class Case:
    def __init__(self, path, folder):
        self.path, self.folder = Path(path), folder
        with np.load(self.path / "case.npz") as z:
            d = {k: z[k] for k in z.files}
        self.hour, device = int(d["hour"]), folder.grid.device
        self.weather = Weather(folder.grid, {v: d[v] for v in SURFACE + PRESSURE}, self.hour, self.hour // 6, folder.mean, folder.sd)
        self.observed = Observed(*(torch.as_tensor(d[f"stations_{k}"].astype(np.float32), device=device) for k in ("mean", "now", "afternoon")))
        first, ox = int(d["reanalysis_ox_first"]), d["reanalysis_ox"].astype(np.float32)

        def ox_at(hour):
            k, f = hour // 3 - first, hour / 3 - hour // 3
            return ox[k] if f == 0 else (1 - f) * ox[k] + f * ox[k + 1]
        self.background = background(folder.grid, self.hour, *(d[f"reanalysis_{k}"].astype(np.float32) for k in ("mean", "mean_dust", "now", "now_dust")), ox_at)
        self.truth = d["withheld_observed"]  # [hours, 5, withheld stations]

    def start(self, without_reanalysis=False):
        f = self.folder
        return stations_only(f.stations, self.observed, f.land) if without_reanalysis else from_stations(f.stations, self.observed, self.background)

    def expected(self, name):
        with np.load(self.path / "expected.npz") as z:
            return z[name]

    def run(self, hours=24, without_reanalysis=False, keep=()):
        """values at all stations [hours, 5, stations] and fields; without the reanalysis there is no map of the dust sources either."""
        m, source = self.folder.model, self.folder.model.dust_source.clone()
        if without_reanalysis:
            m.dust_source.zero_()
        start = self.start(without_reanalysis)
        out = run(m, self.folder.stations, begin(m, start, self.weather, self.hour), self.weather, start.pattern[1:], hours, keep)
        m.dust_source.copy_(source)
        return out


def example(a):
    clock = time.time()
    f = Folder(a.model, a.device)
    case = Case(a.case, f)
    size = sum(p.numel() for p in f.model.parameters())
    print(f"model with {size:,} parameters on {f.grid.size:,} cells, {len(f.table['lon']):,} stations; read in {time.time() - clock:.0f} s")
    clock, name = time.time(), "without_reanalysis" if a.without_reanalysis else "standard"
    values = case.run(a.hours, a.without_reanalysis)[0][:, :, torch.as_tensor(f.table["withheld"])].numpy()
    print(f"forecast of {a.hours} h from {time_of(case.hour)} UTC on {a.device} in {time.time() - clock:.0f} s")
    difference = np.abs(values - case.expected(name)[:a.hours])
    print("largest difference from the expected values: " + ", ".join(f"{s} {difference[:, k].max():.3g}" for k, s in enumerate(OBSERVED)))
    y, now = case.truth[:a.hours], case.observed.now[:, torch.as_tensor(f.table["withheld"])].cpu().numpy()
    print("withheld stations, RMSE of the forecast / of the station's own value at the start, which the forecast does not know:")
    for k, s in enumerate(SPECIES):
        ok = np.isfinite(y[:, k]) & np.isfinite(now[k])[None]
        rmse = lambda x: float(np.sqrt(np.mean((np.broadcast_to(x, y[:, k].shape)[ok] - y[:, k][ok]) ** 2)))
        print(f"  {s:5s} {rmse(values[:, k]):6.2f} / {rmse(now[k]):6.2f}   ({int(ok.any(0).sum())} stations)")
