"""Model folder: weights.npz (parameters by name), static.npz (regions, weights and scales from prepare.py) and stations.csv."""
import csv
from pathlib import Path

import numpy as np
import torch

from .constants import SPECIES
from .grid import Grid
from .model import Model
from .prepare import far_term_weight, far_weight
from .stations import Stations

COLUMNS = ("id", "network", "country", "lon", "lat", "withheld") + tuple(s.lower() for s in SPECIES)


def read_stations(path):
    """stations.csv -> arrays by column; "reported" [4, stations]: the species that count for the weight of the reanalysis."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    t = {k: np.array([r[k] for r in rows]) for k in ("id", "network", "country")}
    t["lon"], t["lat"] = (np.array([float(r[k]) for r in rows]) for k in ("lon", "lat"))
    t["withheld"] = np.array([r["withheld"] == "1" for r in rows])
    t["reported"] = np.array([[r[s.lower()] == "1" for r in rows] for s in SPECIES])
    return t


def write_stations(path, table):
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(COLUMNS)
        for i in range(len(table["lon"])):
            place = f"{table['lon'][i]:.6f}", f"{table['lat'][i]:.6f}"
            out.writerow([table["id"][i], table["network"][i], table["country"][i], *place, int(table["withheld"][i]), *(int(v) for v in table["reported"][:, i])])


class Folder:
    def __init__(self, path, device="cpu", weights="weights.npz"):
        self.path = Path(path)
        with np.load(self.path / "static.npz") as z:
            self.static = {k: z[k] for k in z.files}
        self.grid = Grid(int(self.static["n"]), device)
        self.grid.set_regions(self.static["region"])
        self.table = t = read_stations(self.path / "stations.csv")
        self.counted = t["reported"] & ~t["withheld"]
        self.stations = Stations(self.grid, t["lon"], t["lat"], ~t["withheld"], far_weight(self.grid, t["lon"], t["lat"], self.counted))
        self.land = torch.as_tensor(self.static["land"].astype(np.float32), device=self.grid.device)  # land share of the cells
        self.model = Model(self.grid).to(self.grid.device)
        self.model.dust_source.copy_(torch.as_tensor(self.static["dust_source"].astype(np.float32)))
        if self.grid.n >= 2304:
            self.model.largest = 0.9  # fewer diffusion sub-steps on 4-km cells
        if "vegetation" in self.static:
            self.model.set_vegetation(torch.as_tensor(self.static["vegetation"].astype(np.float32), device=self.grid.device))
        if (self.path / weights).exists():
            load_weights(self.model, self.path / weights)
        self.mean, self.sd = self.static["mean"], self.static["sd"]  # of the weather inputs

    def far_term_weight(self):
        return far_term_weight(self.grid, self.table["lon"], self.table["lat"], self.counted)


def load_weights(model, path):
    with np.load(path) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)


def save_weights(model, path):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in model.named_parameters()})
