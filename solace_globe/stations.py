"""Stations on the grid: values of a field at the stations and optimal interpolation of station values to the cells.

The background of the interpolation is the mean of the stations with the weights exp(-r / L), the increments have a Matern covariance of smoothness 3/2.
The length L and the diagonal (small-scale variance plus observation error) are in constants.COVARIANCE; they were fitted to the dense network of the
Republic of Korea."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .constants import COVARIANCE, EARTH_RADIUS, MIN_STATIONS, SPECIES
from .grid import unit_vectors

NEGLIGIBLE = 1e-6  # cells in which the stations have a smaller weight take no interpolated field


def decay(q):
    """exp(-q). Results below the range of single precision take a CPU many times longer, so q ends at 80."""
    return torch.exp(-q.clamp(max=80.0))


def matern(q):
    """correlation at the distance q in units of the length."""
    s = 3 ** 0.5 * q
    return (1 + s) * decay(s)


def arc(cos):
    """distance in km from the cosine of the angle."""
    return EARTH_RADIUS * torch.acos(cos.clamp(-1, 1))


class Stations:
    def __init__(self, grid, lon, lat, in_use, far=None, chunk=None):
        """in_use [stations]: False for the withheld stations. far [4, cells]: weight of the values from elsewhere, 1 - matern(d / L) with the distance d
        to the nearest station in use that reported the species on more than 30 % of the training days (prepare.far_weight). chunk: cells at a time."""
        self.grid, self.chunk = grid, chunk or (1024 if torch.device(grid.device).type == "cpu" else 16384)
        self.lon, self.lat = np.asarray(lon, float), np.asarray(lat, float)
        self.xyz = unit_vectors(np.asarray(lon, np.float32), np.asarray(lat, np.float32)).to(grid.device)
        self.cells, weights = grid.corners(unit_vectors(self.lon, self.lat))
        self.share = weights.float().to(grid.device)
        self.in_use = torch.as_tensor(np.asarray(in_use, bool), device=grid.device)
        self.far = None if far is None else torch.as_tensor(np.asarray(far, np.float32), device=grid.device)

    def read(self, field):
        """field [..., cells] at the stations."""
        return sum(self.share[q] * field.index_select(-1, self.cells[q]) for q in range(4))

    def solve(self, values, k):
        """weights of the increments of species k: (numbers of the stations used, their values, solution), None with fewer than ten stations.
        values [stations], NaN: missing."""
        length, nugget = COVARIANCE[SPECIES[k]]
        used = (torch.isfinite(values) & self.in_use).nonzero()[:, 0]
        if len(used) < MIN_STATIONS:
            return None
        x, y = self.xyz[used], values[used]
        d = arc(x @ x.T).float()
        near = decay(d / length)
        background = (near @ y) / near.sum(1)
        c = matern(d / length)
        c.diagonal().add_(nugget)
        return used, y, torch.cholesky_solve((y - background)[:, None], torch.linalg.cholesky(c))[:, 0]

    def fields(self, values, k, where=None):
        """interpolated fields of several sets of values [sets, stations] of species k: a list of [cells], None for a set with fewer than ten stations.
        where [cells]: the cells that need them, by default those in reach of the stations; the fields are 0 elsewhere. The background goes to 0 at
        about 28 lengths from the stations of the set."""
        solved = {j: v for j, v in ((j, self.solve(v, k)) for j, v in enumerate(values)) if v is not None}
        y, seen, increment = (values.new_zeros(values.shape[1], len(solved)) for _ in range(3))
        for q, (used, value, solution) in enumerate(solved.values()):
            y[used, q], seen[used, q], increment[used, q] = value, 1.0, solution
        used = seen.any(1).nonzero()[:, 0]
        cells = (self.far[k] < 1 - NEGLIGIBLE if where is None else where).nonzero()[:, 0]
        out = torch.zeros(len(solved), self.grid.size, device=self.grid.device)
        if len(used):
            for c in cells.split(self.chunk):
                out[:, c] = interpolate(self.grid.xyz[c], self.xyz[used].float(), y[used], seen[used], increment[used], COVARIANCE[SPECIES[k]][0])[0].T
        out = dict(zip(solved, out.clamp(min=0)))
        return [out.get(j) for j in range(len(values))]

    def join(self, field, k, far):
        """species k: the interpolated field near the stations, the field far elsewhere."""
        return far if field is None else (1 - self.far[k]) * field + self.far[k] * far

    def sums(self, values, length):
        """[n, cells]: sums of the station values [stations, n] with the weights exp(-r / length)."""
        used, out = values.any(1).nonzero()[:, 0], torch.zeros(values.shape[1], self.grid.size, device=self.grid.device)
        for a in range(0, self.grid.size, self.chunk):
            out[:, a:a + self.chunk] = (decay(arc(self.grid.xyz[a:a + self.chunk] @ self.xyz[used].float().T) / length) @ values[used]).T
        return out.clamp(min=0)

    def far_weight(self, reporting, length):
        """1 - matern(d / length) with the distance d of every cell to the nearest station of reporting [stations] that is in use."""
        x = self.xyz[reporting & self.in_use].cpu().numpy()
        if not len(x):
            return torch.ones(self.grid.size, device=self.grid.device)
        centre = self.grid.xyz.double().cpu().numpy()
        chord = cKDTree(x / np.linalg.norm(x, axis=1, keepdims=True)).query(centre / np.linalg.norm(centre, axis=1, keepdims=True), workers=-1)[0]
        d = EARTH_RADIUS * 2 * np.arcsin(np.clip(chord / 2, 0, 1))
        return (1 - matern(torch.from_numpy(d / length))).float().to(self.grid.device)


def interpolate(points, x, y, seen, increment, length):
    """background and increments at the points [m, 3] for sets of values y [stations, sets] that are present where seen is 1, and the distance to the
    stations in units of the length [m, stations]."""
    r = arc(points @ x.T) / length
    near = decay(r)
    return (near @ y) / (near @ seen).clamp(min=1e-12) + matern(r) @ increment, r
