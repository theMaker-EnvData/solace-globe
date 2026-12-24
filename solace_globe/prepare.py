"""Preparation before a training: withheld stations, process regions, weights of the reanalysis, scales of the loss, dust sources, weather statistics."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .analysis import cube_cells
from .constants import COVARIANCE, EARTH_RADIUS, SPECIES, hour_of
from .grid import unit_vectors
from .stations import matern

TRAINING = (hour_of("2022-01-01"), hour_of("2024-01-01"))
GROUPS = ("africa", "middle_east", "central_asia", "south_asia", "southeast_asia", "east_asia", "north_asia", "europe", "north_america", "central_america",
          "south_america", "oceania", "polar")
SEAS = ("arctic", "southern", "med_black_caspian", "east_asian_seas", "north_indian", "south_indian", "north_atlantic", "south_atlantic", "north_pacific",
        "south_pacific")


def points(lon, lat):
    return unit_vectors(lon, lat).numpy()


def nearest_km(points_a, points_b):
    """distance from every point of b to the nearest point of a."""
    return EARTH_RADIUS * 2 * np.arcsin(np.clip(cKDTree(points_a).query(points_b, workers=-1)[0] / 2, 0, 1))


# ---------------------------------------------------------------- stations
def withhold(lon, lat, share=0.1, seed=0):
    """True for the stations of every tenth cell of about 150 km, drawn at random; whole cells are withheld, so that no station in use is close by."""
    cell = cube_cells(lon, lat)
    kept = np.unique(cell)
    return np.isin(cell, np.random.default_rng(seed).choice(kept, max(1, int(len(kept) * share)), replace=False))


def reporting(record, period=TRAINING):
    """[4, stations]: the station has the species on more than 30 % of the days of the period (first hour of the day)."""
    return np.isfinite(np.asarray(record[period[0]:period[1]:24, :4], np.float32)).mean(0) > 0.3


# ---------------------------------------------------------------- regions
def group_of(lon, lat, code):
    """group of a country without a region of its own, by its centroid."""
    if code in ("ATA", "GRL") or lat < -60:
        return "polar"
    if lon < -30:
        return "north_america" if lat > 23 else "central_america" if lat > 7 and lon > -118 else "south_america"
    if -20 <= lon < 52 and lat < 37 and not (lon > 34 and lat > 12):
        return "africa"
    if 34 <= lon < 63 and 12 <= lat < 42:
        return "middle_east"
    if lat >= 35 and lon < 45:
        return "europe"
    if lat >= 55 or (lat >= 50 and lon >= 45):
        return "north_asia"
    if 46 <= lon < 90 and 35 <= lat < 56:
        return "central_asia"
    if 60 <= lon < 98 and lat < 37:
        return "south_asia"
    if lon >= 92 and lat < 22:
        return "southeast_asia" if lat > -11 or lon < 120 else "oceania"
    if lon >= 110 and lat < -10:
        return "oceania"
    if lon >= 73:
        return "east_asia"
    return "africa" if lat < 20 else "middle_east"


def sea_of(lon, lat):
    if lat > 66:
        return "arctic"
    if lat < -50:
        return "southern"
    if (30 <= lat <= 47 and -6 <= lon <= 42) or (36 <= lat <= 47.5 and 46 <= lon <= 55.5):
        return "med_black_caspian"
    if (100 <= lon <= 130 and 0 <= lat <= 45) or (127 <= lon <= 142 and 33 <= lat <= 52):
        return "east_asian_seas"
    if 20 <= lon < 100 and lat >= 0:
        return "north_indian"
    if 20 <= lon < 120 and lat < 0 and not (lon > 115 and lat > -10):
        return "south_indian"
    if lat >= 0:
        return "north_atlantic" if -100 <= lon < 20 and not (lon < -83 and lat < 17) else "north_pacific"
    return "south_atlantic" if -70 <= lon < 20 else "south_pacific"


def split(x, k, seed=0, rounds=30):
    """k-means of the points x [n, 3]."""
    centre = x[np.random.default_rng(seed).choice(len(x), k, replace=False)]
    for _ in range(rounds):
        part = cKDTree(centre).query(x)[1]
        centre = np.stack([x[part == j].mean(0) if (part == j).any() else centre[j] for j in range(k)])
    return cKDTree(centre).query(x)[1]


def regions(grid, country, land, codes, lon, lat, ozone):
    """region number of every cell and the names of the regions. country [cells]: number of the country, -1 at sea; land [cells]: True on land; codes
    {number: three-letter code}; lon, lat: stations with ozone [True, False] in use. A country with at least 20 of them is a region, one with 200 or more is
    split into up to eight; the others form 13 groups; the sea has ten basins, which come last."""
    cells = grid.xyz.double().cpu().numpy()
    cell_lon, cell_lat = grid.lon.cpu().numpy(), grid.lat.cpu().numpy()
    at = country[cKDTree(cells).query(points(lon, lat))[1]]
    region, names = np.full(grid.size, -1), []
    counts = {c: int(((at == c) & ozone).sum()) for c in np.unique(country[country >= 0])}
    for c, n in sorted(counts.items(), key=lambda x: -x[1]):
        inside = np.where((country == c) & land)[0]
        if n < 20 or not len(inside):
            continue
        k = min(8, n // 100) if n >= 200 else 1
        part = split(cells[inside], k) if k > 1 else np.zeros(len(inside), int)
        for j in range(k):
            region[inside[part == j]] = len(names)
            names.append(codes.get(c, str(c)) + (f"_{j + 1}" if k > 1 else ""))
    first = len(names)
    names += [f"rest_{g}" for g in GROUPS]
    centre = {}
    for c in np.unique(country[country >= 0]):
        v = cells[country == c].mean(0)
        v /= np.linalg.norm(v)
        centre[c] = float(np.degrees(np.arctan2(v[1], v[0]))), float(np.degrees(np.arcsin(v[2])))
    for i in np.where((region < 0) & (land | (country >= 0)))[0]:
        c = country[i]
        region[i] = first + GROUPS.index(group_of(*(centre[c] if c >= 0 else (float(cell_lon[i]), float(cell_lat[i]))), codes.get(c, "")))
    first = len(names)
    names += [f"sea_{s}" for s in SEAS]
    for i in np.where(region < 0)[0]:
        region[i] = first + SEAS.index(sea_of(float(cell_lon[i]), float(cell_lat[i])))
    used, region = np.unique(region, return_inverse=True)
    return region.ravel(), [names[i] for i in used]


# ---------------------------------------------------------------- weights and scales
def far_weight(grid, lon, lat, counted):
    """[4, cells]: weight of the reanalysis in the starting fields, 1 - Matern correlation at the distance to the nearest station counted [4, stations]."""
    return _by_distance(grid, lon, lat, counted, lambda d, length: 1 - matern(torch.from_numpy(d / length)).numpy())


def far_term_weight(grid, lon, lat, counted):
    """[4, cells]: weight of the reanalysis in the loss, zero within one correlation length of a station."""
    return _by_distance(grid, lon, lat, counted, lambda d, length: np.where(d > length, 1 - np.exp(-(d - length) / length), 0.0))


def _by_distance(grid, lon, lat, counted, f):
    x, cells = points(lon, lat), grid.xyz.cpu().numpy().astype(np.float64)
    return np.stack([f(nearest_km(x[counted[k]], cells), COVARIANCE[s][0]) for k, s in enumerate(SPECIES)]).astype(np.float32)


def persistence_error(record, in_use, period=TRAINING, hours=96, samples=1500, seed=11):
    """[hours, 5]: RMSE of the value of the start hour kept for 1 .. hours, over random starts."""
    squares, n, used = np.zeros((hours, 5)), np.zeros((hours, 5)), np.where(in_use)[0]
    for h in np.random.default_rng(seed).integers(period[0], period[1] - hours - 1, samples):
        o = np.asarray(record[h:h + hours + 1], np.float64)[:, :, used]
        d = o[1:] - o[:1]
        squares += np.nansum(d ** 2, -1)
        n += np.isfinite(d).sum(-1)
    return np.where(n > 0, np.sqrt(squares / np.maximum(n, 1)), 1.0).astype(np.float32)


def highest(record, in_use, period=TRAINING):
    """[4]: 99.9th percentile of the station values, every sixth hour."""
    v = np.asarray(record[period[0]:period[1]:6, :4], np.float32)[:, :, np.where(in_use)[0]]
    return np.array([np.nanpercentile(v[:, k], 99.9) for k in range(4)], np.float32)


def dust_source(lon, lat, dust):
    """map of the dust sources from the mean spring PM10 dust of the reanalysis on the cells: zero below 30 ug m-3, elsewhere relative to the 99th percentile
    of its zone, at most 1."""
    zone = np.select([(lon >= -20) & (lon < 65) & (lat >= 10) & (lat < 42), (lon >= 65) & (lon < 130) & (lat >= 25) & (lat < 55), (lon >= 110) & (lat < -10),
                      lon < -30, (lon >= -20) & (lon < 60) & (lat < 10)], [0, 1, 2, 3, 4], 5)
    out = np.zeros(len(dust), np.float32)
    for z in range(6):
        inside = (zone == z) & (dust > 30)
        if inside.sum() >= 20:
            out[inside] = np.minimum(dust[inside] / np.quantile(dust[inside], 0.99), 1.0)
    return out


def weather_statistics(archive, grid, period=TRAINING, samples=60, seed=1):
    """mean and standard deviation of the ten inputs of the networks over random hours."""
    parts = []
    for h in np.random.default_rng(seed).integers(period[0], period[1] - 3, samples):
        w = archive.weather(grid, int(h), 2, np.zeros(10), np.ones(10))
        parts.append(w.at(int(h))["inputs"][:, ::37].cpu().numpy())
    v = np.concatenate(parts, 1)
    return v.mean(1).astype(np.float32), np.maximum(v.std(1), 1e-3).astype(np.float32)
