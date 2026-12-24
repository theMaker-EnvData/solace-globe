"""Analyses of the paper that go beyond the comparison of forecasts: what a station is worth, whether forecasts carry the errors of the reanalysis, how
long a correction of the start lasts, and how far the reanalysis is from the stations."""
import numpy as np
from scipy.spatial import cKDTree

from .evaluate import interval
from .grid import centres, unit_vectors


def _weights(rng, n, draws):
    w = np.ones((draws + 1, n))
    w[1:] = rng.multinomial(n, np.full(n, 1 / n), draws)
    return w


def cube_cells(lon, lat, n=64):
    """nearest cell of the cube with n x n cells per face; the withheld stations of the paper fill whole cells of n = 64 (about 150 km)."""
    return cKDTree(centres(n).numpy()).query(unit_vectors(lon, lat).numpy())[1]


# ---------------------------------------------------------------- worth of a station
def daily_rmse(forecast, observed, seen, given, least):
    """RMSE of daily means per station over the hours given [leads] of the day; days on which all of them were seen."""
    starts, leads, stations = forecast.shape
    day = lambda v: v.reshape(starts, leads // 24, 24, stations)
    full = day(seen | ~given[None, :, None]).all(2)
    mean = lambda v: day(np.where(np.isfinite(v), v, 0) * given[None, :, None]).sum(2) / np.maximum(given.reshape(-1, 24).sum(1), 1)[None, :, None]
    n = full.sum((0, 1))
    squared = np.where(full, (mean(forecast) - mean(observed)) ** 2, 0).sum((0, 1), dtype=np.float64)
    return np.where(n >= least, np.sqrt(squared / np.maximum(n, 1)), np.nan)


def advantage(forecast, reference, observed, least=40):
    """ln(RMSE of the forecast / RMSE of the reference) of the daily means of days 1-4 at every station."""
    f, r, y = (np.asarray(v, np.float32) for v in (forecast, reference, observed))
    seen, given = np.isfinite(f) & np.isfinite(r) & np.isfinite(y), np.isfinite(r).any((0, 2))
    return np.log(daily_rmse(f, y, seen, given, least) / daily_rmse(r, y, seen, given, least))


def station_worth(in_use, withheld, cell_in_use, cell_withheld, rng=None, draws=2000):
    """advantage at the stations in use less that at the withheld stations. Both groups come from one random draw of cells, so the difference is the effect
    of the station itself. Returns the two means and the effect with intervals from resampled cells."""
    rng, means = rng or np.random.default_rng(0), []
    for v, cell in ((in_use, cell_in_use), (withheld, cell_withheld)):
        ok = np.isfinite(v)
        kept, column = np.unique(np.asarray(cell)[ok], return_inverse=True)
        total, n = np.bincount(column, v[ok], minlength=len(kept)), np.bincount(column, minlength=len(kept)).astype(float)
        w = _weights(rng, len(kept), draws)
        means.append((w @ total) / np.maximum(w @ n, 1e-9))
    percent = lambda v: 100 * (np.exp(v) - 1)
    return {"in use": interval(percent(means[0])), "withheld": interval(percent(means[1])), "effect": interval(percent(means[0] - means[1]))}


# ---------------------------------------------------------------- errors of the reanalysis in other forecasts
def correlation(x, y, w):
    """correlation of x and y [n] under the weights w [draws, n]."""
    s = w.sum(1)
    mx, my = (w @ x) / s, (w @ y) / s
    return ((w @ (x * y)) / s - mx * my) / np.sqrt(np.maximum(((w @ (x * x)) / s - mx ** 2) * ((w @ (y * y)) / s - my ** 2), 1e-20))


def mean_errors(forecasts, observed, region, least=100):
    """{name: ln((mean forecast + 1) / (mean observation + 1)) less the mean of its region} of the stations with enough common hours, and their indices."""
    f = {k: np.asarray(v, np.float32) for k, v in forecasts.items()}
    y = np.asarray(observed, np.float32)
    seen = np.isfinite(y) & np.all([np.isfinite(v) for v in f.values()], 0)
    n = seen.sum((0, 1))
    kept = np.nonzero(n >= least)[0]
    level = lambda v: np.log(np.where(seen, v, 0).sum((0, 1), dtype=np.float64)[kept] / n[kept] + 1)
    names, group = np.unique(np.asarray(region)[kept].astype(str), return_inverse=True)
    inner = lambda v: v - (np.bincount(group, v) / np.bincount(group))[group]
    return kept, {k: inner(level(v) - level(y)) for k, v in f.items()}


def shared_error(forecasts, observed, region, block, reference, rng=None, draws=2000, least=100):
    """correlation of the station mean errors of every forecast with those of the reference."""
    kept, e = mean_errors(forecasts, observed, region, least)
    blocks, column = np.unique(np.asarray(block)[kept], return_inverse=True)
    w = _weights(rng or np.random.default_rng(0), len(blocks), draws)[:, column]
    return {k: interval(correlation(v, e[reference], w)) for k, v in e.items() if k != reference}


# ---------------------------------------------------------------- memory of the start
def correction_left(corrected, plain, corrected_start, plain_start, seen, block, rng=None, draws=2000, least=5):
    """share of a correction of the start that is left in the forecast: slope through the origin of the mean ln ratio of the two forecasts on that of the two
    starts, over the stations. corrected, plain, seen [starts, steps, stations]; *_start [starts, stations]."""
    now = np.where(seen, np.log((np.maximum(corrected, 0) + 1) / (np.maximum(plain, 0) + 1)), 0)
    first = np.where(seen, np.log((corrected_start + 1) / (plain_start + 1))[:, None], 0)
    n = seen.sum((0, 1))
    kept = n >= least
    x, y = (v.sum((0, 1), dtype=np.float64)[kept] / n[kept] for v in (first, now))
    blocks, column = np.unique(np.asarray(block)[kept], return_inverse=True)
    w = _weights(rng or np.random.default_rng(0), len(blocks), draws)
    add = lambda v: w @ np.bincount(column, v, minlength=len(blocks))
    return interval(add(x * y) / np.maximum(add(x * x), 1e-12))


# ---------------------------------------------------------------- distance of the reanalysis from the stations
def gap(observed, field, least_hours=6, least_days=120):
    """per station of 3-hourly values [times, stations]: mean observation and mean field on the common samples, correlation of the daily means."""
    days = len(observed) // 8
    seen = (np.isfinite(observed) & np.isfinite(field))[:8 * days].reshape(days, 8, -1)
    n = seen.sum(1)

    def daily(v):
        m = np.where(seen, v[:8 * days].reshape(days, 8, -1), 0).sum(1, dtype=np.float64) / np.maximum(n, 1)
        return np.where(n < least_hours, np.nan, m)
    y, f = daily(observed), daily(field)
    ok = np.isfinite(y)
    count = np.maximum(ok.sum(0), 1)
    y, f = np.where(ok, y, 0), np.where(ok, f, 0)
    my, mf = y.sum(0) / count, f.sum(0) / count
    dy, df = np.where(ok, y - my, 0), np.where(ok, f - mf, 0)
    r = (dy * df).sum(0) / np.sqrt(np.maximum((dy ** 2).sum(0) * (df ** 2).sum(0), 1e-12))
    out = np.stack([my, mf, r], 1)
    out[ok.sum(0) < least_days] = np.nan
    return out


def gap_summary(out):
    """median ratio field / observation, share of stations outside a factor of 1.5, mean difference, median correlation."""
    v = out[np.isfinite(out[:, 0])]
    ratio = np.log((v[:, 1] + 1e-3) / (v[:, 0] + 1e-3))
    return {"stations": len(v), "median ratio": float(np.exp(np.median(ratio))), "outside 1.5": float((np.abs(ratio) > np.log(1.5)).mean()),
            "difference": float((v[:, 1] - v[:, 0]).mean()), "median correlation": float(np.nanmedian(v[:, 2]))}
