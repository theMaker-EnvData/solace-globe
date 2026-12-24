"""Comparison of forecasts with the observations and with each other.

A comparison uses one common sample, the hours at which the observation and all forecasts exist. Sums are kept for every start time, lead time and cell of
1.5 degrees; intervals (5-95 %) follow from resampled start times, cells or both."""
import numpy as np

COUNTRIES = {"east_asia": "KR JP CN TW HK MN MO", "north_america": "US CA MX PR", "south_asia": "IN PK BD NP LK BT AF", "oceania": "AU NZ",
             "europe": "GB IE FR DE IT ES PT NL BE LU CH AT PL CZ SK HU SI HR BA RS ME MK AL XK GR BG RO DK SE NO FI EE LV LT IS MT CY AD GI TR"}
WINDOWS = {"1": (1, 1), "12": (12, 12), "1-24": (1, 24), "25-48": (25, 48), "49-72": (49, 72), "73-96": (73, 96), "25-96": (25, 96), "1-96": (1, 96)}
SUMS = ("n", "error", "error2", "forecast", "forecast2", "observed", "observed2", "product", "hit", "miss", "false")


def region_of(country, network=None):
    """region name of every station from its two-letter country code; stations reported to the European Environment Agency count as Europe."""
    country = np.asarray(country).astype(str)
    out = np.full(len(country), "other", object)
    for name, codes in COUNTRIES.items():
        out[np.isin(country, codes.split())] = name
    if network is not None:
        out[np.char.startswith(np.asarray(network).astype(str), "EEA")] = "europe"
    return out


def blocks(lat, lon, size=1.5):
    """number of the latitude-longitude block of about equal size that holds a station."""
    j = np.floor(np.asarray(lat, float) / size)
    i = np.floor(np.asarray(lon, float) * np.cos(np.radians((j + 0.5) * size)) / size)
    return np.unique(np.stack([j, i], 1), axis=0, return_inverse=True)[1].ravel()


def interval(v):
    """(value of the sample, 5 %, 95 %) from [1 + draws]."""
    return [float(v[0]), *(float(x) for x in np.nanpercentile(v[1:], [5, 95]))]


def scores(s):
    """{score: array} from sums [11, ...]."""
    n, e, e2, f, f2, y, y2, fy, hit, miss, false = s
    n = np.maximum(n, 1e-9)
    vf, vy = f2 / n - (f / n) ** 2, y2 / n - (y / n) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"rmse": np.sqrt(e2 / n), "bias": e / n, "corr": (fy / n - f * y / n ** 2) / np.sqrt(vf * vy), "sd_ratio": np.sqrt(vf / vy),
                "csi": hit / (hit + miss + false), "pod": hit / (hit + miss)}


class Comparison:
    def __init__(self, forecasts, observed, block, limit, rng=None, draws=1000, by=("starts", "cells")):
        """forecasts {name: [starts, leads, stations]}, observed [starts, leads, stations], block [stations] (see blocks), limit: alert limit."""
        self.names, rng = list(forecasts), rng or np.random.default_rng(0)
        y = np.asarray(observed, np.float64)
        f = np.stack([np.asarray(forecasts[k], np.float64) for k in self.names])
        seen = np.isfinite(y) & np.isfinite(f).all(0)
        kept, column = np.unique(block, return_inverse=True)
        member = np.zeros((len(column), len(kept)))
        member[np.arange(len(column)), column] = 1
        add = lambda v: np.where(seen, v, 0).astype(np.float64) @ member
        y, f = np.nan_to_num(y), np.nan_to_num(f)
        event, (runs, starts, leads, _), cells = y >= limit, f.shape, len(kept)
        s = np.zeros((len(SUMS), runs, starts, leads, cells))
        for r, x in enumerate(f):
            alert = x >= limit
            for i, v in enumerate((np.ones_like(y), x - y, (x - y) ** 2, x, x ** 2, y, y ** 2, x * y, alert & event, event & ~alert, alert & ~event)):
                s[i, r] = add(v)
        self.size = {"stations": int(seen.any((0, 1)).sum()), "blocks": cells, "hours": int(seen.sum())}

        def weights(n):
            w = np.ones((draws + 1, n))
            w[1:] = rng.multinomial(n, np.full(n, 1 / n), draws)
            return w
        wc = weights(cells) if "cells" in by else None
        wt = weights(starts) if "starts" in by else None
        if wt is None:
            self.sums = np.moveaxis(s.sum(2) @ wc.T, -1, 0)
        elif wc is None:
            self.sums = np.tensordot(wt, s.sum(-1), (1, 2))
        else:
            flat = np.moveaxis(s, 2, 0).reshape(starts, -1)
            self.sums = np.stack([(wt[b] @ flat).reshape(len(SUMS), runs, leads, cells) @ wc[b] for b in range(draws + 1)])  # [draw, sum, run, lead]

    def scores(self, window="25-96"):
        """{score: [1 + draws, runs]} of the hours of a window."""
        first, last = WINDOWS[window]
        return scores(np.moveaxis(self.sums[..., first - 1:last].sum(-1), 1, 0))

    def table(self, window="25-96"):
        return {name: {k: interval(v[:, i]) for k, v in self.scores(window).items()} for i, name in enumerate(self.names)}

    def pair(self, a, b, window="25-96"):
        """RMSE of a against b in per cent, differences a - b of correlation and CSI."""
        q, i, j = self.scores(window), self.names.index(a), self.names.index(b)
        return {"rmse_percent": interval(100 * (q["rmse"][:, i] / q["rmse"][:, j] - 1)), **{k: interval(q[k][:, i] - q[k][:, j]) for k in ("corr", "csi")}}

    def better_from(self, a, b):
        """lead hour from which a has the smaller error to the end (squared errors in a running mean of 3 h); one more than the last lead: never."""
        e = scores(np.moveaxis(self.sums, 1, 0))["rmse"] ** 2
        d = e[:, self.names.index(a)] - e[:, self.names.index(b)]
        worse = np.stack([np.convolve(np.pad(x, 1, mode="edge"), np.ones(3) / 3, "valid") for x in d]) >= 0
        return interval(np.where(worse.any(1), worse.shape[1] + 1 - np.argmax(worse[:, ::-1], 1), 1).astype(float))

    def share(self, x, a, b, window="25-96"):
        """part of the difference in RMSE between a and b that x reproduces."""
        r = self.scores(window)["rmse"]
        x, a, b = (r[:, self.names.index(k)] for k in (x, a, b))
        return interval((x - a) / (b - a))


def alert_level(forecast, observed, limit, step=0.5, events=500):
    """value of the forecast at which it gives as many alerts as there were events, never above the limit; the limit itself after fewer than 500 events.
    Learned on one year and used in another."""
    seen = np.isfinite(forecast) & np.isfinite(observed)
    x, count = np.floor(np.asarray(forecast)[seen] / step), int((np.asarray(observed)[seen] >= limit).sum())
    if count < events:
        return limit
    top = int(round(limit / step))
    alerts = np.cumsum(np.bincount(np.clip(x, 0, 2399).astype(int), minlength=2400)[::-1])[::-1]
    enough = np.nonzero(alerts >= count)[0]
    return min(int(enough[-1]), top) * step if len(enough) else limit


def moved(forecast, value_now, forecast_now):
    """forecast [leads, stations] moved by its difference from the station at the start, which fades with 12 h."""
    fade = np.exp(-np.arange(1, len(forecast) + 1) / 12.0)[:, None]
    return np.maximum(forecast + np.nan_to_num(value_now - forecast_now)[None] * fade, 0)
