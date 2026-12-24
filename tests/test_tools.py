"""Scores, analyses and preparation on invented data with known answers."""
import numpy as np
from world import World

from solace_globe import analysis, evaluate, prepare
from solace_globe.grid import unit_vectors


def case(seed=0, starts=20, leads=96, stations=80):
    rng = np.random.default_rng(seed)
    y = 40 * rng.lognormal(0, 0.8, (starts, leads, stations))
    noise = rng.normal(0, 10, y.shape)
    y_seen = np.where(rng.random(y.shape) < 0.2, np.nan, y)
    return {"a": y + noise, "b": y + 2 * noise, "c": y + 1.5 * noise}, y_seen, rng.uniform(-50, 50, stations), rng.uniform(-170, 170, stations)


def test_scores_of_a_common_sample():
    f, y, lat, lon = case()
    c = evaluate.Comparison(f, y, evaluate.blocks(lat, lon), 75.0, draws=200)
    ok = np.isfinite(y[:, 24:96])
    for k, name in enumerate(f):
        x, o = f[name][:, 24:96][ok], y[:, 24:96][ok]
        s = {k: v[0] for k, v in c.table()[name].items()}
        alert, event = x >= 75, o >= 75
        assert np.isclose(s["rmse"], np.sqrt(np.mean((x - o) ** 2))) and np.isclose(s["bias"], np.mean(x - o)) and np.isclose(s["corr"], np.corrcoef(x, o)[0, 1])
        assert np.isclose(s["csi"], (alert & event).sum() / (alert | event).sum()) and np.isclose(s["pod"], (alert & event).sum() / event.sum())
        assert c.table()[name]["rmse"][1] < s["rmse"] < c.table()[name]["rmse"][2], k
    value, low, high = c.pair("a", "b")["rmse_percent"]
    assert abs(value + 50) < 0.1 and low <= value <= high
    assert abs(c.share("c", "a", "b")[0] - 0.5) < 0.02
    assert c.better_from("a", "b")[0] == 1 and c.better_from("b", "a")[0] == 97


def test_alert_level_and_correction_of_the_start():
    rng = np.random.default_rng(0)
    y = 40 * rng.lognormal(0, 0.8, 40000)
    level = evaluate.alert_level(0.7 * y, y, 75.0)
    assert abs(level - 52.5) <= 0.5 and evaluate.alert_level(1.3 * y, y, 75.0) == 75.0 and evaluate.alert_level(0.7 * y[:500], y[:500], 75.0) == 75.0
    f = np.full((48, 3), 20.0)
    m = evaluate.moved(f, np.array([30.0, np.nan, 5.0]), np.array([20.0, 20.0, 20.0]))
    assert np.allclose(m[11], [20 + 10 / np.e, 20, 20 - 15 / np.e]) and (m >= 0).all()


def test_regions_of_the_comparison():
    r = evaluate.region_of(["KR", "FR", "XX", "IN", "US"], ["AirKorea", "EEA", "EEA_extra", "CPCB", "AirNow"])
    assert list(r) == ["east_asia", "europe", "europe", "south_asia", "north_america"]


def test_analyses_find_what_was_put_in():
    rng = np.random.default_rng(1)
    starts, n = 30, 400
    y = 40 * rng.lognormal(0, 0.4, (starts, 96, n))
    error = rng.normal(0, 0.3, n)
    other = 0.6 * error + rng.normal(0, 0.4, n)
    cell, region = np.arange(n) // 4, np.repeat(["x", "y"], n // 2)
    names = {"reanalysis": y * np.exp(error), "inherits": y * np.exp(other), "free": y * np.exp(rng.normal(0, 0.3, n))}
    r = analysis.shared_error(names, y, region, cell, "reanalysis", draws=200)
    assert 0.25 < r["inherits"][0] < 0.55 and abs(r["free"][0]) < 0.2 and r["inherits"][1] < r["inherits"][0] < r["inherits"][2]
    # stations in use: errors 20 % smaller than those of the reference, withheld stations: 10 %
    noise = lambda s: s * rng.normal(0, 8, (starts, 4, n)).repeat(24, 1)
    a = [analysis.advantage(y + noise(s), y + noise(1.0), y) for s in (0.8, 0.9)]
    w = analysis.station_worth(a[0], a[1], cell, cell, draws=200)
    assert abs(w["in use"][0] + 20) < 3 and abs(w["withheld"][0] + 10) < 3 and abs(w["effect"][0] + 11) < 4
    # a correction of the start that fades to 37 %
    plain = np.full((starts, 4, n), 30.0)
    first = 31 * np.exp(rng.normal(0, 0.2, (starts, n))) - 1
    now = (plain + 1) * (((first + 1) / 31)[:, None] ** 0.37) - 1
    left = analysis.correction_left(now, plain, first, np.full((starts, n), 30.0), np.ones(plain.shape, bool), cell, draws=200)
    assert abs(left[0] - 0.37) < 1e-6
    field = 1.8 * y[:, :8 * 6].reshape(-1, n)[:1200]
    g = analysis.gap_summary(analysis.gap(y[:, :8 * 6].reshape(-1, n)[:1200], field))
    assert abs(g["median ratio"] - 1.8) < 1e-3 and g["outside 1.5"] == 1 and g["median correlation"] > 0.999


def test_preparation():
    w = World()
    g, rng = w.grid, np.random.default_rng(2)
    lon, lat = rng.uniform(-180, 180, 3000), np.degrees(np.arcsin(rng.uniform(-1, 1, 3000)))
    held = prepare.withhold(lon, lat)
    cell = analysis.cube_cells(lon, lat)
    assert 0.07 < held.mean() < 0.13 and not np.intersect1d(cell[held], cell[~held]).size
    centre = analysis.centres(64).numpy()
    v = unit_vectors(lon, lat).numpy()
    assert np.allclose((centre[cell] * v).sum(1), (v[:50] @ centre.T).max(1).tolist() + (centre[cell] * v).sum(1)[50:].tolist())
    # a dense country in three parts, a small one of its own, the rest by group and basin
    x, y = g.lon.numpy(), g.lat.numpy()
    country = np.where((x > 60) & (x < 130) & (y > 10) & (y < 55), 0, np.where((x > -10) & (x < 40) & (y > 35) & (y < 60), 1, np.where((x > -80) & (x < -40) & (y > -40) & (y < 0), 2, -1)))
    at = [rng.choice(np.nonzero(country == c)[0], m) for c, m in ((0, 330), (1, 40), (2, 5))]
    at = np.concatenate(at)
    region, names = prepare.regions(g, country, country >= 0, {0: "AAA", 1: "BBB", 2: "CCC"}, x[at], y[at], np.ones(len(at), bool))
    assert names[:4] == ["AAA_1", "AAA_2", "AAA_3", "BBB"] and "rest_south_america" in names and len(np.unique(region)) == len(names) and names[-1].startswith("sea_")
    assert set(np.unique(region[country == 0])) == {0, 1, 2} and (region[country == 1] == 3).all()
    near = prepare.far_weight(g, w.lon, w.lat, np.ones((4, len(w.lon)), bool))
    term = prepare.far_term_weight(g, w.lon, w.lat, np.ones((4, len(w.lon)), bool))
    assert near.min() >= 0 and near.max() <= 1 and (term <= near + 1e-6).all() and term.min() == 0
    record = np.random.default_rng(0).normal(50, 10, (24 * 60, 5, 30)).astype(np.float32)
    e = prepare.persistence_error(record, np.ones(30, bool), (0, 24 * 60), samples=200)
    assert e.shape == (96, 5) and abs(e.mean() - 10 * 2 ** 0.5) < 0.2
