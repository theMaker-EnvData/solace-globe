"""The commands from the preparation to the forecast, on files of an invented world."""
import sys

import numpy as np
from world import weather_fields, waves

from solace_globe.__main__ import main
from solace_globe.constants import SPECIES, hour_of, time_of
from solace_globe.folder import write_stations
from solace_globe.grid import Grid
from solace_globe.weather import PRESSURE, SURFACE

ROWS, COLUMNS = 19, 36  # 10 degrees


def save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values.astype(np.float16))


def files(root, n=8, stations=60):
    rng = np.random.default_rng(3)
    for month, hours in (("202201", 744), ("202202", 72)):
        for v, f in weather_fields(rng, hours, hours // 6, ROWS, COLUMNS).items():
            save(root / "archive" / "weather" / ("surface" if v in SURFACE else "pressure") / month / f"{v}.npy", f)
    for run in range(hour_of("2022-01-29"), hour_of("2022-02-02"), 6):
        f = weather_fields(rng, 24, 4, ROWS, COLUMNS)
        for kind in ("analyses", "forecasts"):
            for v in SURFACE + PRESSURE:
                save(root / "archive" / kind / str(time_of(run)).replace("-", "").replace("T", "")[:10] / ("surface" if v in SURFACE else "pressure") / f"{v}.npy", f[v])
    level = dict(o3=30, no2=8, pm25=20, pm10=40, dust_pm25=6, dust_pm10=30)
    for month in ("202112", "202201", "202202"):
        base = 1 + 0.5 * waves(rng, 248, ROWS, COLUMNS)
        for v, a in level.items():
            save(root / "archive" / "reanalysis" / month / f"{v}.npy", a * base)
    for month in ("202203", "202204", "202205"):
        save(root / "archive" / "reanalysis" / month / "dust_pm10.npy", 40 + 30 * waves(rng, 248, ROWS, COLUMNS))
    g = Grid(n)
    x, y = g.lon.numpy(), g.lat.numpy()
    country = np.where((x > 60) & (x < 140) & (y > 0) & (y < 60), 0, np.where((x > -120) & (x < -60) & (y > 10) & (y < 60), 1, -1))
    at = np.concatenate([rng.choice(np.nonzero(country == c)[0], stations // 2) for c in (0, 1)])
    np.savez(root / "cells.npz", n=n, country=country, codes=np.array(["AAA", "BBB"]), land=(country >= 0).astype(np.float32), vegetation=rng.random((6, g.size)).astype(np.float32))
    table = {"id": np.array([f"s{i}" for i in range(stations)]), "network": np.full(stations, "test"), "country": np.where(at >= 0, "KR", ""), "lon": x[at] + rng.uniform(-2, 2, stations),
             "lat": y[at] + rng.uniform(-2, 2, stations), "withheld": np.zeros(stations, bool), "reported": np.ones((len(SPECIES), stations), bool)}
    write_stations(root / "stations.csv", table)
    record = np.array([35, 12, 14, 30, 24.0])[None, :, None] * rng.lognormal(0, 0.3, (hour_of("2022-02-04"), 5, stations))
    np.save(root / "record.npy", np.where(rng.random(record.shape) < 0.1, np.nan, record).astype(np.float16))
    (root / "starts.txt").write_text("2022-01-30T06\n2022-01-31T00\n", encoding="utf-8")
    rows = [f"{rng.uniform(-60, 60):.3f},{rng.uniform(-180, 180):.3f},2022-01-{d},{h:02d}10,N,{c},{rng.uniform(5, 300):.1f},0" for d in (29, 30) for h in range(24) for c in ("n", "l")]
    (root / "fires.csv").write_text("latitude,longitude,acq_date,acq_time,satellite,confidence,frp,type\n" + "\n".join(rows) + "\n", encoding="utf-8")


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["solace_globe", *(str(a) for a in args)])
    main()


def test_commands(tmp_path, monkeypatch):
    files(tmp_path)
    model, archive, record = tmp_path / "model", ("--archive", tmp_path / "archive"), ("--record", tmp_path / "record.npy")
    common = ("--device", "cpu", "--model", model, *archive, *record)
    command(monkeypatch, "prepare", *common, "--cells", tmp_path / "cells.npz", "--stations", tmp_path / "stations.csv", "--withhold", 0.1, "--first", "2022-01-02", "--last", "2022-01-28", "--dust-years", 2022)
    with np.load(model / "static.npz") as z:
        assert {"region", "names", "land", "dust_source", "mean", "sd", "error", "top", "vegetation"} <= set(z.files) and list(z["names"][:2]) == ["AAA", "BBB"] and z["dust_source"].max() == 1
    train = ("train", *common, "--first", "2022-01-02", "--last", "2022-01-28", "--hours", 4, "--save-every", 1, "--out", tmp_path / "run")
    command(monkeypatch, *train, "--steps", 2)
    first = {k: v for k, v in np.load(tmp_path / "run" / "weights.npz").items()}
    command(monkeypatch, *train, "--steps", 3)  # goes on from the saved state
    assert any(not np.array_equal(v, first[k]) for k, v in np.load(tmp_path / "run" / "weights.npz").items())
    (tmp_path / "run" / "weights.npz").replace(model / "weights.npz")
    values = {}
    for i, kind in enumerate(("stations", "reanalysis", "stations only")):
        command(monkeypatch, "forecast", *common, "--start", "2022-01-20T06", "--start-from", kind, "--hours", 5, "--fields", 0, 5, "--out", tmp_path / f"f{i}.npz")
        with np.load(tmp_path / f"f{i}.npz") as z:
            values[kind] = z["values"]
            assert z["values"].shape == (5, 5, 60) and np.isfinite(z["values"]).all() and z["field_5"].shape == (4, 384)
    assert np.abs(values["stations"] - values["reanalysis"]).max() > 1 and np.abs(values["stations"] - values["stations only"]).max() > 0
    command(monkeypatch, "cycle", *common, "--first", "2022-01-29", "--starts", tmp_path / "starts.txt", "--hours", 6, "--fires", tmp_path / "fires.csv", "--out", tmp_path / "cycle")
    out = sorted((tmp_path / "cycle").iterdir())
    assert [f.name for f in out] == ["2022-01-30T06.npz", "2022-01-31T00.npz"]
    with np.load(out[1]) as z:
        assert z["values"].shape == (6, 5, 60) and np.isfinite(z["values"]).all()
