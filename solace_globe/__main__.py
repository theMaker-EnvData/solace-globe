"""Command line: python -m solace_globe example | forecast | cycle | prepare | train (see README.md)."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import prepare as prep
from .archive import Archive
from .constants import OBSERVED, hour_of, time_of
from .cycle import Cycle
from .example import example
from .fires import read_firms
from .folder import Folder, read_stations, save_weights, write_stations
from .forecast import begin, run
from .grid import Grid
from .inputs import starting_fields
from .train import TRUTHS, Trainer
from .weather import RegularGrid, Weather

STARTS = ("stations", "reanalysis", "stations only")


class Record:
    """observations [hours, species, stations] in the order of stations.csv, from the hour first on; earlier hours are missing."""

    def __init__(self, path, first):
        self.values, self.first = np.load(path, mmap_mode="r"), hour_of(first)

    def __getitem__(self, key):
        hours, rest = (key, ()) if not isinstance(key, tuple) else (key[0], key[1:])
        if not isinstance(hours, slice):
            return self.values[(hours - self.first, *rest)]
        a, b, step = hours.start - self.first, hours.stop - self.first, hours.step or 1
        rows = np.asarray(self.values[(slice(a if a >= 0 else a % step, max(b, 0), step), *rest)], np.float32)
        early = len(range(a, min(b, 0), step))
        return rows if not early else np.concatenate([np.full((early, *rows.shape[1:]), np.nan, np.float32), rows])


def forecast(a):
    f, archive, record, hour = Folder(a.model, a.device), Archive(a.archive), Record(a.record, a.record_from), hour_of(a.start)
    if a.start_from == "stations only":
        f.model.dust_source.zero_()  # its map comes from the reanalysis
    start = starting_fields(a.start_from, f.stations, record, hour, archive, f.land)
    source = ("forecasts", hour) if a.weather_forecast else ("weather", None)
    weather = archive.weather(f.grid, hour, a.hours + 2, f.mean, f.sd, None, *source)
    values, fields = run(f.model, f.stations, begin(f.model, start, weather, hour), weather, start.pattern[1:], a.hours, a.fields)
    save(a.out, f, values, fields, hour)


def cycle(a):
    f, record = Folder(a.model, a.device), Record(a.record, a.record_from)
    with Path(a.starts).open(encoding="utf-8") as h:
        starts = [hour_of(line.strip()) for line in h if line.strip()]
    height = None if a.height is None else torch.as_tensor(np.load(a.height).astype(np.float32), device=f.grid.device)
    c = Cycle(f.model, f.stations, read_firms(f.grid, a.fires) if a.fires else None)
    for hour, values, fields in c.forecasts(Archive(a.archive, years_back=a.years_back), record, hour_of(a.first), starts, f.mean, f.sd, height, a.hours, a.fields):
        save(Path(a.out) / f"{str(time_of(hour)).replace(':', '')}.npz", f, values, fields, hour)


def save(path, folder, values, fields, hour):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, start=str(time_of(hour)), species=np.array(OBSERVED), station=folder.table["id"], values=values.numpy().astype(np.float32),
                        **{f"field_{lead}": v.numpy().astype(np.float32) for lead, v in fields.items()})
    print(f"{path}: {len(values)} h from {time_of(hour)} UTC at {values.shape[-1]} stations", flush=True)


def prepare(a):
    """static.npz and stations.csv of a new model folder."""
    out, archive, record = Path(a.model), Archive(a.archive), Record(a.record, a.record_from)
    out.mkdir(parents=True, exist_ok=True)
    period = hour_of(a.first), hour_of(a.last)
    with np.load(a.cells) as z:
        cells = {k: z[k] for k in z.files}
    grid, table = Grid(int(cells["n"]), a.device), read_stations(a.stations)
    lon, lat = table["lon"], table["lat"]
    if a.withhold:
        table["withheld"] = prep.withhold(lon, lat, a.withhold)
    table["reported"] = prep.reporting(record, period)
    codes = dict(enumerate(cells["codes"].tolist()))
    region, names = prep.regions(grid, cells["country"].astype(int), cells["land"] > 0.5, codes, lon, lat, table["reported"][0] & ~table["withheld"])
    dust = archive.spring_dust(a.dust_years)
    dust = RegularGrid(grid, 360 / dust.shape[-1])(torch.as_tensor(dust, device=grid.device)).cpu().numpy()
    mean, sd = prep.weather_statistics(archive, grid, period)
    write_stations(out / "stations.csv", table)
    extra = {"vegetation": cells["vegetation"]} if "vegetation" in cells else {}
    np.savez_compressed(
        out / "static.npz", n=cells["n"], region=region.astype(np.int16), names=np.array(names), land=cells["land"].astype(np.float16), country=cells["country"],
        codes=cells["codes"], dust_source=prep.dust_source(grid.lon.cpu().numpy(), grid.lat.cpu().numpy(), dust), mean=mean, sd=sd,
        error=prep.persistence_error(record, ~table["withheld"], period), top=prep.highest(record, ~table["withheld"], period), **extra)
    print(f"{out}: {len(names)} regions, {int((~table['withheld']).sum())} stations in use, {int(table['withheld'].sum())} withheld", flush=True)


def train(a):
    torch.manual_seed(a.seed)
    f, archive, record, out = Folder(a.model, a.device, weights=a.initial or "no file"), Archive(a.archive), Record(a.record, a.record_from), Path(a.out)
    if a.start_from == "stations only":
        f.model.dust_source.zero_()
    t = Trainer(f.model, f.stations, f.static["error"][:a.hours], f.static["top"], f.far_term_weight(), a.truth, a.hours, a.steps)
    rng, reanalysis, first, last = np.random.default_rng(a.seed), archive.on_cells(f.grid), hour_of(a.first), hour_of(a.last)
    state = out / "state.pt"
    out.mkdir(parents=True, exist_ok=True)
    if state.exists():
        s = torch.load(state, map_location=a.device, weights_only=False)
        t.model.load_state_dict(s["model"]), t.mean.load_state_dict(s["mean"]), t.adam.load_state_dict(s["adam"])
        rng.bit_generator.state, t.count = s["rng"], s["count"]

    def read():
        before = rng.bit_generator.state
        hour = int(rng.integers(first, last - a.hours - 2))
        return before, hour, pool.submit(archive.fields, hour, a.hours + 2)
    with ThreadPoolExecutor(1) as pool:
        ahead = read()
        while t.count < a.steps:
            clock, (_, hour, fields) = time.time(), ahead
            ahead = read()
            weather = Weather(f.grid, fields.result(), hour, hour // 6, f.mean, f.sd)
            start = starting_fields(a.start_from, f.stations, record, hour, archive, f.land)
            observed = torch.as_tensor(np.asarray(record[hour + 1:hour + a.hours + 1], np.float32), device=f.grid.device)
            near, far = t.step(start, weather, hour, observed, reanalysis)
            print(f"{t.count}/{a.steps} {time_of(hour)} stations {near:.4f} far {far:.4f} {time.time() - clock:.0f} s", flush=True)
            if t.count % a.save_every == 0 or t.count == a.steps:
                torch.save({"model": t.model.state_dict(), "mean": t.mean.state_dict(), "adam": t.adam.state_dict(), "rng": ahead[0], "count": t.count}, state)
                save_weights(t.mean, out / "weights.npz")


def main():
    p = argparse.ArgumentParser(prog="python -m solace_globe")
    commands = p.add_subparsers(dest="command", required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(__file__).resolve().parent.parent

    def command(name, function, help, archive=True):
        c = commands.add_parser(name, help=help)
        c.set_defaults(function=function)
        c.add_argument("--device", default=device)
        c.add_argument("--model", default=str(root / "model24"), help="model folder")
        if archive:
            c.add_argument("--archive", required=True, help="folder of weather and reanalysis, see archive.py")
            c.add_argument("--record", required=True, help="observations .npy [hours, 5, stations]: O3, NO2 (ppb), PM2.5, PM10, SPM (ug m-3), NaN where missing")
            c.add_argument("--record-from", default="2021-12-01T00", help="first hour of the record, UTC")
        return c
    c = command("example", example, "packaged forecast and its comparison with the expected values", archive=False)
    c.add_argument("--case", default=str(root / "examples" / "2024-01-07T00"))
    c.add_argument("--hours", type=int, default=24)
    c.add_argument("--without-reanalysis", action="store_true")
    c = command("forecast", forecast, "one forecast from a start of its own")
    c.add_argument("--start", required=True, help="UTC, for example 2024-01-07T00")
    c.add_argument("--start-from", choices=STARTS, default="stations")
    c.add_argument("--weather-forecast", action="store_true", help="weather from forecasts/<start> of the archive instead of the monthly files")
    c.add_argument("--hours", type=int, default=96)
    c.add_argument("--fields", type=int, nargs="*", default=[], help="lead times of surface fields to keep")
    c.add_argument("--out", required=True)
    c = command("cycle", cycle, "hourly cycle with the stations and forecasts from it")
    c.add_argument("--first", required=True, help="first day of the cycle")
    c.add_argument("--starts", required=True, help="text file with one start of a forecast per line")
    c.add_argument("--fires", nargs="*", help="CSV files of the FIRMS archives of MODIS and VIIRS; needs the vegetation of the cells in static.npz")
    c.add_argument("--height", help=".npy [cells]: height of the cells above the terrain of the weather model in km (4-km cells)")
    c.add_argument("--years-back", type=int, default=0, help="take the reanalysis that many years earlier")
    c.add_argument("--hours", type=int, default=96)
    c.add_argument("--fields", type=int, nargs="*", default=[])
    c.add_argument("--out", required=True)
    c = command("prepare", prepare, "regions, weights, scales and statistics of a new model folder")
    c.add_argument("--cells", required=True, help=".npz with n, country [cells] (-1 at sea), codes (three letters by number), land [cells] (share) and, for smoke, "
                   "vegetation [6, cells] (shares of forest, shrub, savanna, grass, wetland, cropland)")
    c.add_argument("--stations", required=True, help="stations.csv")
    c.add_argument("--withhold", type=float, default=0.0, help="share of the 150-km cells whose stations are withheld; 0 keeps the column of stations.csv")
    c.add_argument("--first", default="2022-01-01")
    c.add_argument("--last", default="2024-01-01")
    c.add_argument("--dust-years", type=int, nargs="*", default=[2020, 2021, 2022, 2023])
    c = command("train", train, "training on forecasts from random hours")
    c.add_argument("--truth", choices=TRUTHS, default="stations")
    c.add_argument("--start-from", choices=STARTS, default="stations")
    c.add_argument("--initial", help="weights to start from, a file name in the model folder")
    c.add_argument("--steps", type=int, default=1500)
    c.add_argument("--hours", type=int, default=96)
    c.add_argument("--first", default="2022-01-01")
    c.add_argument("--last", default="2024-01-01")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--save-every", type=int, default=10)
    c.add_argument("--out", required=True)
    a = p.parse_args()
    a.function(a)


if __name__ == "__main__":
    main()
