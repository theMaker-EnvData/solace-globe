# SOLACE-Globe

SOLACE-Globe forecasts ozone, NO2, PM2.5 and PM10 at the surface of the whole globe, every hour for four days. It learned
from the hourly records of 11,873 monitoring stations. Another 1,453 stations, all those of 156 cells of about 150 km, were
withheld for the tests. A forecast starts from the stations of the start hour and of the 30 days before it, and then needs
only the weather (ERA5 or a weather forecast). The CAMS reanalysis fills the places without stations and can be left out. No
emission inventory is used.

Every hour the wind moves three layers of air on a cubed sphere, each of 84 regions adds its learned emission and net
chemical change, and the layers exchange air. The model has 707,365 trained parameters, and one training step follows a
complete forecast of 96 hours.

This repository holds the model with cells of 24 km and its trained weights, the training, the hourly cycle that keeps the
model at the stations, a packaged forecast, and the analyses of the paper:

> Global air-quality AI needs stations, not chemical reanalysis. Submitted.

The same code runs the 4-km model of the paper on one GPU.

| Path | Content |
|---|---|
| `solace_globe/` | the package |
| `model24/` | weights, regions and scales of the 24-km model, and the table of the stations |
| `examples/2024-01-07T00/` | input and expected output of one forecast |
| `tests/` | tests on small grids, of the commands on an invented world, and of the packaged forecast |

## System requirements

- Python 3.10 or later with the packages of `requirements.txt` (NumPy, PyTorch, SciPy, pandas, pytest).
- Tested on Windows 11 (Python 3.13.9, PyTorch 2.14.1, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.6) and on Ubuntu 22.04
  (Python 3.12, PyTorch 2.9).
- No special hardware. The packaged forecast needs 4 GB of memory on a CPU. A GPU makes it faster.
- Training the 24-km model needs a GPU with 12 GB of memory, and forecasts with cells of 4 km need one with 48 GB.

## Install

```
pip install -r requirements.txt
python -m solace_globe example
```

Installing the packages takes a few minutes on a desktop computer, most of it for the download of PyTorch.

## Demo

`example` makes the first 24 hours of the first evaluation forecast of 2024 (7 January, 00 UTC), with weather on a grid of
1°, and compares it with the expected values. It takes about one minute on a desktop CPU (Intel Core i5-13500) and about ten
seconds on a GPU.

```
model with 707,365 parameters on 884,736 cells, 13,326 stations; read in 2 s
forecast of 24 h from 2024-01-07T00 UTC on cpu in 48 s
largest difference from the expected values: O3 0.00271, NO2 0.00121, PM25 0.00174, PM10 0.0106, SPM 0.00184
withheld stations, RMSE of the forecast / of the station's own value at the start, which the forecast does not know:
  O3      7.91 /  10.39   (391 stations)
  NO2     5.52 /   5.46   (418 stations)
  PM25   10.47 /  13.96   (402 stations)
  PM10   22.93 /  24.87   (305 stations)
```

`python -m solace_globe example --without-reanalysis` makes the same forecast from the stations and the weather alone. The
packaged start lacks the stations of India, Indonesia and other countries whose terms do not allow their values to be passed on.
A few withheld stations near them raise the PM2.5 error of this case (14.1 against 10.5 µg m⁻³ with the reanalysis). In North
America and Europe, where the stations are present, the error is 7 % smaller without the reanalysis (8.1 against 8.7 µg m⁻³).

`pytest` runs all tests (16 tests, about one minute on a desktop CPU).

## Forecasts with your own data

**Observations**: a float array `[hours, 5, stations]` (`.npy`) with O3 and NO2 in ppb and PM2.5, PM10 and suspended
particulate matter (Japan) in µg m⁻³, stations in the order of `stations.csv`, NaN for missing values, hours in UTC named
by their end. It must reach back 30 days before the start.

**Weather and reanalysis**: one folder of monthly `.npy` files, described at the top of `solace_globe/archive.py` with the
variables and units at the top of `solace_globe/weather.py`. `Archive(read=...)` connects any other storage.

```
python -m solace_globe forecast --archive ARCHIVE --record obs.npy --record-from 2021-12-01T00 \
    --start 2024-01-07T00 --out forecast.npz [--weather-forecast] [--start-from "stations only"] [--fields 24 48]
python -m solace_globe cycle --archive ARCHIVE --record obs.npy --record-from 2021-12-01T00 \
    --first 2025-01-01 --starts starts.txt --years-back 1 --out forecasts/ [--fires firms/*.csv] [--height height.npy]
```

`forecast` starts from the stations of the start hour. `cycle` runs the model from hour to hour with the stations and
starts the forecasts of the list from the cycled state, as in the year 2025 of the paper. The output holds the hourly
values at all stations and the surface fields of the chosen lead times.

## Training

```
python -m solace_globe prepare --archive ARCHIVE --record obs.npy --stations stations.csv --cells cells.npz \
    --withhold 0.1 --model mymodel/
python -m solace_globe train --archive ARCHIVE --record obs.npy --model mymodel/ --steps 1500 --out run/
```

`prepare` withholds the stations of every tenth cell of 150 km, builds the regions and computes the weights, scales and
statistics of the training. `train` follows the paper: complete forecasts of 96 hours from random hours of 2022 and 2023.
For the withheld stations of the paper, use `model24/stations.csv` with `--withhold 0`, which keeps its column `withheld`. A share
above 0 draws other cells.
`--truth reanalysis` and `--start-from reanalysis` give the other models of the paired experiment, `--truth "stations only"
--start-from "stations only"` the training without any reanalysis. A step takes 15 s on one RTX PRO 6000, and an interrupted
training goes on from its last saved step.

With cells of 4 km (`n = 2304`) the paper continued from the 24-km weights for another 1,500 steps on eight GPUs. Splitting
the grid over GPUs is left out here. Forecasts and the cycle run on one GPU: on an RTX PRO 6000 a day of the cycle takes three
minutes and a forecast of 96 hours seven minutes, the reading of the weather included.

## Agreement with the runs of the paper

The results of the paper were produced with the research code. This package is a new, shorter version of the same model and
procedures. It was compared with the research code and with the stored results:

| Part | Comparison | Result |
|---|---|---|
| Preparation | withheld stations, regions, scales of the loss, weights of the reanalysis | identical, or equal in the half precision in which they were stored |
| One model hour | the same input to both codes | relative difference below 4 × 10⁻⁷ |
| Starting fields | every cell at four evaluation starts | within 0.05 (ppb or µg m⁻³) with the stored half-precision weights of the reanalysis. With the weights computed here single cells differ by up to 0.55 |
| Forecasts of 96 h, 24 km | withheld stations, four starts | RMS difference 0.01 or less |
| Forecast without the reanalysis | withheld stations, one start | RMS difference 0.0005 or less |
| Training | first three steps | same start hours, loss within 2 × 10⁻⁵, parameters within 0.02 % of the distance moved |
| Paired experiment and its variants | seven combinations of truth and start | gradient within 6 × 10⁻⁵ |
| 4-km model | hourly cycle over six days and the first forecast of 2025 | RMS difference 0.012 or less, RMSE at the withheld stations within 0.001 % |
| Analyses | paired and crossed comparison, worth of a station, shared errors, remaining correction, scores of 2025 | equal to four decimals, correlations and shares to three |

Training on a GPU does not repeat to the last bit. Trainings of the paper that differ only in the random start gave the same
results (Methods and Extended Data of the paper).

## Analyses of the paper

| Item | Code |
|---|---|
| Errors, alerts, comparisons on common samples, 90 % intervals from resampled starts and cells | `evaluate.Comparison` |
| Paired experiment: four models, crossed comparison, part of the difference that a variant reproduces | `evaluate.Comparison.pair`, `better_from`, `share` |
| Training on the reanalysis, on its values at the stations, on the scaled reanalysis, and without any reanalysis | `train.TRUTHS`, `inputs.starting_fields` |
| Forecasts and training without the reanalysis | `inputs.without_reanalysis` |
| Distance of the reanalysis from the stations | `analysis.gap`, `gap_summary` |
| Errors of the reanalysis in other forecasts | `analysis.shared_error` |
| How long a corrected start lasts | `analysis.correction_left` |
| Worth of a station | `analysis.advantage`, `station_worth`, `cube_cells` |
| Alert values learned from past forecasts, forecasts moved to the station at the start | `evaluate.alert_level`, `moved` |

## Licences

- Code, weights and constants of the 24-km model: PolyForm Noncommercial License 1.0.0 (`LICENSE.md`, `NOTICE`). Research,
  teaching and personal use are free, and so is the use by government institutions, public research organisations, schools and
  charities. Commercial use by separate agreement with the author.
- Data in `examples/` and `model24/`: see `examples/README.md`.

## Citation

See `CITATION.cff`.
