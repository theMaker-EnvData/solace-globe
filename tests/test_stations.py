import torch
from world import World

from solace_globe.constants import COVARIANCE, SPECIES
from solace_globe.stations import NEGLIGIBLE, arc


def test_interpolation_of_several_sets_at_once():
    w, k = World(), 2
    s, values, points = w.stations, w.observed(1, 3)[:, 2].clone(), w.grid.xyz.double()
    values[1, 9:] = float("nan")
    fields = s.fields(values, k)
    assert fields[1] is None  # fewer than ten stations
    length, nugget = COVARIANCE[SPECIES[k]]
    weight = lambda d: torch.exp(-d / length)
    correlation = lambda d: (1 + 3 ** 0.5 * d / length) * torch.exp(-3 ** 0.5 * d / length)
    near = s.far[k] < 1 - NEGLIGIBLE
    for j in (0, 2):
        used = torch.isfinite(values[j]) & s.in_use
        x, y = s.xyz[used].double(), values[j][used].double()
        among, to_cells = arc(x @ x.T), arc(points @ x.T)
        mean = lambda d: weight(d) @ y / weight(d).sum(1)
        increment = torch.linalg.solve(correlation(among) + nugget * torch.eye(len(y)), y - mean(among))
        expected = (mean(to_cells) + correlation(to_cells) @ increment).clamp(min=0)
        reached = near & (weight(to_cells).sum(1) > 1e-9)
        assert float((fields[j] - expected)[reached].abs().max()) < 0.05 and not fields[j][~near].any()
        assert float((s.sums(torch.where(used, values[j], 0.0)[:, None], length)[0] - weight(to_cells) @ y).abs().max()) < 0.05
