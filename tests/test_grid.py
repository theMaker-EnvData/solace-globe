import math

import torch

from solace_globe.constants import EARTH_RADIUS
from solace_globe.grid import CoarseLattice, Grid


def test_cells_cover_the_sphere():
    g = Grid(24)
    assert abs(float(g.area.double().sum()) / (4 * math.pi * EARTH_RADIUS ** 2) - 1) < 1e-6
    for q in range(4):  # every neighbour has the cell as a neighbour
        assert bool((g.near[:, g.near[q]] == torch.arange(g.size)).any(0).all())


def test_corners_reproduce_smooth_fields():
    g = Grid(48)
    v = torch.nn.functional.normalize(torch.randn(500, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)), dim=-1)
    cells, weights = g.corners(v)
    assert float((weights.sum(0) - 1).abs().max()) < 1e-6
    field = g.xyz[:, 2] + 0.5 * g.xyz[:, 0]
    assert float(((weights * field[cells]).sum(0) - (v[:, 2] + 0.5 * v[:, 0])).abs().max()) < 0.02


def test_transport_keeps_mass_and_moves_with_the_wind():
    g = Grid(48)
    spin = torch.stack([-g.xyz[:, 1], g.xyz[:, 0], torch.zeros(g.size)], -1)  # rotation about the axis
    speed = math.radians(1.5)  # per hour
    spot = lambda angle: torch.exp(-((g.xyz - torch.tensor([math.cos(angle), math.sin(angle), 0.0])) ** 2).sum(-1) / 0.08)
    c = torch.stack([spot(0.0), torch.ones(g.size)])
    mass = c @ g.area
    for _ in range(20):
        c = g.transport(c, spin * speed * EARTH_RADIUS, torch.full((g.size,), 100.0))
    assert float(((c @ g.area) / mass - 1).abs().max()) < 1e-5
    assert float((c[1] - 1).abs().max()) < 1e-3
    x, y = (float((c[0] * g.area * g.xyz[:, k]).sum()) for k in (0, 1))
    assert abs(math.degrees(math.atan2(y, x)) - 30.0) < 0.1
    assert float((c[0] - spot(math.radians(30.0))).abs().max()) < 0.1


def test_fields_of_a_coarse_cube():
    fine = Grid(48)
    coarse = CoarseLattice(fine, 16)
    v = coarse.to_cells(coarse.coarse.xyz[:, 0])
    assert float((v - fine.xyz[:, 0]).abs().max()) < 0.01
