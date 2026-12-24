"""Hourly cycle: the model runs from hour to hour, and the stations that report in an hour correct its surface.

Near the stations the surface goes to the interpolated field with the weight 1 - w, where w grows with the distance to the nearest reporting station. PM2.5
is corrected by one factor for all particles below 2.5 um, PM10 by a second factor for the rest. The changes of O3 and NO2 become changes of Ox and NOx,
which the upper layers share by the depth of the boundary layer. A forecast starts from the surface of the cycle with upper layers as in training."""
from dataclasses import replace

import torch

from .constants import COVARIANCE, SPECIES
from .forecast import advance, at_stations, begin, run, surface
from .grid import CoarseLattice
from .inputs import emission_pattern, from_stations, observe
from .model import photostationary, stationary_no
from .stations import interpolate, matern

FACTOR = (0.2, 5.0)  # bounds of the correction of particles in one hour
OUT_OF_REACH = 0.995  # cells with a larger static weight of the far field are never corrected


class Cycle:
    def __init__(self, model, stations, fires=None, lattice=384):
        """the interpolated fields are computed on a cube of lattice cells per edge and read off bilinearly by finer grids."""
        self.model, self.stations, self.fires, self.grid = model, stations, fires, model.grid
        self.coarse = CoarseLattice(self.grid, lattice) if self.grid.n > lattice else None
        self.reach = {pair: (stations.far[list(pair)].min(0).values < OUT_OF_REACH).nonzero()[:, 0] for pair in ((0, 1), (2, 3))}

    def interpolated(self, values, pair):
        """[2 species, (field, weight of the model), cells in reach] from the stations that report in the hour."""
        s, cells = self.stations, self.reach[pair]
        points = self.grid.xyz[cells] if self.coarse is None else self.coarse.coarse.xyz
        out = torch.zeros(2, 2, len(cells), device=self.grid.device)
        out[:, 1] = 1.0
        for q, k in enumerate(pair):
            solved = s.solve(values[k], k)
            if solved is None:
                continue
            used, y, increment = solved
            x, parts = s.xyz[used].float(), []
            for p in points.split(s.chunk):
                f, r = interpolate(p, x, y[:, None], torch.ones_like(y)[:, None], increment[:, None], COVARIANCE[SPECIES[k]][0])
                parts.append(torch.stack([f[:, 0].clamp(min=0), 1 - matern(r.min(1).values)]))
            v = torch.cat(parts, 1)
            out[q] = v if self.coarse is None else torch.stack([self.coarse.to_cells(v[0])[cells].clamp(min=0), self.coarse.to_cells(v[1])[cells].clamp(0, 1)])
        return out

    def correct_particles(self, layers, analysis):
        cells = self.reach[2, 3]
        c = layers[0].index_select(1, cells)
        (f25, w25), (f10, w10) = analysis
        smoke = c[6] if len(c) > 6 else 0.0
        fine = c[2] + c[4] + smoke
        a = (((1 - w25) * f25 + w25 * fine) / fine.clamp(min=1e-3)).clamp(*FACTOR)
        a = torch.where(w25 < 1, a, torch.ones_like(a))
        total = c[3] + c[4] + c[5] + smoke
        b = (((1 - w10) * f10 + w10 * total - (c[4] + smoke) * a) / (c[3] + c[5]).clamp(min=1e-3)).clamp(*FACTOR)
        b = torch.where(w10 < 1, b, torch.ones_like(b))
        new = torch.stack([c[0], c[1], c[2] * a, c[3] * b, c[4] * a, c[5] * b] + ([smoke * a] if len(c) > 6 else []))
        return torch.cat([layers[0].index_copy(1, cells, new)[None], layers[1:]])

    def correct_gases(self, layers, analysis, field, radiation, t2m, depth):
        """field: surface O3 and NO2 of the model in this hour."""
        cells = self.reach[0, 1]
        (f3, w3), (f2, w2) = analysis
        o3, no2, radiation, t2m = field[0][cells], field[1][cells], radiation[cells], t2m[cells]
        a3 = torch.where(w3 < 1, (1 - w3) * f3 + w3 * o3, o3)
        a2 = torch.where(w2 < 1, (1 - w2) * f2 + w2 * no2, no2)
        nox = lambda x3, x2: x2 + stationary_no(x3, x2, radiation, t2m)
        change = torch.stack([a3 + a2 - o3 - no2, nox(a3, a2) - nox(o3, no2)])
        x = 2 * torch.log(depth[cells] / 1000.0).clamp(-4, 1.5)
        upper = torch.stack([change, torch.sigmoid(x) * change, torch.sigmoid(x - 2) * change])
        return torch.cat([layers[:, :2].index_add(2, cells, upper).clamp(min=0), layers[:, 2:]], 1)

    @torch.no_grad()
    def hour(self, state, weather, pattern, values):
        """one hour of the model and the stations of its end. values [5, stations]. Returns the state and the values of the model at the stations before
        and after the correction."""
        if self.fires is not None:
            self.model.set_fires(self.fires.last_day(state.hour), state.hour)
        particles, gases = self.interpolated(values, (2, 3)), self.interpolated(values, (0, 1))
        state = advance(self.model, state, weather, pattern)
        field = surface(self.model, state, weather)
        layers = self.correct_particles(state.layers, particles)
        layers = self.correct_gases(layers, gases, field, *weather.surface(state.hour), state.depth)
        state = replace(state, layers=layers)
        after = at_stations(self.model, self.stations, surface(self.model, state, weather))
        return state, at_stations(self.model, self.stations, field), after

    @torch.no_grad()
    def forecast_start(self, state, observed, weather):
        """state for a forecast with its own weather. Particles start from the surface of the cycle and the learned ratios of the upper layers, without
        dust and smoke of their own; the residual layer takes the Ox of the last afternoon, the top layer that of the surface, both from the stations near
        them and from the cycle elsewhere."""
        m, s = self.model, self.stations
        radiation, t2m = weather.surface(state.hour)
        r1, r2 = m.ratios()
        o3, no2 = photostationary(state.layers[0, 0], state.layers[0, 1], radiation, t2m)
        share, own = no2 / (o3 + no2).clamp(min=1e-3), state.layers[2, 0] / r2[0]
        (ozone, afternoon), (nitrogen,) = s.fields(torch.stack([observed.now[0], observed.afternoon]), 0), s.fields(observed.now[1:2], 1)
        top = s.join(ozone, 0, own * (1 - share)) + s.join(nitrogen, 1, own * share)
        residual = s.join(afternoon, 0, state.layers[1, 0] / r1[0])
        field = m.surface(state.layers, radiation, t2m)
        new = torch.zeros_like(state.layers)
        new[:, 1] = state.layers[:, 1]
        new[0, 0], new[1, 0], new[2, 0] = state.layers[0, 0], residual * r1[0], top * r2[0]
        new[0, 2:4], new[1, 2:4], new[2, 2:4] = field[2:4], field[2:4] * r1[2:4], field[2:4] * r2[2:4]
        if self.fires is not None:
            m.set_fires(self.fires.last_day(state.hour), state.hour)
        return replace(state, layers=new, depth=weather.at(state.hour)["h"])

    @torch.no_grad()
    def forecasts(self, archive, record, first, starts, mean, sd, raised=None, hours=96, keep=()):
        """runs the cycle from first (00 UTC) and yields (start, values at the stations [hours, 5, stations], fields) for every forecast start of the list.
        The cycle takes the weather analyses, a forecast the weather forecast of its start; record: see inputs.observe."""
        g, s, m, state = self.grid, self.stations, self.model, None
        for day in range(first, max(starts), 24):
            weather, observed, background = archive.weather(g, day, 26, mean, sd, raised, "analyses"), observe(record, day, s.lon, g.device), archive.background(g, day)
            if state is None:
                if self.fires is not None:
                    m.set_fires(self.fires.last_day(day), day)
                start = from_stations(s, observed, background, far_from_pattern=True)
                state, pattern = begin(m, start, weather, day), start.pattern[1:]
            else:
                pattern = emission_pattern(s, observed, background)[0][1:]
            for hour in range(day, min(day + 24, max(starts))):
                state, _, _ = self.hour(state, weather, pattern, torch.tensor(record[hour + 1], dtype=torch.float32, device=g.device))
                if state.hour in starts:
                    ahead = archive.weather(g, state.hour, hours + 2, mean, sd, raised, "forecasts", state.hour)
                    observed = observe(record, state.hour, s.lon, g.device)
                    ahead_pattern = emission_pattern(s, observed, archive.background(g, state.hour))[0][1:]
                    yield (state.hour, *run(m, s, self.forecast_start(state, observed, ahead), ahead, ahead_pattern, hours, keep))
