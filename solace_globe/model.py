"""One hour of the model: transport, then the learned processes of the boundary layer, the exchange between the layers, dust and smoke.

State [3 layers, 6 or 7 species, cells]: Ox (O3 + NO2) and NOx in ppb, PM2.5 and PM10 without dust, dust below 2.5 um and of 2.5-10 um and, when
fires are given, smoke, in ug m-3. The layers are the boundary layer with its depth h and layers of 1,000 and 1,500 m above it."""
import math

import torch
import torch.nn as nn
from torch.nn.functional import gelu
from torch.utils.checkpoint import checkpoint

from . import constants as K
from .constants import DEPTH, calendar
from .grid import take


def light(radiation):
    """sunlight as a share of 900 W m-2."""
    return (radiation / 900.0).clamp(0, 1.2)


def rate_no_o3(t2m):
    """rate of NO + O3 per ppb and hour, t2m in degrees Celsius."""
    t = t2m + 273.15
    return 1.4e-12 * torch.exp(-1310.0 / t) * 2.46e10 * (298.0 / t) * 3600.0


def photostationary(ox, nox, radiation, t2m):
    """O3 and NO2 of the photostationary state for given Ox and NOx."""
    j, k = 30.0 * light(radiation), rate_no_o3(t2m)
    b = k * (ox - nox) + j
    root = torch.sqrt(b ** 2 + 4 * k * j * nox + 1e-12)
    no = torch.where(b >= 0, 2 * j * nox / (b + root + 1e-9), (root - b) / (2 * k))
    no2 = nox - torch.minimum(no.clamp(min=0), nox)
    return (ox - no2).clamp(min=0), no2.clamp(min=0)


def stationary_no(o3, no2, radiation, t2m):
    """NO in equilibrium with O3 and NO2, at most 3 NO2 + 1 ppb."""
    return torch.minimum(30.0 * light(radiation) * no2 / (rate_no_o3(t2m) * o3.clamp(min=1.0)), 3 * no2 + 1)


class RegionNetwork(nn.Module):
    """a network of its own for every region: inputs -> 32 -> 32 -> outputs, GELU, starting from zero output."""

    def __init__(self, regions, inputs, outputs, hidden=32):
        super().__init__()
        random = lambda b, a: nn.Parameter(torch.randn(regions, b, a) / math.sqrt(a))
        zero = lambda *s: nn.Parameter(torch.zeros(regions, *s))
        self.w1, self.b1 = random(hidden, inputs), zero(hidden)
        self.w2, self.b2 = random(hidden, hidden), zero(hidden)
        self.w3, self.b3 = zero(outputs, hidden), zero(outputs)

    def forward(self, x, region):
        """x [pieces, inputs, cells], region [pieces]."""
        layer = lambda x, w, b: torch.einsum("pin,poi->pon", x, w.index_select(0, region)) + b.index_select(0, region)[:, :, None]
        return layer(gelu(layer(gelu(layer(x, self.w1, self.b1)), self.w2, self.b2)), self.w3, self.b3)


class Model(nn.Module):
    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        n = grid.n_regions
        # net change: 694,008 parameters for 84 regions
        self.production, self.nox_loss, self.deposition = RegionNetwork(n, 18, 1), RegionNetwork(n, 17, 1), RegionNetwork(n, 15, 2)
        self.particle_change = nn.ModuleList([RegionNetwork(n, 16, 1) for _ in range(2)])
        # emission of NOx, PM2.5 and PM10: strength, and its course over 24 h on weekdays and weekends (12,348)
        self.strength = nn.Parameter(torch.full((n, 3), math.log(0.02 / 0.98)))
        self.course = nn.Parameter(torch.zeros(n, 3, 2, 24))
        # exchange between the layers, starting ratios of the upper layers, inlet of the Japanese SPM monitors (1,009)
        for name, (low, high, start) in K.EXCHANGE.items():
            self.register_parameter(name, nn.Parameter(torch.full((n,), math.log((start - low) / (high - start)))))
        self.ratio_residual, self.ratio_top = nn.Parameter(torch.zeros(n, 4)), nn.Parameter(torch.zeros(n, 4))
        self.inlet = nn.Parameter(torch.zeros(()))
        self.register_buffer("dust_source", torch.zeros(grid.size), persistent=False)
        self.fires = None

    def groups(self):
        """names of the parameters by group, as exchanged between trained models in the paper."""
        out = {"emission": ["strength", "course"], "exchange": list(K.EXCHANGE) + ["ratio_residual", "ratio_top", "inlet"]}
        out["net change"] = [k for k, _ in self.named_parameters() if k not in out["emission"] + out["exchange"]]
        return out

    # ---------------------------------------------------------------- start and surface
    def ratios(self):
        """concentration of the two upper layers over that of the surface at the start, [4, cells] each."""
        return [(0.2 + 1.8 * torch.sigmoid(self.grid.blend(p))).T for p in (self.ratio_residual, self.ratio_top)]

    def start(self, surface, ox_afternoon, radiation, t2m):
        """state from the surface fields [4, cells] and the surface Ox of the last afternoon, which the residual layer keeps."""
        o3, no2, pm25, pm10 = surface
        c = torch.stack([o3 + no2, no2 + stationary_no(o3, no2, radiation, t2m), pm25, pm10])
        r1, r2 = self.ratios()
        residual = torch.cat([(ox_afternoon * r1[0])[None], (c * r1)[1:]])
        s = torch.stack([c, residual, c * r2])
        return torch.cat([s, s.new_zeros(3, 2 if self.fires is None else 3, s.shape[2])], 1)

    def surface(self, s, radiation, t2m):
        """surface O3, NO2, PM2.5, PM10 [4, cells]."""
        o3, no2 = photostationary(s[0, 0], s[0, 1], radiation, t2m)
        fine = s[0, 2] + s[0, 4]
        total = s[0, 3] + s[0, 4] + s[0, 5]
        return torch.stack([o3, no2, fine, total] if s.shape[1] == 6 else [o3, no2, fine + s[0, 6], total + s[0, 6]])

    # ---------------------------------------------------------------- one hour
    def step(self, s, hour, met, h_before, pattern):
        """state one hour later. met: weather of the hour (weather.py) with rain24, h_before: depth of the boundary layer an hour before,
        pattern [3, cells]: 30-day means of NO2, PM2.5 and PM10."""
        g, h = self.grid, met["h"]
        a = (300.0 / h).clamp(0.1, 1.0)[:, None]
        mean = lambda p, q: (met[p] + met[q]) / 2
        winds = (a * met["wind10"] + (1 - a) * mean("wind925", "wind850"), mean("wind925", "wind850"), mean("wind850", "wind700"))
        with torch.no_grad():
            heat = 0.3 * met["radiation"] * g.land
            convection = (9.81 / (met["t2m"] + 273.15) * heat / (1.2 * 1005.0) * h).clamp(min=0) ** (1 / 3)
            spread = [K.MIXING_LENGTH ** 2 * g.deformation(w) for w in winds]
            spread[0] = spread[0] + K.CONVECTIVE * convection * h
        moved = torch.stack([g.transport(s[k], winds[k], spread[k], self.largest) for k in range(3)])
        # time of the hour: sun height and local hour of the cells, local hour and weekend of the regions
        clock, day, weekday = calendar(hour)
        tilt = math.radians(23.45) * math.sin(2 * math.pi * (284 + day) / 365)
        angle, lat = torch.deg2rad(15.0 * (clock + g.lon / 15.0 - 12.0)), torch.deg2rad(g.lat)
        sun = torch.sin(lat) * math.sin(tilt) + torch.cos(lat) * math.cos(tilt) * torch.cos(angle)
        local = torch.round(clock + g.lon / 15.0).long() % 24
        shifted = clock + g.region_lon / 15.0
        weekend = ((weekday + torch.floor(shifted / 24.0)) % 7).long() >= 5
        t, y = 2 * math.pi * (shifted % 24.0) / 24, 2 * math.pi * day / 366
        time = torch.stack([torch.sin(t), torch.cos(t), torch.full_like(t, math.sin(y)), torch.full_like(t, math.cos(y)), weekend.float()], 1)
        gases_and_particles = moved.new_zeros(3, 4, g.size)
        for region, cells, weight in g.pieces:
            here = {k: met[k][cells] for k in ("h", "radiation", "t2m", "sinking")}
            args = (take(moved[:, :4], cells), region, cells, met["inputs"][:, cells], time[region], sun[cells], here, h_before[cells], take(pattern, cells), local[cells],
                    weekend[region].long())
            r = checkpoint(self.processes, *args, use_reentrant=False) if torch.is_grad_enabled() else self.processes(*args)
            gases_and_particles = gases_and_particles.index_add(2, cells.reshape(-1), (r * weight).reshape(3, 4, -1))
        parts = [gases_and_particles, self.dust(moved[:, 4:6].clamp(min=0), met, h_before)]
        if s.shape[1] == 7:
            parts.append(self.smoke(moved[:, 6].clamp(min=0), met, h_before, hour)[:, None])
        return torch.cat(parts, 1)

    largest = 0.45  # sum of the neighbour weights per diffusion sub-step (0.9 with 4-km cells)

    def processes(self, s, region, cells, inputs, time, sun, met, h_before, pattern, local, weekend):
        """emission, net change and exchange for pieces of regions: s [3, 4, pieces, m], inputs [10, pieces, m], the rest [pieces, m]."""
        m = cells.shape[1]
        c0, c1, c2 = (x.permute(1, 0, 2) for x in s)
        h = met["h"]
        base = torch.cat([inputs.permute(1, 0, 2), time[:, :, None].expand(-1, 5, m)], 1)
        course = self.course[region[:, None].expand(-1, m), :, weekend[:, None].expand(-1, m), local].permute(0, 2, 1)
        strength = 0.3 * torch.sigmoid(self.strength.index_select(0, region)[:, :, None])
        emission = strength * pattern.permute(1, 0, 2) * torch.exp(course) * (500.0 / h).clamp(max=10.0)[:, None]
        # O3, NO2: emission with one tenth of the NOx as NO2, production of Ox in daylight, loss of NOx, dry deposition
        ox, nox = c0[:, 0] + 0.1 * emission[:, 0], c0[:, 1] + emission[:, 0]
        level = lambda v: torch.log1p(v.clamp(min=0))[:, None] / 5
        gas = torch.cat([base, level(nox), level(ox)], 1)
        ox = ox + 100.0 * torch.sigmoid(self.production(torch.cat([gas, sun[:, None]], 1), region)[:, 0] - 5.3) * (met["radiation"] > 0)
        no2 = photostationary(ox, nox, met["radiation"], met["t2m"])[1]
        lost = 0.2 * torch.sigmoid(self.nox_loss(gas, region)[:, 0] - 2.0) * no2
        kept = torch.exp(-0.01 * torch.sigmoid(self.deposition(base, region) - 1.0) * 3600.0 / h[:, None])
        new = [(ox - lost) * kept[:, 0], (nox - lost) * kept[:, 1]]
        # particles without dust: a factor within exp(-0.3) .. exp(0.3) and the emission
        for k, network in enumerate(self.particle_change):
            x = c0[:, 2 + k]
            new.append(x * torch.exp(0.3 * torch.tanh(network(torch.cat([base, level(x)], 1), region)[:, 0])) + emission[:, 1 + k])
        c0 = torch.stack(new, 1).clamp(min=0)
        # a growing boundary layer takes in air of the residual layer, a collapsing one leaves its air there; the upper layers mix slowly, faster with sinking air
        p = {k: (low + (high - low) * torch.sigmoid(getattr(self, k)[region]))[:, None, None] for k, (low, high, _) in K.EXCHANGE.items()}
        grow, fall = torch.relu(1 - h_before / h)[:, None], torch.relu(1 - h / h_before)[:, None]
        a, b = c0 + p["entrain"] * grow * (c1 - c0), c1 + p["detrain"] * fall * (c0 - c1)
        r = (p["mix"] + p["mix_sinking"] * torch.relu(met["sinking"])[:, None]).clamp(max=0.3)
        return torch.stack([a, b + r * (c2 - b), c2 + r * (b - c2)]).clamp(min=0).permute(0, 2, 1, 3)

    # ---------------------------------------------------------------- dust and smoke
    def _exchange_fixed(self, d, h, h_before):
        """exchange between the layers for dust and smoke, d [3, ...]."""
        grow, fall = torch.relu(1 - h_before / h), torch.relu(1 - h / h_before)
        d0, d1, d2 = d[0] + grow * (d[1] - d[0]), d[1] + fall * (d[0] - d[1]), d[2]
        return d0, d1 + K.DUST_MIXING * (d2 - d1), d2 + K.DUST_MIXING * (d1 - d2)

    @staticmethod
    def _removal(d0, d1, d2, settling, washout, h, rain):
        """settling through the layers, dry deposition and wash-out from the two lower layers."""
        wet = torch.exp(-washout * rain.clamp(min=0) ** 0.8 * 3600.0)
        out1, out2 = (min(settling * 3600.0 / depth, 1.0) for depth in DEPTH)
        x0 = d0 * torch.exp(-(settling + K.DUST_DEPOSITION) * 3600.0 / h) + d1 * out1 * DEPTH[0] / h
        return torch.stack([x0 * wet, (d1 * (1 - out1) + d2 * out2 * DEPTH[1] / DEPTH[0]) * wet, d2 * (1 - out2)])

    def dust(self, d, met, h_before):
        """d [3, 2 sizes, cells]; dust rises from unfrozen ground with less than 1 mm of rain left from the last day."""
        h = met["h"]
        d0, d1, d2 = self._exchange_fixed(d, h, h_before)
        u = torch.sqrt(met["u10"] ** 2 + met["v10"] ** 2)
        raised = K.DUST_C * self.dust_source * u ** 2 * (u - K.DUST_THRESHOLD).clamp(min=0) * 3600.0 / h * (met["t2m"] > 0) * (met["rain24"] < 1.0)
        return torch.stack([self._removal(d0[b] + K.DUST_SHARE[b] * raised, d1[b], d2[b], K.DUST_SETTLING[b], K.DUST_WASHOUT, h, met["rain"]) for b in range(2)], 1)

    def set_vegetation(self, share):
        """share [6, cells] of forest, shrub, savanna, grass, wetland and cropland: smoke per fire radiative energy, g MJ-1."""
        total = share.sum(0)
        w = torch.where(total > 0.05, share / total.clamp(min=1e-6), torch.zeros_like(share))
        w[3] = torch.where(total > 0.05, w[3], torch.ones_like(total))  # cells without vegetation count as grass
        factor = K.FUEL_PER_ENERGY * K.SMOKE_SCALE * torch.tensor(K.SMOKE_FACTORS, device=w.device)
        self.register_buffer("smoke_factor", (w * factor[:, None]).sum(0), persistent=False)

    def set_fires(self, power, hour):
        """fire radiative power (MW per cell, mean of the last 24 h) from which the smoke of the following hours is computed."""
        self.fires = (power.clamp(min=0), int(hour))

    def smoke(self, d, met, h_before, hour):
        """d [3, cells]; smoke spreads evenly from the ground to the plume top of Sofiev et al. (2012)."""
        h, (power, since) = met["h"], self.fires
        d0, d1, d2 = self._exchange_fixed(d, h, h_before)
        power = power * math.exp(-(hour - since) / K.FIRE_DECAY)
        mass = self.smoke_factor * power * 3600.0 * 1e6 / (self.grid.area * 1e6)  # ug m-2 per hour
        warm = [(met[k] + 273.15, p) for k, p in (("t850", 850.0), ("t700", 700.0))]
        theta = [t * (1000.0 / p) ** 0.286 for t, p in warm]
        thickness = 287.05 * 0.5 * (warm[0][0] + warm[1][0]) / 9.81 * math.log(850.0 / 700.0)
        stability = (9.81 / (0.5 * (theta[0] + theta[1])) * (theta[1] - theta[0]) / thickness).clamp(min=0)
        top = 0.24 * h + 170.0 * power.clamp(min=1e-3) ** 0.35 * torch.exp(-0.6 * stability / 2.5e-4)
        low, middle = torch.minimum(h, top) / top, (torch.minimum(top, DEPTH[0] + h) - h).clamp(min=0) / top
        added = d0 + low * mass / h, d1 + middle * mass / DEPTH[0], d2 + (1 - low - middle) * mass / DEPTH[1]
        return self._removal(*added, K.DUST_SETTLING[0], K.SMOKE_WASHOUT, h, met["rain"])
