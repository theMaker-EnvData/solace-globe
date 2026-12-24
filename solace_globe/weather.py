"""Weather of the model hours from global fields on a regular latitude-longitude grid.

Hourly at the surface: wind at 10 m u10, v10 (m s-1), temperature t2m and dew point d2m at 2 m (degrees Celsius), depth of the boundary layer blh (m),
cloud cover tcc (0-1), precipitation tp (mm h-1) and solar radiation ssrd (W m-2). Every six hours at 925, 850 and 700 hPa: wind u, v (m s-1),
temperature t (degrees Celsius), relative humidity r (%) and vertical velocity w (Pa s-1, positive for sinking air). Latitudes ascend from -90,
longitudes from -180."""
import numpy as np
import torch

SURFACE = ("u10", "v10", "t2m", "d2m", "blh", "tcc", "tp", "ssrd")
PRESSURE = ("u", "v", "t", "r", "w")
LAPSE = 6.5  # K km-1


def saturation(t):
    """saturation vapour pressure in hPa, t in degrees Celsius."""
    return 6.112 * torch.exp(17.62 * t / (243.12 + t))


class RegularGrid:
    """bilinear interpolation from a global latitude-longitude grid of equal spacing to the cells."""

    def __init__(self, grid, spacing):
        self.spacing, self.shape = spacing, (round(180 / spacing) + 1, round(360 / spacing))
        y, x = (grid.lat + 90) / spacing, (grid.lon + 180) / spacing
        self.j = y.floor().long().clamp(0, self.shape[0] - 2)
        self.i = x.floor().long() % self.shape[1]
        self.i1 = (self.i + 1) % self.shape[1]
        self.a, self.b = y - self.j, x - x.floor()

    def __call__(self, f):
        """f [..., latitude, longitude] -> [..., cells]."""
        south = (1 - self.b) * f[..., self.j, self.i] + self.b * f[..., self.j, self.i1]
        north = (1 - self.b) * f[..., self.j + 1, self.i] + self.b * f[..., self.j + 1, self.i1]
        return (1 - self.a) * south + self.a * north


class Weather:
    def __init__(self, grid, fields, first_hour, first_slot, mean, sd, raised=None):
        """fields {name: array}: surface [hours, latitude, longitude] from first_hour on, pressure [slots, 3, latitude, longitude] from the hour
        6 first_slot on; mean, sd [10]: statistics of the inputs of the networks; raised [cells]: height of the cell above the terrain of the
        weather model in km, by which t2m and d2m are corrected (4-km cells)."""
        self.grid, self.fields, self.first_hour, self.first_slot, self.raised = grid, fields, first_hour, first_slot, raised
        rows, columns = fields["t2m"].shape[-2:]
        self.to_cells = RegularGrid(grid, 360 / columns)
        assert self.to_cells.shape == (rows, columns)
        d = grid.device
        self.mean, self.sd = (torch.as_tensor(np.asarray(v), dtype=torch.float32, device=d)[:, None] for v in (mean, sd))
        lat = torch.deg2rad(torch.arange(rows, device=d) * (360 / columns) - 90)[:, None]
        lon = torch.deg2rad(torch.arange(columns, device=d) * (360 / columns) - 180)[None]
        full = lambda v: v.expand(rows, columns)
        self.east = torch.stack([full(-torch.sin(lon)), full(torch.cos(lon)), torch.zeros(rows, columns, device=d)])
        self.north = torch.stack([-torch.sin(lat) * torch.cos(lon), -torch.sin(lat) * torch.sin(lon), full(torch.cos(lat))])

    def _surface(self, name, hour):
        return torch.as_tensor(np.asarray(self.fields[name][hour - self.first_hour]), device=self.grid.device).float()

    def _pressure(self, name, hour):
        q = hour / 6 - self.first_slot
        k = int(q)
        a, b = (torch.as_tensor(np.asarray(self.fields[name][i]), device=self.grid.device).float() for i in (k, k + 1))
        return (1 - (q - k)) * a + (q - k) * b

    def _wind(self, u, v):
        """wind on the cells as vectors along the sphere, km/h; interpolated as vectors in space, so that the poles need no treatment."""
        w = self.to_cells(u * self.east + v * self.north).T * 3.6
        return w - (w * self.grid.xyz).sum(-1, keepdim=True) * self.grid.xyz

    def _raise(self, s):
        """t2m by the lapse rate, d2m at the same relative humidity."""
        t = s["t2m"] - LAPSE * self.raised
        humidity = (saturation(s["d2m"]) / saturation(s["t2m"])).clamp(1e-3, 1.0)
        g = torch.log(humidity) + 17.62 * t / (243.12 + t)
        return dict(s, t2m=t, d2m=torch.minimum(243.12 * g / (17.62 - g), t))

    def at(self, hour):
        """weather of one hour on the cells and the ten inputs of the networks."""
        s = dict(zip(SURFACE, self.to_cells(torch.stack([self._surface(v, hour) for v in SURFACE]))))
        if self.raised is not None:
            s = self._raise(s)
        p = {v: self._pressure(v, hour) for v in PRESSURE}
        t925, r925, t850, w850, t700 = self.to_cells(torch.stack([p["t"][0], p["r"][0], p["t"][1], p["w"][1], p["t"][2]]))
        h, rain, radiation = s["blh"].clamp(min=50), s["tp"].clamp(min=0), s["ssrd"].clamp(min=0)
        humidity = (100 * saturation(s["d2m"]) / saturation(s["t2m"])).clamp(0, 100)
        speed = torch.sqrt(s["u10"] ** 2 + s["v10"] ** 2)
        x = torch.stack([torch.log(h / 500), torch.log1p(h * speed) / 10, (t925 - s["t2m"]) / 5, (t850 - s["t2m"]) / 5, humidity / 100,
                         r925.clamp(0, 100) / 100, s["t2m"] / 20, radiation / 500, torch.log1p(rain), s["tcc"]])
        return {"h": h, "t2m": s["t2m"], "u10": s["u10"], "v10": s["v10"], "radiation": radiation, "rain": rain, "t850": t850, "t700": t700, "sinking": w850,
                "inputs": (x - self.mean) / self.sd, "wind10": self._wind(self._surface("u10", hour), self._surface("v10", hour)),
                **{f"wind{level}": self._wind(p["u"][k], p["v"][k]) for k, level in enumerate((925, 850, 700))}}

    def surface(self, hour):
        """radiation and temperature at an hour, for the photostationary state of the surface."""
        f = self.to_cells(torch.stack([self._surface("ssrd", hour), self._surface("t2m", hour)]))
        return f[0].clamp(min=0), f[1] if self.raised is None else f[1] - LAPSE * self.raised
