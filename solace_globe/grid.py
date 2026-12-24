"""Cubed sphere: six faces of n x n cells with equal angles. Cell number = (face * n + j) * n + i.

Transport on it has three steps per layer and hour. The state is read at the departure points of the wind (semi-Lagrangian, great circles,
bilinear), one factor per species restores its global mass, and an explicit diffusion follows in flux form."""
import math

import numpy as np
import torch

from .constants import EARTH_RADIUS, MAX_DIFFUSIVITY, N_SEA


def face_vectors(face, x, y):
    """unit vectors of the points with tangent coordinates x, y on a face."""
    o = torch.ones_like(x)
    v = torch.stack(((o, x, y), (-x, o, y), (-o, -x, y), (x, -o, y), (-y, x, o), (y, x, -o))[face], -1)
    return v / v.norm(dim=-1, keepdim=True)


def lattice(n, face, i, j):
    """unit vectors of the lattice points (i, j) of a face; whole numbers are cell centres, points outside 0 .. n - 1 lie on other faces."""
    angle = lambda k: -math.pi / 4 + (k.double() + 0.5) * math.pi / (2 * n)
    return face_vectors(face, torch.tan(angle(i)), torch.tan(angle(j)))


def centres(n):
    """float64 unit vectors of all cell centres [6 n n, 3]."""
    k = torch.arange(n)
    j, i = torch.meshgrid(k, k, indexing="ij")
    return torch.cat([lattice(n, f, i, j).reshape(-1, 3) for f in range(6)])


def locate(v, n):
    """face and fractional position (i, j) of unit vectors."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    ax, ay, az = x.abs(), y.abs(), z.abs()
    on_x = (ax >= ay) & (ax >= az)
    on_y = ~on_x & (ay >= az)
    face = torch.where(on_x, torch.where(x > 0, 0, 2), torch.where(on_y, torch.where(y > 0, 1, 3), torch.where(z > 0, 4, 5)))
    d = torch.where(on_x, x, torch.where(on_y, y, z))
    p = torch.where(on_x, y / d, torch.where(on_y, -x / d, torch.where(z > 0, y / d, -y / d)))
    q = torch.where(on_x, torch.where(x > 0, z / d, -z / d), torch.where(on_y, torch.where(y > 0, z / d, -z / d), -x / d))
    s = 2 * n / math.pi
    return face, (torch.atan(p) + math.pi / 4) * s - 0.5, (torch.atan(q) + math.pi / 4) * s - 0.5


def distance(a, b):
    """great-circle distance in km."""
    return EARTH_RADIUS * torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1))


def unit_vectors(lon, lat):
    """float64 unit vectors of points in degrees."""
    lo, la = (torch.deg2rad(torch.from_numpy(np.array(v, np.float64))) for v in (lon, lat))
    return torch.stack([torch.cos(la) * torch.cos(lo), torch.cos(la) * torch.sin(lo), torch.sin(la)], -1)


def _triangle(a, b, c):
    """solid angle of spherical triangles."""
    num = (a * torch.linalg.cross(b, c)).sum(-1).abs()
    return 2 * torch.atan2(num, 1 + (a * b).sum(-1) + (b * c).sum(-1) + (c * a).sum(-1))


def take(c, index):
    """c[..., index]; the gradient is a scatter-add, which is fast on a GPU."""
    return c.index_select(-1, index.reshape(-1)).reshape(c.shape[:-1] + index.shape)


class Grid:
    def __init__(self, n, device="cpu"):
        self.n, self.size, self.device = n, 6 * n * n, torch.device(device)
        k = torch.arange(n)
        jj, ii = torch.meshgrid(k, k, indexing="ij")
        centre = torch.stack([lattice(n, f, ii, jj) for f in range(6)])  # [6, n, n, 3]
        flat = centre.reshape(-1, 3)
        # area, neighbours (i + 1, i - 1, j + 1, j - 1) and shared edge length / distance / area
        e = torch.arange(n + 1) - 0.5
        ej, ei = torch.meshgrid(e, e, indexing="ij")
        area, near, geo = torch.empty(6, n, n, dtype=torch.float64), torch.empty(4, 6, n, n, dtype=torch.long), torch.empty(4, 6, n, n, dtype=torch.float64)
        for f in range(6):
            c = lattice(n, f, ei, ej)
            sw, se, nw, ne = c[:-1, :-1], c[:-1, 1:], c[1:, :-1], c[1:, 1:]
            area[f] = (_triangle(sw, se, ne) + _triangle(sw, ne, nw)) * EARTH_RADIUS ** 2
            for q, (di, dj, a, b) in enumerate(((1, 0, se, ne), (-1, 0, sw, nw), (0, 1, nw, ne), (0, -1, sw, se))):
                near[q, f] = self._nearest(lattice(n, f, ii + di, jj + dj))
                normal = torch.linalg.cross(a, b)
                normal = normal / normal.norm(dim=-1, keepdim=True)
                across = sum(torch.asin((p * normal).sum(-1).abs()) for p in (centre[f], flat[near[q, f]])) * EARTH_RADIUS
                geo[q, f] = distance(a, b) / across / area[f]
        # one ring of lattice points around each face, taken from the nearest cell of the face that holds it
        h = torch.arange(-1, n + 1)
        hj, hi = torch.meshgrid(h, h, indexing="ij")
        inside = (hi >= 0) & (hi < n) & (hj >= 0) & (hj < n)
        ring = torch.stack([torch.where(inside, (f * n + hj) * n + hi, self._nearest(lattice(n, f, hi, hj))) for f in range(6)])
        east = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).expand_as(flat), flat)
        length = east.norm(dim=-1, keepdim=True)
        east = torch.where(length > 1e-9, east / length.clamp(min=1e-12), torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))
        put = lambda v: v.float().to(self.device)
        self.xyz, self.east, self.north = put(flat), put(east), put(torch.linalg.cross(flat, east))
        self.lon, self.lat = put(torch.rad2deg(torch.atan2(flat[:, 1], flat[:, 0]))), put(torch.rad2deg(torch.asin(flat[:, 2].clamp(-1, 1))))
        self.area, self.geo = put(area.reshape(-1)), put(geo.reshape(4, -1))
        self.near, self.ring = near.reshape(4, -1).to(self.device), ring.to(self.device)
        # matrix that turns the differences between opposite neighbours into derivatives along east and north
        a, b = (self.xyz[self.near[q]] - self.xyz[self.near[q + 1]] for q in (0, 2))
        m = torch.stack([torch.stack([(d * self.east).sum(-1), (d * self.north).sum(-1)], -1) for d in (a, b)], 1) * EARTH_RADIUS
        self.gradient = torch.linalg.inv(m.double()).float()

    def _nearest(self, v):
        face, i, j = locate(v, self.n)
        i, j = (torch.round(k).long().clamp(0, self.n - 1) for k in (i, j))
        return (face * self.n + j) * self.n + i

    # ---------------------------------------------------------------- points
    def corners(self, v):
        """the four cells around the points v [m, 3] and their bilinear weights, both [4, m]."""
        face, i, j = locate(v, self.n)
        i0, j0 = torch.floor(i).long(), torch.floor(j).long()
        a, b = i - i0, j - j0
        i0, j0 = i0.clamp(-1, self.n - 1), j0.clamp(-1, self.n - 1)
        cells, weights = [], []
        for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
            cells.append(self.ring[face, (j0 + dj + 1).clamp(0, self.n + 1), (i0 + di + 1).clamp(0, self.n + 1)])
            weights.append(w)
        return torch.stack(cells), torch.stack(weights)

    # ---------------------------------------------------------------- transport
    @torch.no_grad()
    def departure(self, wind):
        """corner cells and weights of the points from which the air came one hour earlier; wind [size, 3] in km/h along the sphere."""
        speed = wind.norm(dim=-1, keepdim=True)
        angle = speed / EARTH_RADIUS
        p = torch.cos(angle) * self.xyz - torch.sin(angle) * (wind / speed.clamp(min=1e-9))
        return self.corners(p / p.norm(dim=-1, keepdim=True))

    @torch.no_grad()
    def deformation(self, wind):
        """deformation of the wind in s-1."""
        d = []
        for axis in (self.east, self.north):
            v = [(wind[self.near[q]] * axis).sum(-1) for q in range(4)]
            d.append(torch.einsum("nij,nj->ni", self.gradient, torch.stack([v[0] - v[1], v[2] - v[3]], -1)))
        return torch.sqrt((d[0][:, 0] - d[1][:, 1]) ** 2 + (d[1][:, 0] + d[0][:, 1]) ** 2) / 3600.0

    def transport(self, c, wind, diffusivity, largest=0.45):
        """c [species, size] after one hour of wind (km/h) and diffusion (m2 s-1); largest: sum of the neighbour weights per diffusion sub-step."""
        cells, weights = self.departure(wind)
        out = sum(weights[q] * take(c, cells[q]) for q in range(4))
        before, after = c @ self.area, out @ self.area
        out = out * (before / torch.where(after.abs() > 0, after, torch.ones_like(after)))[:, None]
        with torch.no_grad():
            k = diffusivity.clamp(max=MAX_DIFFUSIVITY) * 3600.0 / 1e6  # km2 per hour
            share = [0.5 * (k + k[self.near[q]]) * self.geo[q] for q in range(4)]
            steps = max(1, math.ceil(float(sum(share).max()) / largest))
            share = [s / steps for s in share]
        for _ in range(steps):
            out = out + sum(share[q] * (take(out, self.near[q]) - out) for q in range(4))
        return out

    # ---------------------------------------------------------------- regions
    def set_regions(self, region, chunk=4096, batch=32):
        """region [size]: number of the process region of every cell, sea basins last. A cell within two cells of another region of the same
        kind (land or sea) mixes the processes of both: weight 0.5 + 0.5 d / 3 for its own region at a distance of d cells."""
        own = torch.as_tensor(np.asarray(region), dtype=torch.long, device=self.device)
        self.n_regions = int(own.max()) + 1
        first_sea = self.n_regions - N_SEA
        self.land = own < first_sea
        other, dist = own.clone(), torch.full((self.size,), 1e9, device=self.device)
        rings = ((1.0, [self.near[q] for q in range(4)]), (2.0, [self.near[q][self.near[r]] for q in range(4) for r in range(4)]))
        for d, cells in rings:
            for c in cells:
                r = own[c]
                new = (r != own) & ((r < first_sea) == self.land) & (dist > d)
                other, dist = torch.where(new, r, other), torch.where(new, torch.full_like(dist, d), dist)
        self.region, self.other = own, other
        self.weight = torch.where(other != own, 0.5 + 0.5 * (dist / 3).clamp(max=1.0), torch.ones_like(dist))
        lon = torch.deg2rad(self.lon.double())
        total = lambda v: torch.zeros(self.n_regions, dtype=torch.float64, device=self.device).index_add_(0, own, v)
        self.region_lon = torch.rad2deg(torch.atan2(total(torch.sin(lon)), total(torch.cos(lon)))).float()
        # the cells of every region in pieces of equal size, so that the networks of many regions run in one call
        pieces = []
        for r in range(self.n_regions):
            a, b = (own == r).nonzero()[:, 0], ((other == r) & (own != r)).nonzero()[:, 0]
            cells, weight = torch.cat([a, b]), torch.cat([self.weight[a], 1 - self.weight[b]])
            pad = -len(cells) % chunk
            cells, weight = torch.cat([cells, cells.new_zeros(pad)]), torch.cat([weight, weight.new_zeros(pad)])
            pieces += [(r, cells[k:k + chunk], weight[k:k + chunk]) for k in range(0, len(cells), chunk)]
        self.pieces = [(torch.tensor([p[0] for p in part], device=self.device), torch.stack([p[1] for p in part]), torch.stack([p[2] for p in part]))
                       for part in (pieces[k:k + batch] for k in range(0, len(pieces), batch))]

    def blend(self, p):
        """values per region [n_regions, ...] -> values per cell with the weights of the borders."""
        w = self.weight.view(-1, *([1] * (p.dim() - 1)))
        return w * p[self.region] + (1 - w) * p[self.other]


class CoarseLattice:
    """Smooth fields of a fine grid are computed on a coarser cube whose cells it divides and read off bilinearly on the face."""

    def __init__(self, grid, n):
        self.k = grid.n // n
        assert self.k * n == grid.n
        self.coarse, self.width = Grid(n, grid.device), n + 2
        # the ring around each face at its exact position on the neighbouring face
        h = torch.arange(-1, n + 1)
        hj, hi = torch.meshgrid(h, h, indexing="ij")
        cells, weights = [], []
        for f in range(6):
            face, i, j = locate(lattice(n, f, hi, hj), n)
            inside = (hi >= 0) & (hi < n) & (hj >= 0) & (hj < n)
            face, i, j = torch.where(inside, f, face), torch.where(inside, hi.double(), i).clamp(0, n - 1), torch.where(inside, hj.double(), j).clamp(0, n - 1)
            i0, j0 = torch.floor(i).clamp(0, n - 2).long(), torch.floor(j).clamp(0, n - 2).long()
            a, b = i - i0, j - j0
            corner = lambda di, dj: (face * n + j0 + dj) * n + i0 + di
            cells.append(torch.stack([corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)], -1))
            weights.append(torch.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1))
        self.ring, self.ring_weight = torch.stack(cells).reshape(-1, 4).to(grid.device), torch.stack(weights).reshape(-1, 4).float().to(grid.device)
        cell = torch.arange(grid.size, device=grid.device)
        face, rest = cell // grid.n ** 2, cell % grid.n ** 2
        x, y = ((v + 0.5) / self.k - 0.5 for v in ((rest % grid.n).double(), (rest // grid.n).double()))
        i0, j0 = torch.floor(x).long(), torch.floor(y).long()
        self.base, self.a, self.b = (face * self.width + j0 + 1) * self.width + i0 + 1, (x - i0).float(), (y - j0).float()

    def to_cells(self, v):
        """v [coarse cells] -> [fine cells]."""
        e = (v[self.ring] * self.ring_weight).sum(-1)
        p, a, b, w = self.base, self.a, self.b, self.width
        return (1 - a) * (1 - b) * e[p] + a * (1 - b) * e[p + 1] + (1 - a) * b * e[p + w] + a * b * e[p + w + 1]
