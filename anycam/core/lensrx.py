"""Point spread functions of real photographic lenses by ray tracing their published prescriptions.

A prescription is a list of spherical surfaces (radius, distance to the next one, glass, clear diameter). For an object
point at a given distance and image height a grid of rays is sent through the entrance pupil and traced surface by surface
to the sensor; where the rays land is the spot. Spherical aberration, coma, astigmatism, field curvature, colour and the
vignetting by the lens barrel are therefore those of the design, at every aperture, distance and place in the frame.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

INF = float("inf")

# Sample wavelengths (um) of the camera's red, green and blue channel.
BANDS = ((0.575, 0.600, 0.630), (0.510, 0.535, 0.560), (0.440, 0.460, 0.485))
COARSE = 65             # traced rays across the pupil per wavelength; landing points are smooth and are interpolated to more


@dataclass(frozen=True)
class Prescription:
    """surfaces: (radius, distance to next, nd, Vd, clear diameter) in mm; nd 0 = air; radius None = the aperture stop, inf = flat.
    The last distance is not used (the sensor is placed by focusing). grey: (surface index, absorption per mm) of a grey
    glass element, the apodisation filter of an STF lens."""
    name: str
    fnum: float
    surfaces: tuple
    grey: tuple = (-1, 0.0)


# DE 1 045 120, example 1: Leitz, 50 mm f/1.4, the spherical Summilux
SUMMILUX = Prescription("Leitz Summilux 50 mm f/1.4 (DE 1045120)", 1.4, (
    (46.5310, 6.125, 1.79128, 47.4, 35.84), (209.4575, 1.250, 0, 0, 35.84),
    (21.1635, 7.375, 1.64515, 57.8, 31.88), (75.0470, 2.798, 1.69416, 30.9, 31.88), (15.0010, 5.663, 0, 0, 22.14),
    (None, 4.462, 0, 0, 21.757),
    (-19.3885, 2.029, 1.67158, 32.9, 21.30), (40.8155, 7.625, 1.74793, 44.7, 24.49), (-29.4425, 0.250, 0, 0, 24.49),
    (291.5940, 3.375, 1.79128, 47.4, 27.26), (-88.2500, 0.250, 0, 0, 27.26),
    (150.1230, 2.548, 1.79128, 47.4, 29.32), (-200.4125, 0, 0, 0, 29.32)))

# US 1 786 916, example 2: Zeiss Biotar 50 mm f/1.4 (1927)
BIOTAR = Prescription("Zeiss Biotar 50 mm f/1.4 (US 1786916)", 1.4, (
    (41.80, 5.375, 1.64238, 48.0, 36.08), (160.50, 0.825, 0, 0, 36.08),
    (22.40, 7.775, 1.62306, 56.9, 32.18), (-575.00, 2.525, 1.57566, 41.2, 32.18), (14.15, 5.720, 0, 0, 22.57),
    (None, 3.73, 0, 0, 22.530),
    (-19.25, 2.525, 1.67270, 32.2, 22.51), (25.25, 10.610, 1.64238, 48.0, 28.48), (-26.60, 0.485, 0, 0, 28.48),
    (53.00, 6.950, 1.64238, 48.0, 28.70), (-60.00, 0, 0, 0, 28.70)))

# US 4 124 276, example 3: Minolta 85 mm f/2.8 VariSoft, the air space B0 (2.07 sharp .. 6.96 softest) at 4.0
VARISOFT = Prescription("Minolta VariSoft 85 mm f/2.8 (US 4124276)", 2.8, (
    (40.55860, 7.3440, 1.74950, 50.1, 37.16), (846.19030, 7.9560, 0, 0, 37.16),
    (-60.86595, 2.7370, 1.63980, 34.7, 28.88), (30.57195, 4.4540, 0, 0, 24.69),
    (None, 1.8275, 0, 0, 24.481),
    (553.10860, 2.1505, 1.54072, 46.8, 31.16), (30.35435, 9.0865, 1.72000, 52.1, 31.16), (-46.08360, 2.3460, 0, 0, 31.16),
    (-42.19995, 4.9130, 1.69680, 55.5, 31.16), (-29.52135, 4.0, 0, 0, 31.16),
    (-26.82515, 2.7370, 1.57616, 41.4, 33.2), (-41.43240, 0, 0, 0, 33.2)))


# JP 1999-231209, example 1: Minolta STF 135 mm f/2.8 (T4.5). Surface 8 starts the grey plano-concave element; its absorption
# makes the mean transmission of the pupil (2.8 / 4.5)^2
STF = Prescription("Minolta STF 135 mm f/2.8 T4.5 (JP 1999-231209)", 2.83, (
    (75.063, 9.00, 1.60311, 60.74, 64.36), (INF, 0.25, 0, 0, 64.36),
    (37.102, 3.00, 1.72342, 37.99, 53.56), (26.475, 16.00, 1.51680, 64.20, 47.42), (104.186, 2.05, 0, 0, 47.42),
    (678.979, 2.00, 1.61293, 36.96, 41.00), (30.584, 14.397, 0, 0, 35.42),
    (None, 1.50, 0, 0, 28.756),
    (INF, 0.30, 1.50690, 58.94, 31.32), (20.731, 9.33, 1.50137, 56.46, 31.32), (INF, 17.25, 0, 0, 31.32),
    (97.643, 7.50, 1.58913, 61.11, 38.28), (-47.530, 9.50, 0, 0, 38.28),
    (-41.707, 1.80, 1.62041, 60.29, 35.00), (-923.182, 0, 0, 0, 35.00)), (8, 0.361))


def _index(nd: float, vd: float, wl):
    """Refractive index at wl (um) from nd and the Abbe number (two-term Cauchy formula)."""
    if not nd:
        return 1.0
    b = (nd - 1) / vd / (1 / 0.4861 ** 2 - 1 / 0.6563 ** 2)
    return nd + b * (1 / wl ** 2 - 1 / 0.5876 ** 2)


class RealLens:
    """A prescription focused at focus_m with the aperture at f/fnum."""

    def __init__(self, rx: Prescription, fnum: float, focus_m: float, device):
        self.rx, self.fnum, self.dev = rx, fnum, torch.device(device)
        z, self.surf = 0.0, []
        for r, t, nd, vd, dia in rx.surfaces:
            self.surf.append((z, r, nd, vd, dia / 2))
            z += t
        self.z_last = self.surf[-1][0]
        # paraxial data at 0.5876 um: focal length, rear principal plane, entrance pupil (image of the stop seen from the front)
        y, u = self._paraxial(1.0, 0.0)
        self.f = -1.0 / u
        self.z_h2 = self.z_last - y / u - self.f                 # rear principal plane
        a, b = self._front_matrix()                              # height at the stop = a * y + b * u, y at the first vertex
        self.z_ep, self.ep_r = b / a, self.f / (2 * fnum)        # a ray through (z_ep, 0) reaches the stop on the axis
        self.stop_r = abs(a) * self.ep_r
        self.dtype = torch.float32                               # doubles are many times slower on consumer GPUs; < 0.05 px difference
        self.focus_mm = focus_m * 1000.0
        self.z_sensor = self._focus()
        self.v = self.z_sensor - self.z_h2

    def _paraxial(self, y: float, u: float) -> tuple[float, float]:
        n = 1.0
        for i, (z, r, nd, vd, _) in enumerate(self.surf):
            if r is not None:
                n2 = _index(nd, vd, 0.5876)
                u = (n * u - y * (n2 - n) / r) / n2
                n = n2
            if i + 1 < len(self.surf):
                y += u * (self.surf[i + 1][0] - z)
        return y, u

    def _front_matrix(self) -> tuple[float, float]:
        res = []
        for y, u in ((1.0, 0.0), (0.0, 1.0)):
            n = 1.0
            for i, (z, r, nd, vd, _) in enumerate(self.surf):
                if r is None:
                    break
                n2 = _index(nd, vd, 0.5876)
                u = (n * u - y * (n2 - n) / r) / n2
                n = n2
                y += u * (self.surf[i + 1][0] - z)
            res.append(y)
        # z_ep solves a * (-z * u) + b * u = 0 for a ray crossing the axis at z
        return res[0], res[1]

    def _trace(self, o: torch.Tensor, d: torch.Tensor, wl: float | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trace rays (..., 3) to the last vertex plane's space. Returns origin, direction and the clear-aperture margin
        (1 - height / clear radius, the smallest over all surfaces; negative = blocked)
        and the transmission."""
        n, grey = 1.0, self.rx.grey
        trans = torch.ones(o.shape[:-1], device=o.device, dtype=o.dtype)
        margin = torch.ones(o.shape[:-1], device=o.device, dtype=o.dtype)
        for i, (z, r, nd, vd, semi) in enumerate(self.surf):
            if r is None:
                o = o + d * ((z - o[..., 2]) / d[..., 2])[..., None]
                margin = torch.minimum(margin, 1 - o[..., :2].norm(dim=-1) / self.stop_r)
                continue
            if math.isinf(r):
                s = (z - o[..., 2]) / d[..., 2]
                o = o + d * s[..., None]
                nrm = torch.tensor([0.0, 0.0, -1.0], device=o.device, dtype=o.dtype).expand_as(o)
            else:
                c = torch.tensor([0.0, 0.0, z + r], device=o.device, dtype=o.dtype)
                q = o - c
                b = (q * d).sum(-1)
                disc = b * b - (q * q).sum(-1) + r * r
                margin = torch.where(disc < 0, -1.0, margin)
                s = -b - math.copysign(1.0, r) * disc.clamp_min(0).sqrt()     # the intersection next to the vertex
                o = o + d * s[..., None]
                nrm = (o - c) / r                                             # points towards -z
            if i == grey[0] + 1:
                trans = trans * torch.exp(-grey[1] * s.clamp(0, 50))
            margin = torch.minimum(margin, 1 - o[..., :2].norm(dim=-1) / semi)
            n2 = _index(nd, vd, wl)
            mu = n / n2
            ci = -(nrm * d).sum(-1)
            k = 1 - mu * mu * (1 - ci * ci)
            margin = torch.where(k < 0, -1.0, margin)
            mu = mu[..., None] if torch.is_tensor(mu) else mu
            d = mu * d + (((n / n2) * ci) - k.clamp_min(0).sqrt())[..., None] * nrm
            d = d / d.norm(dim=-1, keepdim=True)
            n = n2
        return o, d, margin, trans

    def _rays(self, dist_mm: float, tan: torch.Tensor, pu: torch.Tensor, pw: torch.Tensor):
        """Rays from an object point at dist_mm in front of the first vertex, seen at slope tan (H,), through the entrance
        pupil points pu, pw (N,): origins and directions (H, N, 3)."""
        pu, pw, t = pu[None], pw[None], tan[:, None]
        if math.isinf(dist_mm):
            dx, dy = t.expand(-1, pu.shape[1]), torch.zeros_like(pw).expand(t.shape[0], -1)
        else:
            L = dist_mm + self.z_ep
            dx, dy = (pu + L * t) / L, (pw / L).expand(t.shape[0], -1)
        d = torch.stack([dx, dy, torch.ones_like(dx)], -1)
        o = torch.stack([pu.expand_as(dx), pw.expand_as(dx), torch.full_like(dx, self.z_ep)], -1)
        return o, d / d.norm(dim=-1, keepdim=True)

    def _focus(self) -> float:
        """Sensor position with the most light in the core of the axial spot (what one sees as sharpest), green light."""
        g = torch.linspace(-1, 1, 201, device=self.dev, dtype=torch.float64) * self.ep_r
        v, u = torch.meshgrid(g, g, indexing="ij")
        ok = (u * u + v * v) <= self.ep_r ** 2
        o, d = self._rays(self.focus_mm, torch.zeros(1, device=self.dev, dtype=torch.float64), u[ok], v[ok])
        o, d, m, _ = self._trace(o, d, 0.535)
        o, d = o[0][m[0] >= 0], d[0][m[0] >= 0]
        zi = self.z_h2 + 1 / (1 / self.f - 1 / self.focus_mm)
        zs = zi + torch.linspace(-1.5, 1.5, 601, device=self.dev, dtype=torch.float64)
        x = o[:, None, :2] + d[:, None, :2] * ((zs[None] - o[:, None, 2]) / d[:, None, 2])[..., None]
        core = torch.exp(-(x ** 2).sum(-1) / (2 * 0.012 ** 2)).sum(0)
        return float(zs[core.argmax()])

    def distance_mm(self, coc_mm: float) -> float:
        """Object distance whose thin-lens circle of confusion (radius on the sensor, + behind focus) is coc_mm."""
        k = self.f * self.f / (2 * self.fnum) / (self.focus_mm - self.f)
        inv = (1 - coc_mm / k) / self.focus_mm
        return INF if inv < 1e-7 else 1 / inv

    def maps(self, coc_mm: float, heights: list[float]) -> torch.Tensor:
        """Landing maps (see _splat) of object points with the given defocus at the image heights (mm), outward along +x,
        relative to the green ray through the middle of the stop."""
        dev, dt = self.dev, self.dtype
        dist = self.distance_mm(coc_mm)
        tan = torch.tensor(heights, device=dev, dtype=dt) / self.v
        g = torch.linspace(-1.25, 1.25, COARSE, device=dev, dtype=dt) * self.ep_r
        w, u = torch.meshgrid(g, g, indexing="ij")
        H = len(heights)
        # all wavelengths in one pass (leading axis): the trace is thousands of tiny GPU calls otherwise
        wl = torch.tensor(BANDS, device=dev, dtype=dt).view(-1, 1, 1)
        o, d = self._rays(dist, tan, torch.cat([u.flatten(), u.new_zeros(1)]), torch.cat([w.flatten(), w.new_zeros(1)]))
        o, d, m, tr = self._trace(o.expand(9, -1, -1, -1), d.expand(9, -1, -1, -1), wl)
        p = o + d * ((self.z_sensor - o[..., 2]) / d[..., 2])[..., None]
        maps = torch.stack([p[..., 0] - p[4:5, :, -1:, 0], p[..., 1], m, tr], 2).permute(1, 0, 2, 3)[..., :-1]
        return maps.reshape(H, 9, 4, COARSE, COARSE).float()                  # (heights, wavelengths, [x, y, margin, transmission], n, n)


def reach_mm(maps: torch.Tensor) -> float:
    """Largest distance of a landing point from the spot's centre along an axis."""
    e = torch.maximum(maps[:, :, 0].abs(), maps[:, :, 1].abs()).nan_to_num(0)
    return float(torch.where(maps[:, :, 2].nan_to_num(-1) > 0, e, 0.0).max())


def spots(maps: torch.Tensor, px_per_mm: float, r_max: int) -> torch.Tensor:
    return _splat(maps.clone(), px_per_mm, r_max)


def _splat(maps: torch.Tensor, px_per_mm: float, r_max: int) -> torch.Tensor:
    """Spots (H, 3, k, k) from landing maps (H, 3 * wavelengths, [x mm, y mm, clear margin, transmission], n, n) over a regular
    grid of the pupil: each map is interpolated to enough rays for the size of the spot and the rays are collected per pixel."""
    dev, H, nw = maps.device, maps.shape[0], maps.shape[1] // 3
    maps[:, :, :2] = maps[:, :, :2].nan_to_num(0).clamp(-50, 50) * px_per_mm
    maps[:, :, 2] = maps[:, :, 2].nan_to_num(-1).clamp_min(-1)
    vis = maps[:, :, 2] > 0
    ext = torch.maximum(maps[:, :, 0].abs(), maps[:, :, 1].abs())[vis]
    e = float(ext.max()) if ext.numel() else 1.0
    R = min(r_max, int(math.ceil(e)) + 2)
    k = 2 * R + 1
    n = int(min(480, max(128, 7 * min(e, r_max))) / math.sqrt(nw / 3))
    up = F.interpolate(maps.flatten(0, 1), size=(n, n), mode="bicubic", align_corners=True).view(H, 3, nw, 4, n, n)
    x, y, m, tr = (up[:, :, :, i].flatten() for i in range(4))
    base = (torch.arange(3 * H, device=dev) * k * k).view(H, 3, 1, 1, 1).expand(H, 3, nw, n, n).flatten()
    x, y = x + R, y + R
    total = torch.where(up[:, :, :, 2] > 0, up[:, :, :, 3].clamp_min(0), 0.0).sum((2, 3, 4)).view(H, 3, 1, 1)
    ok = (m > 0) & (x > 0) & (y > 0) & (x < k - 1) & (y < k - 1)
    x, y, tr, base = x[ok], y[ok], tr[ok].clamp_min(0), base[ok]
    x0, y0 = x.floor(), y.floor()
    fx, fy, i = x - x0, y - y0, base + (y0 * k + x0).long()
    out = torch.zeros(3 * H * k * k, device=dev)
    for di, wt in ((0, (1 - fx) * (1 - fy)), (1, fx * (1 - fy)), (k, (1 - fx) * fy), (k + 1, fx * fy)):
        out.index_add_(0, i + di, wt * tr)
    out = out.view(H, 3, k, k)
    if R > 16:                                                                # big spots: smooth away the pattern of the ray grid
        g1 = torch.exp(-torch.arange(-3, 4, device=dev).float() ** 2 / (2 * 0.8 ** 2))
        g1 = (g1 / g1.sum()).view(1, 1, 1, 7)
        out = F.conv2d(F.conv2d(out.view(-1, 1, k, k), g1, padding=(0, 3)), g1.transpose(2, 3), padding=(3, 0)).view(H, 3, k, k)
    return out / total.clamp_min(1e-9)                                         # 1 over the whole spot, less if r_max cuts it


class ThinLens:
    """An ideal thin lens with over-corrected spherical aberration and a barrel: rays through the pupil radius rho land at
    coc * rho - a3 * rho^3 - a5 * rho^5. Behind the focus the outer rays pile up into a bright edge, which is what makes soap
    bubbles (a5: a thin rim) and double lines (a3: a wide ring); in front of it they spread into a soft one."""

    def __init__(self, a3: float, a5: float, cat: float, device):
        """a3, a5: mm on the sensor at the edge of the pupil; cat: strength of the vignetting."""
        self.a3, self.a5, self.cat, self.dev = a3, a5, cat, torch.device(device)
        rho = torch.linspace(0, 1, 400)                                        # focused where the core holds the most light
        sh = torch.linspace(0, 1.2 * (a3 + a5), 400)[:, None]
        x = sh * rho - a3 * rho ** 3 - a5 * rho ** 5
        self.shift = float(sh[(torch.exp(-x * x / (2 * 0.012 ** 2)) * rho).sum(1).argmax(), 0])

    def maps(self, coc_mm: float, heights: list[float]) -> torch.Tensor:
        g = torch.linspace(-1.05, 1.05, COARSE, device=self.dev)
        w, u = torch.meshgrid(g, g, indexing="ij")
        rho = torch.sqrt(u * u + w * w)
        sc = coc_mm + self.shift - self.a3 * rho ** 2 - self.a5 * rho ** 4
        e = torch.tensor([self.cat * min(1.0, h / 21.6) ** 1.3 * 0.72 for h in heights], device=self.dev).view(-1, 1, 1)
        m = torch.minimum(1 - rho, torch.minimum(1 - torch.sqrt((u - e) ** 2 + w * w), 1 - torch.sqrt((u + e) ** 2 + w * w)))
        one = torch.ones_like(m)
        return torch.stack([u * sc * one, w * sc * one, m, one], 1)[:, None].repeat(1, 3, 1, 1, 1)


def rotate(psf: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Turn spots (N, C, k, k) whose outward direction is +x to the angles theta (N,) (image axes: x right, y down)."""
    c, s = torch.cos(theta), torch.sin(theta)
    z = torch.zeros_like(c)
    m = torch.stack([torch.stack([c, s, z], -1), torch.stack([-s, c, z], -1)], 1).float()
    y = F.grid_sample(psf, F.affine_grid(m, list(psf.shape), align_corners=True), mode="bilinear", align_corners=True)
    return y / y.sum((-1, -2), keepdim=True).clamp_min(1e-9)
