"""Vectorized FotuFilm spectral-physical film, darkroom print, and digital reference engine.

Reads assets/film/fotufilm.bin (FOTUFILM v3, engine Apache-2.0 / data CC BY-SA 4.0) and evaluates
batches of linear ProPhoto D50 scene colours -> linear Display P3 (unclamped).
"""
from dataclasses import dataclass, field
import hashlib
import math
import struct
from pathlib import Path

import numpy as np

N_BANDS = 81
_LN10 = math.log(10.0)
_LOG10_2 = math.log10(2.0)

_XYZ_TO_P3 = np.array([
    [2.4934969, -0.9313836, -0.4027108],
    [-0.8294890, 1.7626641, 0.0236247],
    [0.0358458, -0.0761724, 0.9568845],
], dtype=np.float64)
_P3_TO_REC2020 = np.array([
    [0.753833034, 0.198597369, 0.047569597],
    [0.045743849, 0.941777220, 0.012478931],
    [-0.001210340, 0.017601717, 0.983608623],
], dtype=np.float64)
_REC2020_TO_DOMAIN = np.array([
    [0.670231843, 0.152168745, 0.177599412],
    [0.044501114, 0.854482372, 0.101016514],
    [0.0, 0.025777047, 0.974222953],
], dtype=np.float64)
_DOMAIN_TO_REC2020 = np.array([
    [1.509371119, -0.261310044, -0.248061075],
    [-0.078854123, 1.187622946, -0.108768823],
    [0.002086408, -0.031423416, 1.029337008],
], dtype=np.float64)
_BRADFORD = np.array([
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
], dtype=np.float64)
_BRADFORD_INV = np.array([
    [0.9869929, -0.1470543, 0.1599627],
    [0.4323053, 0.5183603, 0.0492912],
    [-0.0085287, 0.0400428, 0.9684867],
], dtype=np.float64)
_REC2020_LUMA = np.array([0.2627002, 0.6779981, 0.0593017], dtype=np.float64)
_P3_LUMA = np.array([0.2289746, 0.6917385, 0.0792869], dtype=np.float64)
_PROPHOTO_TO_XYZ_D50 = np.array([
    [0.7977604896723027, 0.13518583717574031, 0.0313493495815248],
    [0.2880711282292934, 0.7118432178101014, 0.00008565396060525902],
    [0.0, 0.0, 0.8251046025104601],
], dtype=np.float64)
_BRADFORD_D50_D65 = np.array([
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098],
], dtype=np.float64)
_XYZ_D65_TO_REC2020 = np.array([
    [1.7166512, -0.3556708, -0.2533663],
    [-0.6666844, 1.6164812, 0.0157685],
    [0.0176399, -0.0427706, 0.9421031],
], dtype=np.float64)
PROPHOTO_D50_TO_REC2020 = _XYZ_D65_TO_REC2020 @ _BRADFORD_D50_D65 @ _PROPHOTO_TO_XYZ_D50

K_RECON_ANCHOR = 0.25
K_PROJ_MARGIN = 1.5 / 32.0

PRINT_CODES = (
    "ektacolor-edge", "crystal-archive", "endura-premier", "vision-2383", "vision-2393",
    "eterna-cp", "exr-5386", "eterna-cp-3521xd", "agfa-cp30", "ilfochrome-cps-1k", "ilfochrome-clm-1k",
)


def _softplus_np(z: np.ndarray) -> np.ndarray:
    return np.where(z > 30.0, z, np.log1p(np.exp(np.minimum(z, 30.0))))


@dataclass
class Curve:
    d_min: float = 0.0
    gamma: float = 0.0
    toe: float = 0.0
    toe_w: float = 1.0
    sh: float = 0.0
    sh_w: float = 1.0
    has_sec: bool = False
    s_gamma: float = 0.0
    s_toe: float = 0.0
    s_toe_w: float = 1.0
    s_sh: float = 0.0
    s_sh_w: float = 1.0
    sampled: bool = False
    x: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    y: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    m: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def copy(self) -> "Curve":
        return Curve(
            self.d_min, self.gamma, self.toe, self.toe_w, self.sh, self.sh_w,
            self.has_sec, self.s_gamma, self.s_toe, self.s_toe_w, self.s_sh, self.s_sh_w,
            self.sampled, self.x.copy(), self.y.copy(), self.m.copy(),
        )

    def compute_slopes(self) -> None:
        n = len(self.y)
        self.m = np.zeros(n, dtype=np.float64)
        for i in range(1, n - 1):
            h0 = self.x[i] - self.x[i - 1]
            h1 = self.x[i + 1] - self.x[i]
            d0 = (self.y[i] - self.y[i - 1]) / h0
            d1 = (self.y[i + 1] - self.y[i]) / h1
            if d0 * d1 > 0.0:
                w0, w1 = 2.0 * h1 + h0, h1 + 2.0 * h0
                self.m[i] = (w0 + w1) / (w0 / d0 + w1 / d1)

    def shift(self, stops: float, fog: float) -> None:
        self.toe += stops
        self.sh += stops
        self.d_min += fog
        if self.sampled:
            self.x = self.x + stops
            self.y = self.y + fog
        if self.has_sec:
            self.s_toe += stops
            self.s_sh += stops

    def d_max(self) -> float:
        if self.sampled:
            return float(self.y.max())
        d = self.d_min + self.gamma * (self.sh - self.toe)
        if self.has_sec:
            d += self.s_gamma * (self.s_sh - self.s_toe)
        return d

    def density(self, v):
        arr = np.asarray(v, dtype=np.float64)
        scalar = arr.ndim == 0
        if self.sampled:
            x, y, m = self.x, self.y, self.m
            idx = np.clip(np.searchsorted(x, arr, side="right") - 1, 0, len(x) - 2)
            x0, x1 = x[idx], x[idx + 1]
            y0, y1 = y[idx], y[idx + 1]
            m0, m1 = m[idx], m[idx + 1]
            h = x1 - x0
            t = np.clip((arr - x0) / h, 0.0, 1.0)
            dl = y1 - y0
            a, b = h * m0, h * m1
            out = y0 + t * (a + t * (3.0 * dl - 2.0 * a - b + t * (-2.0 * dl + a + b)))
            out = np.where(arr <= x[0], y[0], np.where(arr >= x[-1], y[-1], out))
            return float(out) if scalar else out
        t = self.toe_w * _softplus_np((arr - self.toe) / self.toe_w)
        s = self.sh_w * _softplus_np((arr - self.sh) / self.sh_w)
        out = self.d_min + self.gamma * np.clip(t - s, 0.0, self.sh - self.toe)
        if self.has_sec:
            t2 = self.s_toe_w * _softplus_np((arr - self.s_toe) / self.s_toe_w)
            s2 = self.s_sh_w * _softplus_np((arr - self.s_sh) / self.s_sh_w)
            out = out + self.s_gamma * np.clip(t2 - s2, 0.0, self.s_sh - self.s_toe)
        return float(out) if scalar else out

    def log_exposure_for_density(self, target) -> np.ndarray | float:
        arr = np.asarray(target, dtype=np.float64)
        scalar = arr.ndim == 0
        lo = np.full(arr.shape, float(self.x[0]) if self.sampled else self.toe - 6.0, dtype=np.float64)
        hi = np.full(arr.shape, float(self.x[-1]) if self.sampled else self.sh + 6.0, dtype=np.float64)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            less = self.density(mid) < arr
            lo = np.where(less, mid, lo)
            hi = np.where(less, hi, mid)
        res = 0.5 * (lo + hi)
        return float(res) if scalar else res


@dataclass
class Grain:
    strength: float = 0.0
    size_mm: float = 0.0
    layer_weights: np.ndarray = field(default_factory=lambda: np.ones(3))
    layer_size_ratio: np.ndarray = field(default_factory=lambda: np.ones(3))
    luma: float = 0.0
    mottle_share: float = 0.0
    mottle_ratio: float = 3.0
    law: int = 0
    profile: np.ndarray = field(default_factory=lambda: np.zeros((3, 6)))
    reversal: np.ndarray = field(default_factory=lambda: np.array([1.1, 3.0]))
    fog: float = 0.03
    read_gross: bool = False


@dataclass
class Halation:
    sigma_mm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    weights: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))


@dataclass
class Stock:
    id: str
    reversal: bool
    reflection_print: bool
    monochrome: bool
    paper_curve: Curve | None
    ref_spec: np.ndarray
    sens: np.ndarray       # (3, 81)
    dye: np.ndarray        # (3, 81)
    min_density: np.ndarray | None
    curves: list[Curve]
    donor: dict | None
    geometry: bool
    transmission: np.ndarray
    release: np.ndarray
    self_retention: float
    inhibition: np.ndarray
    release_gamma: np.ndarray
    reciprocity: dict | None
    native_print: str
    conditions: list[tuple[float, list[Curve], Curve | None]]
    grain: Grain
    halation: Halation
    camera_preflash: float = 0.0
    filter_t: np.ndarray | None = None
    filter_gain: float = 1.0

    def clone(self) -> "Stock":
        return Stock(
            self.id, self.reversal, self.reflection_print, self.monochrome,
            self.paper_curve.copy() if self.paper_curve else None,
            self.ref_spec.copy(), self.sens.copy(), self.dye.copy(),
            self.min_density.copy() if self.min_density is not None else None,
            [c.copy() for c in self.curves],
            ({**self.donor, "curve": self.donor["curve"].copy()} if self.donor else None),
            self.geometry, self.transmission.copy(), self.release.copy(), self.self_retention,
            self.inhibition.copy(), self.release_gamma.copy(),
            (dict(self.reciprocity) if self.reciprocity else None),
            self.native_print, self.conditions,
            Grain(self.grain.strength, self.grain.size_mm, self.grain.layer_weights.copy(),
                  self.grain.layer_size_ratio.copy(), self.grain.luma, self.grain.mottle_share,
                  self.grain.mottle_ratio, self.grain.law, self.grain.profile.copy(),
                  self.grain.reversal.copy(), self.grain.fog, self.grain.read_gross),
            Halation(self.halation.sigma_mm.copy(), self.halation.weights.copy(), self.halation.matrix.copy()),
            self.camera_preflash,
            self.filter_t.copy() if self.filter_t is not None else None,
            self.filter_gain,
        )


@dataclass
class PrintStock:
    key: str
    process: str
    curves: list[Curve]
    analytical_dyes: np.ndarray  # (3, 81)
    dyes: np.ndarray             # (3, 81)
    sens: np.ndarray             # (3, 81)
    lad: np.ndarray | None
    sens_above_min: bool
    trim: np.ndarray

    @property
    def projected(self) -> bool:
        return self.process == "releasePrintFilm"

    @property
    def positive_working(self) -> bool:
        return self.process == "positivePaper"


@dataclass
class LensFilter:
    id: str
    name: str
    transmittance: np.ndarray


@dataclass
class FotuData:
    digest: str
    xbar: np.ndarray
    ybar: np.ndarray
    zbar: np.ndarray
    d65: np.ndarray
    status_a: np.ndarray         # (3, 81)
    d50: np.ndarray
    xenon: np.ndarray
    enlarger3200: np.ndarray
    daylight6504: np.ndarray
    tungsten2856: np.ndarray
    planck3200: np.ndarray
    kodak_dyes: np.ndarray       # (3, 81)
    edge_analytical: np.ndarray
    edge_dyes: np.ndarray
    edge_sens: np.ndarray        # (3, 81)
    prior_dim: int
    prior_bands: int
    prior_anchor: float
    prior: np.ndarray            # (3, dim, dim, 81) float32
    stocks: dict[str, Stock]
    stock_order: list[str]
    prints: dict[str, PrintStock]
    print_order: list[str]
    filters: list[LensFilter]


class _Reader:
    def __init__(self, b: bytes, at: int = 0):
        self.b = b
        self.at = at

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.b, self.at)[0]
        self.at += 4
        return int(v)

    def f64(self) -> float:
        v = struct.unpack_from("<d", self.b, self.at)[0]
        self.at += 8
        return float(v)

    def flag(self) -> bool:
        return self.u32() != 0

    def arr(self) -> np.ndarray:
        n = self.u32()
        a = np.frombuffer(self.b, "<f8", n, self.at).astype(np.float64).copy()
        self.at += n * 8
        return a

    def rows(self, count: int) -> np.ndarray:
        return self.arr().reshape(count, N_BANDS)

    def text(self) -> str:
        n = self.u32()
        s = self.b[self.at:self.at + n].decode("utf-8")
        self.at += n
        return s

    def curve(self) -> Curve:
        c = Curve(
            d_min=self.f64(), gamma=self.f64(), toe=self.f64(), toe_w=self.f64(),
            sh=self.f64(), sh_w=self.f64(), has_sec=self.flag(),
        )
        if c.has_sec:
            c.s_gamma, c.s_toe, c.s_toe_w, c.s_sh, c.s_sh_w = (
                self.f64(), self.f64(), self.f64(), self.f64(), self.f64(),
            )
        c.sampled = self.flag()
        if c.sampled:
            c.x = self.arr()
            c.y = self.arr()
            c.compute_slopes()
        return c


def load_fotufilm_data(path: Path) -> FotuData:
    b = Path(path).read_bytes()
    if len(b) < 12 or b[:8] != b"FOTUFILM":
        raise ValueError(f"Invalid fotufilm magic in {path}")
    r = _Reader(b, 8)
    if r.u32() != 3:
        raise ValueError(f"Unsupported fotufilm data version in {path}")
    digest = hashlib.sha1(b).hexdigest()[:16]

    xbar, ybar, zbar, d65 = r.arr(), r.arr(), r.arr(), r.arr()
    status_a = r.rows(3)
    d50, xenon, enlarger3200, daylight6504, tungsten2856, planck3200 = (
        r.arr(), r.arr(), r.arr(), r.arr(), r.arr(), r.arr(),
    )
    kodak_dyes = r.rows(3)
    edge_analytical, edge_dyes, edge_sens = r.rows(3), r.rows(3), r.rows(3)
    prior_dim, prior_bands, prior_anchor = r.u32(), r.u32(), r.f64()
    prior_cnt = 3 * prior_dim * prior_dim * prior_bands
    prior = np.frombuffer(b, "<f4", prior_cnt, r.at).reshape(3, prior_dim, prior_dim, prior_bands).copy()
    r.at += prior_cnt * 4

    stocks, stock_order = {}, []
    for _ in range(r.u32()):
        sid = r.text()
        reversal, refl_print, mono = r.flag(), r.flag(), r.flag()
        paper_curve = r.curve() if mono else None
        ref_spec = r.arr()
        sens = r.rows(3)
        dye = r.rows(3)
        min_density = r.arr() if r.flag() else None
        curves = [r.curve() for _ in range(3)]
        donor = None
        if r.flag():
            donor = {
                "sens": r.arr(),
                "curve": r.curve(),
                "inhibition": r.arr(),
                "release_gamma": r.f64(),
            }
        geometry = r.flag()
        if geometry:
            transmission = r.arr()
            release = r.arr()
            self_ret = r.f64()
            inhibition = np.zeros((3, 3))
        else:
            transmission = np.ones(2)
            release = np.zeros(3)
            self_ret = 0.091
            inhibition = r.arr().reshape(3, 3)
        release_gamma = r.arr()
        reciprocity = None
        if r.flag():
            thr, rate, through = r.f64(), r.f64(), r.f64()
            rw = r.arr() if r.flag() else None
            reciprocity = {"threshold": thr, "rate": rate, "through": through, "weights": rw}
        native_print = r.text()
        conds = []
        for _ in range(r.u32()):
            stops = r.f64()
            cc = [r.curve() for _ in range(3)]
            dc = r.curve() if r.flag() else None
            conds.append((stops, cc, dc))
        g = Grain(
            strength=r.f64(), size_mm=r.f64(),
            layer_weights=r.arr(), layer_size_ratio=r.arr(),
            luma=r.f64(), mottle_share=r.f64(), mottle_ratio=r.f64(), law=r.u32(),
            profile=r.arr().reshape(3, 6), reversal=r.arr(),
            fog=r.f64(), read_gross=r.flag(),
        )
        h = Halation(
            sigma_mm=r.arr(),
            weights=r.arr().reshape(3, 3),
            matrix=r.arr().reshape(3, 3),
        )
        st = Stock(
            sid, reversal, refl_print, mono, paper_curve, ref_spec, sens, dye, min_density,
            curves, donor, geometry, transmission, release, self_ret, inhibition, release_gamma,
            reciprocity, native_print, conds, g, h,
        )
        stocks[sid] = st
        stock_order.append(sid)

    prints, print_order = {}, []
    for _ in range(r.u32()):
        pkey, pproc = r.text(), r.text()
        pcurves = [r.curve() for _ in range(3)]
        pa, pd, psens = r.rows(3), r.rows(3), r.rows(3)
        lad = r.arr() if r.flag() else None
        sens_above = r.flag()
        trim = r.arr()
        prints[pkey] = PrintStock(pkey, pproc, pcurves, pa, pd, psens, lad, sens_above, trim)
        print_order.append(pkey)

    filters = [LensFilter(r.text(), r.text(), r.arr()) for _ in range(r.u32())]
    if r.at != len(b):
        raise ValueError(f"Trailing bytes in {path}: {r.at} != {len(b)}")
    return FotuData(
        digest, xbar, ybar, zbar, d65, status_a, d50, xenon, enlarger3200,
        daylight6504, tungsten2856, planck3200, kodak_dyes,
        edge_analytical, edge_dyes, edge_sens, prior_dim, prior_bands, prior_anchor, prior,
        stocks, stock_order, prints, print_order, filters,
    )


@dataclass(frozen=True)
class FilmOptions:
    film: str
    medium: str = "print"         # "print" | "digital-reference" | "negative"
    print_stock: str = ""         # "" = Match Film
    style: int = 0                # 0 reference-exposure | 1 graded-print
    grade: float = 2.0            # 0..5
    push: float = 0.0
    expired_years: float = 0.0
    filter_id: str = ""
    shutter_seconds: float = 0.0
    dir_strength: float = 1.0
    bleach: float = 0.0
    viewing_kelvin: float = 0.0
    printer_preflash: float = 0.0
    camera_preflash: float = 0.0
    printer_filter: bool = False
    magenta: float = 0.4
    yellow: float = 0.5
    printer_lights: tuple[float, float, float] = (25.0, 25.0, 25.0)
    negative_scanner: bool = False
    shadow_detail: float = 0.0
    highlight_detail: float = 0.0


def apply_processing(data: FotuData, base: Stock, o: FilmOptions) -> Stock:
    out = base.clone()
    out.camera_preflash = max(float(o.camera_preflash), 0.0)
    if o.filter_id:
        match_f = [f for f in data.filters if f.id == o.filter_id]
        if not match_f:
            raise ValueError(f"Unknown lens filter '{o.filter_id}'")
        out.filter_t = match_f[0].transmittance.copy()
        w = base.ref_spec * data.ybar
        wsum = float(w.sum())
        tsum = float((w * out.filter_t).sum())
        out.filter_gain = 1.0 / max(tsum / wsum if wsum > 0.0 else 1.0, 1e-6)
    if abs(o.push) > 1e-6:
        match_c = [c for c in base.conditions if abs(c[0] - o.push) <= 1e-4]
        if not match_c or (base.donor is not None and match_c[0][2] is None):
            raise ValueError(f"{base.id} has no push/pull at {o.push:+.2f} stops")
        _, cc, dc = match_c[0]
        out.curves = [c.copy() for c in cc]
        if out.donor is not None:
            out.donor["curve"] = dc.copy()
        if out.reversal:
            shift_stops = o.push * _LOG10_2
            for c in out.curves:
                c.shift(shift_stops, 0.0)
            if out.donor is not None:
                out.donor["curve"].shift(shift_stops, 0.0)
    if o.expired_years > 0.0:
        weights = (0.7, 1.0, 1.3)
        decades = o.expired_years / 10.0
        fog_total = 0.0
        for l in range(3):
            lost = decades * weights[l]
            fog = 0.08 * lost
            fog_total += fog
            out.curves[l].shift(lost * _LOG10_2, fog)
            if out.min_density is not None:
                out.min_density = out.min_density + fog * base.dye[l]
        out.grain.strength *= 1.0 + fog_total / 3.0
        out.grain.fog += fog_total / 3.0
    if out.reciprocity is not None and o.shutter_seconds > 0.0:
        rec = out.reciprocity
        if o.shutter_seconds > rec["threshold"] and rec["rate"] > 0.0:
            covered = min(o.shutter_seconds, rec["through"] if rec["through"] > 0.0 else o.shutter_seconds)
            decades = math.log10(covered / rec["threshold"])
            fallback = (1.2, 0.8, 1.0)
            for l in range(3):
                w = float(rec["weights"][l]) if rec["weights"] is not None else (1.0 if out.monochrome else fallback[l])
                lost = rec["rate"] * decades * w * _LOG10_2
                c = out.curves[l]
                c.toe += lost
                c.sh += lost
                if c.sampled:
                    c.x = c.x + lost
    return out


class ExposureModel:
    """Vectorized scene Rec.2020 -> film layer exposures (N, 3 or 4)."""

    def __init__(self, data: FotuData, stock: Stock):
        self.d = data
        self.s = stock
        mask = data.ybar >= 0.01
        self.bands = np.flatnonzero(mask)
        xyz = np.stack([data.xbar[self.bands], data.ybar[self.bands], data.zbar[self.bands]], -1)
        rgb = xyz @ (_P3_TO_REC2020 @ _XYZ_TO_P3).T
        self.chroma = rgb[:, :2] / data.ybar[self.bands, None] - 1.0  # (M, 2)

        filt = stock.filter_t if stock.filter_t is not None else np.ones(N_BANDS)
        fgain = stock.filter_gain
        ly = float(stock.ref_spec @ data.ybar)
        light = stock.ref_spec / ly
        self._den = np.maximum((stock.sens * light[None, :]).sum(axis=1), 1e-12)  # (3,)
        self._sens_eff = (stock.sens * (light * filt)[None, :] * fgain) / self._den[:, None]  # (3, 81)
        self._light_filt = light * filt
        if stock.donor is not None:
            ds = stock.donor["sens"]
            dden = max(float((ds * light).sum()), 1e-12)
            self._donor_eff = (ds * self._light_filt * fgain) / dden
        else:
            self._donor_eff = None

    def _reflectance_v(self, rgb: np.ndarray) -> np.ndarray:
        """rgb: (N, 3) >= 0 -> reflectance (N, 81)."""
        n = len(rgb)
        out = np.zeros((n, N_BANDS), dtype=np.float64)
        peak = rgb.max(axis=1)
        pos = peak > 0.0
        if not np.any(pos):
            return out
        anchor = self.d.prior_anchor
        dim = self.d.prior_dim
        ext = float(dim - 1)
        ray = peak[pos] / anchor
        a = rgb[pos] / ray[:, None]
        dom = np.argmax(a, axis=1)
        # Match C++ dominance tie-break (>=): a[1]>=a[0], a[2]>=a[dom]
        dom = np.where(a[:, 1] >= a[:, 0], 1, 0)
        dom = np.where(a[:, 2] >= np.take_along_axis(a, dom[:, None], 1)[:, 0], 2, dom)
        c1 = np.take_along_axis(a, ((dom + 1) % 3)[:, None], 1)[:, 0]
        c2 = np.take_along_axis(a, ((dom + 2) % 3)[:, None], 1)[:, 0]
        x = np.clip(c1 / anchor * ext, 0.0, ext)
        y = np.clip(c2 / anchor * ext, 0.0, ext)
        xi = np.minimum(x.astype(np.int64), dim - 2)
        yi = np.minimum(y.astype(np.int64), dim - 2)
        xf = (x - xi)[:, None]
        yf = (y - yi)[:, None]
        pr = self.d.prior
        p00 = pr[dom, yi, xi].astype(np.float64)
        p01 = pr[dom, yi, xi + 1].astype(np.float64)
        p10 = pr[dom, yi + 1, xi].astype(np.float64)
        p11 = pr[dom, yi + 1, xi + 1].astype(np.float64)
        lo = p00 + xf * (p01 - p00)
        hi = p10 + xf * (p11 - p10)
        out[pos] = np.maximum((lo + yf * (hi - lo)) * ray[:, None], 0.0)
        return out

    def _anchored_v(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        n = len(rgb)
        e = np.zeros((n, 3), dtype=np.float64)
        ed = np.zeros(n, dtype=np.float64) if self._donor_eff is not None else None
        peak = rgb.max(axis=1)
        pos = peak > 0.0
        if not np.any(pos):
            return e, ed
        rad = peak[pos] / K_RECON_ANCHOR
        refl = self._reflectance_v(rgb[pos] / rad[:, None])
        e[pos] = (refl @ self._sens_eff.T) * rad[:, None]
        if ed is not None:
            ed[pos] = (refl @ self._donor_eff) * rad
        return e, ed

    def _boundary_v(self, dx: np.ndarray, dy: np.ndarray):
        ch = self.chroma
        m = len(ch)
        frm = ch
        nxt = np.roll(ch, -1, axis=0)
        ex = nxt[:, 0] - frm[:, 0]
        ey = nxt[:, 1] - frm[:, 1]
        det = -dx[:, None] * ey[None, :] + ex[None, :] * dy[:, None]
        good = np.abs(det) > 1e-18
        safe_det = np.where(good, det, 1.0)
        alpha = (-frm[None, :, 0] * ey[None, :] + ex[None, :] * frm[None, :, 1]) / safe_det
        beta = (dx[:, None] * frm[None, :, 1] - dy[:, None] * frm[None, :, 0]) / safe_det
        valid = good & (alpha > 0.0) & (beta >= -1e-9) & (beta <= 1.0 + 1e-9)
        alpha_m = np.where(valid, alpha, np.inf)
        best_i = np.argmin(alpha_m, axis=1)
        has_hit = np.any(valid, axis=1)
        best_a = alpha_m[np.arange(len(dx)), best_i]
        best_b = np.clip(beta[np.arange(len(dx)), best_i], 0.0, 1.0)
        return has_hit, best_a, best_b, self.bands[best_i], self.bands[(best_i + 1) % m]

    def _domain_v(self, pts: np.ndarray) -> np.ndarray:
        n = len(pts)
        has_d = self._donor_eff is not None
        out = np.zeros((n, 4 if has_d else 3), dtype=np.float64)
        rgb = pts @ _DOMAIN_TO_REC2020.T
        peak = rgb.max(axis=1)
        binding = rgb.min(axis=1)
        is_refl = ~(binding < -1e-6 * np.maximum(peak, 1.0))

        if np.any(is_refl):
            e, ed = self._anchored_v(np.maximum(rgb[is_refl], 0.0))
            out[is_refl, :3] = e
            if has_d:
                out[is_refl, 3] = ed

        non_refl = ~is_refl
        if np.any(non_refl):
            rgb_nr = rgb[non_refl]
            peak_nr = peak[non_refl]
            lum = rgb_nr @ _REC2020_LUMA
            pos_lum = lum > 0.0
            if np.any(pos_lum):
                idxs = np.flatnonzero(non_refl)[pos_lum]
                r_p = rgb_nr[pos_lum]
                l_p = lum[pos_lum]
                p_p = peak_nr[pos_lum]
                # Find cube reach along (rgb - lum)
                neg = r_p < 0.0
                safe_den = np.where(neg, l_p[:, None] - r_p, 1.0)
                reaches = np.where(neg, l_p[:, None] / safe_den, 1.0)
                cube = np.min(reaches, axis=1)
                face = np.maximum(l_p[:, None] + cube[:, None] * (r_p - l_p[:, None]), 0.0)

                want_locus = r_p.min(axis=1) < -K_PROJ_MARGIN * p_p
                has_hit = np.zeros(len(idxs), dtype=bool)
                alpha = np.ones(len(idxs), dtype=np.float64)
                beta = np.zeros(len(idxs), dtype=np.float64)
                low_b = np.zeros(len(idxs), dtype=np.int64)
                hi_b = np.zeros(len(idxs), dtype=np.int64)
                if np.any(want_locus):
                    ok_h, al, be, lo, hi = self._boundary_v(
                        r_p[want_locus, 0] / l_p[want_locus] - 1.0,
                        r_p[want_locus, 1] / l_p[want_locus] - 1.0,
                    )
                    has_hit[want_locus] = ok_h
                    alpha[want_locus] = al
                    beta[want_locus] = be
                    low_b[want_locus] = lo
                    hi_b[want_locus] = hi

                is_loc = want_locus & has_hit
                is_ext = ~is_loc

                if np.any(is_ext):
                    ii = idxs[is_ext]
                    f_sub = face[is_ext]
                    mir = np.maximum(2.0 * f_sub - r_p[is_ext], 0.0)
                    ef, edf = self._anchored_v(f_sub)
                    em, edm = self._anchored_v(mir)
                    out[ii, :3] = np.maximum(2.0 * ef - em, 0.0)
                    if has_d:
                        out[ii, 3] = np.maximum(2.0 * edf - edm, 0.0)

                if np.any(is_loc):
                    ii = idxs[is_loc]
                    f_sub = face[is_loc]
                    rl = r_p[is_loc]
                    ll = l_p[is_loc]
                    pl = p_p[is_loc]
                    b_ch = np.argmin(rl, axis=1)
                    p_ch = np.argmax(rl, axis=1)
                    depth = ll - rl[np.arange(len(ii)), b_ch]
                    rise = rl[np.arange(len(ii)), p_ch] - ll
                    start = ll * (1.0 + K_PROJ_MARGIN) / (depth - K_PROJ_MARGIN * rise)
                    mp = ll[:, None] + start[:, None] * (rl - ll[:, None])
                    mir = np.maximum(2.0 * f_sub - mp, 0.0)
                    ef, edf = self._anchored_v(f_sub)
                    em, edm = self._anchored_v(mir)
                    edge = np.maximum(2.0 * ef - em, 0.0)

                    al, be, lo, hi = alpha[is_loc], beta[is_loc], low_b[is_loc], hi_b[is_loc]
                    share = np.where((al - start) > 1e-6, np.clip((1.0 - start) / (al - start), 0.0, 1.0), 1.0)
                    ly = float(self.s.ref_spec @ self.d.ybar)
                    target = ll * (float(((self.s.ref_spec / ly) * self.d.ybar).sum()))
                    p_lo = (1.0 - be) * target / np.maximum(self.d.ybar[lo], 1e-12)
                    p_hi = be * target / np.maximum(self.d.ybar[hi], 1e-12)
                    ft = self.s.filter_t if self.s.filter_t is not None else np.ones(N_BANDS)
                    mono_e = (p_lo[:, None] * ft[lo, None] * self.s.sens[:, lo].T + p_hi[:, None] * ft[hi, None] * self.s.sens[:, hi].T)
                    mono = self.s.filter_gain * mono_e / self._den[None, :]
                    out[ii, :3] = (1.0 - share[:, None]) * edge + share[:, None] * mono
                    if has_d:
                        edged = np.maximum(2.0 * edf - edm, 0.0)
                        ds = self.s.donor["sens"]
                        dden = max(float(((self.s.ref_spec / ly) * ds).sum()), 1e-12)
                        md = self.s.filter_gain * (p_lo * ft[lo] * ds[lo] + p_hi * ft[hi] * ds[hi]) / dden
                        out[ii, 3] = (1.0 - share) * edged + share * md
        return out

    def layer(self, prophoto: np.ndarray, gain: float = 1.0 / 0.18) -> np.ndarray:
        """prophoto (N, 3) -> layer exposures (N, 3 or 4)."""
        rec = prophoto @ PROPHOTO_D50_TO_REC2020.T
        n = len(rec)
        n_ch = 4 if self.s.donor is not None else 3
        out = np.full((n, n_ch), self.s.camera_preflash, dtype=np.float64)
        y = rec @ _REC2020_LUMA
        pos = y > 0.0
        if not np.any(pos):
            return out
        dom = rec[pos] @ _REC2020_TO_DOMAIN.T
        yp = y[pos]
        has_neg = np.any(dom < 0.0, axis=1)
        if np.any(has_neg):
            dn = dom[has_neg]
            yn = yp[has_neg][:, None]
            neg_m = dn < 0.0
            reach = np.where(neg_m, yn / (yn - dn), 1.0)
            k = np.min(reach, axis=1, keepdims=True)
            dom = dom.copy()
            dom[has_neg] = yn + k * (dn - yn)
        rgb = np.maximum(dom, 0.0)
        rad = np.maximum(1e-6, rgb.max(axis=1))
        sampled = self._domain_v(rgb / rad[:, None])
        out[pos] = np.maximum(sampled * (rad[:, None] * gain), 0.0) + self.s.camera_preflash
        return out


def _inhibitor_release_v(a, gamma: float):
    ac = np.clip(a, 0.0, 1.0)
    if gamma == 1.0:
        return ac
    r = np.power(ac, gamma)
    t = np.power(1.0 - ac, gamma)
    return r / np.maximum(r + t, 1e-300)


class DeveloperModel:
    def __init__(self, stock: Stock, coupler_scale: float):
        self.s = stock
        v = max(float(coupler_scale), 0.0)
        self.scale = v if v <= 1.0 else (1.0 + (v - 1.0) / v)
        if stock.geometry:
            K = np.zeros((3, 3), dtype=np.float64)
            for r in range(3):
                for d in range(3):
                    if r == d:
                        K[r, d] = stock.release[r] * stock.self_retention
                    else:
                        c = 1.0
                        for gap in range(min(r, d), max(r, d)):
                            c *= stock.transmission[gap]
                        K[r, d] = stock.release[d] * c
            self.K = K
        else:
            self.K = stock.inhibition.copy()
        self.gamma = stock.release_gamma.copy()
        self.d_min = np.array([c.d_min for c in stock.curves], dtype=np.float64)
        self.d_max = np.array([c.d_max() for c in stock.curves], dtype=np.float64)
        self.d_rng = self.d_max - self.d_min
        has_inh = bool(np.any(self.K != 0.0)) or (stock.donor is not None and bool(np.any(stock.donor["inhibition"] != 0.0)))
        self.has_inh = has_inh and self.scale > 0.0
        self.nonlinear = bool(np.any(self.gamma != 1.0)) or (stock.donor is not None and stock.donor["release_gamma"] != 1.0)
        self.warp_tbl = np.zeros((3, 128), dtype=np.float64)
        if self.has_inh:
            self._build_warp()

    def _build_warp(self) -> None:
        k_min, k_max, k_warp = -4.0, 4.0, 128
        n = 4 * k_warp
        l = np.linspace(k_min - 1.0, k_max + 1.0, n)
        act = np.stack([
            _inhibitor_release_v((self.s.curves[i].density(l) - self.d_min[i]) / self.d_rng[i], float(self.gamma[i]))
            for i in range(3)
        ], axis=1)  # (n, 3)
        d_act = None
        if self.s.donor is not None:
            dc = self.s.donor["curve"]
            dr = dc.d_max() - dc.d_min
            if dr > 0.0:
                d_act = _inhibitor_release_v((dc.density(l) - dc.d_min) / dr, float(self.s.donor["release_gamma"]))
        targets = np.linspace(k_min, k_max, k_warp)
        for ch in range(3):
            rel = act @ self.K[ch]
            if d_act is not None:
                rel = rel + self.s.donor["inhibition"][ch] * d_act
            offset = self.scale * rel
            u = l - offset
            for i in range(1, n):
                if u[i] <= u[i - 1]:
                    u[i] = u[i - 1] + 1e-6
            self.warp_tbl[ch] = np.interp(targets, u, offset)

    def _warp_v(self, ch: int, u: np.ndarray) -> np.ndarray:
        k_warp = 128
        q = np.clip((u + 4.0) * ((k_warp - 1) / 8.0), 0.0, k_warp - 1.0)
        i = np.minimum(q.astype(np.int64), k_warp - 2)
        f = q - i
        b = self.warp_tbl[ch]
        lo, hi = b[i], b[i + 1]
        if not self.nonlinear:
            return lo + f * (hi - lo)
        prev = b[np.maximum(i - 1, 0)]
        nxt = b[np.minimum(i + 2, k_warp - 1)]
        delta = np.maximum(hi - lo, 0.0)
        ls = np.clip(0.5 * (hi - prev), 0.0, 3.0 * delta)
        hs = np.clip(0.5 * (nxt - lo), 0.0, 3.0 * delta)
        f2 = f * f
        f3 = f2 * f
        return (2 * f3 - 3 * f2 + 1) * lo + (f3 - 2 * f2 + f) * ls + (-2 * f3 + 3 * f2) * hi + (f3 - f2) * hs

    def density(self, exposure: np.ndarray) -> np.ndarray:
        log_e = np.log10(np.maximum(exposure[:, :3], 1e-6))
        eff = log_e
        if self.has_inh:
            act = np.stack([
                _inhibitor_release_v((self.s.curves[j].density(log_e[:, j]) - self.d_min[j]) / self.d_rng[j], float(self.gamma[j]))
                for j in range(3)
            ], axis=1)
            inh = self.scale * (act @ self.K.T)
            if self.s.donor is not None and exposure.shape[1] > 3:
                dc = self.s.donor["curve"]
                dlog = np.log10(np.maximum(exposure[:, 3], 1e-6))
                dact = (dc.density(dlog) - dc.d_min) / max(dc.d_max() - dc.d_min, 1e-6)
                dr = _inhibitor_release_v(dact, float(self.s.donor["release_gamma"]))
                inh = inh + dr[:, None] * (self.s.donor["inhibition"][None, :] * self.scale)
            u = log_e - inh
            eff = np.stack([u[:, c] + self._warp_v(c, u[:, c]) for c in range(3)], axis=1)
        out = np.stack([self.s.curves[c].density(eff[:, c]) for c in range(3)], axis=1)
        if self.s.reversal:
            out = (self.d_min + self.d_max)[None, :] - out
        return out


def _display_matrix(data: FotuData, ill: np.ndarray) -> np.ndarray:
    wxyz = np.stack([ill * data.xbar, ill * data.ybar, ill * data.zbar], axis=1)  # (81, 3)
    white = wxyz.sum(axis=0)
    wy = max(float(white[1]), 1e-12)
    w = white / wy
    d65_xyz = np.array([float((data.d65 * data.xbar).sum()), float((data.d65 * data.ybar).sum()), float((data.d65 * data.zbar).sum())])
    dw = d65_xyz / max(float(d65_xyz[1]), 1e-12)
    src = _BRADFORD @ w
    dst = _BRADFORD @ dw
    cat = _BRADFORD_INV @ np.diag(dst / np.maximum(src, 1e-12)) @ _BRADFORD
    chain = _XYZ_TO_P3 @ cat
    p3_w = _XYZ_TO_P3 @ dw
    m = chain / p3_w[:, None]
    return (wxyz @ m.T) / wy  # (81, 3): refl @ _display_matrix -> linear P3


def _film_offset(stock: Stock) -> np.ndarray | None:
    if stock.min_density is None:
        return None
    mins = np.array([c.d_min for c in stock.curves], dtype=np.float64)
    return stock.min_density - mins @ stock.dye


def _detail_hold(at: np.ndarray, mid: float | np.ndarray, black: float, knee: float, white: float,
                 shadows: float, highlights: float) -> np.ndarray:
    hold = np.zeros_like(at, dtype=np.float64)
    span = black - mid
    if shadows > 0.0:
        if np.any(span > 0.05):
            u = (at - mid) / np.maximum(span, 1e-3)
            t1 = np.clip(u / 0.7, 0.0, 1.0)
            t2 = np.clip((u - 0.75) / 0.25, 0.0, 1.0)
            shape = (t1 * t1 * (3.0 - 2.0 * t1)) * (1.0 - t2 * t2 * (3.0 - 2.0 * t2))
            hold = np.where(span > 0.05, hold + shadows * 0.22 * span * shape, hold)
    room = knee - white
    if highlights > 0.0 and room > 0.05:
        past = np.maximum(knee - at, 0.0)
        hold = hold - highlights * (past * past) / (past + room)
    return hold


def _status_a_unmix_v(data: FotuData, dyes: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Vectorized StatusADyeUnmix active-set Newton solver for (N, 3) Status A densities -> dye amounts."""
    sa = data.status_a / data.status_a.sum(axis=1, keepdims=True)  # (3, 81)
    n = len(target)
    amounts = np.zeros((n, 3), dtype=np.float64)
    masks = []
    for mask in range(1, 8):
        cols = [i for i in range(3) if mask & (1 << i)]
        masks.append(cols)

    def measure(a: np.ndarray):
        dd = a @ dyes
        t = np.exp(-dd * _LN10)  # (N, 81)
        s = np.maximum(t @ sa.T, 1e-20)  # (N, 3)
        dens = -np.log10(s)
        # mom[n, c, j] = sum_k t[n,k]*sa[c,k]*dyes[j,k]
        mom = np.einsum("nk,ck,jk->ncj", t, sa, dyes)
        jac = mom / s[:, :, None]
        return dens, jac

    reg = 1e-7
    for _ in range(24):
        dens, jac = measure(amounts)
        res = dens - target
        if float(np.max(np.abs(res))) < 1e-6:
            break
        b = np.einsum("ncj,nj->nc", jac, amounts) - res
        normal = np.einsum("ncj,nck->njk", jac, jac)
        normal[:, 0, 0] += reg
        normal[:, 1, 1] += reg
        normal[:, 2, 2] += reg
        rhs = reg * amounts + np.einsum("ncj,nc->nj", jac, b)

        best = np.zeros_like(amounts)
        best_err = np.sum(b * b, axis=1) + reg * np.sum(amounts * amounts, axis=1)
        for cols in masks:
            k = len(cols)
            sub_a = normal[:, cols, :][:, :, cols]
            sub_b = rhs[:, cols]
            try:
                cand_sub = np.linalg.solve(sub_a, sub_b[..., None])[..., 0]
            except np.linalg.LinAlgError:
                continue
            cand = np.zeros_like(amounts)
            cand[:, cols] = cand_sub
            ok = np.all(cand_sub >= 0.0, axis=1)
            pred = np.einsum("ncj,nj->nc", jac, cand) - b
            diff = cand - amounts
            score = np.sum(pred * pred, axis=1) + reg * np.sum(diff * diff, axis=1)
            better = ok & (score < best_err)
            best = np.where(better[:, None], cand, best)
            best_err = np.where(better, score, best_err)

        step = best - amounts
        if float(np.max(np.abs(step))) < 2e-7:
            break
        err0 = np.sum(res * res, axis=1)
        scale = np.ones(n, dtype=np.float64)
        active = np.ones(n, dtype=bool)
        accepted = np.zeros(n, dtype=bool)
        for _ in range(12):
            if not np.any(active):
                break
            idx_a = np.flatnonzero(active)
            cand = amounts[idx_a] + scale[idx_a, None] * step[idx_a]
            dn, _ = measure(cand)
            e2 = np.sum((dn - target[idx_a]) ** 2, axis=1)
            hit = e2 < err0[idx_a]
            if np.any(hit):
                hi_idx = idx_a[hit]
                amounts[hi_idx] = cand[hit]
                accepted[hi_idx] = True
                active[hi_idx] = False
            scale[active] *= 0.5
        if not np.any(accepted):
            break
    return amounts


class _DigitalReference:
    def __init__(self, data: FotuData, stock: Stock, o: FilmOptions):
        self.s = stock
        self.data = data
        self.style = 1 if o.style == 1 else 0
        self.grade = float(np.clip(o.grade, 0.0, 5.0)) if math.isfinite(o.grade) else 2.0
        self.ref_curve = stock.paper_curve if stock.monochrome else Curve(0.07, 2.60, -0.52, 0.16, 0.42, 0.14)
        self.straight = Curve(0.0, 1.0, -0.8, 0.01, 0.9, 0.01)
        self.floor = 10.0 ** -(self.ref_curve.d_max() - self.ref_curve.d_min)
        self.anchor = float(self.ref_curve.log_exposure_for_density(self.ref_curve.d_min + 0.744))
        self.base_target = float(self.ref_curve.log_exposure_for_density(self.ref_curve.d_max() - 0.03)) - self.anchor
        self.curve = self.ref_curve if self.style == 0 else self.straight
        self.x_mid = float(self.curve.log_exposure_for_density(self.curve.d_min + 0.744))
        # edge_sens (3, 81) @ kodak_dyes.T (81, 3)
        w = data.edge_sens / data.edge_sens.sum(axis=1, keepdims=True)
        inv = np.linalg.inv(w @ data.kodak_dyes.T)
        self.rows = inv / inv.sum(axis=1, keepdims=True)
        self.offset = _film_offset(stock)
        mid = np.array([[c.density(0.0) for c in stock.curves]])
        self.mid_energy = self._energy(mid)[0]
        base = max(self._base_read(), 0.05)
        self.shadow_scale = self.base_target / base if self.style == 0 else 1.0
        self.level_scale = (0.54 * (0.73 / 0.54) / base) if (self.style == 1 and not stock.reflection_print) else 1.0
        self.sh_det = float(np.clip(o.shadow_detail, 0.0, 1.0))
        self.hi_det = float(np.clip(o.highlight_detail, 0.0, 1.0))
        self.detail = self.sh_det > 0.0 or self.hi_det > 0.0
        if self.detail:
            d_min = np.array([[c.d_min for c in stock.curves]])
            d_max = np.array([[c.d_max() for c in stock.curves]])
            pk = np.array([0.25, 0.65, 0.10])
            self.black = max(float(self._axis_of(d_min)[0] @ pk), float(self._axis_of(d_max)[0] @ pk))
            if self.style == 0:
                lightest = self.ref_curve.d_min + 0.03
                bright = max(self.ref_curve.d_min + 0.744 - _LOG10_2, lightest + 0.01)
                self.knee = float(self.ref_curve.log_exposure_for_density(bright))
                self.white = float(self.ref_curve.log_exposure_for_density(lightest))
            else:
                def d_showing(tgt):
                    lo, hi = 0.0, 0.744
                    for _ in range(40):
                        m = 0.5 * (lo + hi)
                        if float(self._screen_rgb(np.full((1, 3), m))[0, 1]) > tgt:
                            lo = m
                        else:
                            hi = m
                    return 0.5 * (lo + hi)
                grey_y = float(self._screen_rgb(np.full((1, 3), 0.744))[0, 1])
                s_knee = d_showing(min(grey_y * 2.0, 0.99))
                pw = 10.0 ** -0.03
                s_white = d_showing(pw) if float(self._screen_rgb(np.zeros((1, 3)))[0, 1]) > pw else 0.0
                self.knee = float(self.curve.log_exposure_for_density(self.curve.d_min + s_knee))
                self.white = float(self.curve.log_exposure_for_density(self.curve.d_min + s_white))
            self.detail = math.isfinite(self.knee) and math.isfinite(self.white) and math.isfinite(self.black) and self.knee > self.white

    def _base_read(self) -> float:
        if self.s.monochrome:
            d_min = sum(c.d_min for c in self.s.curves) / 3.0
            mid = sum(c.density(0.0) for c in self.s.curves) / 3.0
            return mid - d_min
        return self.s.curves[1].density(0.0) - self.s.curves[1].d_min

    def _energy(self, dens: np.ndarray) -> np.ndarray:
        dd = dens @ self.s.dye
        if self.offset is not None:
            dd = dd + self.offset[None, :]
        return np.exp(-dd * _LN10) @ self.data.edge_sens.T

    def _axis_of(self, dens: np.ndarray) -> np.ndarray:
        if self.s.monochrome:
            mid = sum(c.density(0.0) for c in self.s.curves) / 3.0
            rel = np.empty_like(dens)
            for c in range(3):
                cv = self.s.curves[c]
                d = np.clip(dens[:, c], cv.d_min, cv.d_max())
                le = cv.log_exposure_for_density(d)
                nd = (self.s.curves[0].density(le) + self.s.curves[1].density(le) + self.s.curves[2].density(le)) / 3.0
                rel[:, c] = mid - nd
        else:
            e = self._energy(dens)
            r = np.log10(np.maximum(e, 1e-12) / np.maximum(self.mid_energy[None, :], 1e-12))
            rel = r @ self.rows.T
        if self.style == 0:
            rel = np.where(rel <= 0.0, rel, rel + (self.shadow_scale - 1.0) * rel * (1.0 - np.exp(-rel / 0.08)))
        return self.x_mid + self.level_scale * rel

    def _screen_rgb(self, d: np.ndarray) -> np.ndarray:
        if self.style == 0:
            t = np.exp(-d * _LN10)
            return np.maximum((t - self.floor) / (1.0 - self.floor), 0.0)
        k_anchor, k_grad_anchor, k_read_per_val = 0.744, 0.46, 0.73 / 0.54
        k_base_read = (1.0 - k_grad_anchor) * k_read_per_val
        k = 2.894 * math.exp(0.225 * (self.grade - 2.0))
        ratio = k / 2.894
        rel = d - k_anchor
        val = rel / k_read_per_val + k_grad_anchor
        v_star = 0.6955
        pivot = k_grad_anchor - v_star / k
        v = k * (val - pivot)
        v = v + 0.03 * np.tanh((v - v_star) / 0.6)
        v1 = 0.004 + _softplus_np(3.0 * (v - 0.004)) / 3.0
        dm = 2.295 - _softplus_np(6.0 * (2.295 - v1)) / 6.0
        blk = 10.0 ** -2.3
        hi_v = np.clip((np.exp(-dm * _LN10) - blk) / (1.0 - blk), 0.0, 1.0)
        if abs(ratio - 1.0) < 1e-12:
            graded = rel
        else:
            u = rel / k_base_read
            graded = np.where(rel <= 0.0, ratio * rel, np.where(rel < k_base_read, k_base_read * ratio * u / (1.0 + (ratio - 1.0) * u), rel))
        sc = self.base_target / k_base_read
        sh_read = np.where(graded <= 0.0, graded, graded + (sc - 1.0) * graded * (1.0 - np.exp(-graded / 0.08)))
        sd = self.ref_curve.density(self.anchor + sh_read) - self.ref_curve.d_min
        sh_v = np.maximum((np.exp(-sd * _LN10) - self.floor) / (1.0 - self.floor), 0.0)
        t = np.clip((rel + 0.04) / 0.08, 0.0, 1.0)
        blend = t * t * (3.0 - 2.0 * t)
        return hi_v * (1.0 - blend) + sh_v * blend

    def view(self, dens: np.ndarray) -> np.ndarray:
        axis = self._axis_of(dens)
        if self.detail:
            key = axis @ np.array([0.25, 0.65, 0.10])
            hold = _detail_hold(key, self.x_mid, self.black, self.knee, self.white, self.sh_det, self.hi_det)
            axis = axis - hold[:, None]
        d = self.curve.density(axis) - self.curve.d_min
        rgb = self._screen_rgb(d)
        if self.s.monochrome:
            avg = rgb.mean(axis=1, keepdims=True)
            return np.repeat(avg, 3, axis=1)
        return rgb


class _ReversalDirect:
    def __init__(self, data: FotuData, stock: Stock, o: FilmOptions):
        self.data = data
        self.s = stock
        self.disp_m = _display_matrix(data, data.d65)
        self.offset = _film_offset(stock)
        self.kind = "id" if stock.min_density is not None else ("refl" if stock.reflection_print else "status_a")
        if self.kind == "refl":
            norm = np.zeros((3, 4, 4))
            mom = np.zeros((3, 4))
            for le in np.arange(-1.5, 0.75 + 1e-9, 0.025):
                dens = np.array([c.d_min + c.d_max() - c.density(le) for c in stock.curves])
                neutral = float(dens.mean())
                w = 10.0 ** -neutral
                for l in range(3):
                    d = dens[l]
                    terms = np.array([1.0, d, d * d, d * d * d])
                    norm[l] += w * np.outer(terms, terms)
                    mom[l] += w * terms * neutral
            self.fit = np.stack([np.linalg.solve(norm[l], mom[l]) if np.linalg.cond(norm[l]) < 1e10 else np.array([0.0, 1.0, 0.0, 0.0]) for l in range(3)])
        mid = np.array([[c.d_min + c.d_max() - c.density(0.0) for c in stock.curves]])
        raw = self._rgb_of(self._basis(mid))[0]
        self.balance = 0.18 / np.maximum(raw, 1e-6)
        if stock.reflection_print:
            clr = np.array([[c.d_min for c in stock.curves]])
            white = self._rgb_of(self._basis(clr))[0]
            lvl = max(float((white * self.balance) @ _P3_LUMA), 1e-6)
            self.balance /= lvl
        self.sh_det = float(np.clip(o.shadow_detail, 0.0, 1.0))
        self.hi_det = float(np.clip(o.highlight_detail, 0.0, 1.0))
        self.detail = self.sh_det > 0.0 or self.hi_det > 0.0
        if self.detail:
            dmin = np.array([[c.d_min for c in stock.curves]])
            dmax = np.array([[c.d_max() for c in stock.curves]])
            vg = -math.log10(0.18)
            self.black = float(-np.log10(np.maximum(self._raw_view(dmax) @ _P3_LUMA, 1e-6))[0])
            self.knee = vg - _LOG10_2
            self.white = float(-np.log10(np.maximum(self._raw_view(dmin) @ _P3_LUMA, 1e-6))[0]) + 0.03

    def _basis(self, d: np.ndarray) -> np.ndarray:
        if self.kind == "id":
            return np.maximum(d, 0.0)
        if self.kind == "refl":
            c = self.fit
            out = c[:, 0][None, :] + c[:, 1][None, :] * d + c[:, 2][None, :] * (d ** 2) + c[:, 3][None, :] * (d ** 3)
            return np.maximum(out, 0.0)
        return _status_a_unmix_v(self.data, self.s.dye, d)

    def _rgb_of(self, amounts: np.ndarray) -> np.ndarray:
        dd = amounts @ self.s.dye
        if self.offset is not None:
            dd = dd + self.offset[None, :]
        return np.exp(-dd * _LN10) @ self.disp_m

    def _raw_view(self, d: np.ndarray) -> np.ndarray:
        return np.maximum(self._rgb_of(self._basis(d)) * self.balance[None, :], 0.0)

    def view(self, d: np.ndarray) -> np.ndarray:
        rgb = self._raw_view(d)
        if self.detail:
            vk = -np.log10(np.maximum(rgb @ _P3_LUMA, 1e-6))
            hold = _detail_hold(vk, -math.log10(0.18), self.black, self.knee, self.white, self.sh_det, self.hi_det)
            rgb = rgb * np.power(10.0, hold)[:, None]
        return rgb


class _NegativeView:
    def __init__(self, data: FotuData, stock: Stock, o: FilmOptions):
        self.s = stock
        self.disp_m = _display_matrix(data, data.d65)
        self.offset = _film_offset(stock)
        self.bleach = 0.0 if stock.monochrome else float(np.clip(o.bleach, 0.0, 1.0))
        self.d_min = np.array([c.d_min for c in stock.curves], dtype=np.float64)
        base = self._rgb_of(self.d_min[None, :], np.zeros(1))[0]
        peak = float(np.max(base))
        self.divisor = np.maximum(base, 1e-6) if o.negative_scanner else (np.full(3, max(peak, 1e-6) / 0.9))

    def _rgb_of(self, d: np.ndarray, neutral: np.ndarray) -> np.ndarray:
        dd = d @ self.s.dye + neutral[:, None]
        if self.offset is not None:
            dd = dd + self.offset[None, :]
        return np.exp(-dd * _LN10) @ self.disp_m

    def view(self, d: np.ndarray) -> np.ndarray:
        neutral = self.bleach * np.sum(np.maximum(d - self.d_min[None, :], 0.0), axis=1)
        rgb = np.maximum(self._rgb_of(d, neutral) / self.divisor[None, :], 0.0)
        if self.s.monochrome:
            return np.repeat(rgb.mean(axis=1, keepdims=True), 3, axis=1)
        return rgb


class _PrintChain:
    def __init__(self, data: FotuData, stock: Stock, ps: PrintStock, o: FilmOptions):
        self.data = data
        self.s = stock
        self.ps = ps
        self.rev_basis = _ReversalDirect(data, stock, o) if stock.reversal else None
        # PrintDyeUnmix
        sa = data.status_a / data.status_a.sum(axis=1, keepdims=True)
        self.unmix_sa = sa
        cols = []
        for d_i in range(3):
            a = np.zeros((1, 3))
            a[0, d_i] = 1.0
            cols.append(self._unmix_read(a)[0])
        self.unmix_inv = np.linalg.inv(np.column_stack(cols))
        # Viewing light
        k_v = float(o.viewing_kelvin)
        if k_v <= 0.0:
            vill = data.xenon if ps.projected else data.d50
        elif abs(k_v - 5003.0) < 50.0:
            vill = data.d50
        elif abs(k_v - 6504.0) < 50.0:
            vill = data.daylight6504
        elif abs(k_v - 2856.0) < 50.0:
            vill = data.tungsten2856
        else:
            raise ValueError(f"film: unsupported viewing_kelvin={k_v}; use 0 (default), 2856, 5003, or 6504")
        self.disp_m = _display_matrix(data, vill)
        self.preflash = max(float(o.printer_preflash), 0.0)
        self.bleach = 0.0 if (stock.reversal or stock.monochrome) else float(np.clip(o.bleach, 0.0, 1.0))
        self.d_min = np.array([c.d_min for c in stock.curves], dtype=np.float64)
        self.d_max = np.array([c.d_max() for c in stock.curves], dtype=np.float64)
        self.offset = _film_offset(stock)
        self.dir = -1.0 if ps.positive_working else 1.0

        mid_t = 1.0 if ps.projected else 0.744
        self.x_mid = np.zeros(3)
        for c in range(3):
            cv = ps.curves[1 if stock.monochrome else c]
            if stock.monochrome:
                self.x_mid[c] = float(cv.log_exposure_for_density(cv.d_min + mid_t))
            elif ps.lad is not None:
                self.x_mid[c] = float(cv.log_exposure_for_density(ps.lad[c]))
            else:
                self.x_mid[c] = float(cv.log_exposure_for_density(cv.d_min + mid_t + (0.0 if ps.projected else ps.trim[c])))

        mid0 = np.array([[c.density(0.0) for c in stock.curves]])
        if stock.reversal:
            mid0 = (self.d_min + self.d_max)[None, :] - mid0
        mid_b = self._basis_of(mid0)
        mid_n = np.array([self.bleach * float(np.sum(np.maximum(mid_b[0] - self.d_min, 0.0)))])

        if not ps.projected:
            self.lamp = data.enlarger3200
            self.mid_energy = self._exposure_of(mid_b, self.lamp, mid_n)[0]
            if o.printer_filter:
                self.lamp = self._filtered_lamp(o.magenta, o.yellow)
                self.mid_energy = self._exposure_of(mid_b, self._filtered_lamp(0.4, 0.5), mid_n)[0]
        else:
            aim = np.array([10.0 ** (self.x_mid[c] - float(ps.curves[c].log_exposure_for_density(ps.curves[c].d_min + 1.0 if ps.sens_above_min else 1.0))) for c in range(3)])
            raw_lamp = self._release_lamp(mid_b, mid_n, aim)
            peak = max(float(raw_lamp.max()), 1e-12)
            pl = o.printer_lights
            if pl != (25.0, 25.0, 25.0):
                bg = np.array([10.0 ** ((float(np.clip(pl[b], 1.0, 50.0)) - 25.0) * 0.025) for b in range(3)])
                raw_lamp = self._release_lamp(mid_b, mid_n, aim, bg)
            self.lamp = raw_lamp / peak
            self.mid_energy = aim / peak

        self.sh_det = float(np.clip(o.shadow_detail, 0.0, 1.0))
        self.hi_det = float(np.clip(o.highlight_detail, 0.0, 1.0))
        self.detail = self.sh_det > 0.0 or self.hi_det > 0.0
        if self.detail:
            wt = np.array([0.25, 0.65, 0.10])
            self.knee = 0.0
            self.white = 0.0
            for r in range(3):
                cv = ps.curves[1 if stock.monochrome else r]
                lightest = cv.d_min + 0.03
                bright = max(cv.density(self.x_mid[r]) - _LOG10_2, lightest + 0.01)
                self.knee += wt[r] * float(cv.log_exposure_for_density(bright))
                self.white += wt[r] * float(cv.log_exposure_for_density(lightest))
            ca = self.x_mid + self.dir * self._read_of(self.d_min[None, :])[0]
            cb = self.x_mid + self.dir * self._read_of(self.d_max[None, :])[0]
            self.black = max(float(ca @ wt), float(cb @ wt))

    def _filtered_lamp(self, mg: float, yl: float) -> np.ndarray:
        mg = float(np.clip(mg, 0.0, 1.2))
        yl = float(np.clip(yl, 0.0, 1.2))
        wl = 380.0 + 5.0 * np.arange(N_BANDS, dtype=np.float64)
        m = np.exp(-0.5 * ((wl - 550.0) / 45.0) ** 2)
        y = 1.0 / (1.0 + np.exp((wl - 500.0) / 12.0))
        return self.data.planck3200 * np.exp(-(mg * m + yl * y) * _LN10)

    def _release_lamp(self, dens: np.ndarray, neutral: np.ndarray, target: np.ndarray, beam_gain=None) -> np.ndarray:
        edges = ((590, 610, 700, 730), (490, 510, 580, 610), (400, 410, 480, 500))
        wl = 380.0 + 5.0 * np.arange(N_BANDS, dtype=np.float64)
        beams, cols, norms = [], np.zeros((3, 3)), np.zeros(3)
        for b in range(3):
            e0, e1, e2, e3 = edges[b]
            t = np.clip(np.minimum((wl - e0) / (e1 - e0), (e3 - wl) / (e3 - e2)), 0.0, 1.0)
            bm = self.data.enlarger3200 * t
            beams.append(bm)
            resp = self._exposure_of(dens, bm, neutral)[0]
            norms[b] = max(float(resp.max()), 1e-12)
            cols[:, b] = resp / norms[b]
        lights = np.ones(3)
        residual = cols.sum(axis=1) - target
        for _ in range(64):
            for ch in range(3):
                cc = max(float(cols[:, ch] @ cols[:, ch]), 1e-12)
                cr = float(cols[:, ch] @ residual)
                nxt = max(0.0, lights[ch] - cr / cc)
                residual += cols[:, ch] * (nxt - lights[ch])
                lights[ch] = nxt
        out = np.zeros(N_BANDS)
        for b in range(3):
            out += beams[b] * (lights[b] / norms[b]) * (beam_gain[b] if beam_gain is not None else 1.0)
        return out

    def _basis_of(self, d: np.ndarray) -> np.ndarray:
        return self.rev_basis._basis(d) if self.s.reversal else d

    def _exposure_of(self, d: np.ndarray, lamp: np.ndarray, neutral: np.ndarray) -> np.ndarray:
        dd = d @ self.s.dye + neutral[:, None]
        if self.offset is not None:
            dd = dd + self.offset[None, :]
        lt = lamp[None, :] * np.exp(-dd * _LN10)
        return lt @ self.ps.sens.T

    def _read_of(self, d: np.ndarray) -> np.ndarray:
        db = self._basis_of(d)
        neutral = self.bleach * np.sum(np.maximum(db - self.d_min[None, :], 0.0), axis=1)
        e = self._exposure_of(db, self.lamp, neutral)
        return np.log10(np.maximum(e, 1e-12) / np.maximum(self.mid_energy[None, :], 1e-12))

    def _unmix_read(self, a: np.ndarray) -> np.ndarray:
        t = np.exp(-(a @ self.ps.analytical_dyes) * _LN10)
        s = np.maximum(t @ self.unmix_sa.T, 1e-12)
        return -np.log10(s)

    def _unmix_amounts(self, target: np.ndarray) -> np.ndarray:
        a = target @ self.unmix_inv.T
        for _ in range(16):
            r = self._unmix_read(a)
            res = r - target
            if float(np.max(np.abs(res))) < 1e-6:
                break
            a = a - res @ self.unmix_inv.T
        return np.maximum(a, 0.0)

    def view(self, d: np.ndarray) -> np.ndarray:
        rel0 = self._read_of(d)
        if self.preflash > 0.0:
            rel0 = np.log10(np.maximum(np.exp(rel0 * _LN10) + self.preflash, 1e-12))
        axis = self.x_mid[None, :] + self.dir * rel0
        if self.detail:
            key = axis @ np.array([0.25, 0.65, 0.10])
            hold = _detail_hold(key, float(self.x_mid @ np.array([0.25, 0.65, 0.10])),
                                self.black, self.knee, self.white, self.sh_det, self.hi_det)
            axis = axis - hold[:, None]
        if self.s.monochrome:
            cv = self.ps.curves[1]
            printed = cv.density(axis) - cv.d_min
            t = np.exp(-(printed @ self.ps.dyes) * _LN10)
            rgb = t @ self.disp_m
            return np.repeat(rgb.mean(axis=1, keepdims=True), 3, axis=1)
        printed = np.stack([self.ps.curves[c].density(axis[:, c]) - self.ps.curves[c].d_min for c in range(3)], axis=1)
        amounts = self._unmix_amounts(printed)
        t = np.exp(-(amounts @ self.ps.analytical_dyes) * _LN10)
        return t @ self.disp_m


class PreparedFilm:
    """Prepared film pipeline: exposure, develop, and display view + delivery knee."""

    def __init__(self, data: FotuData, options: FilmOptions):
        if options.film not in data.stocks:
            raise ValueError(f"Unknown film '{options.film}'")
        self.data = data
        self.options = options
        self.stock = apply_processing(data, data.stocks[options.film], options)
        self.exp_model = ExposureModel(data, self.stock)
        self.dev_model = DeveloperModel(self.stock, options.dir_strength)

        med = options.medium.strip().lower()
        if med == "match-film":
            med = "digital-reference" if self.stock.reversal else (self.stock.native_print or "ektacolor-edge")
            if med == "screen":
                med = "digital-reference"
            elif med not in data.prints:
                med = "ektacolor-edge"

        if med == "digital-reference":
            self.chain = _ReversalDirect(data, self.stock, options) if self.stock.reversal else _DigitalReference(data, self.stock, options)
            carries_headroom = self.stock.reversal and not self.stock.reflection_print
        elif med == "negative":
            if self.stock.reversal:
                raise ValueError(f"Reversal film '{options.film}' has no negative view")
            self.chain = _NegativeView(data, self.stock, options)
            carries_headroom = False
        elif med == "print":
            ps_key = options.print_stock or (self.stock.native_print or "ektacolor-edge")
            if self.stock.reversal and not options.print_stock:
                self.chain = _ReversalDirect(data, self.stock, options)
                carries_headroom = not self.stock.reflection_print
            else:
                if ps_key == "screen" or ps_key not in data.prints or data.prints[ps_key].positive_working != self.stock.reversal:
                    ps_key = "ilfochrome-cps-1k" if self.stock.reversal else "ektacolor-edge"
                self.chain = _PrintChain(data, self.stock, data.prints[ps_key], options)
                carries_headroom = False
        elif med in data.prints:
            ps = data.prints[med]
            if self.stock.reversal != ps.positive_working:
                raise ValueError(f"Incompatible print stock '{med}' for film '{options.film}'")
            self.chain = _PrintChain(data, self.stock, ps, options)
            carries_headroom = False
        else:
            raise ValueError(f"Unknown medium / print stock '{options.medium}'")
        self.knee = 0.7 if carries_headroom else 1.0

    def exposure(self, prophoto: np.ndarray) -> np.ndarray:
        return self.exp_model.layer(prophoto, 1.0 / 0.18)

    def develop(self, exp: np.ndarray) -> np.ndarray:
        return self.dev_model.density(exp)

    def render_p3_linear(self, prophoto: np.ndarray) -> np.ndarray:
        """Linear ProPhoto D50 (N, 3) -> rolled linear Display P3 (N, 3)."""
        p3 = self.chain.view(self.dev_model.density(self.exposure(prophoto)))
        if self.knee < 1.0:
            room = 1.0 - self.knee
            over = np.maximum(p3 - self.knee, 0.0)
            p3 = np.where(p3 > self.knee, self.knee + room * over / (over + room), p3)
        return p3
