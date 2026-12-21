"""Progressive depth-of-field and bokeh in scene-linear light.

The stage works on linear camera RGB (energy-preserving blur) with a metric depth map in metres and a
virtual lens (equivalent focal length, f-number). It does not copy any open-source renderer; the parts are:

* Circle of confusion from thin-lens optics, signed (behind focus +, in front -). Every pixel is shared
  between the two nearest radius layers by linear interpolation, so blur grows continuously with depth.
* Two surfaces per pixel: the visible one and, near outlines, the one that continues behind it (`behind`, found once for the
  whole picture). Both are spread over the radius layers, blurred, and composited near to far: pieces of one surface add up,
  separate objects multiply (see render). Checked against pupil-sampled truth in tests/test_bokeh_truth.py; the constants
  of the rule are fitted offline by tests/fit_bokeh.py.
* Spots are physical: the transmission of the pupil (disc, blades, grey filter, barrel), rays through a thin lens with
  spherical aberration, or rays traced through the prescription of a real lens (lensrx.py), in colour. They vary with
  the position in the frame: kernels sit on a grid of nodes and are blended bilinearly between nodes.
* Highlights: clipped small bright regions carry the energy their clipped pixels lost, so spots stay bright.
* Full-resolution detail is kept where the pixel is in focus; blur is rendered at a working resolution.

Speed: everything runs on the GPU. A layer is blurred at the coarsest resolution that still carries its kernel
(reduced radius 4 .. 8 px for small layers, 20 .. 40 px for large ones), so the cost of a layer no longer grows with its radius; layers that own no pixel are
skipped; the position-dependent kernels cost four batched FFT convolutions per layer instead of one per tile.
"""
from dataclasses import dataclass, replace
import math

import numpy as np
import torch
import torch.nn.functional as F

from .light_sources import BOOSTS, extra_light
from .lensrx import BIOTAR, STF, SUMMILUX, VARISOFT, Prescription, RealLens, ThinLens, reach_mm, rotate, spots


# --------------------------------------------------------------------------- menus

@dataclass(frozen=True)
class Look:
    """Aperture character."""
    label: str
    sa3: float = 0.0         # over-corrected spherical aberration, 3rd order: mm on the sensor at the pupil edge of a 50 mm f/1.4
    sa5: float = 0.0         # the same of 5th order: only the outer rays, a thin bright rim
    apod: float = 0.0        # apodisation: absorption of the grey filter at the pupil edge, exp(-apod * rho^2)
    ring: float = 0.0        # onion rings: contrast of the ripple of a moulded asphere at a spot radius of 60 px
    ring_n: int = 8          # number of ripples across the radius
    cat: float = 0.4         # optical (aperture) vignetting: lemon-shaped spots towards the frame corner (0 .. ~1)
    blades: int = 0          # iris blade count (0 = circle)
    roundness: float = 0.6   # 0 = straight blade edges, 1 = circle
    rx: Prescription | None = None   # a real lens: the spots are ray-traced from its prescription, the fields above are unused
    fine: float = 20.0       # smallest reduced radius (px) a large layer is blurred at: ripples and polygon corners need more


LOOKS = {
    "clean":  Look("圆润：无像差，均匀圆盘", cat=0.4),
    "creamy": Look("奶油：变迹滤镜（STF 原理），光斑由中心向外变暗，前后景都柔", apod=2.09, cat=0.4),
    "soap":   Look("肥皂泡：高级球差过校正，背景光斑一圈细亮边", sa5=0.085, cat=0.4),
    "nisen":  Look("二线性：球差过校正，背景光斑宽亮环，线条焦外成双线", sa3=0.14, cat=0.4),
    "cateye": Look("猫眼：口径蚀加重，边角光斑被挤成柠檬形", cat=0.9),
    "onion":  Look("洋葱圈：模压非球面的波纹", ring=0.22, ring_n=6, cat=0.4, fine=28.0),
    "blades": Look("叶片：七叶光圈的多边形", blades=7, roundness=0.15, cat=0.35, fine=32.0),
    "summilux": Look("Leitz Summilux 50 mm f/1.4（非球面之前）：按处方光线追迹", rx=SUMMILUX),
    "swirl":  Look("旋焦：Zeiss Biotar 50 mm f/1.4（1927），按处方光线追迹", rx=BIOTAR),
    "soft":   Look("柔焦：Minolta VariSoft 85 mm f/2.8，按处方光线追迹", rx=VARISOFT),
    "stf":    Look("Minolta STF 135 mm f/2.8 T4.5（变迹滤镜）：按处方光线追迹", rx=STF),
}


@dataclass(frozen=True)
class Lens:
    label: str
    focal_mm: float   # full-frame equivalent focal length
    fnum: float


LENSES = {
    "35": Lens("35 mm f/1.4", 35.0, 1.4),
    "50": Lens("50 mm f/1.4", 50.0, 1.4),
    "85": Lens("85 mm f/1.4", 85.0, 1.4),
    "135": Lens("135 mm f/1.8", 135.0, 1.8),
}
FNUM_RANGE = (0.7, 22.0)


def at_aperture(look: Look, lens: Lens, fnum: float | None) -> tuple[Look, Lens]:
    """The lens set to f/fnum (None: its own f-number) and the aperture character that goes with it.

    Opening up beyond the lens's own f-number, the pupil outgrows the barrel (more vignetting) and marginal rays carry
    more spherical aberration (with the 3rd or 5th power of the pupil); stopping down, both fade and the spots turn into even, round discs.
    """
    if look.rx is not None:                                       # the look is a lens of its own
        n = look.rx.fnum if fnum is None else fnum
        if not look.rx.fnum <= n <= FNUM_RANGE[1]:
            raise ValueError(f"{look.rx.name} opens to f/{look.rx.fnum:g}, f/{n:g} is not possible")
        return look, Lens(f"{look.rx.name} at f/{n:g}", RealLens(look.rx, n, 10.0, "cpu").f, n)
    if fnum is None or fnum == lens.fnum:
        return look, lens
    if not FNUM_RANGE[0] <= fnum <= FNUM_RANGE[1]:
        raise ValueError(f"f-number {fnum} outside {FNUM_RANGE[0]} .. {FNUM_RANGE[1]}")
    t = lens.fnum / fnum                                          # pupil diameter relative to the lens's own
    return (replace(look, sa3=look.sa3 * t ** 3, sa5=look.sa5 * t ** 5, cat=min(1.1, look.cat * t)),
            Lens(f"{lens.focal_mm:g} mm f/{fnum:g}", lens.focal_mm, fnum))


# --------------------------------------------------------------------------- optics

def to_lens_scale(depth_m: torch.Tensor, focus_m: float, photo_focal: float | None, lens: Lens) -> tuple[torch.Tensor, float]:
    """Distances for the lens formulas, from the distances of the photo.

    The blur belongs to the photo's own viewpoint and perspective: an aperture of diameter D = f/N at the place of the phone,
    imaged at the photo's focal length, gives  r = D/2 * f_photo / (z_f - f_photo) * (z - z_f) / z.  That is exactly the
    formula of the virtual lens with every distance multiplied by f / f_photo.
    """
    k = lens.focal_mm / photo_focal if photo_focal else 1.0
    return depth_m * k, focus_m * k


def coc_radius_px(depth_m: torch.Tensor, focus_m: float, lens: Lens, long_side_px: int) -> torch.Tensor:
    """Signed circle-of-confusion radius in pixels of a full-frame sensor whose long side is `long_side_px`."""
    f = lens.focal_mm
    zf = focus_m * 1000.0
    z = depth_m.clamp_min(0.05) * 1000.0
    aperture_r = 0.5 * f / lens.fnum
    r_mm = aperture_r * f / max(zf - f, 1.0) * (z - zf) / z
    return r_mm * (long_side_px / 36.0)


# --------------------------------------------------------------------------- GPU helpers

def _gauss1d(sigma: float, dev: torch.device) -> torch.Tensor:
    r = (int(round(sigma * 8 + 1)) | 1) // 2                    # OpenCV's kernel size for float images (4 sigma each side)
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (1, C, H, W) with reflected borders."""
    k = _gauss1d(sigma, x.device)
    r = (k.numel() - 1) // 2
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _box(x: torch.Tensor, r: int, mode: str = "replicate") -> torch.Tensor:
    k = 2 * r + 1
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode=mode), k, stride=1)


def _median5(x: torch.Tensor) -> torch.Tensor:
    """5 x 5 median of (1, 1, H, W)."""
    h, w = x.shape[-2:]
    u = F.unfold(F.pad(x, (2, 2, 2, 2), mode="replicate"), 5)            # (1, 25, H*W)
    return u.median(dim=1).values.view(1, 1, h, w)


def _maxp(x: torch.Tensor, r: int) -> torch.Tensor:
    """Maximum over a (2r+1)^2 window (separable)."""
    k = 2 * r + 1
    return F.max_pool2d(F.max_pool2d(x, (1, k), stride=1, padding=(0, r)), (k, 1), stride=1, padding=(r, 0))


MODEL_SIDE = 1536       # Depth Pro sees the whole photo as a square of this side
EDGE_MODEL_PX = 10      # how far, in the model's own pixels, its outlines may lie from the picture's edges
SAMPLES = 256           # neighbours each uncertain pixel consults (a sunflower over a disc reaching past the band)
NBINS = 64              # bins of the histogram a weighted quantile is read from


def refine_depth(depth: torch.Tensor, img: torch.Tensor, cap: torch.Tensor | None = None, islands: bool = True) -> torch.Tensor:
    """Put the depth steps of the model where the picture's edges are.

    The model sees the photo at MODEL_SIDE pixels: near a step it cannot tell, within some EDGE_MODEL_PX of its pixels,
    which surface a pixel belongs to. It fattens outlines (a halo of background around hair keeps the subject's depth, the
    sky between twigs takes the twigs'), makes them wobble, and puts ramps of depths that exist nowhere in the scene between
    surfaces. Within that band of every step its word counts for nothing; the picture decides.

    The surfaces around a pixel are known from outside the band (plateaus inside the band count a little, so twigs thinner
    than the band keep each other). A pixel in the band takes the depth of the neighbours that look like it: the median of their
    depths weighted by colour likeness, distance and trust, which sorts any number of surfaces (twig, trunk, sky) and, where
    colours cannot be told apart, follows the surface that surrounds it (a sliver of trunk stays trunk, grass beside hair stays
    backdrop). A colour that nothing around explains and that lies between the nearest surface's and the one behind is a mixture (a hair, an antialiased outline, the soft fringe of an object
    the photo already shows out of focus): it carries the nearest surface's light and goes with it, which must blur with it;
    left behind it would stay a sharp seam. Continuous slopes are left alone.
    cap: blur radius (px) the photo itself has at each pixel (its own depth of field); an object out of focus in the photo
    spills that far over its surroundings, so the band reaches at least so far.
    depth (1,1,H,W) metres, img (1,3,H,W) linear.
    """
    H, W = depth.shape[-2:]
    k = max(H, W) / 3072
    r = max(2, round(5 * k))
    band = max(r, round(EDGE_MODEL_PX * max(H, W) / MODEL_SIDE))
    g = img.clamp(0, 1) ** (1 / 2.2)
    ld = torch.log(depth.nan_to_num(1e4).clamp(0.05, 1e4))         # skies may come as inf
    mx, mn = _maxp(ld, r), -_maxp(-ld, r)
    gap = mx - mn
    gap2 = _maxp(ld, 2 * r) + _maxp(-ld, 2 * r)
    step = ((gap2 < 1.6 * gap) & (gap > 0.09)).float()             # a slope doubles with the window, a step does not
    zone = _maxp(step, band) > 0
    reach = band
    if cap is not None:                                             # the spill of what the photo shows out of focus
        cap = _maxp(cap, r)
        rad = 2 * band
        while rad <= 8 * band and float(cap.max()) > rad / 2:
            zone |= _maxp(step * (cap > rad / 2).float(), rad) > 0
            reach, rad = rad, 2 * rad
    todo = zone[0, 0].flatten().nonzero()[:, 0]
    if todo.numel() == 0:
        return depth
    R = band + reach
    big = (_maxp(ld, R) + _maxp(-ld, R)).clamp_min(0.09)[0, 0].flatten()   # depth range across the band
    local = _maxp(ld, 1) + _maxp(-ld, 1)
    t = (ld - mn) / gap.clamp_min(1e-4)                              # 0 nearest .. 1 farthest surface in the window
    ramp = (_maxp((local > 0.08 * gap).float(), 1) > 0) & (local > 0.01) & (t > 0.12) & (t < 0.88)   # the ends of a ramp are the surfaces
    trust = torch.where(zone, torch.where(ramp, 0.0, 0.15), 1.0)[0, 0].flatten()
    i_ = torch.arange(SAMPLES, device=ld.device, dtype=torch.float32) + 0.5
    rad, ang = R * (i_ / SAMPLES).sqrt(), i_ * 2.399963
    oy, ox = (rad * ang.sin()).round().long(), (rad * ang.cos()).round().long()
    ws = torch.exp(-(rad * rad) / (2 * (0.6 * R) ** 2))
    col, flat, out = g[0].flatten(1), ld.flatten(), ld.flatten().clone()
    for i in todo.split(max(1, 30_000_000 // SAMPLES)):
        nb = (i // W)[:, None].add(oy).clamp(0, H - 1) * W + (i % W)[:, None].add(ox).clamp(0, W - 1)
        d, w = flat[nb], ws * trust[nb]
        k2 = torch.exp(-((col[:, nb] - col[:, i][:, :, None]) ** 2).sum(0) / 0.006)   # colour likeness to each neighbour
        lo0, hi0 = d.min(1).values, d.max(1).values

        span = (hi0 - lo0).clamp_min(1e-6)
        bins = ((d - lo0[:, None]) / span[:, None] * NBINS).floor().clamp(0, NBINS - 1).long()

        def quant(wt, q):                                            # weighted quantile of the neighbours' depths: a histogram
            h = torch.zeros(wt.shape[0], NBINS, device=wt.device).scatter_add_(1, bins, wt)   # of NBINS bins between their
            c = h.cumsum(1)                                          # extremes, linear within the bin (one pass on a GPU)
            need = q * c[:, -1:]
            k = (c < need).sum(1, keepdim=True).clamp(0, NBINS - 1)
            prev = torch.where(k > 0, c.gather(1, (k - 1).clamp_min(0)), torch.zeros_like(need))
            frac = ((need - prev) / h.gather(1, k).clamp_min(1e-12)).clamp(0, 1)
            return lo0 + (k[:, 0] + frac[:, 0]) * span / NBINS
        explained = (w * k2).sum(1) / w.sum(1).clamp_min(1e-6)
        prior = torch.exp(-((d - flat[i][:, None]) / big[i][:, None]) ** 2 / 0.5)    # the model's word, weak but not nothing
        # a colour nothing explains goes with the nearest surface only if it is a blend of that surface and the one behind
        dn = quant(w, 0.2)
        is_n = (d <= dn[:, None] + 0.1 * big[i][:, None]).float()
        cs = col[:, nb]
        cn = (cs * w * is_n).sum(2) / (w * is_n).sum(1).clamp_min(1e-6)
        cf = (cs * w * (1 - is_n)).sum(2) / (w * (1 - is_n)).sum(1).clamp_min(1e-6)
        ax = cn - cf
        L2 = (ax * ax).sum(0).clamp_min(1e-6)
        a = ((col[:, i] - cf) * ax).sum(0) / L2
        off = ((col[:, i] - cf - a * ax) ** 2).sum(0)
        blend = (a > 0.1) & (a < 1.2) & (off < 0.25 * L2)
        pick = torch.where(explained > 0.05, quant(w * k2 * prior, 0.5), torch.where(blend, dn, flat[i]))
        # the model is overruled only where the picture is decisive: the colour must be clearly more at home on the surface
        # picked than on the model's own (each judged by its own samples, so the trust given to the band does not vote)
        def at_home(z):
            on = w * ((d - z[:, None]).abs() < 0.1 * big[i][:, None]).float()
            return (on * k2).sum(1) / on.sum(1).clamp_min(1e-6), on.sum(1)
        l_pick, n_pick = at_home(pick)
        l_own, n_own = at_home(flat[i])
        keep = (explained > 0.05) & (n_own > 1e-3) & (l_pick < 3 * l_own)
        pick = torch.where(keep, flat[i], pick)
        ok = (w.sum(1) > 1e-3) & (hi0 - lo0 >= 0.09)                 # no step within reach: nothing to decide
        out[i] = torch.where(ok, pick, flat[i])
    # a pixel moved to another surface must hang together with that surface: a piece cut off from it (a speck of subject
    # floating in the backdrop) has nothing to say it belongs there and keeps the model's depth
    out = out.view(1, 1, H, W)
    return torch.exp(_drop_islands(out, ld, gap) if islands else out)


def _drop_islands(out: torch.Tensor, ld: torch.Tensor, gap: torch.Tensor) -> torch.Tensor:
    """Pieces of refine_depth's moves that do not touch the surface they were moved to go back to the model's depth (log)."""
    H, W = out.shape[-2:]
    moved = ((out - ld).abs() > 0.5 * gap.clamp_min(0.09))[0, 0]
    if moved.any():
        import cv2
        n, lab = cv2.connectedComponents(moved.cpu().numpy().astype("uint8"), connectivity=8)
        lab = torch.from_numpy(lab).to(ld.device)
        pad = F.pad(out, (1, 1, 1, 1), mode="replicate")[0, 0]
        still = F.pad((~moved).float()[None, None], (1, 1, 1, 1))[0, 0]
        held = torch.zeros_like(moved)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                q, u = pad[dy:dy + H, dx:dx + W], still[dy:dy + H, dx:dx + W] > 0
                held |= u & ((q - out[0, 0]).abs() < 0.25 * gap[0, 0].clamp_min(0.09))
        ok_lab = torch.zeros(n, dtype=torch.bool, device=ld.device)
        ok_lab[lab[held & moved]] = True
        out = torch.where((moved & ~ok_lab[lab])[None, None], ld, out)
    return out


def focus_at_point(depth: torch.Tensor, at: tuple[float, float]) -> float:
    """Focus distance at a point (x, y in 0..1 of the upright picture): the nearer half of a small window there, so a point
    on an outline takes the object, not what lies behind it."""
    H, W = depth.shape[-2:]
    x, y = int(min(max(at[0], 0), 1) * (W - 1)), int(min(max(at[1], 0), 1) * (H - 1))
    r = max(2, round(0.006 * max(H, W)))
    win = depth[0, 0, max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].flatten()
    return float(win.quantile(0.25))


def auto_focus_m(depth: torch.Tensor, img_lin: torch.Tensor) -> float:
    """Focus distance without a user target: where the photo is sharp, with the subject expected near the centre and near.

    Sharpness is the ratio of fine to coarse contrast, so it says how crisp an edge is and not how much texture there is;
    the texture only decides how far it can be trusted. The weights are collected in a log-depth histogram and the nearest
    significant peak wins: a backdrop often fills more of the frame than the subject.
    """
    y = img_lin.mean(1, keepdim=True).clamp_min(0)
    y = (y / torch.quantile(y[..., ::4, ::4].flatten(), 0.99).clamp_min(1e-6)).clamp(0, 1) ** (1 / 2.2)
    y0, y1, y2 = _gauss(y, 0.7), _gauss(y, 1.4), _gauss(y, 4.0)
    fine, coarse = _gauss((y0 - y1) ** 2, 8.0), _gauss((y1 - y2) ** 2, 8.0)
    noise = 4 * torch.quantile(fine[..., ::4, ::4].flatten(), 0.05)
    crisp = (fine - noise).clamp_min(0) / (coarse + 1e-5)
    w = crisp * coarse / (coarse + 4e-4)
    H, W = w.shape[-2:]
    yy = ((torch.arange(H, device=w.device, dtype=torch.float32) + 0.5) / H - 0.5).view(-1, 1)
    xx = ((torch.arange(W, device=w.device, dtype=torch.float32) + 0.5) / W - 0.5).view(1, -1)
    w = w * torch.exp(-(xx * xx + yy * yy) / (2 * 0.22 ** 2))
    ld = torch.log(depth.nan_to_num(1e4).clamp(0.05, 1e4))         # skies may come as inf
    lo, hi, bins = math.log(0.1), math.log(100.0), 112
    idx = ((ld - lo) / (hi - lo) * bins).long().clamp(0, bins - 1)
    hist = torch.bincount(idx.flatten(), weights=w.flatten(), minlength=bins)
    win = torch.hann_window(9, periodic=False, device=w.device)
    hist = F.conv1d(hist.view(1, 1, -1), (win / win.sum()).view(1, 1, -1), padding=4).view(-1).cpu().tolist()
    top = max(hist)
    if top <= 0:
        return float(depth.median())
    k = next(i for i in range(bins) if hist[i] >= 0.6 * top and hist[i] >= hist[max(i - 1, 0)] and hist[i] >= hist[min(i + 1, bins - 1)])
    # the peak is a few tens of percent wide: settle on what stands in the very middle within it (its nearer part: one focuses on the front of a subject)
    z0 = lo + (k + 0.5) * (hi - lo) / bins
    w = w * torch.exp(-(xx * xx + yy * yy) / (2 * 0.09 ** 2)) * ((ld - z0).abs() < 0.25)
    lv, order = ld[..., ::2, ::2].flatten().sort()
    cum = w[..., ::2, ::2].flatten()[order].double().cumsum(0)
    if float(cum[-1]) <= 1e-9 * float(sum(hist)):
        return float(math.exp(z0))
    return float(lv[int((cum < 0.3 * cum[-1]).sum())].exp())


def _march(col: torch.Tensor, c: torch.Tensor, want: torch.Tensor, steps: int, skip: int, thr: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For every pixel of the mask `want` look in 8 directions, up to `steps` px, for the first surface that lies farther back
    (blur larger by thr), and continue that surface to the pixel. Returns its colour, its blur and a mask where there is one.

    Two opposite finds that look alike are joined by a straight line (a lamp tube or a window frame runs on behind a pole);
    otherwise the nearest find counts. `skip`: px taken beyond the edge, where the colours of the two sides no longer mix.
    """
    H, W = c.shape[-2:]
    dev = c.device
    out_k, out_c, out_m = torch.zeros_like(col), torch.zeros_like(c), torch.zeros_like(c)
    todo = (want & (_maxp(c, steps) > c + thr))[0, 0].flatten().nonzero()[:, 0]
    fc, fk = c.flatten(), col[0].flatten(1)
    for p in todo.split(1_500_000):
        py, px, own = p // W, p % W, fc[p] + thr
        found = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            pair = []
            for sg in (1, -1):
                t = torch.full_like(p, steps + 1)
                at = lambda e: (py + sg * dy * e).clamp(0, H - 1) * W + (px + sg * dx * e).clamp(0, W - 1)
                for k in range(steps, 0, -1):                                      # last write wins: the nearest find
                    t = torch.where(fc[at(k)] > own, k, t)
                near, far = at(t), at(t + skip)
                flat = (fc[at(t + 1)] - fc[near]).abs() < 0.1 * fc[near].abs() + thr                       # else a pixel of the depth ramp
                same = (fc[far] - fc[near]).abs() < 0.25 * fc[near].abs() + thr
                i = torch.where((same | ~flat) & (fc[far] > own), far, near)
                pair.append((t <= steps, t.float() * math.hypot(dy, dx), fc[i], fk[:, i]))
            (h1, d1, c1, k1), (h2, d2, c2, k2) = pair
            like = torch.exp(-(((k1.clamp_min(0) ** 0.45 - k2.clamp_min(0) ** 0.45) ** 2).sum(0)) / 0.02) * torch.exp(-((c1 - c2) / (0.15 * c1.abs() + 2)) ** 2)
            f = d2 / (d1 + d2)
            found += [((h1 & h2) * like * 4 / (d1 + d2) ** 2, c1 * f + c2 * (1 - f), k1 * f + k2 * (1 - f)),
                      (h1 / (4 * d1 ** 2), c1, k1), (h2 / (4 * d2 ** 2), c2, k2)]
        w, cc = torch.stack([f[0] for f in found]), torch.stack([f[1] for f in found])
        best = w.max(0, keepdim=True)
        c_b = cc.gather(0, best.indices)
        w = w * (((cc - c_b).abs() < 0.2 * c_b.abs() + 2) & (best.values > 0))      # colours of one surface only
        tot = w.sum(0)
        out_k[0].flatten(1)[:, p] = sum(a * f[2] for a, f in zip(w, found)) / tot.clamp_min(1e-12)
        out_c.view(-1)[p], out_m.view(-1)[p] = c_b[0], (tot > 0).float()
    return out_k, out_c, out_m


def behind(img: torch.Tensor, c: torch.Tensor, reach: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The hidden layer: what continues behind each object near its outline, where the light of the object lets it through.
    reach: how far that light spreads at each pixel (px). One layer for the whole picture: colour, blur and mask."""
    H, W = c.shape[-2:]
    k = max(H, W) / 3072
    col, cb, m = _march(img, c, reach > 0, 8, max(2, round(5 * k)), 1.2)
    far = float(reach.max())
    if far > 8:
        q = 4
        small = F.avg_pool2d(F.pad(img, (0, -W % q, 0, -H % q), mode="replicate"), q)
        cs = F.pad(c, (0, -W % q, 0, -H % q), mode="replicate")[..., q // 2::q, q // 2::q]
        col4, cb4, m4 = _march(small, cs, _maxp(F.pad(reach, (0, -W % q, 0, -H % q), mode="replicate"), 2)[..., q // 2::q, q // 2::q] > 8, int(min(far, 250) / q) + 2, 1, 1.5)
        up = lambda x, mode: F.interpolate(x, scale_factor=q, mode=mode)[..., :H, :W]
        use = (m < 0.5) & (reach > 8) & (up(m4, "nearest") > 0.5)
        use &= up(cb4, "nearest") > c + 1.0
        col, cb, m = torch.where(use, up(col4, "nearest"), col), torch.where(use, up(cb4, "nearest"), cb), torch.maximum(m, use.float())
    return col, cb, m


def clip_level(cam_rgb: np.ndarray) -> float:
    """Sensor clip level of a frame: the plateau of the brightest values, or 1.0 when nothing is clipped."""
    mx = cam_rgb[::2, ::2].max(-1)
    top = float(np.percentile(mx[::2, ::2], 99.99))
    plateau = float((mx >= 0.985 * top).mean())
    return top if (plateau > 2e-4 and top < 0.95) else 1.0


def _reconstruct_clipped(img: torch.Tensor, wb: np.ndarray | None) -> torch.Tensor:
    """Clipped channels (at 1.0) are raised to the brightest channel after white balance; channels that did not clip are
    measurements and stay, so a red lamp remains red while a white one loses the cast of its clipped green. Green lies between red and blue in the
    spectrum of most lights: it is taken as their geometric mean, else warm lamps would turn lemon."""
    if wb is None:
        return img
    g = torch.as_tensor(np.asarray(wb, np.float32) / float(wb[1]), device=img.device).view(1, 3, 1, 1)
    h = ((img - 0.93) / 0.06).clamp(0, 1)
    v = img * g
    top = v.amax(1, keepdim=True)
    rb = v + h * (top - v)                                        # red and blue first: green follows from them
    est = torch.cat([top, (rb[:, :1] * rb[:, 2:]).clamp_min(0).sqrt(), top], 1) / g
    return img + h * (est - img).clamp_min(0)


# --------------------------------------------------------------------------- kernels

def _poly_dist(px: torch.Tensor, py: torch.Tensor, n: int, rot: float = 0.3) -> torch.Tensor:
    """Distance-like value of an n-gon of unit apothem-circumradius 1 (inside when <= 1)."""
    ang = torch.arange(n, device=px.device) * (2 * math.pi / n) + rot
    nx, ny = torch.cos(ang), torch.sin(ang)
    proj = px[..., None] * nx + py[..., None] * ny
    return proj.max(-1).values / math.cos(math.pi / n)


def make_kernels(r: float, look: Look, side: int, e, theta, dev: torch.device, ring_r: float | None = None) -> torch.Tensor:
    """Aperture kernels of radius r (px), one per entry of e / theta: (N, k, k). side +1 behind focus, -1 in front.
    e: vignetting clip 0..1 along direction theta (sequences of N).
    ring_r: the full-resolution radius the onion-ring amplitude is judged by (the kernel may be built at a reduced size)."""
    e = torch.as_tensor(e, device=dev, dtype=torch.float32).view(-1, 1, 1)
    th = torch.as_tensor(theta, device=dev, dtype=torch.float32).view(-1, 1, 1)
    R = int(math.ceil(r)) + 1
    ax = torch.arange(-R, R + 1, device=dev, dtype=torch.float32)
    py, px = torch.meshgrid(ax, ax, indexing="ij")
    dist = torch.sqrt(px * px + py * py)
    if look.blades >= 3:
        pd = _poly_dist(px / r, py / r, look.blades) * r
        dd = look.roundness * dist + (1 - look.roundness) * pd
    else:
        dd = dist
    cover = (r - dd + 0.5).clamp(0, 1)[None]
    ox, oy = e * r * torch.cos(th), e * r * torch.sin(th)
    clip = ((r - torch.sqrt((px - ox) ** 2 + (py - oy) ** 2) + 0.5).clamp(0, 1)
            * (r - torch.sqrt((px + ox) ** 2 + (py + oy) ** 2) + 0.5).clamp(0, 1))
    cover = cover * torch.where(e > 1e-3, clip, torch.ones_like(clip))
    rho = (dd / r).clamp(0, 1)
    w = torch.exp(-look.apod * rho * rho)                         # no aberration: the spot is the pupil's transmission
    if look.ring > 0:                                             # ray displacement by slope errors: contrast falls with defocus
        amp = look.ring * side * min(1.6, 60.0 / (r if ring_r is None else ring_r))
        w = w * (1.0 + amp * torch.cos(2 * math.pi * look.ring_n * rho))
    k = cover * w.clamp_min(0.02)[None]
    s = k.sum((-1, -2), keepdim=True)
    return torch.where(s > 0, k / s.clamp_min(1e-12), k)


def make_kernel(r: float, look: Look, side: int, e: float, theta: float, dev: torch.device, ring_r: float | None = None) -> torch.Tensor:
    """One aperture kernel (k, k); see make_kernels."""
    return make_kernels(r, look, side, [e], [theta], dev, ring_r)[0]


def _fast_len(n: int) -> int:
    """Smallest multiple of 16 that is >= n with only the prime factors 2, 3 and 5 (cuFFT-friendly)."""
    m = (n + 15) // 16 * 16
    while True:
        t = m
        for f in (2, 3, 5):
            while t % f == 0:
                t //= f
        if t == 1:
            return m
        m += 16


def _conv_direct(x: torch.Tensor, ker: torch.Tensor) -> torch.Tensor:
    """Depthwise convolution of (1, C, H, W) with one (k, k) kernel; reflected borders."""
    c, k = x.shape[1], ker.shape[-1]
    r = (k - 1) // 2
    return F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), ker.view(1, 1, k, k).expand(c, 1, k, k), groups=c)


def _conv_fft(x: torch.Tensor, ker: torch.Tensor) -> torch.Tensor:
    """Convolution of (1, C, H, W) with one (k, k) kernel through the FFT; reflected borders, kernel centred."""
    _, C, H, W = x.shape
    k = ker.shape[-1]
    R = (k - 1) // 2
    Hp, Wp = _fast_len(H + 2 * R), _fast_len(W + 2 * R)
    xp = F.pad(F.pad(x, (R, R, R, R), mode="reflect"), (0, Wp - W - 2 * R, 0, Hp - H - 2 * R))
    kp = torch.zeros(Hp, Wp, device=x.device, dtype=x.dtype)
    kp[:k, :k] = ker
    full = _checked(lambda: torch.fft.irfft2(torch.fft.rfft2(xp) * torch.fft.rfft2(kp), s=(Hp, Wp)), xp.amax((2, 3), keepdim=True))
    return full[:, :, 2 * R:2 * R + H, 2 * R:2 * R + W]              # circular conv without wrap for n >= 2R


def _checked(run, top: torch.Tensor):
    """run() -> blurred (N, C, h, w), repeated when it breaks the bound of a blur: a kernel that is non-negative and sums to at most
    1 cannot exceed the input's maximum `top` (N, C, 1, 1) nor go below 0. cuFFT on this GPU now and then returns a row of garbage."""
    for _ in range(5):
        y = run()
        tol = 0.02 * top + 1e-3
        if bool(((y <= top + tol) & (y >= -tol)).all()):                       # false for NaN too
            return y
    raise RuntimeError("the GPU returned an invalid convolution five times in a row")


def _conv_cells(x: torch.Tensor, G: int, nodes_at) -> torch.Tensor:
    """Position-dependent aperture (vignetting) convolution of (1, C, h, w) by cells.

    The frame is cut into G x G cells; kernels are built at the (G+1)^2 cell corners (nodes_at(dx, dy): offsets from the
    frame centre in px -> (N, 1 or C, k, k)) and every pixel blends the four kernels of its cell bilinearly:
    out = sum over corners of weight * (kernel_corner * x). One forward FFT of the cell regions and four batched inverse
    FFTs per layer, whatever the number of cells.
    """
    dev = x.device
    _, C, h, w = x.shape
    ch, cw = -(-h // G), -(-w // G)
    nodes = nodes_at([nj * cw - w / 2 for _ in range(G + 1) for nj in range(G + 1)],
                     [ni * ch - h / 2 for ni in range(G + 1) for _ in range(G + 1)])
    k = nodes.shape[-1]
    R = (k - 1) // 2
    nodes = nodes.view(G + 1, G + 1, -1, k, k)
    xp = F.pad(x, (R, R, R, R), mode="reflect")
    xp = F.pad(xp, (0, G * cw + 2 * R - xp.shape[-1], 0, G * ch + 2 * R - xp.shape[-2]))
    Hp, Wp = _fast_len(ch + 2 * R), _fast_len(cw + 2 * R)
    regs = torch.stack([xp[0, :, i * ch:i * ch + ch + 2 * R, j * cw:j * cw + cw + 2 * R] for i in range(G) for j in range(G)])
    regs = F.pad(regs, (0, Wp - regs.shape[-1], 0, Hp - regs.shape[-2]))                   # (G*G, C, Hp, Wp)
    t_y = (torch.arange(ch, device=dev, dtype=torch.float32) + 0.5) / ch
    t_x = (torch.arange(cw, device=dev, dtype=torch.float32) + 0.5) / cw

    def run():
        spec = torch.fft.rfft2(regs)
        out = torch.zeros(G * G, C, ch, cw, device=dev)
        for a in range(2):
            wy = (t_y if a else 1 - t_y).view(1, 1, ch, 1)
            for b in range(2):
                wx = (t_x if b else 1 - t_x).view(1, 1, 1, cw)
                ks = torch.zeros(G * G, nodes.shape[2], Hp, Wp, device=dev)
                for i in range(G):
                    for j in range(G):
                        ks[i * G + j, :, :k, :k] = nodes[i + a, j + b]
                full = torch.fft.irfft2(spec * torch.fft.rfft2(ks), s=(Hp, Wp))
                out += full[:, :, 2 * R:2 * R + ch, 2 * R:2 * R + cw] * (wy * wx)
        return out
    out = _checked(run, regs.amax((2, 3), keepdim=True))
    out = out.view(G, G, C, ch, cw).permute(2, 0, 3, 1, 4).reshape(C, G * ch, G * cw)
    return out[None, :, :h, :w]


# --------------------------------------------------------------------------- renderer

LAYER_CENTERS = [0.0, 0.8, 1.7, 2.9, 4.4, 6.3, 8.7, 11.7, 15.3, 19.7, 25.0, 31.5, 39.0, 48.0, 59.0, 72.0, 88.0, 107.0, 131.0, 160.0, 196.0, 242.0]
DIRECT_MAX = 6.0        # radius up to which a layer is convolved directly at full working resolution
CELLS_MIN = 16.0        # radius from which the aperture vignetting is rendered (smaller spots are too small to show it)
CELLS = 8               # cells per side for the position-dependent kernels: with fewer, the kernels blended in a cell differ
                        # enough to show a double outline (twice as many with strong vignetting)


def _reduction(r: float, look: Look) -> int:
    """Power-of-two reduction of the working resolution for a layer of radius r: the reduced radius stays in
    [fine, 2 fine) px for large layers (20 .. 40 by default) and in 4 .. 8 px for small ones, which keeps the kernel and its
    edge resolved."""
    if r <= DIRECT_MAX:
        return 1
    target = look.fine if r >= CELLS_MIN else 4.0
    return max(1, 2 ** int(math.floor(math.log2(r / target))))


def _optic(look: Look, lens: Lens, focus_m: float, dev: torch.device) -> RealLens | ThinLens | None:
    """What the spots come from: a prescription, a thin lens with spherical aberration, or None (the pupil itself)."""
    if look.rx is not None:
        return RealLens(look.rx, lens.fnum, focus_m, dev)
    if look.sa3 or look.sa5:
        return ThinLens(look.sa3 * lens.focal_mm / 50.0, look.sa5 * lens.focal_mm / 50.0, look.cat, dev)
    return None


def _blur_real(pa: torch.Tensor, r: float, side: int, optic: RealLens | ThinLens, look: Look) -> torch.Tensor:
    """Blur colour (3 channels) and weights with the traced spots of a real lens; red, green and blue have their own, the weights
    take the green one. Also used in focus: that is where a lens is soft."""
    H, W = pa.shape[-2:]
    f = _reduction(r, look) if r >= look.fine else 1
    x = F.avg_pool2d(F.pad(pa, (0, -W % f, 0, -H % f), mode="replicate"), f) if f > 1 else pa
    mm = side * r * 36.0 / max(H, W)
    cells = CELLS if r >= 6 else CELLS // 2

    cache, energy = {}, {}

    def trace(dx, dy, ppm):                                       # one trace serves the core and the halo
        hs = [round(math.hypot(a, b) / ppm, 1) for a, b in zip(dx, dy)]
        uniq = sorted(set(hs))
        key = tuple(uniq)
        if key not in cache:
            cache[key] = optic.maps(mm, uniq)
        return hs, uniq, cache[key]

    def nodes(ppm, r_max, win):
        def at(dx, dy):
            hs, uniq, maps = trace(dx, dy, ppm)
            psf = spots(maps, ppm, r_max)
            m = (psf.shape[-1] - 1) // 2
            ax = torch.arange(-m, m + 1, device=pa.device, dtype=torch.float32)
            if win is not None:
                psf = psf * win(torch.sqrt(ax[None] ** 2 + ax[:, None] ** 2))
            keep = psf.sum((-1, -2), keepdim=True)
            if win is not None:                                   # core and halo share the light: together exactly 1
                if energy:                                        # the halo, second: its heights may differ by a rounding step
                    keep = 1 - torch.stack([energy[min(energy, key=lambda q: abs(q - h))] for h in uniq])
                else:
                    energy.update(zip(uniq, keep))
            else:
                keep = torch.ones_like(keep)
            k = rotate(psf[[uniq.index(h) for h in hs]], torch.tensor([math.atan2(b, a) for a, b in zip(dx, dy)], device=pa.device))
            k = k * keep[[uniq.index(h) for h in hs]]
            return torch.cat([k] + [k[:, 1:2]] * (pa.shape[1] - 3), 1)     # weights go with green
        return at

    def ramp(d, lo, hi):
        t = ((d - lo) / (hi - lo)).clamp(0, 1)
        return t * t * (3 - 2 * t)
    ppm = max(H, W) / 36.0 / f
    q = 4
    h, w = x.shape[-2:]
    ch, cw = -(-h // cells), -(-w // cells)
    reach = ppm * reach_mm(trace([nj * cw - w / 2 for _ in range(cells + 1) for nj in range(cells + 1)],
                                 [ni * ch - h / 2 for ni in range(cells + 1) for _ in range(cells + 1)], ppm)[2])
    if reach > 40:                                                # sharp core plus wide halo: the halo at a quarter of the size
        core = _conv_cells(x, cells, nodes(ppm, 25, lambda d: 1 - ramp(d, 8.0, 24.0)))
        xq = F.avg_pool2d(F.pad(x, (0, -w % q, 0, -h % q), mode="replicate"), q)
        halo = _conv_cells(xq, cells, nodes(ppm / q, 100, lambda d: ramp(d * q, 8.0, 24.0)))
        halo = F.interpolate(halo, scale_factor=q, mode="bicubic", align_corners=False)[..., :h, :w]
        y = core + halo
    else:
        y = _conv_cells(x, cells, nodes(ppm, 60, None))
    if f > 1:
        y = F.interpolate(y, size=(x.shape[-2] * f, x.shape[-1] * f), mode="bicubic", align_corners=False)[..., :H, :W]
    return y


def _blur_layer(pa: torch.Tensor, r: float, look: Look, side: int) -> torch.Tensor:
    """Blur the premultiplied sheet pa (1, 4, H, W) with the aperture of radius r px, at the coarsest resolution that
    still carries the kernel (see _reduction)."""
    dev = pa.device
    H, W = pa.shape[-2:]
    f = _reduction(r, look)
    if f == 1 and r <= DIRECT_MAX:
        return _conv_direct(pa, make_kernel(r, look, side, 0.0, 0.0, dev))
    x = F.avg_pool2d(F.pad(pa, (0, -W % f, 0, -H % f), mode="replicate"), f) if f > 1 else pa
    if look.cat > 0 and r >= CELLS_MIN:
        diag = math.hypot(*x.shape[-2:]) / 2

        def nodes_at(dx, dy):
            es = [look.cat * min(1.0, math.hypot(a, b) / diag) ** 1.3 * 0.72 for a, b in zip(dx, dy)]
            return make_kernels(r / f, look, side, es, [math.atan2(b, a) for a, b in zip(dx, dy)], dev, r)[:, None]
        y = _conv_cells(x, CELLS * 2 if look.cat > 0.6 else CELLS, nodes_at)
    else:
        y = _conv_fft(x, make_kernel(r / f, look, side, 0.0, 0.0, dev, r))
    if f > 1:
        y = F.interpolate(y, size=(x.shape[-2] * f, x.shape[-1] * f), mode="bicubic", align_corners=False)[..., :H, :W]
    return y


def _fit_centers(signed: list[float], c_t: torch.Tensor) -> list[float]:
    """Move every large radius layer to the median blur of the pixels nearest to it.

    A pixel between two layers is drawn as two discs of different size, which shows as a double outline on a point of light.
    Backgrounds mostly sit at few distances; with a layer exactly there the spots are single discs. On slopes the median
    stays near the old centre, so the transition remains continuous.
    """
    v = c_t.flatten()[::7].sort().values
    sc = torch.tensor(signed, device=v.device, dtype=torch.float32)
    cut = torch.searchsorted(v, (sc[1:] + sc[:-1]) / 2).cpu().tolist()
    lo, hi = [0] + cut, cut + [v.numel()]
    med = v[torch.tensor([min((a + b) // 2, v.numel() - 1) for a, b in zip(lo, hi)], device=v.device)].cpu().tolist()
    return [m if abs(c) >= CELLS_MIN and b - a > 20 else c for c, m, a, b in zip(signed, med, lo, hi)]


# element-wise helpers
# Constants of the compositing rule (see render), fitted offline by tests/fit_bokeh.py on random scenes with known truth.
# `close` is set by the invariant that no light, however bright, shines through a slanted wall; it costs no accuracy.
RULE = dict(keep=0.22, link=0.15, gap=2.0, close=0.06)


def _layer_weight(c_t: torch.Tensor, lo: float, c: float, hi: float) -> torch.Tensor:
    return torch.minimum((c_t - lo) / (c - lo), (hi - c_t) / (hi - c)).clamp(0, 1)


def render(lin: np.ndarray, depth_m: np.ndarray, look: Look, lens: Lens, focus_m: float | None = None, *,
           work_long: int = 3072, white: float = 1.0, wb: np.ndarray | None = None, flip: int = 0,
           photo_focal: float | None = None, photo_fnum: float | None = None, boost: str = "moderate",
           focus_at: tuple[float, float] | None = None, device: str | torch.device = "cuda") -> tuple[np.ndarray, dict]:
    """lin: (H,W,3) float32 scene-linear in sensor orientation; depth_m: (h,w) metres, upright (any size); flip: the LibRaw
    orientation code turning the sensor frame upright (the frame is turned on the GPU, rendered upright and turned back).
    photo_focal, photo_fnum: 35 mm-equivalent focal length and f-number of the photo (see to_lens_scale); with both, the depth
    of field the photo already has is taken into account: outlines of what it shows out of focus, and only the blur it lacks is added. boost: light-source compensation
    (light_sources.BOOSTS or "off"). focus_at: (x, y) in 0..1 of the upright picture to focus on, instead of the automatic choice.
    Returns the bokeh image (H,W,3) in sensor orientation, and info."""
    dev = torch.device(device)
    k_turn = {3: 2, 5: 1, 8: 1, 6: 3}.get(flip, 0)              # quarter turns of orient_np
    H, W = (lin.shape[1], lin.shape[0]) if k_turn % 2 else lin.shape[:2]
    scale = min(1.0, work_long / max(H, W))
    Hw, Ww = max(16, int(round(H * scale))), max(16, int(round(W * scale)))
    with torch.no_grad():
        full = torch.from_numpy(lin).to(dev).permute(2, 0, 1)[None]
        if k_turn:
            full = torch.rot90(full, k_turn, (2, 3))
        full = full.contiguous() / white                                                       # 1.0 = sensor clip level
        small = F.interpolate(full, size=(Hw, Ww), mode="area") if scale < 1 else full
        img = _reconstruct_clipped(small, wb)
        d0 = torch.from_numpy(depth_m.astype(np.float32)).to(dev)[None, None]
        if d0.shape[-1] < Ww:                                     # a coarse model map: bicubic in log depth keeps its steps' outlines smoother than bilinear
            depth = F.interpolate(d0.clamp_min(1e-3).log(), size=(Hw, Ww), mode="bicubic", align_corners=False).exp()
        else:
            depth = F.interpolate(d0, size=(Hw, Ww), mode="bilinear", align_corners=False)
        shot = Lens("photo", photo_focal, photo_fnum) if photo_focal and photo_fnum else None
        if shot:                                                  # where the photo itself is sharp: its own focus
            shot_focus = auto_focus_m(depth, img)
            depth = refine_depth(depth, img, coc_radius_px(depth, shot_focus, shot, max(Hw, Ww)).abs())
        else:
            depth = refine_depth(depth, img)
        if focus_m is None and focus_at is not None:
            focus_m = focus_at_point(depth, focus_at)
        if focus_m is None:
            focus_m = auto_focus_m(depth, img)
        seen_depth, lens_focus = to_lens_scale(depth, focus_m, photo_focal, lens)
        coc = coc_radius_px(seen_depth, lens_focus, lens, max(Hw, Ww))
        if shot:                                                  # blurs add up in quadrature: add only what the photo lacks
            had = coc_radius_px(depth, shot_focus, shot, max(Hw, Ww))
            coc = torch.sign(coc) * (coc * coc - had * had).clamp_min(0).sqrt()
        optic = _optic(look, lens, lens_focus, dev)
        centers = [c * min(1.0, max(Hw, Ww) / 3072.0) for c in LAYER_CENTERS]
        rmax = centers[-1]
        dz = 1.4 * max(Hw, Ww) / 3072.0                        # depth-of-field tolerance: sub-pixel-ish blur is in focus
        coc = torch.sign(coc) * (coc.abs() - dz).clamp_min(0)
        c_t = _median5(coc).clamp(-rmax, rmax)                                                  # (1,1,H,W)
        if optic:                                                # spots of a real lens differ little over the smallest steps
            centers = [c for i, c in enumerate(centers) if i not in (1, 3, 5)]
        signed = sorted({-c for c in centers[1:]} | {0.0} | set(centers[1:]))                   # ascending, far side positive
        signed = _fit_centers(signed, c_t)
        n = len(signed)

        # light sources: the energy their clipped cores lost (the film engine's light-source compensation), white-balanced space
        g_wb = torch.as_tensor(np.asarray(wb, np.float32)[:3] / float(wb[1]) if wb is not None else np.ones(3, np.float32), device=dev).view(1, 3, 1, 1)
        extra = extra_light(small * g_wb, BOOSTS[boost]) / g_wb if boost != "off" else torch.zeros_like(img)

        ppm = max(Hw, Ww) / 36.0
        rest = reach_mm(optic.maps(0.0, [0.0, 14.0])) * ppm if optic else 0.0                  # spread of the lens in focus
        hid, c_h, m_h = behind(img, c_t, torch.maximum(c_t.abs(), torch.full_like(c_t, min(rest, 200.0))) + 2.0)
        c_h = c_h.clamp(-rmax, rmax)
        sc = torch.tensor(signed, device=dev, dtype=torch.float32)

        def place(c):                                             # position in the sequence of layers
            i = torch.bucketize(c.contiguous(), sc).clamp(1, n - 1)
            return i - 1 + ((c - sc[i - 1]) / (sc[i] - sc[i - 1]).clamp_min(1e-3)).clamp(0, 1)
        m_h = m_h * (place(c_h) - place(c_t) - RULE["gap"]).clamp(0, 1)     # hidden is only what is another surface in the sense used below
        hit = sum(torch.bincount(torch.bucketize(q, sc).clamp(1, n - 1), minlength=n) for q in (c_t.flatten(), c_h[m_h > 0])).cpu().tolist()
        active = [j for j in range(n) if hit[j] > 0 or (j + 1 < n and hit[j + 1] > 0)]     # layers that own a pixel
        layers = len(active)
        # Near to far. Layers that follow each other at a pixel are pieces of one surface: their coverages add up (to 1 on a slope,
        # which neither leaks nor shows seams). After a gap in blur comes another object, seen through what the nearer ones
        # let pass: coverages multiply. The state is `front` (passed by all nearer surfaces) and `taken` (covered by the current
        # one); with every empty layer the current surface moves to the front, front * (1 - taken) staying the same. No
        # per-pixel decision anywhere, so no lines where a decision would flip.
        acc = img * 1e-3
        front, taken = torch.ones_like(c_t), torch.zeros_like(c_t)
        total = torch.zeros_like(c_t) + 1e-3
        vis = torch.zeros_like(c_t)                              # share of the in-focus content, for the full-resolution detail
        for j, nxt in zip(active, active[1:] + [n]):
            c = signed[j]
            r = abs(c)
            lo = signed[j - 1] if j > 0 else c - 1e9
            hi = signed[j + 1] if j < n - 1 else c + 1e9
            w_j = _layer_weight(c_t, lo, c, hi)                   # triangular weight: linear between the neighbours' centres
            h_j = _layer_weight(c_h, lo, c, hi) * m_h
            v = w_j                                               # pixels mixing a nearer object's light belong to it (refine_depth)
            data = img + extra if r > 1.5 or optic else img
            pa = torch.cat([data * v + hid * h_j, v + h_j, w_j + h_j], 1)
            if r < 0.3 and not optic:
                soft = _gauss(pa, 0.7)                            # sharp outlines: antialiased, not stair-stepped
                a = soft[:, 4:5]
                col = torch.where(w_j > 0.5, img, soft[:, :3] / soft[:, 3:4].clamp_min(1e-4)) * a
            else:
                b = _blur_real(pa, r, 1 if c > 0 else -1, optic, look) if optic else _blur_layer(pa, r, look, 1 if c > 0 else -1)
                a = b[:, 4:5].clamp_min(0)
                col = b[:, :3].clamp_min(0) * (b[:, 4:5] / b[:, 3:4].clamp_min(1e-3)).clamp(0, 20)
            # spots of unequal size tile to within some 5 %: a small gap counts as closed, or lights far brighter than the surface
            # would show through it
            t = front * (torch.minimum(a, (1 - taken).clamp_min(0)) / a.clamp_min(1e-6))
            taken = taken + a
            keep = RULE["keep"]
            empty = 1 - keep ** (nxt - j) if nxt - j > 1 else (1 - keep) * (1 - (a / RULE["link"]).clamp(0, 1))
            passed = front * (1 - taken - RULE["close"] * taken ** 12).clamp_min(0)
            taken = taken.clamp(0, 1) * (1 - empty)
            front = torch.where(taken < 1, passed / (1 - taken).clamp_min(1e-3), front)
            acc += t * col
            total += t * a
            if r < 1.5:
                vis += t * _gauss(w_j * (1.0 - c_t.abs() / 1.5).clamp(0, 1), 0.7)
        acc = acc / total

        # full-resolution detail where the pixel is in focus
        if scale < 1:
            out = F.interpolate(acc, size=(H, W), mode="bicubic", align_corners=False)
            base = F.interpolate(img, size=(H, W), mode="bicubic", align_corners=False)
            # the photo's detail at a pixel is the detail of what that pixel shows: it may return only where that is itself in
            # focus. Beside a blurred twig the sharp trunk is seen, but the pixel shows the twig's edge, which must not come back
            own = (1.0 - c_t.abs() / 1.5).clamp(0, 1)
            g = F.interpolate((vis * own).clamp(0, 1), size=(H, W), mode="bilinear", align_corners=False)
            if optic:                                             # fine detail only as far as the lens itself resolves it
                p = spots(optic.maps(0.0, [0.0]), max(Hw, Ww) / 36.0, 260)[0, 1]
                m = p.shape[-1] // 2
                g = g * p[m - 1:m + 2, m - 1:m + 2].sum()
            out += (full - base) * g
        else:
            out = acc
        out = out.clamp_min(0) * white
        if k_turn:
            out = torch.rot90(out, -k_turn, (2, 3))
        out = out[0].permute(1, 2, 0).contiguous().cpu().numpy()
    return out, {"depth": depth, "focus_m": focus_m, "work": (Ww, Hw), "scale": scale, "layers": layers,
                                    "coc_range": (float(c_t.min()), float(c_t.max()))}


def apply(cam_rgb: np.ndarray, flip: int, wb: np.ndarray, depth_m: np.ndarray, look: str, lens: str,
          focus_m: float | None, device: str | torch.device, fnum: float | None = None,
          photo_focal: float | None = None, boost: str = "moderate", focus_at: tuple[float, float] | None = None,
          photo_fnum: float | None = None) -> tuple[np.ndarray, dict]:
    """Bokeh stage for an AnyCam frame: sensor-orientation linear camera RGB in, the same out.

    depth_m is upright (as the photo is viewed). The stage sits on the source camera's linear RGB; the dual-DCP
    bridge is a near-linear map (HueSatMap pair cancels), so blurring before or after it differs by far less than
    the blur itself, and every engine then receives a frame that already carries the optics.
    """
    lk, ln = at_aperture(LOOKS[look], LENSES[lens], fnum)
    out, info = render(cam_rgb, depth_m, lk, ln, focus_m, white=clip_level(cam_rgb), wb=wb, flip=flip, photo_focal=photo_focal, photo_fnum=photo_fnum, boost=boost, focus_at=focus_at, device=device)
    return out, {**info, "lens": ln.label}
