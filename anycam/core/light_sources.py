"""Light-source compensation: the energy clipped light sources lost at the sensor, ported from the film engine of OmniCam-Muse
(app/src/main/cpp/film_proproc.cpp: film_core_weight, film_source, film_reduce, film_stage, film_boost and the blur
sequence of makeReturnedLight), with its three presets.

Clipped samples carry no record of how far above saturation a light stood. The engine decides, on a grid of cells, how much a
clipped region looks like a compact light source (a white or two-channel clipped core, prominent against its unclipped
surround, with a glare skirt around it, not a large bright sheet such as an overcast sky or a white wall, a backlit window
indoors) and gives it up to `peak` times its recorded energy. The colour of a white core is taken from its glare skirt, where
the light is not clipped. Only the camera's linear light is used here (the film engine works on its own exposure).
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Boost:
    """film_proproc.cpp BoostProfile, field for field."""
    label: str
    peak: float
    white_lo: float
    dual_lo: float
    dual_span: float
    dual_weight: float
    prom_lo: float
    prom_hi: float
    ramp_damp: float
    macro_div: float
    sheet_lo: float
    sheet_hi: float
    win_floor: float
    dome_base: float
    skirt_gain: float


BOOSTS = {
    "moderate": Boost("适中：均衡放开点线光源、近距灯具与逆光门窗，压制阴天与大面积白墙",
                      20.0, 0.90, 0.34, 0.32, 0.86, 0.90, 2.90, 0.78, 5.8, 0.36, 0.50, 0.24, 0.86, 0.35),
    "gentle": Boost("保守：仅高反差紧凑强光源触发，严格抑制漫反射亮面与柔边高光",
                    9.0, 0.92, 0.40, 0.36, 0.72, 1.30, 3.80, 0.88, 6.4, 0.34, 0.48, 0.12, 0.72, 0.25),
    "bold": Boost("激进：积极响应各类直射灯具、暖色霓虹、眩光高光与室内逆光窗景",
                  42.0, 0.88, 0.26, 0.28, 0.98, 0.55, 2.10, 0.64, 5.3, 0.38, 0.52, 0.38, 1.00, 0.50),
}
FRAME_MM = math.hypot(36.0, 24.0)        # the film engine's 35 mm frame diagonal: pixels per mm of the picture
CELL_MIN, FINEST_MM = 8, 0.22            # film_prelmt.h kFilmMinCell; the finest geometry the grid keeps (film_prelmt.cpp)


def _ss(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian of `sigma` cells with clamped borders (film_blur_sym_half4; exact instead of its pyramid)."""
    s = max(sigma, 0.5)
    r = max(1, int(math.ceil(3 * s)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / s) ** 2)
    k = (k / k.sum()).view(1, 1, 1, -1)
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.transpose(2, 3).expand(c, 1, -1, 1), groups=c)


def core_weight(c: torch.Tensor, b: Boost) -> torch.Tensor:
    """film_core_weight: how much a pixel (1, 3, H, W, white-balanced, 1 = clip) is the clipped core of a light."""
    s = c.clamp(0, 1).sort(1).values                                                  # min, mid, max
    w_white = _ss(b.white_lo, 0.995, s[:, :1])
    geo = (s[:, :1] * s[:, 1:2]).clamp_min(0).sqrt()
    w_dual = _ss(b.dual_lo, b.dual_lo + b.dual_span, geo) * _ss(0.92, 0.996, s[:, 2:])
    return torch.maximum(w_white, b.dual_weight * w_dual)


def extra_light(lin: torch.Tensor, b: Boost) -> torch.Tensor:
    """Energy (1, 3, H, W) to add to the white-balanced linear picture `lin` (1 = clip) at the clipped cores of light sources."""
    H, W = lin.shape[-2:]
    px_mm = math.hypot(H, W) / FRAME_MM
    cell = CELL_MIN
    while cell < 32 and FINEST_MM * px_mm / (2 * cell) >= 2:
        cell *= 2
    c = lin.clamp(0, 1)
    s = c.sort(1).values
    w_clip = core_weight(c, b)
    y = (0.2289746 * c[:, :1] + 0.6917385 * c[:, 1:2] + 0.0792869 * c[:, 2:])
    w_sh = _ss(0.40, 0.62, y) * (1 - w_clip)
    w_ring = _ss(0.12, 0.35, s[:, 2:]) * (1 - _ss(0.82, 0.97, s[:, :1]))
    # film_source: cell means over every second pixel
    h2, w2, q = (H + 1) // 2, (W + 1) // 2, cell // 2
    sub = lambda x: F.avg_pool2d(F.pad(x[..., ::2, ::2], (0, -w2 % q, 0, -h2 % q), mode="replicate"), q)
    e_cell, ring, clip_e = sub(c), sub(w_ring * c), sub(w_clip * c)
    wG, yG, shG = sub(w_clip), sub(y), sub(w_sh)
    cminG = sub(w_clip * s[:, :1]) / wG.clamp_min(1e-4) * (wG > 1e-4 / 4)
    unclip = 1 - wG
    p6 = torch.cat([yG * unclip, unclip, shG], 1)
    p5 = torch.cat([wG, cminG, (wG + shG).clamp(0, 1)], 1)
    global_y = float((yG * unclip).sum() / unclip.sum().clamp_min(1e-3))            # film_reduce
    global_bright = float(p5[:, 2].mean())
    # makeReturnedLight: the blurs in cells
    min_dim = min(H, W)
    sig_chroma, sig_in, sig_out = max(1.5, 0.35 * px_mm / cell), max(1.0, 0.16 * px_mm / cell), max(2.5, 0.65 * px_mm / cell)
    sig_dome, sig_env, sig_sh = max(1.0, 0.20 * px_mm / cell), max(3.0, min_dim / 9.0 / cell), max(2.5, min_dim / 10.0 / cell)
    sig_macro = max(3.5, min_dim / b.macro_div / cell)
    vec_blur = _blur(ring, sig_chroma)
    env3 = _blur(p6, sig_env)
    skirt_in = _blur(p6, sig_in)[:, :1]
    out7 = _blur(p6, sig_out)
    sh_blur = _blur(p6, sig_sh)[:, 2:]
    # stage 0
    y_env = (env3[:, :1] + 0.06 * global_y) / (env3[:, 1:2] + 0.06)
    near_clip = (1 - out7[:, 1:2]).clamp_min(0)
    skirt_excess = (skirt_in - 1.10 * out7[:, :1]).clamp_min(0) * unclip
    sh_mask = _ss(0.11, 0.25, sh_blur)
    # stage 1
    skirt_support = _blur(skirt_excess, sig_in * 1.5)
    sh_spread = _blur(sh_mask, sig_sh * 0.8)
    w_dome = _blur(p5, sig_dome)[:, :1]
    raw_skirt = _ss(0.003, 0.045, skirt_support) * _ss(0.01, 0.10, near_clip)
    eff_sharp = torch.maximum(1 - b.ramp_damp * _ss(0.04, 0.22, sh_spread), raw_skirt)
    # stage 2
    sheet = _blur(_ss(b.sheet_lo, b.sheet_hi, _blur(p5, sig_macro)[:, 2:]), sig_macro * 1.15)
    # film_boost
    y_ref = 0.70 * y_env + 0.30 * global_y
    ev_env = torch.log2((0.98 + 0.003) / (y_ref + 0.003))
    prominence = _ss(b.prom_lo, b.prom_hi, ev_env)
    compact_macro = 1 - _ss(0.02, 0.10, sheet)
    indoor = (1 - _ss(0.025, 0.065, torch.tensor(global_y))) * (1 - _ss(0.28, 0.46, torch.tensor(global_bright)))
    window_floor = b.win_floor * float(indoor) * _ss(1.8, 4.0, ev_env)
    compactness = torch.maximum(compact_macro, window_floor)
    dome = b.dome_base + 0.26 * w_dome
    spatial = ((0.95 * prominence * eff_sharp + b.skirt_gain * raw_skirt) * compactness).clamp(0, 1)
    mult = max(b.peak - 1, 0) * dome * spatial
    e_sum = clip_e.sum(1, keepdim=True)
    u_self = clip_e / e_sum.clamp_min(1e-6)
    den = vec_blur.sum(1, keepdim=True)
    blend = _ss(0.01, 0.08, den) * _ss(0.75, 0.98, cminG)
    u_dir = (1 - blend) * u_self + blend * vec_blur / den.clamp_min(1e-6)
    extra = u_dir * mult * e_sum                                                       # per cell
    # film_halation: spread over the cell's clipped pixels in proportion to their core weight
    up = lambda x: F.interpolate(x, size=(x.shape[-2] * cell, x.shape[-1] * cell), mode="bilinear", align_corners=False)[..., :H, :W]
    return up(extra) * (w_clip / up(wG).clamp_min(1e-4)).clamp(0, 1)
