"""PyTorch GPU physical halation and Poisson clump-field film grain for FotuFilm."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from ..core.light_sources import BOOSTS, extra_light
from .film_model import PreparedFilm

FRAMES = {
    "645": 69.7,
    "half": 30.0,
    "135": math.hypot(36.0, 24.0),
    "6x6": 79.2,
    "6x7": 89.6,
    "4x5": 162.9,
}

_APERTURE_RADIUS_MM = 0.024
_SIGMA_FLOOR = 0.151
_RIDGE = 2e-3
_LINEAR_EXP = 2.2


def _gaussian_radius(sigma: float) -> int:
    if sigma <= 0.15:
        return 0
    var = 2.0 * sigma * sigma
    limit = int(math.ceil(4.0 * sigma)) + 1
    tail = [math.exp(-(k * k) / var) for k in range(1, limit + 1)]
    total = 1.0 + 2.0 * sum(tail)
    dropped = 0.0
    for r in range(limit, 0, -1):
        dropped += 2.0 * tail[r - 1]
        if dropped > 0.0027 * total:
            return r
    return 1


def _sampled_corr(sigma: float) -> float:
    r = _gaussian_radius(sigma)
    if r <= 0 or sigma <= 0.0:
        return 0.0
    taps = [math.exp(-(k * k) / (2.0 * sigma * sigma)) for k in range(-r, r + 1)]
    zero = sum(t * t for t in taps)
    one = sum(taps[i] * taps[i + 1] for i in range(len(taps) - 1))
    return one / zero if zero > 0.0 else 0.0


def _lattice_cov(t: float, sigma: float) -> float:
    s = math.sqrt(max(2.0 * sigma * sigma, 1e-8))
    phi = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    z = lambda x: (x - t) / s
    return (1.0 + t) * (cdf(z(0.0)) - cdf(z(-1.0))) + (1.0 - t) * (cdf(z(1.0)) - cdf(z(0.0))) + s * (phi(z(-1.0)) - 2.0 * phi(z(0.0)) + phi(z(1.0)))


def _discrete_grain_sigma(clump_px: float) -> float:
    r0 = _lattice_cov(0.0, clump_px)
    target = _lattice_cov(1.0, clump_px) / r0 if r0 > 0.0 else 0.0
    if target <= 0.0:
        return _SIGMA_FLOOR
    high = 1.0
    while _sampled_corr(high) < target and high < 64.0:
        high *= 2.0
    low = _SIGMA_FLOOR
    if _sampled_corr(low) >= target:
        return low
    for _ in range(40):
        mid = 0.5 * (low + high)
        if _sampled_corr(mid) < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _scaled_i0(x: float) -> float:
    ax = abs(x)
    if ax < 3.75:
        t = (ax / 3.75) ** 2
        return (1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))) * math.exp(-ax)
    t = 3.75 / ax
    return (0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))) / math.sqrt(ax)


def _scaled_i1(x: float) -> float:
    ax = abs(x)
    if ax < 3.75:
        t = (ax / 3.75) ** 2
        return ax * (0.5 + t * (0.87890594 + t * (0.51498869 + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411)))))) * math.exp(-ax)
    t = 3.75 / ax
    tail = 0.02282967 + t * (-0.02895312 + t * (0.01787654 - t * 0.00420059))
    return (0.39894228 + t * (-0.03988024 + t * (-0.00362018 + t * (0.00163801 + t * (-0.01031555 + t * tail))))) / math.sqrt(ax)


def _aperture_response(sigma_mm: float) -> float:
    if sigma_mm <= 0.0:
        return 1.0
    z = _APERTURE_RADIUS_MM ** 2 / (2.0 * sigma_mm ** 2)
    return math.sqrt(max(1.0 - (_scaled_i0(z) + _scaled_i1(z)), 1e-4))


def _grain_variance(g, layer: int, d: np.ndarray) -> np.ndarray:
    if g.law == 1:
        return d * np.power(10.0, 0.21004 * d + 0.06114 * d * d)
    if g.law == 2:
        return d
    if g.law == 3:
        p = np.power(np.maximum(d, 0.0) / max(g.reversal[1], 1e-4), 2.0 * g.reversal[0])
        return p / (1.0 + p)
    r = g.profile[layer]
    off = (d - r[4]) / max(r[5], 1e-4)
    return (1.0 - np.exp(-d / max(r[1], 1e-4))) * (1.0 + r[0] * np.exp(-d / max(r[2], 1e-4)) + r[3] * np.exp(-0.5 * off * off))


def _separable_blur(x: torch.Tensor, sigmas: list[float]) -> torch.Tensor:
    """Apply per-channel 2D Gaussian blur to (1, 3, H, W)."""
    outs = []
    for c in range(3):
        s = sigmas[c]
        xc = x[:, c:c + 1]
        if s <= 0.25:
            outs.append(xc)
            continue
        r = max(1, min(64, int(math.ceil(3.0 * s))))
        ax = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (ax / s) ** 2)
        k = k / k.sum()
        y = F.conv2d(F.pad(xc, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
        outs.append(y)
    return torch.cat(outs, dim=1)


def _grid_sample_3d(vol_3xnxnxn: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Trilinear lookup on (1, C, D, H, W) tensor at normalized [0, 1]^3 points (N, 3)."""
    g = (u.clamp(0.0, 1.0) * 2.0 - 1.0).view(1, 1, 1, -1, 3)
    out = F.grid_sample(vol_3xnxnxn, g, mode="bilinear", padding_mode="border", align_corners=True)
    return out.view(vol_3xnxnxn.shape[1], -1).T


def apply_halation_gpu(pp_hwc: torch.Tensor, prepared: PreparedFilm, pp_clip: float,
                       frame_key: str = "135", boost_name: str = "moderate",
                       lattice_n: int = 33) -> torch.Tensor:
    """Simulate three-Gaussian acetate-base halation on (H, W, 3) ProPhoto D50 linear tensor."""
    hk = prepared.stock.halation
    sources = [any(hk.matrix[c, j] > 0.0 for c in range(3)) for j in range(3)]
    if not any(sources):
        return pp_hwc
    dev = pp_hwc.device
    H, W, _ = pp_hwc.shape
    frame_mm = FRAMES[frame_key]
    px_mm = math.hypot(float(W), float(H)) / frame_mm

    # Build 33^3 linear lattice -> layer exposures and inverse Jacobian d(E)/d(lin)
    ax = np.linspace(0.0, 1.0, lattice_n, dtype=np.float64)
    lin_ax = ax ** _LINEAR_EXP
    bb, gg, rr = np.meshgrid(lin_ax, lin_ax, lin_ax, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3) * pp_clip
    exp_grid = prepared.exposure(pts).reshape(lattice_n, lattice_n, lattice_n, 3)

    d_exp = np.zeros((lattice_n, lattice_n, lattice_n, 3, 3), dtype=np.float64)
    for k in range(3):
        sl_hi = [slice(None)] * 3
        sl_lo = [slice(None)] * 3
        span = np.empty(lattice_n, dtype=np.float64)
        for i in range(lattice_n):
            lo, hi = max(i - 1, 0), min(i + 1, lattice_n - 1)
            span[i] = lin_ax[hi] - lin_ax[lo]
        idx_hi = np.minimum(np.arange(lattice_n) + 1, lattice_n - 1)
        idx_lo = np.maximum(np.arange(lattice_n) - 1, 0)
        e_hi = np.take(exp_grid, idx_hi, axis=2 - k)
        e_lo = np.take(exp_grid, idx_lo, axis=2 - k)
        shape = [1, 1, 1, 1]
        shape[2 - k] = lattice_n
        d_exp[..., :, k] = (e_hi - e_lo) / span.reshape(shape)

    # Normal equations J^T J + 1e-6 I
    jtj = np.einsum("...ik,...jk->...ij", d_exp, d_exp) + np.eye(3)[None, None, None] * 1e-6
    inv_jtj = np.linalg.inv(jtj)
    pinv = np.einsum("...ij,...kj->...ik", inv_jtj, d_exp).reshape(lattice_n, lattice_n, lattice_n, 9)
    log_exp = np.log10(np.maximum(exp_grid, 1e-6)).astype(np.float32)

    exp_vol = torch.from_numpy(log_exp).to(device=dev).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    inv_vol = torch.from_numpy(pinv.astype(np.float32)).to(device=dev).permute(3, 0, 1, 2).unsqueeze(0).contiguous()

    # Cell grid and clipped light-source boost
    finest_mm = min([float(hk.sigma_mm[k]) for k in range(3) if hk.weights[:, k].sum() > 1e-4] or [0.22])
    finest = finest_mm * px_mm
    cell = 8
    while cell < 32 and finest / (2 * cell) >= 2.0:
        cell *= 2
    grid_w, grid_h = (W + cell - 1) // cell, (H + cell - 1) // cell

    pp_norm = (pp_hwc / max(pp_clip, 1e-6)).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    c_clamped = pp_norm.clamp(0.0, 1.0)
    u_img = c_clamped.clamp_min(1e-7).pow(1.0 / _LINEAR_EXP)
    u_img = torch.where(c_clamped == 0.0, 0.0, u_img)

    # Full-res base exposure E_base
    flat_u = u_img[0].permute(1, 2, 0).reshape(-1, 3)
    e_base = torch.empty((flat_u.shape[0], 3), device=dev, dtype=torch.float32)
    chunk = 4_000_000
    for s0 in range(0, flat_u.shape[0], chunk):
        e_base[s0:s0 + chunk] = torch.pow(10.0, _grid_sample_3d(exp_vol, flat_u[s0:s0 + chunk]))

    # Clipped light-source extra exposure on full frame + cell scatter (evaluated along exact degree-1 homogeneous spectral ray)
    e_source_hwc = e_base.view(H, W, 3)
    if boost_name != "off" and boost_name in BOOSTS:
        pp_extra = extra_light(c_clamped, BOOSTS[boost_name])[0].permute(1, 2, 0)
        pk = pp_extra.amax(dim=-1)
        mask = pk > 0.0
        if bool(mask.any()):
            u_dir = pp_extra[mask] / pk[mask].unsqueeze(-1).clamp_min(1e-6)
            u_enc = u_dir.clamp_min(1e-7).pow(1.0 / _LINEAR_EXP)
            e_unit = torch.empty_like(u_enc)
            for s0 in range(0, u_enc.shape[0], chunk):
                e_unit[s0:s0 + chunk] = torch.pow(10.0, _grid_sample_3d(exp_vol, u_enc[s0:s0 + chunk]))
            e_source_hwc = e_source_hwc.clone()
            e_source_hwc[mask] = e_source_hwc[mask] + e_unit * pk[mask].unsqueeze(-1)

    src_grid = F.adaptive_avg_pool2d(e_source_hwc.permute(2, 0, 1).unsqueeze(0), (grid_h, grid_w))
    s_scattered = torch.zeros_like(src_grid)
    for k in range(3):
        s_mm = float(hk.sigma_mm[k]) * px_mm
        sig_c = math.sqrt(max(s_mm * s_mm - cell * cell / 4.0, 0.25 * cell * cell)) / cell
        b_k = _separable_blur(src_grid, [sig_c, sig_c, sig_c])
        wk = torch.tensor(hk.weights[:, k], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        s_scattered = s_scattered + wk * b_k

    s_full = F.interpolate(s_scattered, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).reshape(-1, 3)
    src_mask = torch.tensor([1.0 if f else 0.0 for f in sources], device=dev, dtype=torch.float32)
    ret = (s_full - e_base).clamp_min(0.0) * src_mask
    hmat_t = torch.tensor(hk.matrix, device=dev, dtype=torch.float32).T
    d_e = ret @ hmat_t

    d_lin_norm = torch.empty_like(d_e)
    for s0 in range(0, flat_u.shape[0], chunk):
        inv_j = _grid_sample_3d(inv_vol, flat_u[s0:s0 + chunk]).view(-1, 3, 3)
        d_lin_norm[s0:s0 + chunk] = torch.bmm(inv_j, d_e[s0:s0 + chunk].unsqueeze(-1)).squeeze(-1)

    c_flat = c_clamped[0].permute(1, 2, 0).reshape(-1, 3)
    pos_room = (1.0 - c_flat).clamp_min(0.0)
    pos_d = d_lin_norm.clamp_min(0.0)
    pos_req = pos_d.max(dim=-1, keepdim=True).values
    pos_ach = torch.minimum(pos_d, pos_room).max(dim=-1, keepdim=True).values
    neg_scale = torch.where(pos_req > 1e-6, pos_ach / pos_req.clamp_min(1e-6), 1.0)
    d_lin_clamped = pos_d + d_lin_norm.clamp_max(0.0) * neg_scale
    out_norm = (c_flat + d_lin_clamped).clamp(0.0, 1.0).view(H, W, 3)
    return torch.where(pp_hwc > pp_clip, pp_hwc, out_norm * pp_clip)


def apply_grain_to_code_gpu(code_hwc: torch.Tensor, prepared: PreparedFilm, axis_to_scene_fn,
                            frame_key: str = "135", seed: int = 0, lattice_n: int = 33) -> torch.Tensor:
    """Apply physical Poisson clump-field density grain projected onto LUT input codes [0, 1]."""
    g = prepared.stock.grain
    if not (g.strength > 0.0 and g.size_mm > 0.0):
        return code_hwc
    dev = code_hwc.device
    H, W, _ = code_hwc.shape
    frame_mm = FRAMES[frame_key]
    px_mm = math.hypot(float(W), float(H)) / frame_mm

    anchor = np.zeros(3, dtype=np.float64)
    d_min = np.zeros(3, dtype=np.float64)
    for c in range(3):
        cv = prepared.stock.curves[c]
        rng_d = cv.d_max() - cv.d_min
        net = 1.0 - cv.d_min if g.read_gross else 1.0
        read = np.clip(net, 0.05 * rng_d, 0.9 * rng_d) if rng_d > 0.0 else 0.5
        anchor[c] = read + g.fog
        d_min[c] = cv.d_min

    coverage = float(np.clip(1.0 - 10.0 ** (-max(anchor[1], 1e-3)), 1e-4, 0.99))
    clumps_per_mm2 = -math.log(1.0 - coverage) / (math.pi * g.size_mm * g.size_mm)
    rho = float(np.clip(g.luma, 0.0, 1.0))
    share = float(np.clip(g.mottle_share, 0.0, 0.9))

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) if seed else 1337)
    noise_total = torch.zeros((1, 3, H, W), device=dev, dtype=torch.float32)

    n_pops = 2 if share > 0.0 else 1
    for pop in range(n_pops):
        ratio = g.mottle_ratio if pop else 1.0
        lam = clumps_per_mm2 / (px_mm * px_mm) / (ratio * ratio)
        norm = 1.0 / math.sqrt(max(lam, 1e-4))
        own_w = math.sqrt(1.0 - rho)
        sh_w = math.sqrt(rho)

        def _draw():
            if lam < 40.0:
                return (torch.poisson(torch.full((1, 3, H, W), lam, device=dev), generator=gen) - lam) * norm
            return torch.randn((1, 3, H, W), device=dev, generator=gen)

        raw_n = own_w * _draw()
        if sh_w > 0.0:
            sh_field = (torch.poisson(torch.full((1, 1, H, W), lam, device=dev), generator=gen) - lam) * norm if lam < 40.0 else torch.randn((1, 1, H, W), device=dev, generator=gen)
            raw_n = raw_n + sh_w * sh_field

        sigmas = []
        amps = []
        for c in range(3):
            clump_mm = g.size_mm * 0.5 * g.layer_size_ratio[c] * ratio
            sigmas.append(_discrete_grain_sigma(clump_mm * px_mm))
            ap = math.sqrt(math.pi) * _APERTURE_RADIUS_MM * px_mm / _aperture_response(clump_mm)
            amps.append(float(g.strength * g.layer_weights[c] * ap * math.sqrt(share if pop else 1.0 - share)))

        blurred = _separable_blur(raw_n, sigmas)
        amp_t = torch.tensor(amps, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
        noise_total = noise_total + blurred * amp_t

    # Build 33^3 code -> density Jacobian gain matrix M = (J^T J + kRidge I)^-1 J^T diag(m(D))
    ax = np.linspace(0.0, 1.0, lattice_n, dtype=np.float64)
    sc_ax = axis_to_scene_fn(ax)
    bb, gg, rr = np.meshgrid(sc_ax, sc_ax, sc_ax, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    dens = prepared.develop(prepared.exposure(pts)).reshape(lattice_n, lattice_n, lattice_n, 3)

    step = 1.0 / (lattice_n - 1)
    jac = np.zeros((lattice_n, lattice_n, lattice_n, 3, 3), dtype=np.float64)
    for k in range(3):
        idx_hi = np.minimum(np.arange(lattice_n) + 1, lattice_n - 1)
        idx_lo = np.maximum(np.arange(lattice_n) - 1, 0)
        d_hi = np.take(dens, idx_hi, axis=2 - k)
        d_lo = np.take(dens, idx_lo, axis=2 - k)
        span = np.where((np.arange(lattice_n) == 0) | (np.arange(lattice_n) == lattice_n - 1), step, 2.0 * step)
        shape = [1, 1, 1, 1]
        shape[2 - k] = lattice_n
        jac[..., :, k] = (d_hi - d_lo) / shape_arr(span, shape)

    jtj = np.einsum("...ik,...jk->...ij", jac, jac) + np.eye(3)[None, None, None] * _RIDGE
    inv_jtj = np.linalg.inv(jtj)
    pinv = np.einsum("...ij,...kj->...ik", inv_jtj, jac)  # (N,N,N,3,3)

    mod = np.zeros_like(dens)
    for c in range(3):
        here = np.maximum(dens[..., c] - d_min[c], 0.0) + g.fog
        ratio = _grain_variance(g, c, here) / max(float(_grain_variance(g, c, np.array([anchor[c]]))[0]), 1e-20 if g.law == 3 else 1e-6)
        mod[..., c] = np.sqrt(np.maximum(ratio, 0.0))
    gain = (pinv * mod[..., None, :]).reshape(lattice_n, lattice_n, lattice_n, 9).astype(np.float32)
    gain_vol = torch.from_numpy(gain).to(device=dev).permute(3, 0, 1, 2).unsqueeze(0).contiguous()

    flat_c = code_hwc.reshape(-1, 3)
    flat_n = noise_total[0].permute(1, 2, 0).reshape(-1, 3)
    delta = torch.empty_like(flat_c)
    chunk = 4_000_000
    for s0 in range(0, flat_c.shape[0], chunk):
        m = _grid_sample_3d(gain_vol, flat_c[s0:s0 + chunk]).view(-1, 3, 3)
        delta[s0:s0 + chunk] = torch.bmm(m, flat_n[s0:s0 + chunk].unsqueeze(-1)).squeeze(-1).clamp(-0.12, 0.12)
    return (code_hwc + delta.view(H, W, 3)).clamp(0.0, 1.0)


def shape_arr(arr: np.ndarray, shape: list[int]) -> np.ndarray:
    return arr.reshape(shape)
