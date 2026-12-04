"""OPPO Find X9 Ultra Master Mode engine: dual-DCP bridge -> X9U CCM + ProProc gamma -> BasicTone (LMT0..5 + SC + CWCM) -> HDRTransform + GainMap."""
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..core.bridge import DualDcpBridge
from ..core.color import P3_TO_XYZ, SRGB_TO_XYZ, parse_wb_cct_duv, white_xyz_from_cct_duv
from ..core.dcp import DcpProfile, find_adobe_standard
from ..core.gpu import as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame

DEFAULT_OPPO_LOOK = Path(__file__).resolve().parent.parent.parent / "assets" / "oppo" / "oppo_master.bin"
X9U_DCP = "OPPO Find X9 Ultra wide camera 23mm f1.5 Adobe Standard.dcp"

ACR3_GREY_IN = 0.0941414
X9U_BASELINE_EV = 2.0  # DNG BaselineExposure of X9U's own RAW (1.99..2.00); its ISP linear = raw x WB x CCM, no hidden gain
HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073
W601 = (0.299, 0.587, 0.114)
W2100 = (0.2627, 0.6780, 0.0593)
HDR_REF_SCALE = 1000.0 / 203.0
GAIN_MAP_FACTOR = math.log(5.0)
GAIN_MAP_MAX_LOG2 = math.log2(5.0)
P3_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ) @ P3_TO_XYZ


LOOKS = ("x9u", "x8u", "x7u")
X8U_MIDDLE = 0.591  # X8U's TriggerBIN has two CCT nodes per lux entry; the middle slot is their mix (least worst-case weight error over the ramp)


def _x8u_slots(x8: np.ndarray) -> np.ndarray:
    """Find X8 Ultra LMTLut0..3 laid onto six slots: per lux entry cool, mix, warm (same selector as X9U)."""
    slots = np.empty((6,) + x8.shape[1:], dtype=np.float32)
    for e in range(2):
        cool, warm = x8[2 * e], x8[2 * e + 1]
        slots[3 * e], slots[3 * e + 2] = cool, warm
        slots[3 * e + 1] = (1.0 - X8U_MIDDLE) * cool + X8U_MIDDLE * warm
    return slots


def decode_oppo_bin(path: Path = DEFAULT_OPPO_LOOK, dcp_hint: Path | None = None) -> dict:
    """Decode oppo_master.bin and locate OPPO Find X9 Ultra Adobe Standard.dcp."""
    b = Path(path).read_bytes()
    if b[:8] != b"OPMMLOOK":
        raise ValueError(f"Invalid look magic in {path}")
    ver, kind = struct.unpack_from("<II", b, 8)
    if (ver, kind) != (1, 99):
        raise ValueError(f"Unsupported OPPO look header version={ver}, kind={kind} in {path}")
    at = 16
    cap, lux_thr = struct.unpack_from("<ff", b, at)
    at += 8
    n_ccm = struct.unpack_from("<I", b, at)[0]
    at += 4
    ccms = []
    for _ in range(n_ccm):
        lux_lo, lux_hi, cct_lo, cct_hi = struct.unpack_from("<4f", b, at)
        at += 16
        mat = np.frombuffer(b, "<f4", 9, at).astype(np.float64).reshape(3, 3).copy()
        at += 36
        ccms.append((float(lux_lo), float(lux_hi), float(cct_lo), float(cct_hi), mat))
    trig_x = np.frombuffer(b, "<f4", 2, at).astype(np.float64).copy()
    at += 8
    trig_y = np.frombuffer(b, "<f4", 4, at).astype(np.float64).copy()
    at += 16
    raw_len, z_len = struct.unpack_from("<II", b, at)
    at += 8
    if at + z_len != len(b):
        raise ValueError(f"Corrupt OPPO look size in {path}")
    raw = zlib.decompress(b[at:at + z_len])
    if len(raw) != raw_len:
        raise ValueError(f"Corrupt compressed payload length in {path}")

    p = 0
    builtin = np.frombuffer(raw, "<f4", 65536, p).astype(np.float32).copy()
    p += 65536 * 4
    tonecurve = np.frombuffer(raw, "<f4", 1024, p).astype(np.float32).copy()
    p += 1024 * 4
    n_lmt = 6 * 3 * 64 * 64 * 64
    lmt = np.frombuffer(raw, "<f2", n_lmt, p).reshape(6, 3, 64, 64, 64).astype(np.float32).copy()
    p += n_lmt * 2
    n_sc = 9 * 3 * 16 * 16 * 16
    sc = np.frombuffer(raw, "<f2", n_sc, p).reshape(9, 3, 16, 16, 16).astype(np.float32).copy()
    p += n_sc * 2
    cwcm = np.frombuffer(raw, "<f2", n_sc, p).reshape(9, 3, 16, 16, 16).astype(np.float32).copy()
    p += n_sc * 2
    n_x8 = 4 * 3 * 64 * 64 * 64
    x8u = np.frombuffer(raw, "<f2", n_x8, p).reshape(4, 3, 64, 64, 64).astype(np.float32)
    p += n_x8 * 2
    n_x7 = 3 * 64 * 64 * 64
    x7u = np.frombuffer(raw, "<f2", n_x7, p).reshape(3, 64, 64, 64).astype(np.float32)
    p += n_x7 * 2
    if p != len(raw):
        raise ValueError(f"Unexpected trailing bytes in {path}")

    grey_lin = ACR3_GREY_IN * 2.0 ** -X9U_BASELINE_EV
    adobe_profile = DcpProfile(find_adobe_standard(X9U_DCP, dcp_hint))
    return {
        "grey_code": float(np.interp(grey_lin, np.arange(65536, dtype=np.float64) / 65535.0, builtin.astype(np.float64))),
        "grey_lin": grey_lin,
        "cap": float(cap),
        "lux_thr": float(lux_thr),
        "ccms": ccms,
        "trig_x": trig_x,
        "trig_y": trig_y,
        "builtin": builtin,
        "tonecurve": tonecurve,
        "lmt": lmt,
        "slots": {"x9u": lmt, "x8u": _x8u_slots(x8u), "x7u": np.repeat(x7u[None], 6, axis=0)},
        "sc": sc,
        "cwcm": cwcm,
        "adobe_profile": adobe_profile,
    }


def exposure(frame: RawFrame, src: DcpProfile, look: dict, ev: float) -> float:
    """Scale mapping source RAW 18% grey (ACR3 0.0941414 * 2^-BE) to X9U post-CCM grey_lin."""
    src_base_ev = frame.raw_base_ev(raf_input_scale=True) + src.baseline_ev
    return float(2.0 ** (ev + src_base_ev) * (look["grey_lin"] / ACR3_GREY_IN))


def solve_wb(src: DcpProfile, src_neutral: np.ndarray, wb_spec: str, look: dict) -> dict:
    """Resolve scene white (for dual-DCP bridge) and X9U WB gain + CCM CCT."""
    adobe = look["adobe_profile"]
    mode, cct_in, duv_in = parse_wb_cct_duv(wb_spec)
    white_scene, cct_scene = src.white_of_neutral(src_neutral)
    if mode == "camera":
        n_x9u, _ = adobe.neutral_of_white(white_scene)
        cct_ccm = cct_scene
        label = "camera"
    else:
        white_set = white_xyz_from_cct_duv(cct_in, duv_in)
        n_x9u, _ = adobe.neutral_of_white(white_set)
        cct_ccm = cct_in
        label = f"{int(round(cct_in))}K" if abs(duv_in) < 1e-6 else f"{int(round(cct_in))}K,{duv_in:+.4f}"
    return {
        "mode": label,
        "white_scene": white_scene,
        "cct_scene": float(cct_scene),
        "cct_ccm": float(cct_ccm),
        "gain": 1.0 / n_x9u,
    }


def _interp_1d_regions(x: float, bounds: list[tuple[float, float]]) -> list[tuple[int, float]]:
    """Disjoint Chromatix trigger-region weights for scalar x."""
    if x <= bounds[0][1]:
        return [(0, 1.0)]
    if x >= bounds[-1][0]:
        return [(len(bounds) - 1, 1.0)]
    for i, (lo, hi) in enumerate(bounds):
        if lo <= x <= hi:
            return [(i, 1.0)]
        if i + 1 < len(bounds) and hi < x < bounds[i + 1][0]:
            w = (x - hi) / (bounds[i + 1][0] - hi)
            return [(i, 1.0 - w), (i + 1, w)]
    return [(len(bounds) - 1, 1.0)]


def interpolate_ccm(ccms: list, lux: float, cct: float) -> np.ndarray:
    """2D trigger-region bilinear interpolation of X9U Master Mode CCM."""
    lux_bins = sorted({(r[0], r[1]) for r in ccms})
    cct_bins = sorted({(r[2], r[3]) for r in ccms})
    grid = {(r[0], r[1], r[2], r[3]): r[4] for r in ccms}
    wl = _interp_1d_regions(float(lux), lux_bins)
    wc = _interp_1d_regions(float(cct), cct_bins)
    out = np.zeros((3, 3), dtype=np.float64)
    for il, fl in wl:
        for ic, fc in wc:
            key = (*lux_bins[il], *cct_bins[ic])
            out += (fl * fc) * grid[key]
    return out


def _encode_main_t(lin: torch.Tensor, builtin_t: torch.Tensor, cap: float, lux_blend: bool) -> torch.Tensor:
    """ProProc builtin gamma + optional luxIndex > 280 chroma blend (proproc_rgb_p010_pixel_u16)."""
    lin = torch.clamp(lin, 0.0, 1.0)
    idx = torch.clamp((lin * 65535.0).long(), 0, 65535)
    ori = builtin_t[idx]
    if not lux_blend:
        return torch.clamp(ori, max=cap)
    s, _ = torch.sort(lin, dim=-1)
    mn, md = s[..., 0], s[..., 1]
    d2 = torch.clamp(1.0 - torch.clamp(0.01 - lin, 0.0, 0.01) * 90.0, 0.0, 1.0) ** 3
    wgt = (torch.clamp(md - mn, 0.0, 1.0).unsqueeze(-1) + 1e-9) ** d2
    gray = W601[0] * lin[..., 0] + W601[1] * lin[..., 1] + W601[2] * lin[..., 2]
    g1 = builtin_t[torch.clamp((gray * 65535.0).long(), 0, 65535)]
    gv = torch.clamp((lin ** (1.0 / 2.2)) * (g1 / torch.clamp(gray ** (1.0 / 2.2), min=1e-9, max=1.0)).unsqueeze(-1), 0.0, 1.0)
    return torch.clamp(ori * (1.0 - wgt) + gv * wgt, max=cap)


def _blend_grid_3x3(tables: np.ndarray, axis1: float, axis2: float) -> np.ndarray:
    """Bilinearly blend 9 LUTs on [-100, +100]^2 (axis1=row, axis2=col)."""
    def pos(v: float):
        u = float(np.clip(v, -100.0, 100.0)) / 100.0 + 1.0  # 0..2
        i0 = 0 if u < 1.0 else 1
        return i0, u - i0

    r0, fr = pos(axis1)
    c0, fc = pos(axis2)
    r1, c1 = min(r0 + 1, 2), min(c0 + 1, 2)
    return ((1.0 - fr) * (1.0 - fc) * tables[r0 * 3 + c0]
            + (1.0 - fr) * fc * tables[r0 * 3 + c1]
            + fr * (1.0 - fc) * tables[r1 * 3 + c0]
            + fr * fc * tables[r1 * 3 + c1])


def _trilinear_t(lut_5d: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Trilinear lookup of pts (N, 3) in [0, 1] into lut_5d (1, 3, B, G, R)."""
    g = (torch.clamp(pts, 0.0, 1.0) * 2.0 - 1.0).view(1, -1, 1, 1, 3)
    return F.grid_sample(lut_5d, g, mode="bilinear", align_corners=True).view(3, -1).T


def _trigger_lmt_weights(avg_luma: float, ratio: float, trig_x: np.ndarray, trig_y: np.ndarray) -> np.ndarray:
    """TriggerBIN 2x3 LMTLut0..5 bilinear weights from (avg_luma, bright/dark ratio)."""
    x = avg_luma * 10.0 + 0.5
    y = ratio * 10.0 + 0.5
    x0, x1 = float(trig_x[0]), float(trig_x[1])
    wx = float(np.clip((x - x0) / (x1 - x0), 0.0, 1.0))

    y0, y1, y2, y3 = (float(v) for v in trig_y)
    if y <= y0:
        wy = 0.0
    elif y < y1:
        wy = (y - y0) / (y1 - y0)
    elif y <= y2:
        wy = 1.0
    elif y < y3:
        wy = 1.0 + (y - y2) / (y3 - y2)
    else:
        wy = 2.0

    c0 = int(min(math.floor(wy), 1))
    fc = wy - c0
    w = np.zeros(6, dtype=np.float64)
    w[c0] = (1.0 - wx) * (1.0 - fc)
    w[c0 + 1] = (1.0 - wx) * fc
    w[3 + c0] = wx * (1.0 - fc)
    w[3 + c0 + 1] = wx * fc
    return w


def _compose_basictone_lut(look: dict, slots: np.ndarray, lmt_weights: np.ndarray, tone: float, saturation: float,
                           warmth: float, tint: float, dev: torch.device) -> torch.Tensor:
    """Compose CWCM(SC(LMT)) on the 64^3 lattice -> (1, 3, 64, 64, 64) on dev."""
    w = lmt_weights.reshape(6, 1, 1, 1, 1).astype(np.float32)
    lmt = np.sum(slots * w, axis=0)  # (3, 64, 64, 64)
    lmt_t = as_t(lmt, dev)
    if abs(tone) < 1e-4 and abs(saturation) < 1e-4 and abs(warmth) < 1e-4 and abs(tint) < 1e-4:
        return lmt_t.unsqueeze(0).contiguous()

    pts = lmt_t.permute(1, 2, 3, 0).reshape(-1, 3)
    if abs(tone) >= 1e-4 or abs(saturation) >= 1e-4:
        sc = _blend_grid_3x3(look["sc"], saturation, tone)
        sc_t = as_t(sc, dev).unsqueeze(0).contiguous()
        pts = _trilinear_t(sc_t, pts)
    if abs(warmth) >= 1e-4 or abs(tint) >= 1e-4:
        cwcm = _blend_grid_3x3(look["cwcm"], warmth, tint)
        cwcm_t = as_t(cwcm, dev).unsqueeze(0).contiguous()
        pts = _trilinear_t(cwcm_t, pts)
    return pts.reshape(64, 64, 64, 3).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


# ---------------------------------------------------------------- HDRTransform (processMasterV2)
def _maybe_half(v: torch.Tensor) -> torch.Tensor:
    return v.to(torch.float16).to(torch.float32) if v.is_cuda else v


def _resize(v: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(v, (h, w), mode="bilinear", align_corners=False)


def _box(v: torch.Tensor, size: int, reflect101: bool = False) -> torch.Tensor:
    r = size // 2
    h, w = v.shape[-2:]
    y = torch.arange(-r, h + r, device=v.device)
    x = torch.arange(-r, w + r, device=v.device)
    if reflect101:
        y = torch.where(y < 0, -y, torch.where(y >= h, 2 * h - 2 - y, y))
        x = torch.where(x < 0, -x, torch.where(x >= w, 2 * w - 2 - x, x))
    else:
        y = torch.where(y < 0, -y - 1, torch.where(y >= h, 2 * h - 1 - y, y))
        x = torch.where(x < 0, -x - 1, torch.where(x >= w, 2 * w - 1 - x, x))
    return F.avg_pool2d(v.index_select(-2, y).index_select(-1, x), size, stride=1)


def _coefficients(src: torch.Tensor, guide: torch.Tensor, size: int, eps: float, reflect101: bool = False):
    mi, mp = _box(guide, size, reflect101), _box(src, size, reflect101)
    var = _box(guide * guide, size, reflect101) - mi * mi
    cov = _box(guide * src, size, reflect101) - mi * mp
    a = cov / (var + eps)
    b = mp - a * mi
    return a, b


def _guided(src: torch.Tensor, guide: torch.Tensor, size: int, eps: float) -> torch.Tensor:
    a, b = _coefficients(src, guide, size, eps)
    return _maybe_half(_box(a, size) * guide + _box(b, size))


def _hlg_eotf(v: torch.Tensor) -> torch.Tensor:
    return torch.where(
        v <= 0.5,
        v * v * (1.0 / 3.0),
        (torch.exp((v - HLG_C) / HLG_A) + HLG_B) / 12.0,
    ).clamp_min(0.0)


def _srgb_oetf_hdrt(v: torch.Tensor) -> torch.Tensor:
    return torch.where(
        v < 0.0030412825601275209,
        v * 12.92,
        v.clamp_min(0.0).pow(1.0 / 2.4) * 1.0550107189475866 - 0.0550107189475866,
    ).clamp_min(0.0)


def _srgb_eotf_hdrt(e: torch.Tensor) -> torch.Tensor:
    return torch.where(
        e <= 0.04045,
        e / 12.92,
        ((e + 0.0550107189475866) / 1.0550107189475866).clamp_min(0.0).pow(2.4),
    )


def _bt601_y(v: torch.Tensor) -> torch.Tensor:
    return v[:, 0:1] * W601[0] + v[:, 1:2] * W601[1] + v[:, 2:3] * W601[2]


def _area(v: torch.Tensor, height: int, width: int) -> torch.Tensor:
    for dim, length in ((-1, width), (-2, height)):
        orig = v.shape[dim]
        zshape = list(v.shape)
        zshape[dim] = 1
        prefix = torch.cat([torch.zeros(zshape, dtype=torch.float64, device=v.device),
                            v.cumsum(dim, dtype=torch.float64)], dim=dim)
        pos = torch.arange(length + 1, device=v.device, dtype=torch.float64) * (orig / length)
        lo = pos.floor().long().clamp_max(orig)
        hi = (lo + 1).clamp_max(orig)
        fshape = [1] * v.ndim
        fshape[dim] = length + 1
        frac = (pos - lo).reshape(fshape)
        integ = prefix.index_select(dim, lo) * (1.0 - frac) + prefix.index_select(dim, hi) * frac
        v = (integ.diff(dim=dim) * (length / orig)).float()
    return v


def _hdrt_coefficients_from_small(small: torch.Tensor, tonecurve_t: torch.Tensor):
    """Run TmcDownTransformPro on the ~1K image and return guide coefficients (a, b)."""
    sh, sw = small.shape[-2:]
    hdr = _maybe_half(small)
    linear = _hlg_eotf(hdr)
    covert = _maybe_half(_bt601_y(_srgb_oetf_hdrt(linear)))
    tone = _maybe_half(_bt601_y(tonecurve_t[torch.floor(hdr * 1023.0 + 0.5).long().clamp(0, 1023)]))
    ootf_gray = linear[:, 0:1] * W2100[0] + linear[:, 1:2] * W2100[1] + linear[:, 2:3] * W2100[2]
    dark = _srgb_oetf_hdrt((linear * ootf_gray.clamp_min(0.0).pow(0.2)).clamp(0.0, 1.0))
    color = _maybe_half(dark / (_bt601_y(dark).clamp(0.0, 1.0) + 2.0 ** -23))

    cg1 = _maybe_half(F.avg_pool2d(_guided(covert, covert, 7, 0.1), 2))
    tg1 = _maybe_half(F.avg_pool2d(_guided(tone, tone, 7, 0.1), 2))
    lap = _maybe_half(covert - _maybe_half(_resize(cg1, sh, sw)))
    mask = _maybe_half(1.0 - ((tg1 - 0.84) * 6.25).clamp(0.0, 1.0))
    mask = _guided(mask, cg1, 11, 0.01).clamp(0.0, 1.0)
    coarse = _maybe_half(_maybe_half(tg1.pow(1.5)) * (1.0 - mask) + tg1 * mask)
    coarse_gain = _maybe_half((coarse / (cg1 + 2.0 ** -23)).clamp(0.99, 3.0))
    coarse_gain = _guided(coarse_gain, cg1, 11, 1e-4)
    coarse = _maybe_half((cg1 * coarse_gain.clamp(0.99, 3.0)).clamp(0.0, 1.0))
    detail_scale = _maybe_half(_resize(_maybe_half(1.0 + 2.0 * (coarse_gain.clamp(0.99, 3.0) - 1.0)), sh, sw))
    rebuilt = _maybe_half(_maybe_half(_resize(coarse, sh, sw)) + _maybe_half(lap * detail_scale))
    gain = _maybe_half((rebuilt / (covert + 2.0 ** -23)).clamp(0.99, 3.0))
    gain = _guided(gain, covert, 11, 1e-4)
    luma = _maybe_half((covert * gain.clamp(0.99, 3.0)).clamp(0.0, 1.0))
    target = _maybe_half((luma * color).clamp(0.0, 1.0))
    return _coefficients(target, hdr, 3, 1e-7, reflect101=True)


def _apply_hdrt_region(a: torch.Tensor, b: torch.Tensor, hlg_strip: torch.Tensor,
                       full_h: int, full_w: int, top: int) -> torch.Tensor:
    h, w = hlg_strip.shape[-2:]
    y = (torch.arange(top, top + h, device=hlg_strip.device, dtype=torch.float32) + 0.5) * 2.0 / full_h - 1.0
    x = (torch.arange(0, w, device=hlg_strip.device, dtype=torch.float32) + 0.5) * 2.0 / full_w - 1.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), -1)[None]
    aa = F.grid_sample(a, grid, padding_mode="border", align_corners=False)
    bb = F.grid_sample(b, grid, padding_mode="border", align_corners=False)
    return (aa * hlg_strip + bb).clamp(0.0, 1.0)


def _hlg_to_hdr_linear_t(hlg: torch.Tensor) -> torch.Tensor:
    """HLG P3 code -> Display P3 linear scaled by 1000/203 (reference white 0.75 -> 1.0)."""
    lin = _hlg_eotf(hlg)
    y = lin[:, 0:1] * W2100[0] + lin[:, 1:2] * W2100[1] + lin[:, 2:3] * W2100[2]
    return lin * y.clamp_min(0.0).pow(0.2) * HDR_REF_SCALE


def render(cam_rgb: np.ndarray, src: DcpProfile, look: dict, wb_state: dict, k_to_x9u: float, *,
           flip: int = 0, lux: float = 200.0, look_name: str = "x9u", lmt_mode: str = "auto", tone: float = 0.0,
           saturation: float = 0.0, warmth: float = 0.0, tint: float = 0.0,
           display: str = "uhdr", use_hsm: bool = True, out_space: str = "p3",
           device: str = "auto", chunk_pixels: int = 8_000_000) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Render source RAW through OPPO Find X9 Ultra Master Mode pipeline.

    Returns (main_img, gainmap_img_or_None, info_dict) already oriented by `flip`.
    """
    from ..core.raw import orient_np

    if look_name not in LOOKS:
        raise ValueError(f"oppo: --look must be one of {', '.join(LOOKS)}, got '{look_name}'")
    dev = resolve_device(device)
    bridge = DualDcpBridge(src, look["adobe_profile"], wb_state["white_scene"], k_to_x9u, use_hsm, dev)
    ccm = interpolate_ccm(look["ccms"], lux, wb_state["cct_ccm"])
    m_post_t = as_t(ccm @ np.diag(wb_state["gain"]), dev).T.contiguous()
    builtin_t = as_t(look["builtin"], dev)
    lux_blend = float(lux) > look["lux_thr"]
    cap = look["cap"]

    # Step 1: Dual-DCP bridge -> white balance & X9U CCM -> ProProc gamma (code in [0, CAP])
    def front_fn(c):
        x9u_raw = torch.clamp(bridge(c), min=0.0)
        lin = x9u_raw @ m_post_t
        return _encode_main_t(lin, builtin_t, cap, lux_blend)

    code_np = map_pixels(cam_rgb, front_fn, dev, chunk_pixels)
    code_np = orient_np(code_np, flip)

    # Step 2: Select LMTLut0..5 (TriggerBIN or pinned) & compose CWCM(SC(LMT))
    lmt_s = lmt_mode.strip().lower()
    if lmt_s == "auto":
        # Subsample oriented ProProc code for the AEC luma statistics
        sub = code_np[::8, ::8]
        # AEC statistics (fAvgLuma / fBrightLuma / fDarkLuma) are linear luma on the 8-bit scale of the baseline-exposed
        # frame (18% grey = 0.0941 * 255), so TriggerBIN's X window 195..550 spans ordinary scenes.
        sub_lin = np.interp(sub, look["builtin"], np.linspace(0.0, 1.0, 65536))
        y_lin = sub_lin[..., 0] * W601[0] + sub_lin[..., 1] * W601[1] + sub_lin[..., 2] * W601[2]
        avg_luma = float(y_lin.mean()) * 255.0 * 2.0 ** X9U_BASELINE_EV
        q_hi = float(np.percentile(y_lin, 97.0))
        q_lo = float(np.percentile(y_lin, 30.0))
        bright = float(y_lin[y_lin >= q_hi].mean()) if np.any(y_lin >= q_hi) else q_hi
        dark_mask = y_lin <= q_lo
        dark = float(y_lin[dark_mask].mean()) if np.any(dark_mask) else q_lo
        ratio = bright / max(dark, 1e-4)
        lmt_weights = _trigger_lmt_weights(avg_luma, ratio, look["trig_x"], look["trig_y"])
    else:
        slot = int(lmt_s)
        if not 0 <= slot <= 5:
            raise ValueError(f"oppo: --lmt must be 'auto' or 0..5, got '{lmt_mode}'")
        lmt_weights = np.zeros(6, dtype=np.float64)
        lmt_weights[slot] = 1.0

    with torch.no_grad():
        lut_t = _compose_basictone_lut(look, look["slots"][look_name], lmt_weights, tone, saturation, warmth, tint, dev)
        hlg_np = map_pixels(code_np, lambda x: _trilinear_t(lut_t, x), dev, chunk_pixels)

    info = {
        "cct_ccm": wb_state["cct_ccm"],
        "lux": float(lux),
        "lux_blend": lux_blend,
        "lmt_weights": np.round(lmt_weights, 3).tolist(),
    }

    if display == "hdr":
        return hlg_np, None, info

    # Step 3: HDRTransform processMasterV2 (Display P3 HLG -> Display P3 SDR + optional GainMap)
    h, w, _ = hlg_np.shape
    tonecurve_t = as_t(look["tonecurve"], dev)
    p3_to_srgb_t = as_t(P3_TO_SRGB, dev).T.contiguous()

    # For large images (>~12MP), stage stripwise from CPU to avoid VRAM exhaustion
    hlg_nchw = torch.from_numpy(np.ascontiguousarray(hlg_np.transpose(2, 0, 1))).unsqueeze(0)
    with torch.no_grad():
        if min(h, w) / max(h, w) <= 0.8:
            sh, sw = (1024, 768) if h > w else (768, 1024)
        else:
            sc_f = float(np.float32(1024.0 / max(h, w)))
            sh, sw = max(16, int(sc_f * h)), max(16, int(sc_f * w))

        if h * w <= 24_000_000:
            hlg_dev = hlg_nchw.to(device=dev, dtype=torch.float32)
            small = _area(hlg_dev, sh, sw)
        else:
            hlg_dev = None
            small = _area(hlg_nchw, sh, sw).to(device=dev, dtype=torch.float32)
        a_t, b_t = _hdrt_coefficients_from_small(small, tonecurve_t)

        sdr_out = np.empty((h, w, 3), dtype=np.float32)
        want_gm = display == "uhdr"
        gh, gw = max(1, h // 2), max(1, w // 2)
        gm_out = np.empty((gh, gw, 3), dtype=np.float32) if want_gm else None

        strip_h = 256  # even so 2x2 GainMap strips align cleanly
        for top in range(0, h, strip_h):
            bot = min(top + strip_h, h)
            strip = (hlg_dev[:, :, top:bot] if hlg_dev is not None
                     else hlg_nchw[:, :, top:bot].to(device=dev, dtype=torch.float32))
            sdr_p3 = _apply_hdrt_region(a_t, b_t, strip, h, w, top)  # (1, 3, sh_i, w) sRGB-OETF P3

            if want_gm:
                # Pairwise 2x2 average in linear light before computing log ratio
                eh = (sdr_p3.shape[-2] // 2) * 2
                ew = (sdr_p3.shape[-1] // 2) * 2
                if eh > 0 and ew > 0:
                    hdr_lin = _hlg_to_hdr_linear_t(strip[:, :, :eh, :ew])
                    sdr_lin_p3 = _srgb_eotf_hdrt(sdr_p3[:, :, :eh, :ew])
                    if out_space == "srgb":
                        hdr_lin = torch.clamp(hdr_lin.permute(0, 2, 3, 1) @ p3_to_srgb_t, min=0.0).permute(0, 3, 1, 2)
                        sdr_lin_use = torch.clamp(sdr_lin_p3.permute(0, 2, 3, 1) @ p3_to_srgb_t, min=0.0).permute(0, 3, 1, 2)
                    else:
                        sdr_lin_use = sdr_lin_p3
                    hdr_avg = F.avg_pool2d(hdr_lin, 2)
                    sdr_avg = F.avg_pool2d(sdr_lin_use, 2)
                    ratio = hdr_avg / torch.clamp(sdr_avg, min=1e-6)
                    gm_s = torch.clamp(torch.log(torch.clamp(ratio, min=1e-6)) / GAIN_MAP_FACTOR, 0.0, 1.0)
                    g_top = top // 2
                    g_bot = g_top + gm_s.shape[-2]
                    gm_out[g_top:g_bot, :gm_s.shape[-1]] = gm_s[0].permute(1, 2, 0).cpu().numpy()

            # Encode SDR base into requested out_space
            sdr_hwc = sdr_p3[0].permute(1, 2, 0)
            if out_space == "p3":
                enc_out = sdr_hwc
            elif out_space == "srgb":
                lin_srgb = torch.clamp(_srgb_eotf_hdrt(sdr_hwc) @ p3_to_srgb_t, 0.0, 1.0)
                enc_out = srgb_oetf_t(lin_srgb)
            else:
                lin_srgb = torch.clamp(_srgb_eotf_hdrt(sdr_hwc) @ p3_to_srgb_t, 0.0, 1.0)
                enc_out = encode_from_srgb_t(srgb_oetf_t(lin_srgb), out_space, dev)
            sdr_out[top:bot] = enc_out.cpu().numpy()

    return sdr_out, gm_out, info
