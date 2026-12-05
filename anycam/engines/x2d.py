"""Hasselblad X2D II 100C / HNCS engine (PyTorch GPU/CPU).

RealSensor RAW -> DualDcpBridge -> Virtual X2D II 100C sensor -> Hasselblad RGB
-> BT.601 YCbCr 2D colour map + CColorCorrect near-neutral & shadow desaturation
-> HDR film curve -> CIE L* preset gradation & contrast/saturation -> HighlightStrength
-> Display P3 SDR (C1 luma shoulder + gamut pull) or HLG HDR.
"""
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from ..core.bridge import DualDcpBridge
from ..core.color import BRADFORD, BRADFORD_INV, P3_TO_XYZ, XYZ_D50, XYZ_D65, cct_duv, parse_wb_cct_duv, white_xyz_from_cct_duv
from ..core.dcp import DcpProfile, find_adobe_standard
from ..core.gpu import as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame

DEFAULT_X2D_LOOK = Path(__file__).resolve().parent.parent.parent / "assets" / "x2d" / "hasselblad_x2d.bin"
X2D_DCP = "Hasselblad 100-20-Coated6 Adobe Standard.dcp"

LOOKS = ("standard", "saturated", "extra_contrast", "lighten", "old_standard", "reproduction")

ACR3_GREY_IN = 0.0941414
HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073
HNCS_HDR_PEAK = 10.23
GREY_SCENE = float(0.18 * ((math.exp((0.75 - HLG_C) / HLG_A) + HLG_B) / 12.0))
HDR_MAX_GAIN = 10000.0 / 203.0
GAMMA_HASS = 563.0 / 256.0
HDR_RGB_LIMIT = HDR_MAX_GAIN ** (1.0 / GAMMA_HASS)

# Phocus CColorCorrect near-neutral & shadow desaturation parameters on Hasselblad RGB [0, HDR_MAX_GAIN]
CC_GRAY_LOW = 0.005
CC_GRAY_HIGH = 0.07
CC_DARK_DROP = 0.123
CC_DARK_LUMA_LIMIT = 15500.0 / 65535.0

XYZ_D50_TO_HASS = np.array([
    [1.768049, -0.490119, -0.260191],
    [-0.805970, 1.750069, 0.032788],
    [0.034066, -0.093962, 1.286342],
], dtype=np.float64)
HASS_TO_XYZ_D50 = np.linalg.inv(XYZ_D50_TO_HASS)
_KR, _KG, _KB = 0.2989, 0.5866, 0.1145
RGB_TO_YCC = np.array([
    [_KR, _KG, _KB],
    [-_KR / (2.0 * (1.0 - _KB)), -_KG / (2.0 * (1.0 - _KB)), 0.5],
    [0.5, -_KG / (2.0 * (1.0 - _KR)), -_KB / (2.0 * (1.0 - _KR))],
], dtype=np.float64)
YCC_TO_RGB = np.linalg.inv(RGB_TO_YCC)
_CAT_D50_D65 = BRADFORD_INV @ np.diag((BRADFORD @ XYZ_D65) / (BRADFORD @ XYZ_D50)) @ BRADFORD
HASS_TO_P3 = np.linalg.inv(P3_TO_XYZ) @ _CAT_D50_D65 @ HASS_TO_XYZ_D50
P3_LUMA = P3_TO_XYZ[1]
P3_TO_SRGB = np.linalg.inv([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]) @ P3_TO_XYZ

# 31-row Robertson isotherm table {mired, u, v, slope}
_ROB_TABLE = np.array([
    [0.0, 0.18006, 0.26352, -0.24341], [10.0, 0.18066, 0.26589, -0.25479], [20.0, 0.18133, 0.26846, -0.26876],
    [30.0, 0.18208, 0.27119, -0.28539], [40.0, 0.18293, 0.27407, -0.30470], [50.0, 0.18388, 0.27709, -0.32675],
    [60.0, 0.18494, 0.28021, -0.35156], [70.0, 0.18611, 0.28342, -0.37915], [80.0, 0.18740, 0.28668, -0.40955],
    [90.0, 0.18880, 0.28997, -0.44278], [100.0, 0.19032, 0.29326, -0.47888], [125.0, 0.19462, 0.30141, -0.58204],
    [150.0, 0.19962, 0.30921, -0.70471], [175.0, 0.20525, 0.31647, -0.84901], [200.0, 0.21142, 0.32312, -1.01820],
    [225.0, 0.21807, 0.32909, -1.21680], [250.0, 0.22511, 0.33439, -1.45120], [275.0, 0.23247, 0.33904, -1.72980],
    [300.0, 0.24010, 0.34308, -2.06370], [325.0, 0.24702, 0.34655, -2.46810], [350.0, 0.25591, 0.34951, -2.96410],
    [375.0, 0.26400, 0.35200, -3.58140], [400.0, 0.27218, 0.35407, -4.36330], [425.0, 0.28039, 0.35577, -5.37620],
    [450.0, 0.28863, 0.35714, -6.72620], [475.0, 0.29685, 0.35823, -8.59550], [500.0, 0.30505, 0.35907, -11.3240],
    [525.0, 0.31320, 0.35968, -15.6280], [550.0, 0.32129, 0.36011, -23.3250], [575.0, 0.32931, 0.36038, -40.7700],
    [600.0, 0.33724, 0.36051, -116.450],
], dtype=np.float64)


def xyz_to_temp_tint_robertson(xyz: np.ndarray) -> tuple[float, float]:
    den = float(xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2])
    u = 4.0 * float(xyz[0]) / den
    v = 6.0 * float(xyz[1]) / den
    ds = [(-(u - ru) * sl + (v - rv)) / math.hypot(1.0, sl) for _, ru, rv, sl in _ROB_TABLE]
    for i in range(len(_ROB_TABLE) - 1):
        if ds[i] * ds[i + 1] <= 0.0:
            f = abs(ds[i]) / (abs(ds[i]) + abs(ds[i + 1]) + 1e-18)
            mired = _ROB_TABLE[i, 0] * (1.0 - f) + _ROB_TABLE[i + 1, 0] * f
            temp = 1e6 / mired if mired > 1e-9 else 50000.0
            v0 = np.array([1.0, _ROB_TABLE[i, 3]]) / math.hypot(1.0, _ROB_TABLE[i, 3])
            v1 = np.array([1.0, _ROB_TABLE[i + 1, 3]]) / math.hypot(1.0, _ROB_TABLE[i + 1, 3])
            vi = v0 * (1.0 - f) + v1 * f
            vi /= np.linalg.norm(vi)
            uv0 = _ROB_TABLE[i, 1:3] * (1.0 - f) + _ROB_TABLE[i + 1, 1:3] * f
            return float(temp), float(np.dot(np.array([u, v]) - uv0, vi))
    return 5500.0, 0.0


def temp_tint_to_xyz_robertson(temp: float, tint: float) -> np.ndarray:
    mired = float(np.clip(1e6 / max(float(temp), 1667.0), 0.0, 600.0))
    idx = 0
    for i in range(len(_ROB_TABLE) - 1):
        if mired >= _ROB_TABLE[i, 0]:
            idx = i
    m0, u0, v0, s0 = _ROB_TABLE[idx]
    m1, u1, v1, s1 = _ROB_TABLE[idx + 1]
    w0 = (m1 - mired) / (m1 - m0)
    w1 = 1.0 - w0
    n0, n1 = math.hypot(s0, 1.0), math.hypot(s1, 1.0)
    nu = w0 * (1.0 / n0) + w1 * (1.0 / n1)
    nv = w0 * (s0 / n0) + w1 * (s1 / n1)
    nn = math.hypot(nu, nv)
    u = w0 * u0 + w1 * u1 + float(tint) * (nu / nn)
    v = w0 * v0 + w1 * v1 + float(tint) * (nv / nn)
    den = u - 4.0 * v + 2.0
    x = 1.5 * u / den
    y = v / den
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def _inv_lstar_np(t: np.ndarray) -> np.ndarray:
    return np.where(t <= 0.08, t * (2700.0 / 24389.0), ((t + 0.16) / 1.16) ** 3.0)


def _build_hdr_filmcurve(film: np.ndarray, companding_gamma: bool = False, is_repro: bool = False) -> np.ndarray:
    if is_repro:
        return np.arange(65536, dtype=np.float32) / 65535.0
    base_lin = (film ** GAMMA_HASS) if companding_gamma else _inv_lstar_np(film)
    n = 65535.0
    x_stop = n / math.sqrt(2.0)
    curve = np.zeros(65536, dtype=np.float64)
    join_i = 0
    m_join, b_join = 1.0, 0.0
    for i in range(65536):
        pos = i * HDR_MAX_GAIN
        if pos >= 65535.0:
            break
        lo = int(pos)
        hi = min(lo + 1, 65535)
        f = pos - lo
        curve[i] = base_lin[lo] * (1.0 - f) + base_lin[hi] * f
        join_i = i
        if pos >= 20000.0 and lo >= 20:
            r8 = lo - 20
            m = (base_lin[lo] - base_lin[r8]) / 20.0
            b = base_lin[r8] - m * r8
            if m * x_stop + b < 1.0:
                m_join, b_join = m, b
                break
    for i in range(join_i + 1, 65536):
        curve[i] = m_join * (i * HDR_MAX_GAIN) + b_join
    x1 = max(10, join_i)
    y1 = curve[x1]
    m1 = (curve[x1 + 10] - curve[x1 - 10]) / 20.0
    x2 = n / HDR_MAX_GAIN
    if x2 > x1 + 2:
        dx = x2 - x1
        yt = math.sqrt(2.0)
        a = (yt - y1 - m1 * dx) / (dx * dx)
        b = m1 - 2.0 * a * x1
        c = y1 - a * x1 * x1 - b * x1
        m_end = 2.0 * a * x2 + b
        idx = np.arange(x1, 65536, dtype=np.float64)
        curve[x1:] = np.where(idx <= x2, a * idx * idx + b * idx + c, yt + m_end * (idx - x2))
    return (curve / HDR_MAX_GAIN).astype(np.float32)


def decode_x2d_bin(path: Path = DEFAULT_X2D_LOOK, dcp_hint: Path | None = None) -> dict:
    """Decode assets/x2d/hasselblad_x2d.bin and load Hasselblad 100-20-Coated6 Adobe Standard.dcp."""
    b = Path(path).read_bytes()
    if len(b) < 64 or b[:8] != b"X2DHNCS1":
        raise ValueError(f"Invalid X2D HNCS magic in {path}")
    at = 8
    ver, gw, gh, cb_s, cr_s, div_f, mat_max, tbl_max, k_std, k_old, k_rep, raw_len, z_len = struct.unpack_from("<IIIffffffffII", b, at)
    at += 52
    if ver != 1 or at + z_len != len(b):
        raise ValueError(f"Corrupt X2D asset header in {path}")
    raw = zlib.decompress(b[at:at + z_len])
    if len(raw) != raw_len:
        raise ValueError(f"Corrupt X2D compressed payload in {path}")

    p = 0
    cam_to_xyz = np.frombuffer(raw, "<f4", 9, p).astype(np.float64).reshape(3, 3).copy(); p += 36
    n_mat = struct.unpack_from("<I", raw, p)[0]; p += 4
    matrices = []
    for _ in range(n_mat):
        temp = float(struct.unpack_from("<f", raw, p)[0]); p += 4
        m = np.frombuffer(raw, "<f4", 9, p).astype(np.float64).reshape(3, 3).copy(); p += 36
        matrices.append((temp, m))
    n_tbl = struct.unpack_from("<I", raw, p)[0]; p += 4
    tbl_floats = gw * gh * 2
    tables = []
    for _ in range(n_tbl):
        temp = float(struct.unpack_from("<f", raw, p)[0]); p += 4
        t = np.frombuffer(raw, "<f4", tbl_floats, p).astype(np.float32).reshape(gh, gw, 2).copy(); p += tbl_floats * 4
        tables.append((temp, t))
    n_rep = struct.unpack_from("<I", raw, p)[0]; p += 4
    repro_tables = []
    for _ in range(n_rep):
        temp = float(struct.unpack_from("<f", raw, p)[0]); p += 4
        t = np.frombuffer(raw, "<f4", tbl_floats, p).astype(np.float32).reshape(gh, gw, 2).copy(); p += tbl_floats * 4
        repro_tables.append((temp, t))

    film_std = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0; p += 65536 * 2
    film_old = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0; p += 65536 * 2
    film_rep = np.frombuffer(raw, "<u2", 65536, p).astype(np.float64) / 65535.0; p += 65536 * 2
    lighten_grad = (np.frombuffer(raw, "<u2", 65536, p).astype(np.float32) / 65535.0).copy(); p += 65536 * 2
    if p != len(raw):
        raise ValueError(f"Trailing bytes in {path}")

    hdr_std = _build_hdr_filmcurve(film_std, False, False)
    hdr_old = _build_hdr_filmcurve(film_old, True, False)
    hdr_rep = _build_hdr_filmcurve(film_rep, False, True)
    adobe_profile = DcpProfile(find_adobe_standard(X2D_DCP, dcp_hint))

    return {
        "gw": gw, "gh": gh, "cb_start": cb_s, "cr_start": cr_s, "div_factor": div_f,
        "mat_max": mat_max, "tbl_max": tbl_max,
        "phocus_cam_to_xyz": cam_to_xyz,
        "matrices": matrices, "tables": tables, "repro_tables": repro_tables,
        "hdr_std": hdr_std, "hdr_old": hdr_old, "hdr_rep": hdr_rep,
        "lighten_grad": lighten_grad,
        "k_std": k_std, "k_old": k_old, "k_rep": k_rep,
        "adobe_profile": adobe_profile,
    }


def _interp_anchors(anchors: list[tuple[float, np.ndarray]], t: float) -> np.ndarray:
    if t <= anchors[0][0]:
        return anchors[0][1]
    if t >= anchors[-1][0]:
        return anchors[-1][1]
    for (t0, v0), (t1, v1) in zip(anchors, anchors[1:]):
        if t0 <= t <= t1:
            w = (t - t0) / (t1 - t0)
            return v0 * (1.0 - w) + v1 * w
    return anchors[-1][1]


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> float:
    """Scale mapping RealSensor 18% grey (ACR3 0.0941414 * 2^-src_base_ev) to 0.18 scene units."""
    src_base_ev = frame.raw_base_ev(raf_input_scale=True) + src.baseline_ev
    return float(2.0 ** (ev + src_base_ev) * (0.18 / ACR3_GREY_IN))


def solve_wb(src: DcpProfile, src_neutral: np.ndarray, look_data: dict, wb_spec: str = "camera",
             wb_temp: float = 0.0, wb_tint: float = 0.0) -> dict:
    """Resolve scene illuminant (bridge), target Virtual X2D WB gain, and Phocus LUT CCT."""
    adobe = look_data["adobe_profile"]
    white_scene, cct_scene = src.white_of_neutral(src_neutral)
    mode, cct_in, duv_in = parse_wb_cct_duv(wb_spec)
    if mode == "camera":
        w_target = white_scene
        label = "camera"
    else:
        w_target = white_xyz_from_cct_duv(cct_in, duv_in)
        label = f"{int(round(cct_in))}K" if abs(duv_in) < 1e-6 else f"{int(round(cct_in))}K,{duv_in:+.4f}"

    wb_temp = float(np.clip(wb_temp, -800.0, 800.0))
    wb_tint = float(np.clip(wb_tint, -50.0, 50.0))
    if wb_temp != 0.0 or wb_tint != 0.0:
        t0, ti0 = xyz_to_temp_tint_robertson(w_target)
        t_new = float(np.clip(t0 + wb_temp, 1667.0, 20000.0))
        ti_new = ti0 - wb_tint * 0.0002
        w_target = temp_tint_to_xyz_robertson(t_new, ti_new)

    n_target, _ = adobe.neutral_of_white(w_target)
    gain_x2d = 1.0 / n_target
    n_ph = np.min(gain_x2d) / gain_x2d
    cct_phocus, tint_phocus = xyz_to_temp_tint_robertson(look_data["phocus_cam_to_xyz"] @ n_ph)
    return {
        "mode": label,
        "white_scene": white_scene,
        "cct_scene": float(cct_scene),
        "gain_x2d": gain_x2d,
        "cct_phocus": float(cct_phocus),
        "tint_phocus": float(tint_phocus),
    }


def _eval_1d_t(tbl: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    n = len(tbl)
    p = x.clamp(0.0, 1.0) * float(n - 1)
    i0 = torch.floor(p).long().clamp(0, n - 2)
    f = p - i0.to(torch.float32)
    return tbl[i0] * (1.0 - f) + tbl[i0 + 1] * f


def _fwd_lstar_t(x: torch.Tensor) -> torch.Tensor:
    lin = x * (24389.0 / 2700.0)
    pw = 1.16 * torch.pow(x.clamp_min(1e-12), 1.0 / 3.0) - 0.16
    return torch.where(x <= (216.0 / 24389.0), lin, pw)


def _inv_lstar_t(t: torch.Tensor) -> torch.Tensor:
    lin = t * (2700.0 / 24389.0)
    pw = ((t + 0.16) / 1.16) ** 3.0
    return torch.where(t <= 0.08, lin, pw)


def _rgb2hsl_t(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb.unbind(-1)
    mn = rgb.min(-1).values
    mx = rgb.max(-1).values
    l = 0.5 * (mx + mn)
    d = mx - mn
    achrom = (d <= 1e-12) | (l <= 1e-12) | (l >= 1.0 - 1e-12)
    sd = torch.where(achrom, 1.0, d)
    sl = torch.where(achrom, 0.5, l)
    s_raw = torch.where(sl <= 0.5, 0.5 * sd / sl, 0.5 * sd / (1.0 - sl).clamp_min(1e-12))
    s = torch.where(achrom, 0.0, s_raw.clamp(0.0, 1.0))
    h = torch.where(mx == r, 60.0 * (((g - b) / sd) % 6.0), torch.where(mx == g, 60.0 * ((b - r) / sd + 2.0), 60.0 * ((r - g) / sd + 4.0)))
    h = torch.where(achrom, 0.0, h % 360.0)
    return torch.stack([h, s, l], -1)


def _hsl2rgb_t(hsl: torch.Tensor) -> torch.Tensor:
    h, s, l = hsl.unbind(-1)
    q = torch.where(l <= 0.5, l * (1.0 + s), l + s - l * s)
    p = 2.0 * l - q
    hk = (h / 360.0) % 1.0

    def ch(t: torch.Tensor) -> torch.Tensor:
        u = t % 1.0
        return torch.where(u < 1.0 / 6.0, p + (q - p) * 6.0 * u,
                           torch.where(u < 0.5, q, torch.where(u < 2.0 / 3.0, p + (q - p) * 6.0 * (2.0 / 3.0 - u), p)))

    out = torch.stack([ch(hk + 1.0 / 3.0), ch(hk), ch(hk - 1.0 / 3.0)], -1)
    return torch.where((s <= 1e-12).unsqueeze(-1), l.unsqueeze(-1), out)


def _contrast_s6_t(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x < 0.5, 2.0 * x * x - x,
                       torch.where(x < 0.9267767, 3.0 * x - 2.0 * x * x - 1.0,
                                   torch.where(x < 1.103553, 2.0 * x * x - (3.0 + math.sqrt(2.0)) * x + 2.43566, 0.0)))


def _apply_hs_t(rgb_hdr_norm: torch.Tensor, strength: float = 50.0, desat: float = 50.0) -> torch.Tensor:
    x1, x2 = 0.0083466849774929425, 0.0203
    y2 = (2.0 ** 0.6) * x2
    p_a = (y2 - x1 - 0.01195331502250706) / 0.00014288174002729295
    p_b = 1.0 - 2.0 * p_a * x1
    p_c = x1 - p_a * x1 * x1 - p_b * x1
    c0 = 0.020284740745262004
    xmm4 = p_a * c0 * c0 + p_b * c0 + p_c
    l_a = (y2 - xmm4) / 1.5259254737998162e-05
    l_b = xmm4 - l_a * c0
    ph_a = ((1.0 - y2) - 0.9797 * l_a) / 0.95981209
    ph_b = l_a - 2.0 * ph_a * x2
    ph_c = y2 - ph_a * x2 * x2 - ph_b * x2
    sb = strength * (strength * 4.5e-5 + 0.01)
    asf = 1.0 - sb
    sat_b = desat / 100.0
    x = rgb_hdr_norm.clamp(0.0, 1.0)
    res_p = p_a * x * x + p_b * x + p_c
    res_hi = (ph_a * x * x + ph_b * x + ph_c) if sb > 0.0 else (l_a * x + l_b)
    rgb_hs = torch.where(x < x1, x, torch.where(x < x2, res_p, res_hi)).clamp(0.0, 1.0)
    hi = _rgb2hsl_t(x)
    ho = _rgb2hsl_t(rgb_hs)
    a = ho[..., 1] - hi[..., 1]
    b = hi[..., 1] - 0.5 * a * asf
    s_new = (a * sat_b + b).clamp(0.0, 1.0)
    l_new = (1.0 - sb) * hi[..., 2] + sb * ho[..., 2]
    return _hsl2rgb_t(torch.stack([hi[..., 0], s_new, l_new], -1))


def _pull_p3_gamut_t(rgb: torch.Tensor, p3_luma_t: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    y = (rgb * p3_luma_t).sum(-1, keepdim=True)
    mn = rgb.min(-1, keepdim=True).values
    neg_scale = torch.where(mn < 0.0, y / (y - mn).clamp_min(1e-12), 1.0)
    rgb = y + (rgb - y) * neg_scale
    mx = rgb.max(-1, keepdim=True).values
    hi_scale = torch.where(mx > max_val, (max_val - y).clamp_min(0.0) / (mx - y).clamp_min(1e-12), 1.0)
    rgb = y + (rgb - y) * hi_scale
    rgb = torch.where(y <= 0.0, 0.0, torch.where(y >= max_val, max_val, rgb))
    return rgb.clamp(0.0, max_val)


def _hlg_oetf_t(e: torch.Tensor) -> torch.Tensor:
    e = e.clamp_min(0.0)
    return torch.where(e <= 1.0 / 12.0, torch.sqrt(3.0 * e), HLG_A * torch.log((12.0 * e - HLG_B).clamp_min(1e-12)) + HLG_C)


def _colormap_t(hass: torch.Tensor, tbl_t: torch.Tensor, rgb_to_ycc_t: torch.Tensor, ycc_to_rgb_t: torch.Tensor,
                gw: int, gh: int, cb_start: float, cr_start: float, div_factor: float) -> torch.Tensor:
    """2D Hasselblad YCbCr colour map + CColorCorrect near-neutral & shadow desaturation."""
    rgb = hass.clamp(0.0, HDR_MAX_GAIN)
    ycc = rgb @ rgb_to_ycc_t.T
    y = ycc[..., 0]
    ok = y > 1e-6
    safe_y = torch.where(ok, y, 1.0)
    px = (div_factor * ycc[..., 1] / safe_y - cb_start).clamp(0.0, float(gw - 1))
    py = (div_factor * ycc[..., 2] / safe_y - cr_start).clamp(0.0, float(gh - 1))
    x0 = torch.floor(px).long().clamp(0, gw - 2)
    y0 = torch.floor(py).long().clamp(0, gh - 2)
    fx = (px - x0.to(torch.float32)).unsqueeze(-1)
    fy = (py - y0.to(torch.float32)).unsqueeze(-1)
    r0 = tbl_t[y0, x0] * (1.0 - fx) + tbl_t[y0, x0 + 1] * fx
    r1 = tbl_t[y0 + 1, x0] * (1.0 - fx) + tbl_t[y0 + 1, x0 + 1] * fx
    mapped = r0 * (1.0 - fy) + r1 * fy

    mean = rgb.mean(-1)
    sat = torch.where(mean > 1e-12, (rgb - mean.unsqueeze(-1)).abs().max(-1).values / mean.clamp_min(1e-12), 0.0)
    gray_w = torch.where(sat < CC_GRAY_HIGH, (sat - CC_GRAY_LOW) / (CC_GRAY_HIGH - CC_GRAY_LOW), 1.0)
    t_dark = (1.0 - y / CC_DARK_LUMA_LIMIT).clamp_min(0.0)
    dark_w = 1.0 - CC_DARK_DROP * t_dark * t_dark
    w = torch.minimum(gray_w, dark_w).clamp_min(0.0)
    chroma = mapped * ((y * w).unsqueeze(-1) / div_factor)
    out = torch.cat([y.unsqueeze(-1), chroma], -1) @ ycc_to_rgb_t.T
    return torch.where(ok.unsqueeze(-1), out, rgb).clamp(0.0, HDR_MAX_GAIN)


def render(cam_rgb: np.ndarray, src: DcpProfile, look_data: dict, wb_state: dict, k_scene: float, *,
           look_name: str = "standard", apply_hs: bool | None = None, display: str = "sdr",
           use_hsm: bool = True, out_space: str = "p3", device: str = "auto",
           chunk_pixels: int = 8_000_000) -> np.ndarray:
    """Render RealSensor RAW -> Virtual X2D II 100C sensor -> HNCS -> Display P3 SDR or HLG HDR."""
    if look_name not in LOOKS:
        raise ValueError(f"x2d: --look must be one of {', '.join(LOOKS)}, got '{look_name}'")
    dev = resolve_device(device)
    cct = wb_state["cct_phocus"]
    ttab = float(int(np.clip(cct, 2000.0, look_data["tbl_max"])))
    tmat = float(np.clip(cct, 2000.0, look_data["mat_max"]))

    is_repro = look_name == "reproduction"
    tables_src = look_data["repro_tables"] if is_repro else look_data["tables"]
    tbl_np = _interp_anchors(tables_src, ttab)
    mat_phocus = _interp_anchors(look_data["matrices"], tmat)
    cam_to_hass = XYZ_D50_TO_HASS @ mat_phocus

    k_eng = look_data["k_old"] if look_name == "old_standard" else (look_data["k_rep"] if is_repro else look_data["k_std"])
    hdr_film_np = look_data["hdr_old"] if look_name == "old_standard" else (look_data["hdr_rep"] if is_repro else look_data["hdr_std"])
    sat_scale = 1.10 if look_name == "saturated" else 1.0
    contrast = 0.20 if look_name == "extra_contrast" else 0.0
    gamma = 1.20 if look_name == "extra_contrast" else 1.0
    gradation_np = look_data["lighten_grad"] if look_name == "lighten" else None
    use_hs = (not is_repro) if apply_hs is None else bool(apply_hs)

    bridge = DualDcpBridge(src, look_data["adobe_profile"], wb_state["white_scene"], k_scene, use_hsm, dev)
    x2d_scale_np = wb_state["gain_x2d"] * (GREY_SCENE / 0.18 * k_eng)
    post_t = as_t(cam_to_hass @ np.diag(x2d_scale_np), dev).T.contiguous()
    tbl_t = as_t(tbl_np, dev)
    hdr_film_t = as_t(hdr_film_np, dev)
    grad_t = as_t(gradation_np, dev) if gradation_np is not None else None
    rgb_to_ycc_t = as_t(RGB_TO_YCC, dev)
    ycc_to_rgb_t = as_t(YCC_TO_RGB, dev)
    hass_to_p3_t = as_t(HASS_TO_P3, dev).T.contiguous()
    p3_luma_t = as_t(P3_LUMA, dev)
    p3_to_srgb_t = as_t(P3_TO_SRGB, dev).T.contiguous()
    gw, gh = look_data["gw"], look_data["gh"]
    cb_s, cr_s, div_f = look_data["cb_start"], look_data["cr_start"], look_data["div_factor"]

    def fn(c: torch.Tensor) -> torch.Tensor:
        x2d_raw = torch.clamp(bridge(c), min=0.0)
        hass = _colormap_t(x2d_raw @ post_t, tbl_t, rgb_to_ycc_t, ycc_to_rgb_t, gw, gh, cb_s, cr_s, div_f)
        hdr_norm = _eval_1d_t(hdr_film_t, hass / HDR_MAX_GAIN)
        perc = (_fwd_lstar_t(hdr_norm * HDR_MAX_GAIN) / HDR_RGB_LIMIT).clamp(0.0, 1.0)
        if grad_t is not None or gamma != 1.0 or contrast != 0.0:
            x_sc = (perc * HDR_RGB_LIMIT).clamp(0.0, HDR_RGB_LIMIT)
            if grad_t is not None:
                y_sc = torch.where(x_sc <= 1.0, _eval_1d_t(grad_t, x_sc), x_sc)
            else:
                g = torch.pow(x_sc.clamp_min(0.0), 1.0 / gamma)
                y_sc = g + 0.5 * contrast * _contrast_s6_t(g)
            curved = (y_sc / HDR_RGB_LIMIT).clamp(0.0, 1.0)
            hb = _rgb2hsl_t(perc)
            hc = _rgb2hsl_t(curved)
            perc = _hsl2rgb_t(torch.stack([hb[..., 0], hc[..., 1], hc[..., 2]], -1))
        if sat_scale != 1.0:
            hsl = _rgb2hsl_t(perc)
            hsl = torch.stack([hsl[..., 0], (hsl[..., 1] * sat_scale).clamp(0.0, 1.0), hsl[..., 2]], -1)
            perc = _hsl2rgb_t(hsl)
        lin_hdr = _inv_lstar_t(perc * HDR_RGB_LIMIT) / HDR_MAX_GAIN
        if use_hs:
            lin_hdr = _apply_hs_t(lin_hdr)
        p3_hdr = (lin_hdr * HDR_MAX_GAIN) @ hass_to_p3_t
        if display == "hdr":
            return _hlg_oetf_t(_pull_p3_gamut_t(p3_hdr, p3_luma_t, HNCS_HDR_PEAK) / HNCS_HDR_PEAK)
        y = (p3_hdr * p3_luma_t).sum(-1, keepdim=True)
        mn = p3_hdr.min(-1, keepdim=True).values
        neg_s = torch.where(mn < 0.0, y / (y - mn).clamp_min(1e-12), 1.0)
        p3_pos = y + (p3_hdr - y) * neg_s
        u = (y - 0.35).clamp_min(0.0)
        r = 1.0 - 0.35
        y2 = torch.where(y <= 0.35, y.clamp_min(0.0), 0.35 + r * (u / (u + r)))
        p3_lin = _pull_p3_gamut_t(torch.where(y > 0.0, p3_pos * (y2 / y.clamp_min(1e-12)), 0.0), p3_luma_t, 1.0)
        if out_space == "p3":
            return srgb_oetf_t(p3_lin)
        lin_srgb = torch.clamp(p3_lin @ p3_to_srgb_t, 0.0, 1.0)
        return encode_from_srgb_t(srgb_oetf_t(lin_srgb), out_space, dev)

    return map_pixels(cam_rgb, fn, dev, chunk_pixels)
