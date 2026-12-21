"""Nikon Z8 colour engine via Dual-DCP bridge and Picture Controls (.NP3)."""
from pathlib import Path
import struct
import zlib

import numpy as np
import torch

from ..core.bridge import DualDcpBridge
from ..core.color import ACR3_GREY_IN, parse_wb_cct_duv, white_xyz_from_cct_duv
from ..core.dcp import DcpProfile, find_adobe_standard
from ..core.gpu import as_t, map_pixels, resolve_device
from ..core.output import encode_from_adobe_t
from ..core.raw import RawFrame, scene_exposure
from .nikonz8_np3 import COLOR_MIXER_CHANNELS, NikonPictureControlParams, load_np3

Z8_DCP = "NIKON Z 8 Adobe Standard.dcp"
DEFAULT_Z8_LOOK = Path(__file__).resolve().parents[2] / "assets" / "nikonz8" / "nikon_z8.bin"

# Built-in Picture Control IDs (pc_base, creative_pc_id)
BUILTIN_PCS: dict[str, tuple[int, int]] = {
    "standard": (1, -1),
    "neutral": (2, -1),
    "vivid": (7, -1),
    "monochrome": (8, -1),
    "portrait": (5, -1),
    "landscape": (6, -1),
    "flat": (3, -1),
    "rich_tone_portrait": (14, -1),
    "deep_tone_monochrome": (9, -1),
    "flat_monochrome": (10, -1),
    "flexible": (12, -1),
}

CREATIVE_PCS: dict[str, tuple[int, int]] = {
    name: (1, 15 + idx)
    for idx, name in enumerate([
        "dream", "morning", "pop", "sunday", "somber",
        "dramatic", "silence", "bleach", "melancholic", "pure",
        "denim", "toy", "sepia", "blue", "red",
        "pink", "charcoal", "graphite", "binary", "carbon",
    ])
}

ALL_PCS: dict[str, tuple[int, int]] = {**BUILTIN_PCS, **CREATIVE_PCS}


def load_z8_look(path: Path = DEFAULT_Z8_LOOK, dcp_hint: Path | None = None) -> dict:
    """Decode assets/nikonz8/nikon_z8.bin and load NIKON Z 8 Adobe Standard.dcp."""
    raw_bytes = Path(path).read_bytes()
    if len(raw_bytes) < 24 or raw_bytes[:8] != b"NKZ8KAIJ":
        raise ValueError(f"Invalid Nikon Z8 asset magic in {path}")
    _, ver, model_id, raw_len, comp_len = struct.unpack_from("<8sIIII", raw_bytes, 0)
    if ver != 2 or model_id != 0x42F or 24 + comp_len != len(raw_bytes):
        raise ValueError(f"Corrupt Nikon Z8 asset header in {path}")
    payload = zlib.decompress(raw_bytes[24:24 + comp_len])
    if len(payload) != raw_len:
        raise ValueError(f"Corrupt Nikon Z8 asset payload in {path}")
    lut1_pts = np.frombuffer(payload[:229 * 4], dtype="<u4").astype(np.float64).copy()
    coef = payload[229 * 4:]
    adobe_profile = DcpProfile(find_adobe_standard(Z8_DCP, dcp_hint))
    return {"lut1_pts": lut1_pts, "coef": coef, "adobe_profile": adobe_profile}


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> float:
    """Scale mapping RealSensor 18% grey to 0.18 scene units."""
    return scene_exposure(frame, src.baseline_ev, ev)


def solve_wb(src: DcpProfile, src_neutral: np.ndarray, look_data: dict, wb_spec: str = "camera") -> dict:
    """Resolve scene illuminant (bridge) and target Virtual Z8 WB gain."""
    adobe = look_data["adobe_profile"]
    white_scene, cct_scene = src.white_of_neutral(src_neutral)
    mode, cct_in, duv_in = parse_wb_cct_duv(wb_spec)
    if mode == "camera":
        w_target = white_scene
        label = "camera"
    else:
        w_target = white_xyz_from_cct_duv(cct_in, duv_in)
        label = f"{int(round(cct_in))}K" if abs(duv_in) < 1e-6 else f"{int(round(cct_in))}K,{duv_in:+.4f}"
    n_target, _ = adobe.neutral_of_white(w_target)
    gain_z8 = 1.0 / n_target
    return {
        "mode": label,
        "white_scene": white_scene,
        "cct_scene": float(cct_scene),
        "gain_z8": gain_z8,
    }


def _round_sym_div_np(x: np.ndarray | int, shift: int):
    half = 1 << (shift - 1)
    if isinstance(x, np.ndarray):
        adj = np.where(x < 0, x - half, x + half)
        return np.trunc(adj / (1 << shift)).astype(np.int64)
    return int((x - half) / (1 << shift)) if x < 0 else int((x + half) / (1 << shift))


def _round_div_denom(num: np.ndarray | int, denom: int):
    half = denom // 2
    if isinstance(num, np.ndarray):
        adj = np.where(num < 0, num - half, num + half)
        return np.trunc(adj / denom).astype(np.int64)
    return int((num - half) / denom) if num < 0 else int((num + half) / denom)


# Sector lookup table: 4 quadrants x 8 sub-sectors -> (s0, s1)
_CPXS_SECTOR_MAP: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 16),
    (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, 23), (23, 24),
    (8, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31), (31, 24),
]

# Per-PC table slots for all 31 Picture Controls:
# (yg_y, yg_c, cpxs_m, cpxs_curve, ycg, cgdy, cc2, cmp_min, cmp_max, lut3_idx, m1_mon, m2_mon, use_ph, blend_std)
# lut3_idx: -1 = identity, >=0 = creative LUT3 index
_PC_TABLE_SPEC: dict[str, tuple] = {
    # Built-in color (7)
    "standard":             (2,  2,  2,  2,  2,  2,  2,  600, 3900, -1, False, False, True,  False),
    "neutral":              (3,  5,  5,  5,  5,  5,  5,    0, 4095, -1, False, False, True,  False),
    "vivid":                (6,  6,  6,  6,  6,  6,  6,  100, 3800, -1, False, False, True,  False),
    "portrait":             (7,  7,  7,  7,  7,  7,  7,  300, 3900, -1, False, False, True,  False),
    "landscape":            (8,  8,  8,  8,  8,  8,  8,  100, 3800, -1, False, False, True,  False),
    "flat":                 (9,  9,  9,  9,  9,  9,  9,    0, 4095, -1, False, False, True,  False),
    "rich_tone_portrait":   (11, 11, 11, 11, 11, 11, 11, 600, 3900, -1, False, False, True,  False),
    # Built-in monochrome (3) — deep_tone_monochrome keeps color M1
    "monochrome":           (10, 10, 10, 10, 10, 10, 10,   0, 4095, -1, True,  False, False, False),
    "flat_monochrome":      (12, 10, 10, 12, 10, 10, 10,   0, 4095, -1, True,  False, False, False),
    "deep_tone_monochrome": (13, 10, 13, 13, 10, 10, 10,   0, 4095, -1, False, False, False, False),
    # Flexible Color (1) — uses FLAT (slot 9) curves/YCGAM/CALCGAMUT/CC2 and raw slot 14 matrix
    "flexible":             (14,  0, 14,  9,  9,  9,  9,   0, 4095, -1, False, False, False, False),
    # Creative color (12) — share Standard PK/PY/PG/PH/CC/CY/YC/CH/YYC/CALCGAMUT (slot 2)
    "dream":                (15, 15, 15,  2, 15,  2, 15, 600, 3600,  0, False, False, True,  False),
    "morning":              (15, 16, 16,  2, 16,  2, 16, 600, 3600,  1, False, False, True,  False),
    "pop":                  (17, 17, 17,  2, 17,  2, 17, 600, 4000, -1, False, False, True,  False),
    "sunday":               (18, 18, 18,  2, 18,  2, 18, 600, 4000, -1, False, False, True,  False),
    "somber":               (19, 19, 19,  2, 19,  2, 19, 600, 3600, -1, False, False, True,  False),
    "dramatic":             (20, 20, 20,  2, 20,  2, 20, 600, 3600, -1, False, False, True,  False),
    "silence":              (21, 21, 21,  2, 21,  2, 21, 600, 3600,  6, False, False, True,  False),
    "bleach":               (22, 22, 22,  2, 22,  2, 22, 600, 3600,  7, False, False, True,  False),
    "melancholic":          (23, 23, 23,  2, 23,  2, 23, 600, 3600,  8, False, False, True,  False),
    "pure":                 (24, 24, 24,  2, 24,  2, 24, 600, 3600,  9, False, False, True,  False),
    "denim":                (25, 25, 25,  2, 25,  2, 25, 600, 3600, 10, False, False, True,  False),
    "toy":                  (26, 26, 26,  2, 26,  2, 26, 600, 3600, 11, False, False, True,  False),
    # Creative 50/50 blends with Standard (4) — PX_ALPHA=1024/2048, YGAM_ALPHA=128/256
    "sepia":                ( 2, 27, 27,  2, 27,  2, 27, 600, 3750, 12, True,  True,  True,  True),
    "blue":                 ( 2, 28, 28,  2, 28,  2, 28, 600, 3750, 13, True,  True,  True,  True),
    "red":                  ( 2, 28, 29,  2, 29,  2, 29, 600, 3750, 14, True,  True,  True,  True),
    "pink":                 ( 2, 28, 30,  2, 30,  2, 30, 600, 3750, 15, True,  True,  True,  True),
    # Creative monochrome (4)
    "charcoal":             (31, 28, 10,  2, 31,  2, 31,   0, 4095, 16, True,  True,  True,  False),
    "graphite":             (32, 28, 10,  2, 31,  2, 32,   0, 4095, 16, True,  True,  True,  False),
    "binary":               (33,  0, 10,  2, 31,  2, 33,   0, 4095, 16, True,  True,  True,  False),
    "carbon":               (34, 28, 10,  2, 31,  2, 34,   0, 4095, 16, True,  True,  True,  False),
}

# Nikon Z8 linear output domain: 2 * (16383 - 1008) = 30750
_Z8_WBCLP_SCALE = 30750.0

# Sector modulation curve input shifts: multipliers are 1 << st
_CPXS_ST_MUL: tuple[int, ...] = tuple(1 << s for s in (1, 2, 2, 1, 2, 0, 0, 2, 2, 3, 0, 2))


def _remap_ygam_257(tbl: np.ndarray, xmap: np.ndarray) -> np.ndarray:
    """Apply x-axis remap to a 257-entry luminance gamma table."""
    i0 = np.clip(xmap >> 4, 0, 255)
    f = xmap & 0xF
    v0 = tbl[i0]
    v1 = tbl[np.minimum(i0 + 1, 256)]
    return (v0 + (((v1 - v0) * f + 8) >> 4)).astype(np.float32)


def _rdiv_half_away(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Integer midpoint (a + b) / 2 rounded half-away-from-zero."""
    s = a + b
    return np.trunc(np.where(s < 0, s - 1, s + 1) / 2.0).astype(np.int64)


def _build_cpxs_base_tables(coef: bytes, slot: int, apply_camera_m: bool = True) -> dict[str, np.ndarray]:
    """Build per-PC sector matrix tables from the packed coefficient block.

    For non-Flexible PCs, left-multiply the slot matrix by the camera base block and shift >> 8.
    For Flexible Color (pc_id == 12), read the raw slot matrix directly.
    """
    sb = 0x22460 + slot * 0x180
    names = ("pa", "pb", "pc", "pd", "pe", "pf")
    slot_t = {k: np.array(struct.unpack_from("<32h", coef, sb + i * 0x40), dtype=np.int64) for i, k in enumerate(names)}
    if not apply_camera_m:
        return slot_t
    cam_t = {k: np.array(struct.unpack_from("<32h", coef, 0x65392 + i * 0x40), dtype=np.int64) for i, k in enumerate(names)}
    diag = 256
    return {
        "pa": _round_sym_div_np(slot_t["pa"] * cam_t["pa"] + slot_t["pb"] * cam_t["pc"], 8),
        "pb": _round_sym_div_np(slot_t["pa"] * cam_t["pb"] + slot_t["pb"] * cam_t["pd"], 8),
        "pc": _round_sym_div_np(slot_t["pc"] * cam_t["pa"] + slot_t["pd"] * cam_t["pc"], 8),
        "pd": _round_sym_div_np(slot_t["pc"] * cam_t["pb"] + slot_t["pd"] * cam_t["pd"], 8),
        "pe": _round_sym_div_np(diag * cam_t["pe"] + slot_t["pe"] * cam_t["pa"] + slot_t["pf"] * cam_t["pc"], 8),
        "pf": _round_sym_div_np(diag * cam_t["pf"] + slot_t["pe"] * cam_t["pb"] + slot_t["pf"] * cam_t["pd"], 8),
    }


def _spec_for_pc(pc_key: str) -> tuple:
    return _PC_TABLE_SPEC.get(pc_key, _PC_TABLE_SPEC["standard"])


def _round_sym_div_t(x: torch.Tensor, shift: int) -> torch.Tensor:
    half = float(1 << (shift - 1))
    return torch.trunc(torch.where(x < 0.0, x - half, x + half) / float(1 << shift))


def _build_z8_tables(look_data: dict, pc_id: int, creative_pc_id: int,
                        color_space: int = 0, sat_idx: int = 12, *,
                        pc_key: str = "standard", flex_sat: int | None = None,
                        m1_cam_q14: np.ndarray | None = None) -> dict:
    """Extract fixed-point tables for a Picture Control."""
    coef = look_data["coef"]
    pts = look_data["lut1_pts"]
    (yg_y_slot, yg_c_slot, cm_slot, curve_slot, ycg_slot, cgdy_slot, cc2_slot,
     cmp_minofs, cmp_maxofs, lut3_idx, m1_mon, m2_mon, use_ph, blend_std) = _spec_for_pc(pc_key)

    m1_nmclip = float(struct.unpack_from("<H", coef, 0x1ECA0)[0])
    # Optional m1_cam_q14 applies a per-camera Q14 adjustment (defaults to identity).
    cam_m = np.array([struct.unpack_from("<h", coef, 0x1ED68 + i * 8 + 2)[0] for i in range(9)], dtype=np.int64).reshape(3, 3)
    m1_std_i = _round_sym_div_np(cam_m @ np.array(struct.unpack_from("<9h", coef, 0x1ECA2), dtype=np.int64).reshape(3, 3), 10)
    if m1_cam_q14 is not None:
        m1_std_i = _round_sym_div_np(m1_std_i @ np.asarray(m1_cam_q14, dtype=np.int64), 14)
    if m1_mon:
        m1_mon_i = _round_sym_div_np(cam_m @ np.array(struct.unpack_from("<9h", coef, 0x1ECB4), dtype=np.int64).reshape(3, 3), 10)
        if m1_cam_q14 is not None:
            m1_mon_i = _round_sym_div_np(m1_mon_i @ np.asarray(m1_cam_q14, dtype=np.int64), 14)
        m1_i = _rdiv_half_away(m1_std_i, m1_mon_i) if blend_std else m1_mon_i
    else:
        m1_i = m1_std_i
    m1 = m1_i.astype(np.float32) / 1024.0

    # When lut_idx == 0, select the base 1D tone table (col 2 for pc_id==12, col 0 otherwise).
    x_grid = np.arange(65536, dtype=np.float64)
    t63 = np.array(struct.unpack_from(f"<{229 * 3}H", coef, 0x63F84), dtype=np.float64).reshape(229, 3)
    col = 2 if pc_id == 12 else 0
    lut1_1d = np.interp(x_grid, pts, t63[:, col]).astype(np.float32)
    lut1_table = np.stack([lut1_1d, lut1_1d, lut1_1d], axis=-1)

    lin_l3 = np.array(struct.unpack_from("<65H", coef, 0x1FD1C), dtype=np.int64)
    if lut3_idx >= 0:
        off = 0x1FD9E + lut3_idx * 0x186
        cr = np.array(struct.unpack_from("<65H", coef, off), dtype=np.int64)
        cg = np.array(struct.unpack_from("<65H", coef, off + 130), dtype=np.int64)
        cb = np.array(struct.unpack_from("<65H", coef, off + 260), dtype=np.int64)
        if blend_std:
            cr, cg, cb = (lin_l3 + cr + 1) >> 1, (lin_l3 + cg + 1) >> 1, (lin_l3 + cb + 1) >> 1
        lut3 = np.stack([cr, cg, cb], axis=-1).astype(np.float32)
    else:
        lut3 = np.stack([lin_l3, lin_l3, lin_l3], axis=-1).astype(np.float32)

    m2_all = np.array(struct.unpack_from("<27h", coef, 0x6535C), dtype=np.int64).reshape(9, 3)
    m2_std = m2_all[:, color_space].reshape(3, 3).copy()
    if m2_mon:
        m2_alt = np.array(struct.unpack_from("<9h", coef, 0x21C24), dtype=np.int64).reshape(3, 3)
        m2 = _rdiv_half_away(m2_std, m2_alt) if blend_std else m2_alt
    else:
        m2 = m2_std
    if pc_id == 12 and flex_sat is not None:
        sat_s = int(np.clip(flex_sat, -100, 100))
        sat_scale = int(struct.unpack_from("<h", coef, 0x68370 + sat_s * 2)[0])
    else:
        sat_scale = int(struct.unpack_from("<H", coef, 0x21C36 + (yg_y_slot * 0x19 + sat_idx) * 2)[0])
    m2[1:, :] = _round_sym_div_np(m2[1:, :] * sat_scale, 10)

    xmap_ygam = np.array(struct.unpack_from("<257H", coef, 0x6180E), dtype=np.int64)

    def _load_yg(base_off: int, slot: int) -> np.ndarray:
        raw = np.frombuffer(coef[base_off + slot * 0x606 : base_off + (slot + 1) * 0x606], dtype="<u2").reshape(257, 3)[:, 0].astype(np.int64)
        return _remap_ygam_257(raw, xmap_ygam)

    ygam_y = _load_yg(0x3BDB6, yg_y_slot)
    ygam_c = _load_yg(0x4A29A, yg_c_slot)
    if blend_std:
        ygam_c = (((ygam_c.astype(np.int64) + _load_yg(0x4A29A, 2).astype(np.int64) + 1) >> 1)).astype(np.float32)

    p_base = 0x25D60 + curve_slot * 0x240
    c_base = 0x285E0 + curve_slot * 0x252
    ycgam_raw = np.array(struct.unpack_from("<65H", coef, 0x30F78 + ycg_slot * 0x82), dtype=np.int64)
    if blend_std:
        ycgam_std = np.array(struct.unpack_from("<65H", coef, 0x30F78 + 2 * 0x82), dtype=np.int64)
        ycgam_raw = (ycgam_raw + ycgam_std + 1) >> 1
    cg_dy_off = 0x30AF8 + cgdy_slot * 0x40

    def _p32(idx: int) -> np.ndarray:
        return np.array(struct.unpack_from("<32h", coef, p_base + idx * 0x40), dtype=np.float32)

    def _c33(idx: int) -> np.ndarray:
        return np.array(struct.unpack_from("<33H", coef, c_base + idx * 0x42), dtype=np.float32)

    pk0, pk1 = _p32(0), _p32(1)
    py0, py1 = _p32(2), _p32(3)
    pg0, pg1 = _p32(4), _p32(5)
    ph0 = _p32(6) if use_ph else np.zeros(32, dtype=np.float32)
    ph1 = _p32(7) if use_ph else np.zeros(32, dtype=np.float32)
    pyy = _p32(8)
    cc10, cc11 = _c33(0), _c33(1)
    cy10, cy11 = _c33(2), _c33(3)
    yc10, yc11 = _c33(4), _c33(5)
    ch10, ch11 = _c33(6), _c33(7)
    yyc = _c33(8)
    yy = np.array(struct.unpack_from("<65h", coef, 0x2AFA4 + curve_slot * 0x82), dtype=np.float32)

    cpxs_m = _build_cpxs_base_tables(coef, cm_slot, apply_camera_m=(pc_id != 12))
    if blend_std:
        # Blend with the standard pre-baked table for 50/50 creative mixes.
        names = ("pa", "pb", "pc", "pd", "pe", "pf")
        std_t2 = {k: np.array(struct.unpack_from("<32h", coef, 0x65692 + i * 0x40), dtype=np.int64) for i, k in enumerate(names)}
        cpxs_m = {k: _rdiv_half_away(cpxs_m[k], std_t2[k]) for k in names}

    cc2_raw = np.array(struct.unpack_from("<33H", coef, 0x2CC60 + cc2_slot * 0x42), dtype=np.int64)
    if blend_std:
        cc2_std = np.array(struct.unpack_from("<33H", coef, 0x2CC60 + 2 * 0x42), dtype=np.int64)
        cc2_raw = (cc2_raw + cc2_std + 1) >> 1
    elif pc_id == 12 and sat_idx != 12:
        # Chroma delta table modulated by (sat_idx - 12) / 12.
        d_sat = sat_idx - 12
        side_off = 0 if d_sat <= 0 else 0x42
        delta_t = np.array(struct.unpack_from("<33H", coef, 0x2B8C8 + cc2_slot * 0x84 + side_off), dtype=np.int64)
        num = (delta_t - 256) * abs(d_sat)
        cc2_raw = cc2_raw + np.trunc(np.where(num < 0, num - 6, num + 6) / 12.0).astype(np.int64)

    # Blend monochrome YCC matrix with identity
    # using signed truncation toward zero (a=256 for creative mono, a=128 for 50/50 blends, 0 otherwise).
    ym_id = np.array(struct.unpack_from("<9h", coef, 0x3080A), dtype=np.int64).reshape(3, 3)
    if m2_mon:
        ym_mono = np.array(struct.unpack_from("<9h", coef, 0x3081C), dtype=np.int64).reshape(3, 3)
        ym_a = 128 if blend_std else 256
        yccmat_i = np.trunc((ym_mono * ym_a + ym_id * (256 - ym_a)) / 256.0).astype(np.int64)
    else:
        yccmat_i = ym_id

    return {
        "m1": m1,
        "m1_nmclip": m1_nmclip,
        "lut1": lut1_table,
        "lut3": lut3,
        "m2": (m2.astype(np.float32) / 512.0),
        "m2_i": m2.astype(np.float32),
        "yccmat_i": yccmat_i.astype(np.float32),
        "yccmat_active": bool(m2_mon),
        "cpxs_pa": (cpxs_m["pa"].astype(np.float32) / 256.0),
        "cpxs_pb": (cpxs_m["pb"].astype(np.float32) / 256.0),
        "cpxs_pc": (cpxs_m["pc"].astype(np.float32) / 256.0),
        "cpxs_pd": (cpxs_m["pd"].astype(np.float32) / 256.0),
        # pe/pf are scaled by 1/256 after the >>2 / >>8 fixed-point path.
        "cpxs_pe": (cpxs_m["pe"].astype(np.float32) / 256.0),
        "cpxs_pf": (cpxs_m["pf"].astype(np.float32) / 256.0),
        "cpxs_pk0": pk0, "cpxs_pk1": pk1,
        "cpxs_py0": py0, "cpxs_py1": py1,
        "cpxs_pg0": pg0, "cpxs_pg1": pg1,
        "cpxs_ph0": ph0, "cpxs_ph1": ph1,
        "cpxs_pyy": pyy,
        "cpxs_pyc": np.zeros(32, dtype=np.float32),
        "cpxs_cg_dy": np.array(struct.unpack_from("<32H", coef, cg_dy_off), dtype=np.float32),
        "cpxs_cc10": cc10, "cpxs_cc11": cc11,
        "cpxs_cy10": cy10, "cpxs_cy11": cy11,
        "cpxs_yc10": yc10, "cpxs_yc11": yc11,
        "cpxs_ch10": ch10, "cpxs_ch11": ch11,
        "cpxs_yyc": yyc,
        "cpxs_cc2": cc2_raw.astype(np.float32),
        "cpxs_yy": yy,
        "cpxs_ch_c": (np.array(struct.unpack_from("<33H", coef, 0x2D62C), dtype=np.float32) / 1024.0),
        "cpxs_ch_s": (np.array(struct.unpack_from("<33h", coef, 0x2D66E), dtype=np.float32) / 1024.0),
        "cpxs_yccc2": np.array([struct.unpack_from("<H", coef, 0x658D2 + i * 6 + color_space * 2)[0] for i in range(33)], dtype=np.float32),
        "cpxs_yccy2": np.array([struct.unpack_from("<H", coef, 0x65998 + i * 6 + color_space * 2)[0] for i in range(33)], dtype=np.float32),
        "ycgam": (ycgam_raw.astype(np.float32) / 1024.0),
        "ygam_y": (ygam_y / 4096.0),
        "ygam_c": (ygam_c / 4096.0),
        "cmp1": (np.array(struct.unpack_from("<65H", coef, 0x63C4A), dtype=np.float32) / 2048.0),
        "cmp2": (np.array(struct.unpack_from("<65H", coef, 0x63CCC), dtype=np.float32) / 2048.0),
        "cmp_maxofs": float(cmp_maxofs),
        "cmp_minofs": float(cmp_minofs),
    }


def _build_flexible_tables(coef: bytes, params: NikonPictureControlParams) -> dict:
    """Synthesize Flexible Color tables from .NP3 parameters."""
    sat = int(np.clip(params.saturation, -100, 100))
    y2y_sat_idx = int(np.clip(_round_div_denom(sat * 6, 25) + 12, 0, 24))

    # Highlights/Shadows + piecewise quadratic White/Black spline
    base_tone = np.array(struct.unpack_from("<257H", coef, 0x62A20), dtype=np.int64)
    h_scaled = _round_div_denom(params.highlights * 6, 10)
    s_scaled = _round_div_denom(params.shadows * 6, 10)
    h_col = 2 if h_scaled < 0 else 3
    s_col = 2 if s_scaled < 0 else 3
    h_deltas = np.array([struct.unpack_from("<h", coef, 0x62C22 + i * 8 + h_col * 2)[0] for i in range(257)], dtype=np.int64)
    s_deltas = np.array([struct.unpack_from("<h", coef, 0x6342A + i * 8 + s_col * 2)[0] for i in range(257)], dtype=np.int64)
    tone_hs = base_tone + _round_div_denom(abs(h_scaled) * h_deltas, 60) + _round_div_denom(abs(s_scaled) * s_deltas, 60)

    if params.has_tone_curve and params.tone_curve_raw is not None and len(params.tone_curve_raw) == 257:
        tone_257 = np.clip(_round_div_denom(np.array(params.tone_curve_raw, dtype=np.int64) * 4095, 32767), 0, 4095)
    else:
        w_gain = struct.unpack_from("<H", coef, 0x6829C if params.white_level < 0 else 0x6829E)[0]
        b_gain = struct.unpack_from("<H", coef, 0x682A0 if params.black_level < 0 else 0x682A2)[0]
        w_val = int(_round_div_denom(params.white_level * w_gain, 100))
        b_val = int(_round_div_denom(params.black_level * b_gain, 100))
        slope = int(_round_div_denom((w_val - b_val) * 64 + 0x40000, 256))
        y0_s = b_val * 64
        wb = np.zeros(257, dtype=np.int64)
        x_w = int(struct.unpack_from("<H", coef, 0x682A4)[0]) if w_val < 0 else 256
        if b_val > 0:
            x_b = int(struct.unpack_from("<H", coef, 0x682A6)[0])
            a_b = int(_round_div_denom(slope, x_b)) + int(_round_div_denom(-(x_b * slope + y0_s), x_b * x_b))
            b_b = slope - 2 * x_b * a_b
            for x in range(x_b):
                wb[x] = int(np.trunc((a_b * x * x + b_b * x) / 64.0))
        else:
            x_b = 0
        for x in range(x_b, min(x_w + 1, 257)):
            wb[x] = int(np.trunc((slope * x + y0_s) / 64.0))
        if w_val < 0:
            bx = 256 - x_w
            a_w = int(_round_div_denom(0x40000 - x_w * slope - y0_s, bx * bx)) - int(_round_div_denom(slope, bx))
            b_w = slope - 2 * x_w * a_w
            c_w = 262144.0 - 65536.0 * a_w - 256.0 * b_w
            for x in range(x_w + 1, 257):
                wb[x] = int(np.trunc((a_w * x * x + b_w * x + c_w) / 64.0))
        tone_257 = np.clip(tone_hs + wb - base_tone, 0, 4095)

    x_t = np.arange(4096, dtype=np.int64)
    idx_t = x_t >> 4
    frac_t = x_t & 0xF
    v0, v1 = tone_257[idx_t], tone_257[idx_t + 1]
    tone_4096 = np.clip(v0 + _round_div_denom((v1 - v0) * frac_t, 16), 0, 4095).astype(np.float32)

    # 8-band Color Mixer: separate PE/PF brightness & chroma-luma crosstalk
    hue_off = np.zeros(32, dtype=np.int64)
    sat_g32 = np.full(32, 1024, dtype=np.int64)
    d_pe = np.zeros(32, dtype=np.int64)
    d_pf = np.zeros(32, dtype=np.int64)
    x_pe = np.array([struct.unpack_from("<h", coef, 0x67522 + sec * 4)[0] for sec in range(32)], dtype=np.int64)
    x_pf = np.array([struct.unpack_from("<h", coef, 0x67524 + sec * 4)[0] for sec in range(32)], dtype=np.int64)
    for idx, ch in enumerate(COLOR_MIXER_CHANNELS):
        e = params.color_mixer[ch]
        h_slot = idx if e.hue < 0 else idx + 8
        s_slot = idx if e.chroma < 0 else idx + 8
        b_slot = idx if e.brightness < 0 else idx + 8
        h_tbl = np.array([struct.unpack_from("<h", coef, 0x66520 + sec * 32 + h_slot * 2)[0] for sec in range(32)], dtype=np.int64)
        s_tbl = np.array([struct.unpack_from("<h", coef, 0x675A2 + sec * 32 + s_slot * 2)[0] for sec in range(32)], dtype=np.int64)
        b_pe = np.array([struct.unpack_from("<h", coef, 0x66920 + sec * 64 + b_slot * 2)[0] for sec in range(32)], dtype=np.int64)
        b_pf = np.array([struct.unpack_from("<h", coef, 0x66940 + sec * 64 + b_slot * 2)[0] for sec in range(32)], dtype=np.int64)
        hue_off += _round_div_denom(h_tbl * abs(e.hue), 100)
        s_delta = _round_div_denom(s_tbl * abs(e.chroma), 100)
        sat_g32 += s_delta
        if e.chroma > 0:
            d_pe += _round_sym_div_np(s_delta * x_pe, 10)
            d_pf += _round_sym_div_np(s_delta * x_pf, 10)
        d_pe += _round_div_denom(b_pe * abs(e.brightness), 100)
        d_pf += _round_div_denom(b_pf * abs(e.brightness), 100)

    # Color Grading -> 65-entry RGB 1D LUT
    bal_off = int(_round_div_denom(params.balance * struct.unpack_from("<H", coef, 0x21C1C)[0], 100))
    blend_half = int(struct.unpack_from("<H", coef, 0x21C1E)[0]) + int(_round_div_denom(params.blending * struct.unpack_from("<H", coef, 0x21C20)[0], 100))
    blend_half = max(1, blend_half)
    k0, k1, k2, k3 = [v - bal_off for v in struct.unpack_from("<4H", coef, 0x679A2)]

    def _knot_idx(x: int) -> int:
        return max(0, min(65, int(np.trunc(x / 16.0)) + 1))

    i_k0, i_k1, i_k2, i_k3 = _knot_idx(k0), _knot_idx(k1), _knot_idx(k2), _knot_idx(k3)
    i_s_end = _knot_idx(k0 + blend_half)
    i_m_in = _knot_idx(k1 - blend_half)
    i_m_out = _knot_idx(k2 + blend_half)
    i_h_in = _knot_idx(k3 - blend_half)
    b_gain = int(struct.unpack_from("<H", coef, 0x21C22)[0])

    def _zone_vals(zname: str) -> tuple[int, int, int, int]:
        g = params.color_grading[zname]
        c0, c1, c2 = struct.unpack_from("<3h", coef, 0x67A2C + (int(g.hue) % 360) * 6)
        return (
            int(_round_div_denom(b_gain * g.brightness, 100)),
            int(_round_div_denom(c0 * g.chroma, 100)),
            int(_round_div_denom(c1 * g.chroma, 100)),
            int(_round_div_denom(c2 * g.chroma, 100)),
        )

    zy = np.zeros(65, dtype=np.int64)
    zrgb = np.zeros((65, 3), dtype=np.int64)
    zs, zm, zh = _zone_vals("shadows"), _zone_vals("midtone"), _zone_vals("highlights")
    for i in range(i_k0):
        zy[i] += zs[0]
        zrgb[i] += zs[1:]
    for i in range(i_k0, i_s_end):
        w = 256 - int(_round_div_denom(((i << 4) - k0) << 8, blend_half))
        zy[i] += int(_round_div_denom(zs[0] * w, 256))
        for c_i in range(3):
            zrgb[i, c_i] += int(_round_div_denom(zs[1 + c_i] * w, 256))
    for i in range(i_m_in, i_k1):
        w = int(_round_div_denom(((i << 4) - (k1 - blend_half)) << 8, blend_half))
        zy[i] += int(_round_div_denom(zm[0] * w, 256))
        for c_i in range(3):
            zrgb[i, c_i] += int(_round_div_denom(zm[1 + c_i] * w, 256))
    for i in range(i_k1, i_k2):
        zy[i] += zm[0]
        zrgb[i] += zm[1:]
    for i in range(i_k2, i_m_out):
        w = 256 - int(_round_div_denom(((i << 4) - k2) << 8, blend_half))
        zy[i] += int(_round_div_denom(zm[0] * w, 256))
        for c_i in range(3):
            zrgb[i, c_i] += int(_round_div_denom(zm[1 + c_i] * w, 256))
    for i in range(i_h_in, i_k3):
        w = int(_round_div_denom(((i << 4) - (k3 - blend_half)) << 8, blend_half))
        zy[i] += int(_round_div_denom(zh[0] * w, 256))
        for c_i in range(3):
            zrgb[i, c_i] += int(_round_div_denom(zh[1 + c_i] * w, 256))
    for i in range(i_k3, 65):
        zy[i] += zh[0]
        zrgb[i] += zh[1:]

    g_bell = np.array(struct.unpack_from("<65H", coef, 0x679AA), dtype=np.int64)
    lut3_flex = np.zeros((65, 3), dtype=np.float32)
    for i in range(65):
        d_y = int(_round_div_denom(int(zy[i]), 16))
        for c_i in range(3):
            lut3_flex[i, c_i] = float(max(0, min(4095, i * 64 + d_y + int(_round_div_denom(int(g_bell[i]) * int(zrgb[i, c_i]), 1024)))))

    # Synthesize sector PA..PF tables using raw slot 14 and the packed trig table
    base_m = _build_cpxs_base_tables(coef, 14, apply_camera_m=False)
    base_pa, base_pb, base_pc = base_m["pa"], base_m["pb"], base_m["pc"]
    base_pd, base_pe, base_pf = base_m["pd"], base_m["pe"], base_m["pf"]
    q_angle = int(struct.unpack_from("<H", coef, 0x2D6B2)[0])  # 2048 = pi/2
    trig_div = max(1, (q_angle + 256) >> 9)
    trig_tbl = np.array(struct.unpack_from("<513h", coef, 0x67120), dtype=np.int64)
    sat_clamped = np.maximum(0, sat_g32)
    h_wrap = hue_off.copy()
    h_wrap[h_wrap < 0] += q_angle * 4
    h_wrap = h_wrap % (q_angle * 4)
    cos_q = np.zeros(32, dtype=np.int64)
    sin_q = np.zeros(32, dtype=np.int64)
    for si in range(32):
        ang = int(h_wrap[si])
        if ang < q_angle:
            ci_i, si_i = ang // trig_div, (q_angle - ang) // trig_div
            cs, ss = 1, 1
        elif ang < q_angle * 2:
            ci_i, si_i = (q_angle * 2 - ang) // trig_div, (ang - q_angle) // trig_div
            cs, ss = -1, 1
        elif ang < q_angle * 3:
            ci_i, si_i = (ang - q_angle * 2) // trig_div, (q_angle * 3 - ang) // trig_div
            cs, ss = -1, -1
        else:
            ci_i, si_i = (q_angle * 4 - ang) // trig_div, (ang - q_angle * 3) // trig_div
            cs, ss = 1, -1
        cos_q[si] = int(trig_tbl[min(512, max(0, ci_i))]) * cs
        sin_q[si] = int(trig_tbl[min(512, max(0, si_i))]) * ss
    pa_flx = np.clip(_round_sym_div_np((base_pa * cos_q - base_pc * sin_q) * sat_clamped, 20), -512, 511)
    pb_flx = np.clip(_round_sym_div_np((base_pb * cos_q - base_pd * sin_q) * sat_clamped, 20), -512, 511)
    pc_flx = np.clip(_round_sym_div_np((base_pc * cos_q + base_pa * sin_q) * sat_clamped, 20), -512, 511)
    pd_flx = np.clip(_round_sym_div_np((base_pd * cos_q + base_pb * sin_q) * sat_clamped, 20), -512, 511)
    pe_flx = base_pe + _round_sym_div_np(d_pe, 7)
    pf_flx = base_pf + _round_sym_div_np(d_pf, 7)

    return {
        "y2y_sat_idx": y2y_sat_idx,
        "sat": sat,
        "tone_4096": tone_4096,
        "lut3": lut3_flex,
        "cpxs_pa": (pa_flx.astype(np.float32) / 256.0),
        "cpxs_pb": (pb_flx.astype(np.float32) / 256.0),
        "cpxs_pc": (pc_flx.astype(np.float32) / 256.0),
        "cpxs_pd": (pd_flx.astype(np.float32) / 256.0),
        "cpxs_pe": (pe_flx.astype(np.float32) / 256.0),
        "cpxs_pf": (pf_flx.astype(np.float32) / 256.0),
    }


def _eval_lut_linear_t(tbl: torch.Tensor, x: torch.Tensor, max_in: float) -> torch.Tensor:
    """Linearly interpolate a 1D per-channel LUT tbl (N, 3) over x in [0, max_in]."""
    n = tbl.shape[0]
    p = (x.clamp(0.0, max_in) / max_in) * float(n - 1)
    i0 = torch.floor(p).long().clamp(0, n - 2)
    f = p - i0.to(torch.float32)
    out = []
    for ch in range(3):
        v0 = tbl[i0[..., ch], ch]
        v1 = tbl[i0[..., ch] + 1, ch]
        out.append(v0 + (v1 - v0) * f[..., ch])
    return torch.stack(out, dim=-1)


def _eval_1d_scalar_t(tbl: torch.Tensor, x: torch.Tensor, max_in: float) -> torch.Tensor:
    n = tbl.shape[0]
    p = (x.clamp(0.0, max_in) / max_in) * float(n - 1)
    i0 = torch.floor(p).long().clamp(0, n - 2)
    f = p - i0.to(torch.float32)
    return tbl[i0] + (tbl[i0 + 1] - tbl[i0]) * f


def render(cam_rgb: np.ndarray, src: DcpProfile, look_data: dict, wb_state: dict, k_scene: float, *,
           pc_name: str = "standard", np3_path: Path | None = None,
           use_hsm: bool = True, out_space: str = "srgb", device: str = "auto",
           chunk_pixels: int = 8_000_000) -> np.ndarray:
    """Render RealSensor RAW -> Virtual Nikon Z8 -> Picture Control -> output space."""
    dev = resolve_device(device)
    np3_params: NikonPictureControlParams | None = load_np3(np3_path) if np3_path else None
    key = pc_name.strip().lower().replace("-", "_").replace(" ", "_")
    if np3_params is not None:
        pc_id, creative_pc_id = 12, -1
        pc_key = "flexible"
        flex = _build_flexible_tables(look_data["coef"], np3_params)
        sat_idx = flex["y2y_sat_idx"]
        flex_sat = flex["sat"]
    elif key in ALL_PCS:
        pc_id, creative_pc_id = ALL_PCS[key]
        pc_key = key
        flex = None
        sat_idx = 12
        flex_sat = None
    else:
        raise ValueError(f"nikonz8: unknown Picture Control '{pc_name}'")

    tbls = _build_z8_tables(look_data, pc_id, creative_pc_id, color_space=0, sat_idx=sat_idx,
                               pc_key=pc_key, flex_sat=flex_sat)
    bridge = DualDcpBridge(src, look_data["adobe_profile"], wb_state["white_scene"], k_scene, use_hsm, dev)
    z8_scale_t = as_t(wb_state["gain_z8"] * (_Z8_WBCLP_SCALE * (ACR3_GREY_IN / 0.18)), dev)

    m1_t = as_t(tbls["m1"], dev).T.contiguous()
    m1_nmclip = tbls["m1_nmclip"]
    lut1_t = as_t(tbls["lut1"], dev)
    lut3_t = as_t(flex["lut3"] if flex is not None else tbls["lut3"], dev)
    m2_i_t = as_t(tbls["m2_i"], dev)
    yccmat_i_t = as_t(tbls["yccmat_i"], dev)
    yccmat_active = tbls["yccmat_active"]
    cpxs_pa_t = as_t(flex["cpxs_pa"] if flex is not None else tbls["cpxs_pa"], dev)
    cpxs_pb_t = as_t(flex["cpxs_pb"] if flex is not None else tbls["cpxs_pb"], dev)
    cpxs_pc_t = as_t(flex["cpxs_pc"] if flex is not None else tbls["cpxs_pc"], dev)
    cpxs_pd_t = as_t(flex["cpxs_pd"] if flex is not None else tbls["cpxs_pd"], dev)
    cpxs_pe_t = as_t(flex["cpxs_pe"] if flex is not None else tbls["cpxs_pe"], dev)
    cpxs_pf_t = as_t(flex["cpxs_pf"] if flex is not None else tbls["cpxs_pf"], dev)
    cpxs_pk0_t, cpxs_pk1_t = as_t(tbls["cpxs_pk0"], dev), as_t(tbls["cpxs_pk1"], dev)
    cpxs_py0_t, cpxs_py1_t = as_t(tbls["cpxs_py0"], dev), as_t(tbls["cpxs_py1"], dev)
    cpxs_pg0_t, cpxs_pg1_t = as_t(tbls["cpxs_pg0"], dev), as_t(tbls["cpxs_pg1"], dev)
    cpxs_ph0_t, cpxs_ph1_t = as_t(tbls["cpxs_ph0"], dev), as_t(tbls["cpxs_ph1"], dev)
    cpxs_pyy_t = as_t(tbls["cpxs_pyy"], dev)
    cpxs_pyc_t = as_t(tbls["cpxs_pyc"], dev)
    cpxs_cg_dy_t = as_t(tbls["cpxs_cg_dy"], dev)
    cpxs_cc10_t, cpxs_cc11_t = as_t(tbls["cpxs_cc10"], dev), as_t(tbls["cpxs_cc11"], dev)
    cpxs_cy10_t, cpxs_cy11_t = as_t(tbls["cpxs_cy10"], dev), as_t(tbls["cpxs_cy11"], dev)
    cpxs_yc10_t, cpxs_yc11_t = as_t(tbls["cpxs_yc10"], dev), as_t(tbls["cpxs_yc11"], dev)
    cpxs_ch10_t, cpxs_ch11_t = as_t(tbls["cpxs_ch10"], dev), as_t(tbls["cpxs_ch11"], dev)
    cpxs_cc2_t = as_t(tbls["cpxs_cc2"], dev)
    cpxs_yyc_t = as_t(tbls["cpxs_yyc"], dev)
    cpxs_yy_t = as_t(tbls["cpxs_yy"], dev)
    cpxs_ch_c_t = as_t(tbls["cpxs_ch_c"], dev)
    cpxs_ch_s_t = as_t(tbls["cpxs_ch_s"], dev)
    cpxs_yccc2_t = as_t(tbls["cpxs_yccc2"], dev)
    cpxs_yccy2_t = as_t(tbls["cpxs_yccy2"], dev)
    s0_map_t = torch.tensor([p[0] for p in _CPXS_SECTOR_MAP], device=dev, dtype=torch.long)
    s1_map_t = torch.tensor([p[1] for p in _CPXS_SECTOR_MAP], device=dev, dtype=torch.long)
    ycgam_t = as_t(tbls["ycgam"], dev)
    ygam_y_t = as_t(tbls["ygam_y"], dev)
    ygam_c_t = as_t(tbls["ygam_c"], dev)
    cmp1_t = as_t(tbls["cmp1"], dev)
    cmp2_t = as_t(tbls["cmp2"], dev)
    cmp_maxofs = tbls["cmp_maxofs"]
    cmp_minofs = tbls["cmp_minofs"]

    ycc_to_rgb = np.array([
        [1.0, 0.0, 1436.0 / 1024.0],
        [1.0, -352.0 / 1024.0, -731.0 / 1024.0],
        [1.0, 1815.0 / 1024.0, 0.0],
    ], dtype=np.float32)
    ycc_to_rgb_t = as_t(ycc_to_rgb, dev).T.contiguous()

    if flex is not None:
        flex_tone_t = as_t(flex["tone_4096"], dev)

    def fn(c: torch.Tensor) -> torch.Tensor:
        z8_raw = (torch.clamp(bridge(c), min=0.0) * z8_scale_t).clamp(0.0, _Z8_WBCLP_SCALE)
        m1_out = (z8_raw @ m1_t).clamp(-m1_nmclip, 65535.0)
        abs_m1 = m1_out.abs().clamp(0.0, 65535.0)
        lut1_15 = _eval_lut_linear_t(lut1_t, abs_m1, 65535.0)
        lut1_15 = torch.where(m1_out < 0.0, -lut1_15, lut1_15).clamp(0.0, 32767.0)

        # LUT1 (15-bit 0..32767) >> 3 -> 12-bit [0, 4095] (ADL/local-contrast off -> NLG passthrough)
        nlg_rgb12 = torch.floor(lut1_15 * (1.0 / 8.0)).clamp(0.0, 4095.0)

        lut3_out = _eval_lut_linear_t(lut3_t, nlg_rgb12, 4095.0).clamp(0.0, 4095.0)
        # RGB -> YCC matrix: round-half-away /64 per term, /8 on sum
        l3i = torch.round(lut3_out)
        def _m2_row(r: int) -> torch.Tensor:
            s = (
                _round_sym_div_t(l3i[..., 0] * m2_i_t[r, 0], 6)
                + _round_sym_div_t(l3i[..., 1] * m2_i_t[r, 1], 6)
                + _round_sym_div_t(l3i[..., 2] * m2_i_t[r, 2], 6)
            )
            return _round_sym_div_t(s, 3)

        y_ch = _m2_row(0).clamp(0.0, 4095.0)
        cb_ch = _m2_row(1).clamp(-2048.0, 2047.0)
        cr_ch = _m2_row(2).clamp(-2048.0, 2047.0)

        # Unified YCC colour tail: sector transform -> gamut scale -> chroma/luma gamma -> Y2R -> clamp
        def _sector_index(cb_t: torch.Tensor, cr_t: torch.Tensor, fbits: int):
            acb_v = cb_t.abs()
            acr_v = cr_t.abs()
            scale = float(1 << (fbits + 3))
            step = float(1 << fbits)
            r_v = ((acr_v * scale) / (acb_v + acr_v).clamp_min(1e-6)).clamp(0.0, scale - 1.0)
            sub_v = torch.floor(r_v / step).long().clamp(0, 7)
            frac_v = (r_v - sub_v.to(torch.float32) * step) / step
            quad_v = torch.where(
                cr_t > 0.0,
                torch.where(cb_t >= 0.0, 3, 2),
                torch.where(cb_t >= 0.0, 1, 0),
            )
            map_v = quad_v * 8 + sub_v
            return s0_map_t[map_v], s1_map_t[map_v], frac_v

        acb = cb_ch.abs()
        acr = cr_ch.abs()
        i0_c, i1_c, frac_c = _sector_index(cb_ch, cr_ch, 6)

        def _sec(tbl: torch.Tensor) -> torch.Tensor:
            return tbl[i0_c] + (tbl[i1_c] - tbl[i0_c]) * frac_c

        pa_v, pb_v = _sec(cpxs_pa_t), _sec(cpxs_pb_t)
        pc_v, pd_v = _sec(cpxs_pc_t), _sec(cpxs_pd_t)
        pe_v, pf_v = _sec(cpxs_pe_t), _sec(cpxs_pf_t)
        pk0_v, pk1_v = _sec(cpxs_pk0_t), _sec(cpxs_pk1_t)
        py0_v, py1_v = _sec(cpxs_py0_t), _sec(cpxs_py1_t)
        pg0_v, pg1_v = _sec(cpxs_pg0_t), _sec(cpxs_pg1_t)
        ph0_v, ph1_v = _sec(cpxs_ph0_t), _sec(cpxs_ph1_t)
        pyy_v = _sec(cpxs_pyy_t)
        pyc_v = _sec(cpxs_pyc_t)

        # Sector colour transform kernel using ST1..ST12 multipliers
        c_l = 0.25 * (acb + acr + (cb_ch + cr_ch).abs() + (cb_ch - cr_ch).abs())
        iy_inv = 4095.0 - y_ch
        cc10 = _eval_1d_scalar_t(cpxs_cc10_t, (c_l * _CPXS_ST_MUL[0]).clamp(0.0, 4095.0), 4095.0)
        cc11 = _eval_1d_scalar_t(cpxs_cc11_t, (c_l * _CPXS_ST_MUL[1]).clamp(0.0, 4095.0), 4095.0)
        cc2 = _eval_1d_scalar_t(cpxs_cc2_t, (c_l * _CPXS_ST_MUL[2]).clamp(0.0, 4095.0), 4095.0)
        cy10 = _eval_1d_scalar_t(cpxs_cy10_t, (c_l * _CPXS_ST_MUL[3]).clamp(0.0, 4095.0), 4095.0)
        cy11 = _eval_1d_scalar_t(cpxs_cy11_t, (c_l * _CPXS_ST_MUL[4]).clamp(0.0, 4095.0), 4095.0)
        yc10 = _eval_1d_scalar_t(cpxs_yc10_t, (y_ch * _CPXS_ST_MUL[5]).clamp(0.0, 4095.0), 4095.0)
        yc11 = _eval_1d_scalar_t(cpxs_yc11_t, (y_ch * _CPXS_ST_MUL[6]).clamp(0.0, 4095.0), 4095.0)
        ch10 = _eval_1d_scalar_t(cpxs_ch10_t, (c_l * _CPXS_ST_MUL[7]).clamp(0.0, 4095.0), 4095.0)
        ch11 = _eval_1d_scalar_t(cpxs_ch11_t, (c_l * _CPXS_ST_MUL[8]).clamp(0.0, 4095.0), 4095.0)
        yccc2 = _eval_1d_scalar_t(cpxs_yccc2_t, (c_l * _CPXS_ST_MUL[9]).clamp(0.0, 4095.0), 4095.0)
        yccy2 = _eval_1d_scalar_t(cpxs_yccy2_t, (iy_inv * _CPXS_ST_MUL[10]).clamp(0.0, 4095.0), 4095.0)
        yyc = _eval_1d_scalar_t(cpxs_yyc_t, (c_l * _CPXS_ST_MUL[11]).clamp(0.0, 4095.0), 4095.0)
        yy = _eval_1d_scalar_t(cpxs_yy_t, y_ch, 4095.0)

        gcc10 = (256.0 + (cc10 - 256.0) * (pk0_v / 256.0)).clamp(0.0, 1023.0)
        gcc11 = (256.0 + (cc11 - 256.0) * (pk1_v / 256.0)).clamp(0.0, 1023.0)
        gcc = (gcc10 * gcc11 * cc2 / 65536.0).clamp(0.0, 1023.0)

        gcy10 = (256.0 + (cy10 - 256.0) * (py0_v / 256.0)).clamp(0.0, 1023.0)
        gcy11 = (256.0 + (cy11 - 256.0) * (py1_v / 256.0)).clamp(0.0, 1023.0)
        gcy = (gcy10 * gcy11 / 256.0).clamp(0.0, 1023.0)

        gyc10 = (256.0 + (yc10 - 256.0) * (pg0_v / 256.0)).clamp(0.0, 1023.0)
        gyc11 = (256.0 + (yc11 - 256.0) * (pg1_v / 256.0)).clamp(0.0, 1023.0)
        gyc = (gyc10 * gyc11 / 256.0).clamp(0.0, 1023.0)

        dh0 = (ch10 * ph0_v / 256.0).clamp(-512.0, 511.0)
        dh1 = (ch11 * ph1_v / 256.0).clamp(-512.0, 511.0)
        dh = (256.0 + (0.5 * (dh0 + dh1)).clamp(-256.0, 255.0)).clamp(0.0, 511.0)
        ch_c = _eval_1d_scalar_t(cpxs_ch_c_t, (dh * 8.0).clamp(0.0, 4095.0), 4095.0)
        ch_s = _eval_1d_scalar_t(cpxs_ch_s_t, (dh * 8.0).clamp(0.0, 4095.0), 4095.0)

        yv = (yccc2 * yccy2 / 256.0).clamp(0.0, 1023.0)
        gycc = (256.0 + (256.0 - yv).clamp(0.0, 1023.0) * (pyc_v / 256.0) - pyc_v).clamp(0.0, 1023.0)

        dy_yy = (yy * pyy_v / 256.0).clamp(-yyc, yyc)
        y_ch = (y_ch * (gcy / 256.0) + pe_v * cb_ch + pf_v * cr_ch + dy_yy).clamp(0.0, 4095.0)

        c_gain = ((gycc * gcc * gyc) / (256.0 * 256.0 * 256.0)).clamp(0.0, 15.999)
        ncb0 = ((pa_v * cb_ch + pb_v * cr_ch) * c_gain).clamp(-4096.0, 4095.0)
        ncr0 = ((pc_v * cb_ch + pd_v * cr_ch) * c_gain).clamp(-4096.0, 4095.0)
        cb_ch = (ch_c * ncb0 - ch_s * ncr0).clamp(-2048.0, 2047.0)
        cr_ch = (ch_s * ncb0 + ch_c * ncr0).clamp(-2048.0, 2047.0)

        # YCC matrix: per-term trunc(m*x/128), summed, trunc(sum/8)
        if yccmat_active:
            yi_m, cbi_m, cri_m = torch.floor(y_ch), torch.floor(cb_ch), torch.floor(cr_ch)
            def _ym_row(r: int) -> torch.Tensor:
                s = (
                    torch.trunc(yi_m * yccmat_i_t[r, 0] / 128.0)
                    + torch.trunc(cbi_m * yccmat_i_t[r, 1] / 128.0)
                    + torch.trunc(cri_m * yccmat_i_t[r, 2] / 128.0)
                )
                return torch.trunc(s / 8.0)

            y_ch = _ym_row(0).clamp(0.0, 4095.0)
            cb_ch = _ym_row(1).clamp(-4096.0, 4095.0)
            cr_ch = _ym_row(2).clamp(-4096.0, 4095.0)

        # Gamut delta luminance lookup: fbits=4 sector lookup on (cb_n, cr_n)
        i0_cg, i1_cg, frac_cg = _sector_index(cb_ch, cr_ch, 4)
        dy_cg = cpxs_cg_dy_t[i0_cg] + (cpxs_cg_dy_t[i1_cg] - cpxs_cg_dy_t[i0_cg]) * frac_cg

        yc_g = _eval_1d_scalar_t(ycgam_t, y_ch, 4095.0)
        cb_ch = (cb_ch * yc_g).clamp(-2048.0, 2047.0)
        cr_ch = (cr_ch * yc_g).clamp(-2048.0, 2047.0)

        c_out = 0.25 * (cb_ch.abs() + cr_ch.abs() + (cb_ch + cr_ch).abs() + (cb_ch - cr_ch).abs())
        ygam_x = (y_ch + c_out * dy_cg / 1024.0).clamp(0.0, 4095.0)
        gy_v = _eval_1d_scalar_t(ygam_y_t, ygam_x, 4095.0)
        gc_v = _eval_1d_scalar_t(ygam_c_t, ygam_x, 4095.0)
        y_ch = (y_ch * gy_v).clamp(0.0, 4095.0)
        cb_ch = (cb_ch * gc_v).clamp(-2048.0, 2047.0)
        cr_ch = (cr_ch * gc_v).clamp(-2048.0, 2047.0)

        if flex is not None:
            y_ch = _eval_1d_scalar_t(flex_tone_t, y_ch, 4095.0).clamp(0.0, 4095.0)

        if cmp_maxofs < 4095.0 or cmp_minofs > 0.0:
            rgb_u = (torch.stack([y_ch, cb_ch, cr_ch], dim=-1) @ ycc_to_rgb_t).clamp(-8192.0, 8191.0)
            g1 = _eval_1d_scalar_t(cmp1_t, (rgb_u.amax(dim=-1) - cmp_maxofs).clamp(0.0, 4095.0), 4095.0)
            g2 = _eval_1d_scalar_t(cmp2_t, (cmp_minofs - rgb_u.amin(dim=-1)).clamp(0.0, 4095.0), 4095.0)
            cg = g1 * g2
            cb_ch = (cb_ch * cg).clamp(-2048.0, 2047.0)
            cr_ch = (cr_ch * cg).clamp(-2048.0, 2047.0)

        # YCC -> RGB: exact per-term floor(coeff*x/1024)
        yi_o, cbi_o, cri_o = torch.floor(y_ch), torch.floor(cb_ch), torch.floor(cr_ch)
        r_12 = yi_o + torch.floor(1436.0 * cri_o / 1024.0)
        g_12 = yi_o + torch.floor(-352.0 * cbi_o / 1024.0) + torch.floor(-731.0 * cri_o / 1024.0)
        b_12 = yi_o + torch.floor(1815.0 * cbi_o / 1024.0)
        rgb = torch.stack([r_12, g_12, b_12], dim=-1) / 4095.0
        # Pipeline natively outputs Adobe RGB (1998, gamma 563/256); convert to out_space
        return encode_from_adobe_t(rgb, out_space, dev)

    return map_pixels(cam_rgb, fn, dev, chunk_pixels)
