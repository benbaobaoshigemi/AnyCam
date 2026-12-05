"""Leica M (Typ 240) / M-P engine: Film Modes Standard 5x5 / Vivid / Natural and Monochrome.

WB and the dual-DCP hand-off stay inside one calibrator: M240 Adobe Standard CM / FM / HSM for the
scene white, the gain and the bridge (Leica DNG-embedded ColorMatrix is never mixed with Adobe FM/HSM).
--wb auto runs the camera's own AWB (m240_awb.py) once on its 30 x 30 windows of the M240 raw bridged under the
source's as-shot white.
Exposure: DNG WhiteLevel 15000 shifted right 2 bits into the 12-bit colorcomp scale (3750), BE_M240 = 0.80 (with 0.18 / ACR3_GREY_IN scene alignment).
"""
import struct
from pathlib import Path

import numpy as np
import torch

from ..core.bridge import DualDcpBridge
from ..core.color import ACR3_GREY_IN, P3_TO_XYZ, SRGB_TO_XYZ, cct_duv, parse_wb_cct_duv, white_xyz_from_cct_duv
from ..core.dcp import DcpProfile, find_adobe_standard
from ..core.gpu import as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame, scene_exposure
from ._leica_enhance import LeicaHighlight, srgb_decode_signed_t
from .m240_awb import PRESET_NAMES, WHITE_LEVEL, Awb, blocks_of_means, sample_windows

DEFAULT_M240P_LOOK = Path(__file__).resolve().parent.parent.parent / "assets" / "m240p" / "leica_m240p.bin"
BE_M240 = 0.80
M240_WHITE_LEVEL = 3750.0
TONE_LEN = 4096
GAMMA_LEN = 4096
LUMISAT_LEN = 256
MODES = ("standard", "vivid", "natural", "smooth")
ENHANCES = ("off", "soft", "gamut")
_SRGB_TO_P3 = np.linalg.inv(P3_TO_XYZ) @ SRGB_TO_XYZ

M240_DCP = "LEICA M (Typ 240) Adobe Standard.dcp"


def decode_m240p_bin(path: Path = DEFAULT_M240P_LOOK, dcp_hint: Path | None = None) -> dict:
    """Decode the M240 look v2 (colorcomp, 7 tone_gain, gamma, 7 lumisat); the M (Typ 240) Adobe Standard
    profile is read from the local Adobe install."""
    b = Path(path).read_bytes()
    if b[:8] != b"M240LOOK":
        raise ValueError(f"Invalid look magic in {path}")
    ver, kind = struct.unpack("<II", b[8:16])
    if (ver, kind) != (2, 240):
        raise ValueError(f"Unsupported M240 look header version={ver}, kind={kind} in {path}")
    at = 16
    colorcomp = np.frombuffer(b, "<f4", 9, at).astype(np.float64).reshape(3, 3).copy(); at += 36
    tone_gain = (np.frombuffer(b, "<u2", 7 * TONE_LEN, at).reshape(7, TONE_LEN).astype(np.float32) / 2048.0).copy(); at += 7 * TONE_LEN * 2
    gamma = (np.frombuffer(b, np.uint8, GAMMA_LEN, at).astype(np.float32) / 255.0).copy(); at += GAMMA_LEN
    lumisat = (np.frombuffer(b, np.uint8, 7 * LUMISAT_LEN, at).reshape(7, LUMISAT_LEN).astype(np.float32) / 128.0).copy(); at += 7 * LUMISAT_LEN
    if at != len(b):
        raise ValueError(f"Corrupt look size in {path}")
    adobe_profile = DcpProfile(find_adobe_standard(M240_DCP, dcp_hint))
    return {"colorcomp": colorcomp, "tone_gain": tone_gain, "gamma": gamma, "lumisat": lumisat, "adobe_profile": adobe_profile}


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> float:
    return scene_exposure(frame, src.baseline_ev, ev) * (2.0 ** -BE_M240)


def metered_bv(frame: RawFrame) -> int:
    """Metered BV x 256 of the frame (APEX, the source's own raw exposure base)."""
    if frame.ev100 is None:
        return 1500
    return round((frame.ev100 + frame.raw_base_ev(raf_input_scale=True) - 5.0) * 256)


def _auto(cam_rgb: np.ndarray, src: DcpProfile, adobe: DcpProfile, white: np.ndarray, k_to_m240: float, bv: int, awb: Awb,
          use_hsm: bool, device: str) -> dict:
    """The M240 AWB, run once on its 30 x 30 windows of the M240 raw bridged under the scene white `white`."""
    dev = resolve_device(device)
    H, W, _ = cam_rgb.shape
    ys, xs, wy, wx = sample_windows(H, W)
    patches = np.stack([cam_rgb[y0:y0 + wy, x0:x0 + wx] for y0 in ys for x0 in xs], axis=0)
    patches_t = torch.from_numpy(np.ascontiguousarray(patches.reshape(-1, 3))).to(device=dev, dtype=torch.float32)
    with torch.no_grad():
        bridge = DualDcpBridge(src, adobe, white, k_to_m240, use_hsm, dev, inverse="iterate", rounds=24)
        means = bridge(patches_t).reshape(900, wy * wx, 3).mean(dim=1).cpu().numpy()
        gains, xy = awb.run(blocks_of_means(means), bv)
    return {"white": white, "gains": gains, "xy": xy}


def solve_wb(src: DcpProfile, src_neutral: np.ndarray, wb_spec: str, look: dict, *, cam_rgb: np.ndarray | None = None,
             k_to_m240: float = 1.0, bv: int = 1500, use_hsm: bool = True, device: str = "auto") -> dict:
    """camera: source Adobe CM -> scene white; CCT[,Duv]: the given white; auto: the M240's own AWB (needs cam_rgb).
    Gain from the M240 Adobe CM for camera / CCT, the camera's Q8 gains for auto."""
    adobe = look["adobe_profile"]
    spec = wb_spec.strip().lower()
    if spec == "auto":
        if cam_rgb is None:
            raise ValueError("--wb auto needs the frame")
        # The bridge takes the scene light, estimated by the source's own as-shot white; the M240 AWB runs once on it.
        r = _auto(cam_rgb, src, adobe, src.white_of_neutral(src_neutral)[0], k_to_m240, bv, Awb(), use_hsm, device)
        cct_scene, duv_scene = cct_duv(r["white"])
        neutral = np.array([256.0 / r["gains"][0], 1.0, 256.0 / r["gains"][2]])
        return {
            "mode": "auto",
            "white_scene": r["white"],
            "cct_scene": float(cct_scene),
            "duv_scene": float(duv_scene),
            "neutral_m240": neutral,
            "gain": 1.0 / neutral,
            "xy": r["xy"],
        }
    if spec in PRESET_NAMES:
        white_scene, cct_scene = src.white_of_neutral(src_neutral)
        _, duv_scene = cct_duv(white_scene)
        awb = Awb()
        xy = awb.preset(spec)
        gains = awb.gains_at(*xy)
        neutral = np.array([256.0 / gains[0], 1.0, 256.0 / gains[2]])
        return {
            "mode": spec,
            "white_scene": white_scene,
            "cct_scene": float(cct_scene),
            "duv_scene": float(duv_scene),
            "neutral_m240": neutral,
            "gain": 1.0 / neutral,
            "xy": xy,
        }
    if "," not in spec and (spec.endswith("k") or spec.replace(".", "", 1).isdigit()):
        white_scene, cct_scene = src.white_of_neutral(src_neutral)
        _, duv_scene = cct_duv(white_scene)
        awb = Awb()
        k_val = float(spec[:-1] if spec.endswith("k") else spec)
        xy = awb.kelvin(k_val)
        gains = awb.gains_at(*xy)
        neutral = np.array([256.0 / gains[0], 1.0, 256.0 / gains[2]])
        return {
            "mode": f"{int(round(k_val))}K",
            "white_scene": white_scene,
            "cct_scene": float(cct_scene),
            "duv_scene": float(duv_scene),
            "neutral_m240": neutral,
            "gain": 1.0 / neutral,
            "xy": xy,
        }
    mode, cct_in, duv_in = parse_wb_cct_duv(wb_spec)
    if mode == "camera":
        white_scene, cct_scene = src.white_of_neutral(src_neutral)
        label = "camera"
    else:
        white_set = white_xyz_from_cct_duv(cct_in, duv_in)
        label = f"{int(round(cct_in))}K" if abs(duv_in) < 1e-6 else f"{int(round(cct_in))}K,{duv_in:+.4f}"
    # The bridge always takes the scene light, estimated by the source's as-shot white; a set CCT only chooses the M240 gain.
    if mode != "camera":
        white_scene, cct_scene = src.white_of_neutral(src_neutral)
    _, duv_scene = cct_duv(white_scene)
    n_m240, _ = adobe.neutral_of_white(white_scene if mode == "camera" else white_set)
    return {
        "mode": label,
        "white_scene": white_scene,
        "cct_scene": float(cct_scene),
        "duv_scene": float(duv_scene),
        "neutral_m240": n_m240,
        "gain": 1.0 / n_m240,
    }


def look_indices(mode: str, contrast: int = 0, saturation: int = 0) -> tuple[int, int]:
    """(mode, contrast, saturation) -> (tone_idx, sat_idx) in the M240 tables."""
    m = mode.strip().lower()
    if m == "standard":
        return int(np.clip(round(contrast), -2, 2)) + 2, int(np.clip(round(saturation), -2, 2)) + 2
    if m == "vivid":
        return 5, 5
    if m in ("natural", "smooth"):
        return 6, 6
    raise ValueError(f"Unsupported mode '{mode}'. Choose standard, vivid, natural, or smooth.")


def _gamut_reach_t(rgb: torch.Tensor, luma: torch.Tensor) -> torch.Tensor:
    d = rgb - luma
    room = torch.where(d > 0.0, 1.0 - luma, luma).clamp_min(1e-6)
    return torch.where(d != 0.0, d.abs() / room, 0.0).max(dim=-1, keepdim=True).values


def m240_kernel_t(cam12_wb: torch.Tensor, cc_t: torch.Tensor, tone_t: torch.Tensor, gamma_t: torch.Tensor,
                  lumisat_t: torch.Tensor | None, enhance: str = "off",
                  highlight: LeicaHighlight | None = None, hl_curve_t: torch.Tensor | None = None,
                  srgb_to_p3_t: torch.Tensor | None = None) -> torch.Tensor:
    """colorcomp -> tone_gain -> 12-bit gamma -> BT.601 lumisat; returns Display P3 linear if enhance=='gamut', else sRGB-encoded."""
    max_in = 1e9 if highlight is not None else float(TONE_LEN - 1)
    rgb = torch.clamp(cam12_wb @ cc_t.T, 0.0, max_in)
    idx_clip = rgb.clamp(0.0, float(TONE_LEN - 1))
    i0 = torch.floor(idx_clip).long().clamp(0, TONE_LEN - 2)
    frac = idx_clip - i0.to(torch.float32)
    gain = tone_t[i0] * (1.0 - frac) + tone_t[i0 + 1] * frac
    rgb_t = torch.clamp(idx_clip * gain, 0.0, float(GAMMA_LEN - 1))

    j0 = torch.floor(rgb_t).long().clamp(0, GAMMA_LEN - 2)
    jfrac = rgb_t - j0.to(torch.float32)
    enc = gamma_t[j0] * (1.0 - jfrac) + gamma_t[j0 + 1] * jfrac
    if highlight is not None and hl_curve_t is not None:
        enc = torch.where(rgb > highlight.knee, highlight.soft_t(rgb, hl_curve_t), enc)

    y = (0.299 * enc[..., 0] + 0.587 * enc[..., 1] + 0.114 * enc[..., 2]).unsqueeze(-1)
    if lumisat_t is None:
        return y.expand_as(enc)
    yi = torch.clamp(y.squeeze(-1) * float(LUMISAT_LEN - 1), 0.0, float(LUMISAT_LEN - 1))
    k0 = torch.floor(yi).long().clamp(0, LUMISAT_LEN - 2)
    kfrac = yi - k0.to(torch.float32)
    sat_g = lumisat_t[k0] * (1.0 - kfrac) + lumisat_t[k0 + 1] * kfrac
    pushed = y + (enc - y) * sat_g.unsqueeze(-1)
    if enhance == "soft":
        before = _gamut_reach_t(enc, y).clamp_max(1.0)
        reach = _gamut_reach_t(pushed, y)
        start = before.clamp_min(0.8)
        u = reach - start
        room = (1.0 - start).clamp_min(0.0)
        soft_r = torch.where(room > 0.0, room * u / (room + u), 0.0)
        keep = torch.where(reach > start, (start + soft_r) / reach.clamp_min(1e-6), 1.0)
        return torch.clamp(y + (pushed - y) * keep, 0.0, 1.0)
    if enhance == "gamut" and srgb_to_p3_t is not None:
        lin_p3 = srgb_decode_signed_t(pushed) @ srgb_to_p3_t.T
        p3_y = (lin_p3 * as_t(P3_TO_XYZ[1], lin_p3.device)).sum(-1, keepdim=True)
        mn = lin_p3.min(-1, keepdim=True).values
        neg_s = torch.where(mn < 0.0, p3_y / (p3_y - mn).clamp_min(1e-12), 1.0)
        lin_p3 = p3_y + (lin_p3 - p3_y) * neg_s
        mx = lin_p3.max(-1, keepdim=True).values
        hi_s = torch.where(mx > 1.0, (1.0 - p3_y).clamp_min(0.0) / (mx - p3_y).clamp_min(1e-12), 1.0)
        lin_p3 = torch.where(p3_y <= 0.0, 0.0, torch.where(p3_y >= 1.0, 1.0, p3_y + (lin_p3 - p3_y) * hi_s))
        return torch.clamp(lin_p3, 0.0, 1.0)
    return torch.clamp(pushed, 0.0, 1.0)


def render(cam_rgb: np.ndarray, src: DcpProfile, look: dict, wb_state: dict, k_to_m240: float, *,
           mode: str = "standard", contrast: int = 0, saturation: int = 0, mono: bool = False,
           enhance: str = "off", use_hsm: bool = True, out_space: str = "srgb", device: str = "auto",
           chunk_pixels: int = 8_000_000) -> np.ndarray:
    if enhance not in ENHANCES:
        raise ValueError(f"Unsupported enhance '{enhance}'. Choose off, soft, or gamut.")
    dev = resolve_device(device)
    bridge = DualDcpBridge(src, look["adobe_profile"], wb_state["white_scene"], k_to_m240, use_hsm, dev)
    g_t = as_t(wb_state["gain"], dev)
    cc_t = as_t(look["colorcomp"], dev)
    gamma_t = as_t(look["gamma"], dev)
    t_idx, s_idx = look_indices(mode, contrast, saturation)
    tone_t = as_t(look["tone_gain"][t_idx], dev)
    ls_t = None if mono else as_t(look["lumisat"][s_idx], dev)
    highlight = None
    hl_curve_t = None
    if enhance == "soft":
        x = np.arange(TONE_LEN, dtype=np.float64)
        idx = np.clip(np.floor(x * look["tone_gain"][t_idx]).astype(np.int64), 0, GAMMA_LEN - 1)
        highlight = LeicaHighlight(look["gamma"][idx], k_to_m240 * M240_WHITE_LEVEL)
        hl_curve_t = as_t(highlight.curve, dev)
    srgb_to_p3_t = as_t(_SRGB_TO_P3, dev) if enhance == "gamut" else None
    p3_to_srgb_t = as_t(np.linalg.inv(_SRGB_TO_P3), dev)

    def fn(c):
        cam12_wb = (torch.clamp(bridge(c), min=0.0) * g_t) * M240_WHITE_LEVEL
        res = m240_kernel_t(cam12_wb, cc_t, tone_t, gamma_t, ls_t, enhance, highlight, hl_curve_t, srgb_to_p3_t)
        if enhance == "gamut" and not mono:
            if out_space == "p3":
                return srgb_oetf_t(res)
            lin_srgb = torch.clamp(res @ p3_to_srgb_t.T, 0.0, 1.0)
            return encode_from_srgb_t(srgb_oetf_t(lin_srgb), out_space, dev)
        return encode_from_srgb_t(res, out_space, dev)

    return map_pixels(cam_rgb, fn, dev, chunk_pixels)
