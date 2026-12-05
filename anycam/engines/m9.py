"""Leica M9 engine: dual-DCP bridge into M9 raw, the camera's AWB, its 5x5 colour kernel and B&W.

B&W (the menu's monochrome) is the 11th matrix pair, the Rec. 709 luminance row applied straight to the white-balanced camera
RGB, with its own five tone curves; those curves are laid out for one stop more signal than the colour ones, so the B&W index
is floor(value / 32768) (the 18 % grey then leaves at sRGB 118 - 127, as the colour look's 112 - 124).

Exposure is bridged to the M9 standard rendering at BE_M9 = 0.60: k = 2^(EV + BE_src - BE_M9) * (0.18 / ACR3_GREY_IN).
"""
import math
import struct
from pathlib import Path

import numpy as np
import torch

from ..core.bridge import DualDcpBridge
from ..core.color import ACR3_GREY_IN, P3_TO_XYZ, SRGB_TO_XYZ, cct_duv
from ..core.dcp import DcpProfile, find_adobe_standard
from ..core.gpu import as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame, scene_exposure
from ._leica_enhance import LeicaHighlight
from .m9_awb import PRESET_NAMES, REF_REFERENCE_BODY, Awb, sample_windows

DEFAULT_M9_LOOK = Path(__file__).resolve().parent.parent.parent / "assets" / "m9" / "leica_m9.bin"
BE_M9 = 0.60
ENHANCES = ("off", "soft", "range")
HLG_A, HLG_B, HLG_C = 0.17883277, 0.28466892, 0.55991073
_SRGB_TO_P3 = np.linalg.inv(P3_TO_XYZ) @ SRGB_TO_XYZ

M9_DCP = "M9 Digital Camera Adobe Standard.dcp"


def decode_m9_bin(path: Path = DEFAULT_M9_LOOK, dcp_hint: Path | None = None) -> dict:
    """Decode the M9 look v2 (colour records + 5 curves + B&W matrix + 5 B&W curves); the M9 Adobe
    Standard profile is read from the local Adobe install."""
    b = Path(path).read_bytes()
    if b[:8] != b"MCOLLOOK":
        raise ValueError(f"Invalid look magic in {path}")
    ver, kind = struct.unpack("<II", b[8:16])
    if (ver, kind) != (2, 10):
        raise ValueError(f"Expected kind 10 in {path}, got version={ver}, kind={kind}")
    at = 16
    scale = struct.unpack_from("<f", b, at)[0]; at += 4
    records = np.frombuffer(b, "<i4", 90, at).reshape(5, 2, 3, 3).copy(); at += 360
    curves = (np.frombuffer(b, np.uint8, 5 * 2048, at).reshape(5, 2048).astype(np.float32) / 255.0).copy(); at += 5 * 2048
    mono = np.frombuffer(b, "<i4", 9, at).reshape(3, 3).copy(); at += 36
    mono_curves = (np.frombuffer(b, np.uint8, 5 * 2048, at).reshape(5, 2048).astype(np.float32) / 255.0).copy(); at += 5 * 2048
    if at != len(b):
        raise ValueError(f"Corrupt look size in {path}")
    profile = DcpProfile(find_adobe_standard(M9_DCP, dcp_hint))
    return {"scale": float(scale), "profile": profile, "records": records, "curves": curves, "mono": mono, "mono_curves": mono_curves}


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> tuple[float, int]:
    """(k_to_m9, metered BV x 256) for the frame."""
    raw_base_ev = frame.raw_base_ev(raf_input_scale=True)
    k = scene_exposure(frame, src.baseline_ev, ev) * (2.0 ** -BE_M9)
    bv = round((frame.ev100 + raw_base_ev - 5.0) * 256) if frame.ev100 is not None else 1500
    return k, bv


def _sample_patches(cam_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 551 sparse 4x4-scaled AWB windows (R/G window and B left-shifted window) in sensor coordinates."""
    H, W, _ = cam_rgb.shape
    ys, xs, xbs, wy, wx = sample_windows(H, W)
    rg = np.stack([cam_rgb[y0:y0 + wy, x0:x0 + wx] for y0 in ys for x0 in xs], axis=0)
    bp = np.stack([cam_rgb[y0:y0 + wy, xb0:xb0 + wx] for y0 in ys for xb0 in xbs], axis=0)
    return rg, bp


def solve_wb(cam_rgb: np.ndarray, src: DcpProfile, src_neutral: np.ndarray, k_to_m9: float, bv: int,
             wb_spec: str, look: dict, awb: Awb, *, ref=REF_REFERENCE_BODY, iso: float | None = None,
             use_hsm: bool = True, device: str = "auto") -> dict:
    """M9 raw gain and common scene white for auto / camera / preset / Kelvin WB."""
    dev = resolve_device(device)
    m9 = look["profile"]
    spec = wb_spec.strip().lower()

    if spec == "camera":
        white, _ = src.white_of_neutral(src_neutral)
        n_m9, _ = m9.neutral_of_white(white)
        g = 1.0 / n_m9
        xy = tuple(int(round(v)) for v in awb.plane_of_gain(g, ref))
        cct, duv = cct_duv(white)
        return dict(mode="camera", white=white, gain=g, xy=xy, cct=cct, duv=duv)

    # The bridge always takes the scene light, estimated by the source's as-shot white; the WB mode only chooses the M9 gain.
    scene, _ = src.white_of_neutral(src_neutral)

    if spec in PRESET_NAMES:
        xy = awb.preset(spec)
        g = awb.gain_at(*xy, ref)
        cct, duv = cct_duv(m9.white_of_neutral(1.0 / g)[0])
        return dict(mode=spec, white=scene, gain=g, xy=xy, cct=cct, duv=duv)

    if spec.endswith("k") or spec.replace(".", "", 1).isdigit():
        k_val = float(spec[:-1] if spec.endswith("k") else spec)
        xy = awb.kelvin(k_val)
        g = awb.gain_at(*xy, ref)
        cct, duv = cct_duv(m9.white_of_neutral(1.0 / g)[0])
        return dict(mode=f"{int(round(k_val))}K", white=scene, gain=g, xy=xy, cct=cct, duv=duv)

    if spec != "auto":
        raise ValueError(f"Unsupported --wb '{wb_spec}'. Use auto, camera, {', '.join(PRESET_NAMES)}, or <Kelvin>K.")

    # The camera's AWB runs once on the bridged M9 raw of its sparse windows; its gain is the result.
    white = scene
    rg_patches, bp_patches = _sample_patches(cam_rgb)
    with torch.no_grad():
        n_blk, wy, wx, _ = rg_patches.shape
        both = np.concatenate([rg_patches.reshape(-1, 3), bp_patches.reshape(-1, 3)], axis=0)
        both_t = torch.from_numpy(both).to(device=dev, dtype=torch.float32)
        bridge = DualDcpBridge(src, m9, white, k_to_m9, use_hsm, dev, inverse="iterate", rounds=24)
        m9_both = bridge(both_t).reshape(2 * n_blk, wy * wx, 3).mean(dim=1).cpu().numpy() * 16383.0
        m9_rg, m9_bp = m9_both[:n_blk], m9_both[n_blk:]
        blks = np.zeros((20, 30, 3), dtype=np.float64)
        blks[1:, 1:, 0] = m9_rg[:, 0].reshape(19, 29)
        blks[1:, 1:, 1] = m9_rg[:, 1].reshape(19, 29)
        blks[1:, 1:, 2] = m9_bp[:, 2].reshape(19, 29)
        g, xy = awb.run(blks.reshape(-1, 3), bv, ref, iso=iso)

    cct, duv = cct_duv(m9.white_of_neutral(1.0 / np.asarray(g, dtype=np.float64))[0])
    return dict(mode="auto", white=white, gain=g, xy=xy, cct=cct, duv=duv)


def m9_kernel_t(m9raw_wb: torch.Tensor, records_2x3x3: torch.Tensor, curve_2048: torch.Tensor,
                index_div: float = 65536.0, enhance: str = "off",
                highlight: LeicaHighlight | None = None, srgb_to_p3_t: torch.Tensor | None = None,
                display: str = "sdr") -> torch.Tensor:
    """Colour kernel: white-balanced M9 raw (N, 3) -> sRGB-encoded (N, 3), or HLG P3 when enhance=='range' and display=='hdr'."""
    if highlight is None:
        px = torch.floor(torch.clamp(m9raw_wb, 0.0, 1.0) * 16383.0)
        first = (px[:, 0] >= px[:, 1]).unsqueeze(-1)
        val = torch.where(first, px @ records_2x3x3[0].T, px @ records_2x3x3[1].T)
        idx = torch.floor(val / index_div).long().clamp(0, 2047)
        return curve_2048[idx]

    px = torch.floor(torch.clamp(m9raw_wb, min=0.0) * 16383.0)
    first = (px[:, 0] >= px[:, 1]).unsqueeze(-1)
    val = torch.where(first, px @ records_2x3x3[0].T, px @ records_2x3x3[1].T)
    idx_f = torch.floor(val / index_div).clamp_min(0.0)
    if enhance == "soft" or display != "hdr":
        return highlight.soft_t(idx_f, curve_2048)

    peak = 1.25 * highlight.knee_light * math.exp(LeicaHighlight.MASTER_SLOPE * highlight.range)
    lin = highlight.extended_linear_t(idx_f, curve_2048, peak)
    p3 = torch.clamp((lin @ srgb_to_p3_t.T) / peak, 0.0, 1.0)
    return torch.where(p3 <= 1.0 / 12.0, torch.sqrt(3.0 * p3), HLG_A * torch.log((12.0 * p3 - HLG_B).clamp_min(1e-12)) + HLG_C)


def render(cam_rgb: np.ndarray, src: DcpProfile, look: dict, wb_state: dict, k_to_m9: float, *,
           contrast: int = 0, saturation: int = 0, mono: bool = False, enhance: str = "off",
           display: str = "sdr", use_hsm: bool = True, out_space: str = "srgb", device: str = "auto",
           chunk_pixels: int = 8_000_000) -> np.ndarray:
    """Sensor-oriented camera RGB -> dual-DCP -> M9 raw x AWB gain -> colour kernel -> encoded output."""
    if enhance not in ENHANCES:
        raise ValueError(f"Unsupported enhance '{enhance}'. Choose off, soft, or range.")
    if display not in ("sdr", "hdr"):
        raise ValueError(f"Unsupported display '{display}'. Choose sdr or hdr.")
    if display == "hdr" and enhance != "range":
        raise ValueError("m9: display='hdr' requires enhance='range'")
    dev = resolve_device(device)
    bridge = DualDcpBridge(src, look["profile"], wb_state["white"], k_to_m9, use_hsm, dev)
    g_t = as_t(wb_state["gain"], dev)
    step = int(np.clip(round(contrast), -2, 2)) + 2
    if mono:
        rec_t = as_t(np.stack([look["mono"], look["mono"]]), dev)
        curve_np, div = look["mono_curves"][step], 32768.0
    else:
        rec_t = as_t(look["records"][int(np.clip(round(saturation), -2, 2)) + 2], dev)
        curve_np, div = look["curves"][step], 65536.0
    curve_t = as_t(curve_np, dev)
    highlight = None if enhance == "off" else LeicaHighlight(curve_np, k_to_m9 * 16383.0 * 8192.0 / div)
    srgb_to_p3_t = as_t(_SRGB_TO_P3, dev) if (enhance == "range" and display == "hdr") else None

    def fn(c):
        res = m9_kernel_t(bridge(c) * g_t, rec_t, curve_t, div, enhance, highlight, srgb_to_p3_t, display)
        return res if (enhance == "range" and display == "hdr") else encode_from_srgb_t(res, out_space, dev)

    return map_pixels(cam_rgb, fn, dev, chunk_pixels)
