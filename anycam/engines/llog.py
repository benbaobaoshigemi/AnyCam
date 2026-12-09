"""Leica L-Log: single-DCP scene -> ITU-R BT.2020 / L-Log -> L-Log 3D LUT -> Rec.709 display transform.

The source Adobe Standard ForwardMatrix + HueSatMap give scene colorimetry in linear ProPhoto D50:
  ProPhoto D50 -> XYZ -> Bradford D50->D65 -> XYZ->BT.2020 -> Leica L-Log OETF
  -> L-Log-to-Rec.709 3D LUT (.CUBE/.cube), BT.1886 decoded, then the chosen --out-space.

Exposure: source 18% grey (ACR3 0.0941414 * 2^-BE_src) is mapped linearly to L-Log's 18% grey = 0.18
(encoded at ~43.5% / ~44% IRE per the Leica L-Log Reference Manual).
"""
import os
from pathlib import Path

import numpy as np
import torch

from ..core.color import PROPHOTO_TO_XYZ, XYZ_D50, XYZ_D65, cat_bradford
from ..core.dcp import DcpProfile
from ..core.gpu import apply_hsm_t, as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame, scene_exposure
from .arri import apply_cube_t, cube_t


def _xyz_to_bt2020() -> np.ndarray:
    """Exact XYZ -> BT.2020 matrix matching color.XYZ_D65 so neutral white maps to (1, 1, 1)."""
    xy = np.array([[0.708, 0.170, 0.131], [0.292, 0.797, 0.046]], dtype=np.float64)
    m_prim = np.vstack([xy[0] / xy[1], np.ones(3), (1.0 - xy[0] - xy[1]) / xy[1]])
    s = np.linalg.solve(m_prim, XYZ_D65)
    return np.linalg.inv(m_prim * s[None, :])


XYZ_TO_BT2020 = _xyz_to_bt2020()


def llog_dir(arg: Path | None) -> Path:
    d = arg or (Path(os.environ["ANYCAM_LLOG_DIR"]) if os.environ.get("ANYCAM_LLOG_DIR") else None)
    if d is None or not Path(d).is_dir():
        raise SystemExit("llog: --llog-dir (or ANYCAM_LLOG_DIR) must point to a folder containing L-Log .cube/.CUBE files")
    return Path(d)


def list_looks(root: Path) -> list[str]:
    return sorted(p.stem for p in Path(root).iterdir() if p.is_file() and p.suffix.lower() == ".cube")


def find_lut(root: Path | None, look: str, size: int = 65, lut: Path | None = None) -> Path:
    if lut is not None:
        if not Path(lut).is_file():
            raise SystemExit(f"llog: LUT file not found: {lut}")
        return Path(lut)
    d = llog_dir(root)
    key = look.strip().lower()
    candidates = [
        f"llog_{key}_{size}.CUBE", f"llog_{key}_{size}.cube",
        f"llog_{key}_65.CUBE", f"llog_{key}_65.cube",
        f"llog_{key}_33.CUBE", f"llog_{key}_33.cube",
        f"{look}.CUBE", f"{look}.cube",
    ]
    for name in candidates:
        p = d / name
        if p.is_file():
            return p
    raise SystemExit(f"llog: look '{look}' (size={size}) not found in {d} (see --list-looks)")


def llog_t(x: torch.Tensor) -> torch.Tensor:
    """Leica L-Log OETF: linear scene reflection -> [0, 1] code."""
    lin = torch.clamp(x, min=0.0)
    return torch.where(
        lin <= 0.006,
        8.0 * lin + 0.09,
        0.27 * torch.log10(torch.clamp(1.3 * lin + 0.0115, min=1e-12)) + 0.6,
    )


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> float:
    """Scene gain putting the source's 18% grey at L-Log's 0.18."""
    return scene_exposure(frame, src.baseline_ev, ev)


def render(cam_rgb: np.ndarray, src: DcpProfile, neutral: np.ndarray, k: float, *, lut_path: Path,
           use_hsm: bool = True, out_space: str = "srgb", device: str = "auto") -> tuple[np.ndarray, dict]:
    dev = resolve_device(device)
    white, cct = src.white_of_neutral(neutral)
    m, hsm, hsm_srgb = src.to_scene_params(white)
    m_t = as_t(m, dev).T.contiguous()
    hsm_t = as_t(hsm, dev) if (use_hsm and hsm is not None) else None
    bt2020_t = as_t(XYZ_TO_BT2020 @ cat_bradford(XYZ_D50, XYZ_D65) @ PROPHOTO_TO_XYZ, dev).T.contiguous()
    lut_t = cube_t(lut_path, dev)

    def fn(c):
        pp = torch.clamp(c @ m_t, min=0.0)
        if hsm_t is not None:
            pp = apply_hsm_t(pp, hsm_t, srgb_encoded=hsm_srgb)
        lv = llog_t((pp * k) @ bt2020_t)
        d = apply_cube_t(lv, lut_t)
        lin709 = torch.clamp(d, 0.0, 1.0) ** 2.4
        return encode_from_srgb_t(srgb_oetf_t(lin709), out_space, dev)

    out = map_pixels(cam_rgb, fn, dev)
    return out, {"cct": cct}
