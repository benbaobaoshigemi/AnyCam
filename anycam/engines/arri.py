"""ARRI LogC3: single-DCP scene -> ALEXA Wide Gamut 3 / LogC3 (EI 800) -> ARRI Look Library -> ARRI display transform.

The source Adobe Standard ForwardMatrix + HueSatMap give scene colorimetry in linear ProPhoto D50; nothing past that
is camera calibrated, so the ARRI side is published maths and ARRI's own 3D LUTs:
  ProPhoto D50 -> XYZ -> Bradford D50->D65 -> XYZ->AWG3 ("ALEXA Log C Curve - Usage in VFX") -> LogC3 EI 800
  -> optional Look Library look (LogC3 -> LogC3) -> display LUT:
     sdr  ARRI_LogC3-to-Gamma24_Rec709_D65-Classic (K1S1), BT.1886 decoded, then the chosen --out-space
     hdr  ARRI_LogC3-to-St2084_2K_P3-D65_DW203_v2 (PQ, 2000 nit peak, diffuse white 203 nit), written as-is

Exposure: the DNG's BaselineExposure is relative to the Adobe reference render's zero point (dng_render.cpp):
raw x -> (x - black) / (2^-BE - black) with black = Shadows 5 x 0.001, then the ACR3 default tone curve, whose
output 0.18 (display mid grey) sits at input 0.0941414. That raw value is placed at LogC3's 18 % grey = 0.18.

The ARRI LUTs are not shipped: --arri-dir (or ANYCAM_ARRI_DIR) points at a folder holding LUTs/ (ARRI LogC3 LUT
Package) and LookLibrary/ (ARRI Look Library LogC3, log-to-log 3D LUTs), both from arri.com.
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..core.color import PROPHOTO_TO_XYZ, SRGB_TO_XYZ, XYZ_D50, XYZ_D65, cat_bradford
from ..core.dcp import DcpProfile
from ..core.gpu import apply_hsm_t, as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame

XYZ_TO_AWG3 = np.array([[1.789066, -0.482534, -0.200076],
                        [-0.639849, 1.396400, 0.194432],
                        [-0.041532, 0.082335, 0.878868]], dtype=np.float64)
EI800 = dict(cut=0.010591, a=5.555556, b=0.052272, c=0.247190, d=0.385537, e=5.367655, f=0.092809)
ACR3_GREY_IN = 0.0941414
ACR_BLACK = 5.0 * 0.001
DISPLAYS = {
    "sdr": "ARRI_LogC3-to-Gamma24_Rec709_D65-Classic_33.cube",
    "hdr": "ARRI_LogC3-to-St2084_2K_P3-D65_DW203_v2_65.cube",
}
PQ_PEAK_NITS = 2000.0
DIFFUSE_WHITE_NITS = 203.0


def arri_dir(arg: Path | None) -> Path:
    d = arg or (Path(os.environ["ANYCAM_ARRI_DIR"]) if os.environ.get("ANYCAM_ARRI_DIR") else None)
    if d is None or not (Path(d) / "LUTs").is_dir():
        raise SystemExit("arri: --arri-dir (or ANYCAM_ARRI_DIR) must hold LUTs/ (ARRI LogC3 LUT Package) and LookLibrary/")
    return Path(d)


def list_looks(root: Path) -> list[str]:
    return sorted(p.stem for p in (root / "LookLibrary").glob("*.cube"))


def find_look(root: Path, code: str) -> Path:
    hits = sorted((root / "LookLibrary").glob(f"{code} *.cube"))
    if len(hits) != 1:
        raise SystemExit(f"arri: look '{code}' not found (use the 4-digit number, see --list-looks)")
    return hits[0]


@lru_cache(maxsize=8)
def read_cube(path: Path) -> np.ndarray:
    """.cube -> (n, n, n, 3) float32 indexed [b][g][r] (R fastest), domain 0..1."""
    n, rows = None, []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s[0] == "#":
            continue
        if s.startswith("LUT_3D_SIZE"):
            n = int(s.split()[1])
        elif s[0].isdigit() or s[0] in "-.":
            rows.append(s.split())
        elif s.startswith(("DOMAIN_MIN", "DOMAIN_MAX")):
            if [float(v) for v in s.split()[1:]] != ([0.0] * 3 if "MIN" in s else [1.0] * 3):
                raise ValueError(f"{path}: non-unit {s.split()[0]} is not supported")
    return np.asarray(rows, np.float32).reshape(n, n, n, 3)


def apply_cube_t(x: torch.Tensor, vol: torch.Tensor) -> torch.Tensor:
    """Trilinear lookup of (N, 3) in [0, 1]; vol is (1, 3, n_b, n_g, n_r)."""
    g = (torch.clamp(x, 0.0, 1.0) * 2.0 - 1.0).view(1, -1, 1, 1, 3)
    return torch.nn.functional.grid_sample(vol, g, mode="bilinear", align_corners=True).view(3, -1).T


def cube_t(path: Path, dev: torch.device) -> torch.Tensor:
    return as_t(read_cube(path), dev).permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def logc3_t(x: torch.Tensor) -> torch.Tensor:
    p = EI800
    return torch.where(x > p["cut"], p["c"] * torch.log10(torch.clamp(p["a"] * x + p["b"], min=1e-12)) + p["d"],
                       p["e"] * x + p["f"])


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> float:
    """Scene gain putting the Adobe reference render's display mid grey at 0.18."""
    be = frame.raw_base_ev(raf_input_scale=True) + src.baseline_ev
    white = 2.0 ** -max(0.0, be)
    x_grey = ACR_BLACK + ACR3_GREY_IN * (white - ACR_BLACK)
    return float(2.0 ** ev * 0.18 / x_grey)


def pq_eotf_t(e: torch.Tensor) -> torch.Tensor:
    """ST 2084 code -> nits."""
    m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    p = torch.clamp(e, 0.0, 1.0) ** (1.0 / m2)
    return 10000.0 * (torch.clamp(p - c1, min=0.0) / (c2 - c3 * p)) ** (1.0 / m1)


def render(cam_rgb: np.ndarray, src: DcpProfile, neutral: np.ndarray, k: float, *, look: Path | None, display: str,
           root: Path, use_hsm: bool = True, out_space: str = "srgb", device: str = "auto") -> tuple[np.ndarray, dict]:
    dev = resolve_device(device)
    white, cct = src.white_of_neutral(neutral)
    m, hsm, hsm_srgb = src.to_scene_params(white)
    m_t = as_t(m, dev).T.contiguous()
    hsm_t = as_t(hsm, dev) if (use_hsm and hsm is not None) else None
    awg_t = as_t(XYZ_TO_AWG3 @ cat_bradford(XYZ_D50, XYZ_D65) @ PROPHOTO_TO_XYZ, dev).T.contiguous()
    look_t = cube_t(look, dev) if look is not None else None
    disp_t = cube_t(root / "LUTs" / DISPLAYS[display], dev)

    def fn(c):
        pp = torch.clamp(c @ m_t, min=0.0)
        if hsm_t is not None:
            pp = apply_hsm_t(pp, hsm_t, srgb_encoded=hsm_srgb)
        lc = logc3_t((pp * k) @ awg_t)
        if look_t is not None:
            lc = apply_cube_t(lc, look_t)
        d = apply_cube_t(lc, disp_t)
        if display == "hdr":
            return d  # PQ-encoded P3 D65, full range
        lin709 = torch.clamp(d, 0.0, 1.0) ** 2.4  # BT.1886 (black 0) -> display-linear Rec.709 = sRGB primaries
        return encode_from_srgb_t(srgb_oetf_t(lin709), out_space, dev)

    out = map_pixels(cam_rgb, fn, dev)
    info = {"cct": cct}
    if display == "hdr":
        nits = pq_eotf_t(torch.from_numpy(out.reshape(-1, 3)))
        info["peak_nits"] = float(nits.max())
        info["median_nits"] = float(nits.mean(1).median())
    return out, info
