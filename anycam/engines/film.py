"""FotuFilm spectral-physical film engine (44 stocks, darkroom prints, GPU LUT + grain & halation).

Single-DCP colorimetric transfer:
  RealSensor RAW -> Adobe Standard ForwardMatrix + HueSatMap -> VirtualScene (ProPhoto D50, 18% grey = 0.18)
  -> [physical halation] -> 65^3 ProPhoto headroom LUT + [Poisson clump grain] -> Display P3 -> --out-space.
"""
import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..core.color import BRADFORD, BRADFORD_INV, P3_TO_XYZ, PROPHOTO_TO_XYZ, SRGB_TO_XYZ, XYZ_D50, XYZ_D65
from ..core.dcp import DcpProfile
from ..core.gpu import apply_hsm_t, as_t, map_pixels, resolve_device
from ..core.output import encode_from_srgb_t, srgb_oetf_t
from ..core.raw import RawFrame, orient_np, scene_exposure
from .film_model import FilmOptions, FotuData, PreparedFilm, load_fotufilm_data
from .film_spatial import FRAMES, apply_grain_to_code_gpu, apply_halation_gpu

DEFAULT_FILM_BIN = Path(__file__).resolve().parent.parent.parent / "assets" / "film" / "fotufilm.bin"
DEFAULT_FILM_CATALOG = Path(__file__).resolve().parent.parent.parent / "assets" / "film" / "catalog.json"

ACR3_GREY_IN = 0.0941414
LATTICE_N = 65
NORMAL_TOP = 2.88
AXIS_NORMAL = 0.8
HEADROOM_STOPS = 7.0
PP_GAMMA = 1.8

_CAT_D50_D65 = BRADFORD_INV @ np.diag((BRADFORD @ XYZ_D65) / (BRADFORD @ XYZ_D50)) @ BRADFORD
_P3_TO_PP = np.linalg.inv(PROPHOTO_TO_XYZ) @ np.linalg.inv(_CAT_D50_D65) @ P3_TO_XYZ
_PP_TO_P3 = np.linalg.inv(P3_TO_XYZ) @ _CAT_D50_D65 @ PROPHOTO_TO_XYZ
_P3_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ) @ P3_TO_XYZ


def axis_to_scene(u: np.ndarray) -> np.ndarray:
    uc = np.clip(u, 0.0, 1.0)
    lo = NORMAL_TOP * np.power(uc / AXIS_NORMAL, PP_GAMMA)
    hi = NORMAL_TOP * np.exp2(HEADROOM_STOPS * (uc - AXIS_NORMAL) / (1.0 - AXIS_NORMAL))
    return np.where(uc <= AXIS_NORMAL, lo, hi)


def scene_to_axis_t(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp_min(0.0)
    lo = AXIS_NORMAL * torch.pow((xc / NORMAL_TOP).clamp(0.0, 1.0), 1.0 / PP_GAMMA)
    hi = (AXIS_NORMAL + (1.0 - AXIS_NORMAL) * torch.log2((xc / NORMAL_TOP).clamp_min(1.0)) / HEADROOM_STOPS).clamp_max(1.0)
    return torch.where(xc <= NORMAL_TOP, lo, hi)


def load_catalog(path: Path = DEFAULT_FILM_CATALOG) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["films"]


def _cache_dir() -> Path:
    base = Path(os.environ.get("ANYCAM_CACHE_DIR") or Path.home() / ".cache" / "anycam")
    return base / "film"


def _lattice_key(data: FotuData, o: FilmOptions) -> str:
    payload = (
        f"v1|{data.digest}|{o.film}|{o.medium}|{o.print_stock}|{o.style}|{o.grade:.4f}|{o.push:.4f}|"
        f"{o.expired_years:.4f}|{o.filter_id}|{o.shutter_seconds:.6g}|{o.dir_strength:.4f}|{o.bleach:.4f}|"
        f"{o.viewing_kelvin:.1f}|{o.printer_preflash:.4f}|{o.camera_preflash:.4f}|{int(o.printer_filter)}|"
        f"{o.magenta:.4f}|{o.yellow:.4f}|{o.printer_lights}|{int(o.negative_scanner)}|"
        f"{o.shadow_detail:.4f}|{o.highlight_detail:.4f}"
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:24]


def get_lattice(data: FotuData, prepared: PreparedFilm, cache: bool = True) -> np.ndarray:
    """Return (65, 65, 65, 3) float32 ProPhoto 1.8 lattice [B][G][R][3], cached on disk."""
    cdir = _cache_dir()
    cpath = cdir / f"{_lattice_key(data, prepared.options)}.npy"
    if cache and cpath.is_file():
        arr = np.load(cpath)
        if arr.shape == (LATTICE_N, LATTICE_N, LATTICE_N, 3):
            return arr

    ax = np.linspace(0.0, 1.0, LATTICE_N, dtype=np.float64)
    sc = axis_to_scene(ax)
    bb, gg, rr = np.meshgrid(sc, sc, sc, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    out_pp = np.empty_like(pts, dtype=np.float32)
    chunk = 65536
    for s0 in range(0, len(pts), chunk):
        p3 = prepared.render_p3_linear(pts[s0:s0 + chunk])
        pp = np.maximum(p3 @ _P3_TO_PP.T, 0.0)
        out_pp[s0:s0 + chunk] = np.clip(np.power(pp, 1.0 / PP_GAMMA), 0.0, 1.0).astype(np.float32)
    lat = out_pp.reshape(LATTICE_N, LATTICE_N, LATTICE_N, 3)
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp.npy")
        np.save(tmp, lat)
        os.replace(tmp, cpath)
    return lat


def exposure(frame: RawFrame, src: DcpProfile, ev: float) -> tuple[float, float]:
    """(k_scene: RealSensor 18% grey -> 0.18 ProPhoto D50, pp_clip: neutral white level in scene units)."""
    k_scene = scene_exposure(frame, src.baseline_ev, ev)
    pp_clip = k_scene / max(1.0, float(np.max(frame.neutral)))
    return k_scene, pp_clip


def render(cam_rgb: np.ndarray, src: DcpProfile, neutral: np.ndarray, k_scene: float, pp_clip: float,
           options: FilmOptions, *, flip: int = 0, film_bin: Path = DEFAULT_FILM_BIN,
           grain: bool = True, halation: bool = True, frame_size: str = "135",
           light_boost: str = "moderate", grain_seed: int = 0,
           use_hsm: bool = True, cache_lattice: bool = True,
           out_space: str = "srgb", device: str = "auto", chunk_pixels: int = 8_000_000) -> tuple[np.ndarray, dict]:
    """Render RealSensor RAW -> VirtualScene ProPhoto D50 -> FotuFilm + halation/grain -> display."""
    if frame_size not in FRAMES:
        raise ValueError(f"film: --frame must be one of {', '.join(FRAMES)}, got '{frame_size}'")
    dev = resolve_device(device)
    data = load_fotufilm_data(film_bin)
    prepared = PreparedFilm(data, options)
    lat = get_lattice(data, prepared, cache=cache_lattice)

    white, cct = src.white_of_neutral(neutral)
    m, hsm, hsm_srgb = src.to_scene_params(white)
    m_t = as_t(m * k_scene, dev).T.contiguous()
    hsm_t = as_t(hsm, dev) if (use_hsm and hsm is not None) else None
    lat_vol = as_t(lat, dev).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    pp_to_p3_t = as_t(_PP_TO_P3, dev).T.contiguous()
    p3_to_srgb_t = as_t(_P3_TO_SRGB, dev).T.contiguous()

    def to_pp_scene(c: torch.Tensor) -> torch.Tensor:
        pp = torch.clamp(c @ (m_t / k_scene), min=0.0)
        if hsm_t is not None:
            pp = apply_hsm_t(pp, hsm_t, srgb_encoded=hsm_srgb)
        return pp * k_scene

    with torch.no_grad():
        pp_np = map_pixels(cam_rgb, to_pp_scene, dev, chunk_pixels)
        pp_np = orient_np(pp_np, flip)
        H, W, _ = pp_np.shape

        use_spatial = (halation and bool(np.any(prepared.stock.halation.matrix > 0))) or (grain and prepared.stock.grain.strength > 0.0)
        spatial_skipped = bool(use_spatial and (H * W > 80_000_000))
        if spatial_skipped:
            warnings.warn(f"film: image has {H * W} pixels (>80M); skipping halation and grain", RuntimeWarning)
        if use_spatial and not spatial_skipped:
            pp_t = torch.from_numpy(np.ascontiguousarray(pp_np)).to(device=dev, dtype=torch.float32)
            if halation:
                pp_t = apply_halation_gpu(pp_t, prepared, pp_clip, frame_size, light_boost)
            code_t = scene_to_axis_t(pp_t)
            if grain:
                code_t = apply_grain_to_code_gpu(code_t, prepared, axis_to_scene, frame_size, grain_seed)
            flat_code = code_t.reshape(-1, 3)
            out_flat = torch.empty_like(flat_code)
            for s0 in range(0, flat_code.shape[0], chunk_pixels):
                part = flat_code[s0:s0 + chunk_pixels]
                g = (part.clamp(0.0, 1.0) * 2.0 - 1.0).view(1, 1, 1, -1, 3)
                enc_pp = F.grid_sample(lat_vol, g, mode="bilinear", padding_mode="border", align_corners=True).view(3, -1).T
                lin_p3 = (enc_pp.clamp(0.0, 1.0) ** PP_GAMMA) @ pp_to_p3_t
                if out_space == "p3":
                    out_flat[s0:s0 + chunk_pixels] = srgb_oetf_t(lin_p3.clamp(0.0, 1.0))
                else:
                    lin_srgb = torch.clamp(lin_p3 @ p3_to_srgb_t, 0.0, 1.0)
                    out_flat[s0:s0 + chunk_pixels] = encode_from_srgb_t(srgb_oetf_t(lin_srgb), out_space, dev)
            out_np = out_flat.view(H, W, 3).cpu().numpy()
        else:
            def eval_lat(c: torch.Tensor) -> torch.Tensor:
                code = scene_to_axis_t(c)
                g = (code.clamp(0.0, 1.0) * 2.0 - 1.0).view(1, 1, 1, -1, 3)
                enc_pp = F.grid_sample(lat_vol, g, mode="bilinear", padding_mode="border", align_corners=True).view(3, -1).T
                lin_p3 = (enc_pp.clamp(0.0, 1.0) ** PP_GAMMA) @ pp_to_p3_t
                if out_space == "p3":
                    return srgb_oetf_t(lin_p3.clamp(0.0, 1.0))
                lin_srgb = torch.clamp(lin_p3 @ p3_to_srgb_t, 0.0, 1.0)
                return encode_from_srgb_t(srgb_oetf_t(lin_srgb), out_space, dev)
            out_np = map_pixels(pp_np, eval_lat, dev, chunk_pixels)

    return out_np, {"cct": float(cct), "stock": prepared.stock.id, "spatial_skipped": spatial_skipped}
