"""Metric depth for the bokeh stage: Apple Depth Pro 2 (S / B / L / H+) on a preview of the linear frame.

Weights live in a folder per size, `DepthPro2-<S|B|L|H>/` (config.json + model.safetensors), found in $ANYCAM_DEPTH_DIR.
The focal length comes from the photo (35 mm-equivalent in EXIF); the models are used without their FOV estimator.
"""
import os
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DEPTH_SIZES = ("s", "b", "l", "h")


def read_focal_35mm(raw_path: Path) -> float | None:
    """35 mm-equivalent focal length from the EXIF of a TIFF-based RAW, or None."""
    try:
        import tifffile
        with tifffile.TiffFile(str(raw_path)) as tf:
            t = tf.pages[0].tags
            ex = t["ExifTag"].value if "ExifTag" in t else {}
            v = ex.get("FocalLengthIn35mmFilm")
            if v:
                return float(v[0] if isinstance(v, (tuple, list)) else v)
    except Exception:
        pass
    return None


def read_fnum_35mm(raw_path: Path) -> float | None:
    """35 mm-equivalent f-number (the depth of field of the photo on a full frame) from the EXIF of a TIFF-based RAW, or None."""
    try:
        import tifffile
        with tifffile.TiffFile(str(raw_path)) as tf:
            t = tf.pages[0].tags
            ex = t["ExifTag"].value if "ExifTag" in t else {}
            q = lambda v: float(v[0]) / float(v[1]) if isinstance(v, (tuple, list)) else float(v)
            n, f, fe = ex.get("FNumber"), ex.get("FocalLength"), ex.get("FocalLengthIn35mmFilm")
            if n and f and fe:
                return q(n) * q(fe) / q(f)
    except Exception:
        pass
    return None


def _model_dir(size: str) -> Path:
    root = os.environ.get("ANYCAM_DEPTH_DIR")
    if not root:
        raise RuntimeError("set ANYCAM_DEPTH_DIR to the folder holding DepthPro2-<S|B|L|H>/")
    d = Path(root) / f"DepthPro2-{size.upper()}"
    if not (d / "model.safetensors").exists():
        raise FileNotFoundError(f"Depth Pro 2 {size.upper()} weights not found in {d}")
    return d


_cache: dict = {}
_orig_sdpa = F.scaled_dot_product_attention


def _matmul_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """Scaled dot-product attention by query chunks from plain matmuls, scores and softmax in float32 (in half precision
    the products of queries and keys overflow). The fallback when the fused kernel gave an invalid map: that kernel of this
    torch build returns whole-frame NaNs or garbage patches now and then on ViT sequences of 10k+ tokens."""
    if attn_mask is not None or is_causal or dropout_p:
        raise NotImplementedError("depth attention uses no mask, causality or dropout")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    out = torch.empty_like(q)
    qf, kf = q.float(), k.float()
    n, nk = q.shape[-2], k.shape[-2]
    chunk = max(256, int(2 ** 28 // max(nk * q.shape[-3] * q.shape[0], 1)))
    kt = kf.transpose(-1, -2)
    for i in range(0, n, chunk):
        sc = torch.matmul(qf[..., i:i + chunk, :] * scale, kt)
        out[..., i:i + chunk, :] = torch.matmul(torch.softmax(sc, dim=-1).to(v.dtype), v)
    return out


class _safe_attention:
    """Scope in which torch's scaled_dot_product_attention is the matmul version."""
    def __enter__(self):
        F.scaled_dot_product_attention = _matmul_sdpa

    def __exit__(self, *exc):
        F.scaled_dot_product_attention = _orig_sdpa


def preview_u8(cam_rgb: np.ndarray, wb: np.ndarray, long_side: int) -> np.ndarray:
    """Quick upright-agnostic display preview of linear camera RGB: white balance, exposure to the 99th percentile, gamma."""
    h, w, _ = cam_rgb.shape
    s = min(1.0, long_side / max(h, w))
    x = cv2.resize(cam_rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else cam_rgb
    x = x * (np.asarray(wb, np.float32) / float(wb[1]))[None, None]
    x = x / max(float(np.percentile(x, 99.5)), 1e-6)
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def estimate_depth(cam_rgb_upright: np.ndarray, wb: np.ndarray, focal_35mm: float, size: str = "l",
                   device: str | torch.device = "cuda", long_side: int = 2048) -> np.ndarray:
    """Metric depth in metres (h, w) of an upright linear frame, at <= long_side."""
    from depth_pro_2.model import DepthPro2, to_normalized_tensor
    dev = torch.device(device)
    def model_at(prec):
        key = (size, str(dev), prec)
        if key not in _cache:
            _cache.clear()
            _cache[key] = DepthPro2.from_pretrained(str(_model_dir(size)), precision=prec).to(dev).eval()
        return _cache[key]
    img = preview_u8(cam_rgb_upright, wb, long_side)
    h, w, _ = img.shape
    f_px = focal_35mm / 36.0 * max(h, w)          # full-frame equivalent: 36 mm across the long side
    x = to_normalized_tensor(img, dev)
    # half precision with the fused attention (within 0.2 % of float32; activations stay below 2e4); when that returns an
    # invalid map, float32 with the chunked attention. A whole map of NaN or negative depth is recognisable and is repeated.
    half = dev.type == "cuda"
    for attempt in range(4):
        fast = half and attempt < 2
        model = model_at(torch.float16 if fast else torch.float32)
        with torch.no_grad(), (nullcontext() if fast else _safe_attention()):
            depth = model.infer(x, f_px)["depth"].float().cpu().numpy()
        if not np.isnan(depth).any() and float((depth <= 0).mean()) < 0.01:      # +inf is the sky
            return np.nan_to_num(depth, posinf=1000.0).clip(0.1, 1000.0)
    raise RuntimeError("Depth Pro 2 returned an invalid depth map four times in a row")
