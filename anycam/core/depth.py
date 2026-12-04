"""Metric depth for the bokeh stage: Apple Depth Pro 2 (S / B / L / H+) on a preview of the linear frame.

Weights live in a folder per size, `DepthPro2-<S|B|L|H>/` (config.json + model.safetensors), found in $ANYCAM_DEPTH_DIR.
The focal length comes from the photo (35 mm-equivalent in EXIF); the models are used without their FOV estimator.
"""
import os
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
    """Scaled dot-product attention by query chunks from plain matmuls.

    The fused memory-efficient kernel of this torch build (there is no flash kernel on Windows) returns whole-frame NaNs,
    garbage patches or illegal memory accesses now and then on ViT sequences of 10k+ tokens, with or without padding.
    Chunked matmuls are repeatable.
    """
    if attn_mask is not None or is_causal or dropout_p:
        raise NotImplementedError("depth attention uses no mask, causality or dropout")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    out = torch.empty_like(q)
    n, nk = q.shape[-2], k.shape[-2]
    chunk = max(256, int(2 ** 28 // max(nk * q.shape[-3] * q.shape[0], 1)))
    kt = k.transpose(-1, -2)
    for i in range(0, n, chunk):
        sc = torch.matmul(q[..., i:i + chunk, :] * scale, kt)
        out[..., i:i + chunk, :] = torch.matmul(torch.softmax(sc, dim=-1), v)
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
    key = (size, str(dev))
    if key not in _cache:
        prec = torch.float32                   # fp16 overflows in the ViT (activations ~1e5); bf16 patches the depth
        _cache.clear()
        model = DepthPro2.from_pretrained(str(_model_dir(size)), precision=prec).to(dev).eval()
        _cache[key] = model
    model = _cache[key]
    img = preview_u8(cam_rgb_upright, wb, long_side)
    h, w, _ = img.shape
    f_px = focal_35mm / 36.0 * max(h, w)          # full-frame equivalent: 36 mm across the long side
    x = to_normalized_tensor(img, dev)
    for _ in range(4):
        with torch.no_grad(), _safe_attention():
            depth = model.infer(x, f_px)["depth"].float().cpu().numpy()
        # Depth Pro 2 on this GPU/driver now and then returns a whole map of NaN or negative depth (cause not isolated:
        # it happens with fused and plain attention, fp16, bf16 and fp32); such a map is recognisable and the run is repeated.
        if not np.isnan(depth).any() and float((depth <= 0).mean()) < 0.01:      # +inf is the sky
            return np.nan_to_num(depth, posinf=1000.0).clip(0.1, 1000.0)
    raise RuntimeError("Depth Pro 2 returned an invalid depth map four times in a row")
