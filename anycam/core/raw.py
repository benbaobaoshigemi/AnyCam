"""RAW decoding: linear sensor-oriented demosaic, exposure baseline and EXIF metering metadata."""
import hashlib
import io
import json
import os
import math
import struct
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy
from threadpoolctl import threadpool_limits

from .color import ACR3_GREY_IN

# Fujifilm RAF: X100VI front-end input scale; folded into RAF baselines so all engines share
# the same scene-referred 18% grey convention (DR100 ~+0.451 EV).
RAF_INPUT_SCALE = 0.569589


@dataclass
class RawFrame:
    cam_rgb: np.ndarray          # (H, W, 3) float32 linear camera RGB, sensor orientation, [0, 1] of white level
    wb: np.ndarray               # camera white balance multipliers (R, G, B)
    neutral: np.ndarray          # camera neutral (G / wb)
    flip: int                    # LibRaw flip code applied by orient_np before export
    raf_dr_ev: float | None      # Fuji DR100/200/400 under-exposure in EV (RAF only)
    dng_baseline_ev: float       # DNG BaselineExposure (0 when absent)
    ev100: float | None
    iso: float | None

    def raw_base_ev(self, *, raf_input_scale: bool) -> float:
        """RAW intrinsic exposure offset that maps 18% grey to the engine's scene grey.

        raf_input_scale=True folds log2(RAF_INPUT_SCALE) into RAF files (Leica engines);
        False keeps the bare Fuji headroom (Fuji engine, which applies the scale itself).
        """
        if self.raf_dr_ev is None:
            return self.dng_baseline_ev
        base = float(np.log2(15360.0 / 3200.0) - 1.0 + self.raf_dr_ev)
        if raf_input_scale:
            base = float(np.log2(15360.0 / 3200.0) - 1.0 + np.log2(RAF_INPUT_SCALE) + self.raf_dr_ev)
        return base


def scene_exposure(frame: RawFrame, baseline_ev: float, ev: float = 0.0) -> float:
    """Scale mapping RealSensor 18% grey (ACR3 0.0941414 * 2^-be) to 0.18 scene units."""
    be = frame.raw_base_ev(raf_input_scale=True) + baseline_ev
    return float(2.0 ** (ev + be) * (0.18 / ACR3_GREY_IN))


def _raf_dr_ev(raw_obj) -> float:
    dr_ev = 0.0
    try:
        thumb = raw_obj.extract_thumb().data
        idx = thumb.find(b"FUJIFILM")
        if idx >= 0:
            n_mn = struct.unpack_from("<H", thumb, idx + 12)[0]
            for i in range(n_mn):
                tag, _, _, val = struct.unpack_from("<HHII", thumb, idx + 14 + i * 12)
                if tag == 0x1403 and val in (100, 200, 400):
                    dr_ev = float(np.log2(val / 100.0))
                    break
    except Exception:
        pass
    return dr_ev


def _read_metadata(raw_path: Path, raw_obj) -> tuple[float, float | None, float | None]:
    """(DNG BaselineExposure, EV100, ISO) from TIFF/EXIF tags, falling back to the embedded JPEG EXIF."""
    base_ev = 0.0
    ev100 = None
    iso_val = None
    rat = lambda v: float(v[0] / v[1]) if isinstance(v, tuple) else float(v)
    try:
        import tifffile
        with tifffile.TiffFile(str(raw_path)) as tf:
            t = tf.pages[0].tags
            if 50730 in t:
                base_ev = rat(t[50730].value)
            ex = t["ExifTag"].value if "ExifTag" in t else {}
            if "ISOSpeedRatings" in ex:
                iso_raw = ex["ISOSpeedRatings"]
                iso_val = float(iso_raw[0] if isinstance(iso_raw, (tuple, list)) else iso_raw)
            if "FNumber" in ex and "ExposureTime" in ex and iso_val:
                ev100 = math.log2(rat(ex["FNumber"]) ** 2 / rat(ex["ExposureTime"])) - math.log2(iso_val / 100.0)
    except Exception:
        pass

    if ev100 is None or iso_val is None:
        try:
            from PIL import Image
            thumb = raw_obj.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                exif = Image.open(io.BytesIO(thumb.data)).getexif().get_ifd(0x8769)
                if iso_val is None and 34855 in exif:
                    iv = exif[34855]
                    iso_val = float(iv[0] if isinstance(iv, (tuple, list)) else iv)
                if ev100 is None and 33437 in exif and 33434 in exif and iso_val:
                    fn, et = float(exif[33437]), float(exif[33434])
                    ev100 = math.log2((fn ** 2) / et) - math.log2(iso_val / 100.0)
        except Exception:
            pass
    return base_ev, ev100, iso_val


CACHE_LIMIT = 8 << 30                    # bytes kept in the decode cache; the least recently used go first


def _cache_dir() -> Path:
    return Path(os.environ.get("ANYCAM_CACHE_DIR") or Path.home() / ".cache" / "anycam" / "raw")


def _cache_key(raw_path: Path, half_size: bool) -> str:
    """The file (path, size, time) and the decoder: this module's source, LibRaw's version."""
    st = raw_path.stat()
    h = hashlib.sha1(f"{raw_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{half_size}|{rawpy.libraw_version}".encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def load_raw(raw_path: Path, half_size: bool = False, cache: bool = True) -> RawFrame:
    """Linear demosaic in sensor orientation. LibRaw (rawpy) decodes and demosaics (AHD) only: camera RGB, white balance
    1/1/1, linear, no automatic brightness; no colour of LibRaw or of the RAW's embedded matrices is used.

    cache: keep the decode (16-bit, bit for bit what the decode gives) and reuse it while the file and this module are unchanged.
    """
    raw_path = Path(raw_path)
    if cache:
        d = _cache_dir(); f = d / (_cache_key(raw_path, half_size) + ".npz")
        if f.exists():
            try:
                z = np.load(f)
                os.utime(f)
                m = json.loads(str(z["meta"]))
                return RawFrame(z["u16"].astype(np.float32) / 65535.0, np.array(m["wb"]), np.array(m["neutral"]), m["flip"],
                                m["raf_dr"], m["base_ev"], m["ev100"], m["iso"])
            except Exception:
                f.unlink(missing_ok=True)
        fr, u16 = _decode(raw_path, half_size)
        d.mkdir(parents=True, exist_ok=True)
        meta = dict(wb=fr.wb.tolist(), neutral=fr.neutral.tolist(), flip=fr.flip, raf_dr=fr.raf_dr_ev, base_ev=fr.dng_baseline_ev, ev100=fr.ev100, iso=fr.iso)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, u16=u16, meta=json.dumps(meta)); os.replace(tmp, f)
        files = sorted(d.glob("*.npz"), key=lambda q: q.stat().st_mtime, reverse=True)
        total = 0
        for q in files:
            total += q.stat().st_size
            if total > CACHE_LIMIT and q != f:
                q.unlink(missing_ok=True)
        return fr
    return _decode(raw_path, half_size)[0]


def _decode(raw_path: Path, half_size: bool) -> tuple[RawFrame, np.ndarray]:
    with rawpy.imread(str(raw_path)) as raw:
        wb = np.array(raw.camera_whitebalance[:3], dtype=np.float64)
        neutral = float(wb[1]) / np.maximum(wb, 1e-9)
        flip = int(raw.sizes.flip)
        dng_base_ev, ev100, iso_val = _read_metadata(raw_path, raw)
        is_raf = raw_path.suffix.lower() == ".raf"
        raf_dr = _raf_dr_ev(raw) if is_raf else None
        # LibRaw's OpenMP X-Trans interpolation races (repeat decodes of one RAF differ on ~0.03 % of
        # pixels at full size, ~12 % at half size); X-Trans decodes run on one thread, Bayer and
        # linear DNG stay multi-threaded (they are deterministic).
        xtrans = raw.raw_pattern is not None and raw.raw_pattern.shape == (6, 6)
        with threadpool_limits(limits=1, user_api="openmp") if xtrans else nullcontext():
            u16 = raw.postprocess(
                half_size=half_size,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                gamma=(1, 1),
                no_auto_bright=True,
                output_bps=16,
                user_wb=[1, 1, 1, 1],
                output_color=rawpy.ColorSpace.raw,
                adjust_maximum_thr=0.0,
                user_flip=0,
            )
    cam_rgb = u16.astype(np.float32) / 65535.0
    return RawFrame(cam_rgb, wb, neutral, flip, raf_dr, 0.0 if is_raf else dng_base_ev, ev100, iso_val), u16


def orient_np(img: np.ndarray, flip: int) -> np.ndarray:
    """Apply LibRaw flip orientation (same result as rawpy's own user_flip=None output); returns a contiguous array."""
    if flip == 3:
        return np.ascontiguousarray(np.rot90(img, 2, (0, 1)))
    if flip in (5, 8):
        return np.ascontiguousarray(np.rot90(img, 1, (0, 1)))
    if flip == 6:
        return np.ascontiguousarray(np.rot90(img, 3, (0, 1)))
    return img


def unorient_np(img: np.ndarray, flip: int) -> np.ndarray:
    """Inverse of orient_np: back to sensor orientation."""
    if flip == 3:
        return np.ascontiguousarray(np.rot90(img, 2, (0, 1)))
    if flip in (5, 8):
        return np.ascontiguousarray(np.rot90(img, 3, (0, 1)))
    if flip == 6:
        return np.ascontiguousarray(np.rot90(img, 1, (0, 1)))
    return img
