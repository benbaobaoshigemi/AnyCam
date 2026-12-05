"""Shared Leica highlight soft-shoulder and extended-range math (port of leica_shoulder.h)."""
import math

import numpy as np
import torch


def _srgb_decode_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb_decode_t(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-9) ** 2.4)


def srgb_decode_signed_t(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs()
    mag = torch.where(ax <= 0.04045, ax / 12.92, ((ax + 0.055) / 1.055).clamp_min(1e-9) ** 2.4)
    return torch.where(x < 0.0, -mag, mag)


def srgb_encode_scalar(x: float) -> float:
    return 12.92 * max(x, 0.0) if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055


class LeicaHighlight:
    """Smooth highlight roll-off (soft shoulder) or power-law HDR extension above curve 0.9."""

    MASTER_SLOPE = 0.6

    def __init__(self, curve: np.ndarray, sensor_clip: float):
        c = np.asarray(curve, dtype=np.float64).reshape(-1)
        n = len(c)
        k = 1
        while k < n - 2 and c[k] < 0.9:
            k += 1
        self.curve = c.astype(np.float32)
        self.knee = float(k)
        self.knee_light = float(_srgb_decode_np(c[k : k + 1])[0])
        lo = int(k * 0.88)
        hi = min(int(k * 1.12), n)
        xs = np.log(np.arange(lo, hi, dtype=np.float64) / k)
        ys = np.log(np.clip(_srgb_decode_np(c[lo:hi]), 1e-12, None))
        sx, sy = float(xs.sum()), float(ys.sum())
        sxx, sxy = float((xs * xs).sum()), float((xs * ys).sum())
        m = float(len(xs))
        self.slope = (m * sxy - sx * sy) / max(m * sxx - sx * sx, 1e-12)
        room = math.log((n - 1) / self.knee)
        self.range = max(math.log(max(float(sensor_clip), 1.0) / self.knee), 0.0)
        self.bend = 1.0 / (1.0 / room - 1.0 / self.range) if self.range > room and room > 0.0 else 0.0

    def soft_t(self, x: torch.Tensor, curve_t: torch.Tensor) -> torch.Tensor:
        """Soft-shoulder sRGB-encoded output for tone indices x (unclipped float32)."""
        n = len(curve_t)
        u = torch.log((x / self.knee).clamp_min(1.0))
        mapped = self.knee * torch.exp(u / (1.0 + u / self.bend)) if self.bend > 0.0 else x
        pos = torch.where(x <= self.knee, x, mapped).clamp(0.0, float(n - 1))
        i0 = torch.floor(pos).long().clamp(0, n - 2)
        f = pos - i0.to(torch.float32)
        return curve_t[i0] * (1.0 - f) + curve_t[i0 + 1] * f

    def extended_linear_t(self, x: torch.Tensor, curve_t: torch.Tensor, peak: float) -> torch.Tensor:
        """Power-law linear highlight extension above the knee, clamped at peak."""
        n = len(curve_t)
        i0 = torch.floor(x.clamp(0.0, float(n - 1))).long().clamp(0, n - 1)
        base_lin = srgb_decode_t(curve_t[i0])
        ext = self.knee_light * (x / self.knee).clamp_min(1.0).pow(self.MASTER_SLOPE)
        return torch.where(x <= self.knee, base_lin, ext).clamp_max(peak)
