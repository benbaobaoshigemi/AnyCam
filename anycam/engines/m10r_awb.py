"""Leica M10-R auto white balance, presets, 63-step Kelvin ladder, and 64x64 lattice sampler."""
import struct
from pathlib import Path

import numpy as np

DEFAULT_M10R_AWB = Path(__file__).resolve().parent.parent.parent / "assets" / "m10r" / "m10r_awb.bin"
WHITE_LEVEL = 15000.0
RAW_MAX = 16383.0

PRESET_NAMES = {
    "daylight": 0,
    "cloudy": 1,
    "shade": 2,
    "tungsten": 3,
    "fluoro_warm": 4,
    "fluoro_cool": 5,
    "flash": 6,
}

KELVIN_STEPS = np.array(
    list(range(2000, 5001, 100)) + list(range(5200, 8001, 200)) + list(range(8300, 13101, 300)),
    dtype=np.float64,
)

# Signed offsets for M10-R cluster weight modifiers
_LOW_PCT_SLOTS = (
    (0x4A, 0x16, 0x2A, 0x68),
    (0x4C, 0x18, 0x2C, 0x6A),
    (0x4E, 0x1A, 0x2E, 0x6C),
    (0x50, 0x1C, 0x32, 0x6E),
    (0x52, 0x1C, 0x34, 0x70),
    (0x54, 0x1C, 0x36, 0x72),
    (0x56, 0x1C, 0x38, 0x74),
    (0x58, 0x1C, 0x3A, 0x76),
    (0x5A, 0x1C, 0x3C, 0x78),
)


def _tdiv(a: int, b: int) -> int:
    """Integer division truncated toward zero."""
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


class M10rAwb:
    """Leica M10-R AWB solver backed by assets/m10r/m10r_awb.bin."""

    def __init__(self, path: Path = DEFAULT_M10R_AWB):
        b = Path(path).read_bytes()
        if len(b) != 40672 or b[:8] != b"M10RAWB1":
            raise ValueError(f"Invalid M10-R AWB block in {path}")
        at = 8

        def i16(n: int) -> list[int]:
            nonlocal at
            v = list(struct.unpack_from(f"<{n}h", b, at))
            at += 2 * n
            return v

        def i32(n: int) -> list[int]:
            nonlocal at
            v = list(struct.unpack_from(f"<{n}i", b, at))
            at += 4 * n
            return v

        def u16(n: int) -> list[int]:
            nonlocal at
            v = list(struct.unpack_from(f"<{n}H", b, at))
            at += 2 * n
            return v

        self.x0, self.x1, self.y0, self.y1 = i16(4)
        self.pct_m, self.pct_min, self.pct_cut = i16(3)
        self.bv_diff = i16(6)
        self.z1_a, self.z1_b, self.z1_c = i16(3)
        self.def_x = i16(17)
        self.def_y = i16(17)
        bv = i32(64)
        self.bv_curves = [bv[r * 8:(r + 1) * 8] for r in range(8)]
        pxy = i16(16)
        self.presets_xy = [(pxy[2 * i], pxy[2 * i + 1]) for i in range(8)]
        kxy = i16(126)
        self.kelvin_xy = [(kxy[2 * i], kxy[2 * i + 1]) for i in range(63)]
        self.lo_still, self.hi_still, self.lo_live, self.hi_live = u16(4)
        cal = u16(8)
        g_h = cal[1] + cal[2]
        g_l = cal[5] + cal[6]
        self.sb = _tdiv(cal[3] << 13, g_h)
        self.r8 = _tdiv(cal[0] << 13, g_h)
        self.sl = _tdiv(cal[7] << 13, g_l)
        self.r5 = _tdiv(cal[4] << 13, g_l)
        self.zone_lut = np.frombuffer(b, np.uint8, 40000, at).reshape(200, 200).copy()

    def gains_at(self, fx: int, fy: int) -> tuple[int, int, int]:
        """Plane point -> Q8 gains (R, 256, B)."""
        dx_g = _tdiv((self.sb - self.sl) << 2, self.x0 - self.x1) if self.x0 != self.x1 else 0
        dy_g = _tdiv((self.r8 - self.r5) << 2, self.y0 - self.y1) if self.y0 != self.y1 else 0
        rx = ((fx - self.x1) * dx_g + (self.sl << 2)) >> 6
        by_v = ((fy - self.y1) * dy_g + (self.r5 << 2)) >> 6
        g_r = 0 if rx == 0 else _tdiv(0x10000, rx)
        g_b = 0 if by_v == 0 else _tdiv(0x10000, by_v)
        return g_r, 256, g_b

    def preset(self, name_or_idx: str | int) -> tuple[int, int]:
        if isinstance(name_or_idx, str):
            idx = PRESET_NAMES[name_or_idx.strip().lower()]
        else:
            idx = int(name_or_idx)
        return self.presets_xy[max(0, min(len(self.presets_xy) - 1, idx))]

    def kelvin(self, k: float) -> tuple[int, int]:
        kc = float(np.clip(k, KELVIN_STEPS[0], KELVIN_STEPS[-1]))
        i = 0
        while i < len(KELVIN_STEPS) - 2 and KELVIN_STEPS[i + 1] < kc:
            i += 1
        a, b = float(KELVIN_STEPS[i]), float(KELVIN_STEPS[i + 1])
        t = 0.0 if kc <= a else (kc - a) / (b - a)
        x = int(round(self.kelvin_xy[i][0] + (self.kelvin_xy[i + 1][0] - self.kelvin_xy[i][0]) * t))
        y = int(round(self.kelvin_xy[i][1] + (self.kelvin_xy[i + 1][1] - self.kelvin_xy[i][1]) * t))
        return x, y

    def _bv_weight(self, cid: int, ext_bv: int) -> int:
        w_pos, b1, b2, b3, b4, b5, b6, w_neg = self.bv_curves[cid]
        if b1 >= ext_bv:
            r = 0
        elif ext_bv < b2:
            r = _tdiv((ext_bv - b1) * w_pos, b2 - b1)
        elif ext_bv <= b3:
            r = w_pos
        elif ext_bv <= b4:
            r = w_pos + (b3 - ext_bv) * _tdiv(w_pos, b4 - b3)
        elif ext_bv <= b5:
            r = 0
        elif ext_bv <= b6:
            r = _tdiv((ext_bv - b5) * w_neg, b6 - b5)
        else:
            r = w_neg
        return r >> 8

    def _bv_diff_weights(self, dw: dict[int, int], ext_bv: int, ir: int = 0) -> None:
        b1, b2, b3, b4, w_pos, w_neg = self.bv_diff
        diff = (ext_bv - ir) & 0xFFFF
        if diff >= 0x8000:
            diff -= 0x10000
        if b1 >= diff:
            v = w_neg
        elif diff < b2:
            v = _tdiv((b1 - diff) * w_neg, b2 - b1) + w_neg
        elif b3 >= diff:
            v = 0
        elif diff >= b4:
            v = w_pos
        else:
            v = _tdiv((diff - b3) * w_pos, b4 - b3)
        if ext_bv < -80:
            v = 0
        elif ext_bv < 0:
            v = _tdiv(ext_bv + 80, 80) * v
        if v < 0:
            for zoff in (0x6E, 0x70, 0x72, 0x76, 0x78):
                dw[zoff] = v
        dw[0x5C] = dw[0x5E] = _tdiv(-v, 25)

    def _pct_weight(self, p: int) -> int:
        if self.pct_m <= self.pct_min or p > 100:
            return 0
        if p <= self.pct_cut:
            v = _tdiv(self.pct_min * p, self.pct_cut)
        else:
            v = self.pct_min + (((p - self.pct_cut) * _tdiv((self.pct_m - self.pct_min) << 8, 100 - self.pct_cut)) >> 8)
        return max(0, v)

    def run(self, r_blk: np.ndarray, g_blk: np.ndarray, b_blk: np.ndarray, ext_bv: int, mode: int = 1) -> tuple[tuple[int, int, int], tuple[int, int]]:
        """Solve AWB from 64x64 block counts (0..16383) and ext_bv (metered bv + 256). Returns (Q8 gains, plane point)."""
        r = np.rint(r_blk).astype(np.int64)
        g = np.rint(g_blk).astype(np.int64)
        b = np.rint(b_blk).astype(np.int64)
        lo, hi = (self.lo_live, self.hi_live) if mode == 2 else (self.lo_still, self.hi_still)
        valid = (r >= lo) & (g >= lo) & (b >= lo) & (r <= hi) & (g <= hi) & (b <= hi)

        dx = _tdiv((self.x0 - self.x1) << 12, self.sb - self.sl)
        dy = _tdiv((self.y0 - self.y1) << 12, self.r8 - self.r5)

        rv = r[valid]
        gv = g[valid] * 2
        bv = b[valid]
        rq = np.where(gv != 0, (rv << 13) // np.maximum(gv, 1), 0)
        bq = np.where(gv != 0, (bv << 13) // np.maximum(gv, 1), 0)
        bx = self.x1 + (((rq - self.sl) * dx) >> 12)
        by = self.y1 + (((bq - self.r5) * dy) >> 12)

        ix = (bx * 0x6667) >> 17
        iy = (by * 0x6667) >> 17
        inb = (ix >= 0) & (ix < 200) & (iy >= 0) & (iy < 200)
        z = np.ones_like(bx)
        z[inb] = self.zone_lut[iy[inb], ix[inb]]
        slot = np.where((z >= 2) & (z <= 16), z, 1)

        acc_x = [0] * 17
        acc_y = [0] * 17
        acc_n = [0] * 17
        for s in range(1, 17):
            m = slot == s
            c = int(m.sum())
            if c:
                acc_x[s] = int(bx[m].sum())
                acc_y[s] = int(by[m].sum())
                acc_n[s] = c

        mean_x = [0] * 17
        mean_y = [0] * 17
        for k in range(1, 17):
            mx, my = (_tdiv(acc_x[k], acc_n[k]), _tdiv(acc_y[k], acc_n[k])) if acc_n[k] > 9 else (self.def_x[k], self.def_y[k])
            if k == 1:
                mean_x[k], mean_y[k] = mx, my
            elif k in (5, 6, 9):
                mean_x[k], mean_y[k] = self.def_x[k], self.def_y[k]
            elif k == 11:
                mean_x[k], mean_y[k] = _tdiv(mx + 3 * self.def_x[k], 4), _tdiv(my + 3 * self.def_y[k], 4)
            elif k == 2:
                mean_x[k], mean_y[k] = _tdiv(2 * mx + self.def_x[k], 3), _tdiv(2 * my + self.def_y[k], 3)
            elif k == 3:
                mean_x[k], mean_y[k] = _tdiv(2 * mx + 3 * self.def_x[k], 5), _tdiv(2 * my + 3 * self.def_y[k], 5)
            else:
                mean_x[k], mean_y[k] = _tdiv(mx + self.def_x[k], 2), _tdiv(my + self.def_y[k], 2)

        tot = sum(acc_n[1:17])
        pct = [_tdiv(acc_n[k] * 100, tot) if tot > 0 else 0 for k in range(17)]
        dw = {off: 0 for off in range(0x0A, 0x7A, 2)}
        dw[0x0A] = self._bv_weight(0, ext_bv)
        dw[0x0C] = self._bv_weight(1, ext_bv)
        dw[0x10] = self._bv_weight(2, ext_bv)
        dw[0x12] = self._bv_weight(3, ext_bv)
        dw[0x16] = self._bv_weight(4, ext_bv)
        dw[0x18] = self._bv_weight(7, ext_bv)
        dw[0x1A] = self._bv_weight(6, ext_bv)
        dw[0x1C] = self._bv_weight(5, ext_bv)
        self._bv_diff_weights(dw, ext_bv)

        pw = [self._pct_weight(pct[k]) * (2 if k in (5, 6) else 1) for k in range(17)]
        dw[0x1E], dw[0x20], dw[0x22], dw[0x24], dw[0x26], dw[0x28], dw[0x2A], dw[0x2C], dw[0x2E] = pw[2:11]
        dw[0x32], dw[0x34], dw[0x36], dw[0x38], dw[0x3A], dw[0x3C] = pw[11:17]

        low_sum = pct[2] + pct[3] + pct[4] + pct[5]
        if low_sum <= 10:
            t = np.float32(1.0) - np.float32(low_sum) / np.float32(10.0)
            dw[0x44] = -int(np.float32(dw[0x10] + dw[0x62]) * t)
            dw[0x40] = int(np.float64(np.float32(-(dw[0x0C] + dw[0x5E])) * t) * 0.9)
            dw[0x3E] = int(np.float64(np.float32(-(dw[0x0A] + dw[0x5C])) * t) * 0.9)
        elif dw[0x10] < 0:
            dw[0x44] = dw[0x10]

        if low_sum > 30:
            for zoff, fw_off, pw_off, d_off in _LOW_PCT_SLOTS:
                dw[zoff] = -(dw[fw_off] + dw[pw_off] + dw[d_off])
        elif low_sum >= 20:
            f = (np.float32(low_sum) - np.float32(10.0)) / np.float32(20.0)
            for zoff, fw_off, pw_off, d_off in _LOW_PCT_SLOTS:
                dw[zoff] = int(np.float32(-(dw[fw_off] + dw[pw_off] + dw[d_off])) * f)
        else:
            if pct[8] < 8:
                dw[0x4A] = int(np.float32(-dw[0x16]) * (np.float32(1.0) - np.float32(pct[8]) * np.float32(0.125)))
            if pct[9] < 8:
                dw[0x4C] = int(np.float32(-dw[0x18]) * (np.float32(1.0) - np.float32(pct[9]) * np.float32(0.125)))
            if pct[10] < 8:
                dw[0x4E] = int(np.float32(-dw[0x1A]) * (np.float32(1.0) - np.float32(pct[10]) * np.float32(0.125)))
            for idx_p, zoff in [(11, 0x50), (12, 0x52), (13, 0x54), (14, 0x56), (15, 0x58), (16, 0x5A)]:
                if pct[idx_p] < 15:
                    dw[zoff] = int(np.float32(-dw[0x1C]) * (np.float32(1.0) - np.float32(pct[idx_p]) / np.float32(15.0)))
        for zoff in range(0x3E, 0x5C, 2):
            if dw[zoff] > 0:
                dw[zoff] = 0

        w = {
            2: max(0, dw[0x0A] + dw[0x1E] + dw[0x3E] + dw[0x5C]),
            3: max(0, dw[0x0C] + dw[0x20] + dw[0x40] + dw[0x5E]),
            5: max(0, dw[0x10] + dw[0x24] + dw[0x44] + dw[0x62]),
            6: 0,
            8: max(0, dw[0x16] + dw[0x2A] + dw[0x4A] + dw[0x68]),
            9: max(0, dw[0x18] + dw[0x2C] + dw[0x4C] + dw[0x6A]),
            10: max(0, dw[0x1A] + dw[0x2E] + dw[0x4E] + dw[0x6C]),
            11: max(0, dw[0x1C] + dw[0x32] + dw[0x50] + dw[0x6E]),
            12: max(0, dw[0x1C] + dw[0x34] + dw[0x52] + dw[0x70]),
            13: max(0, dw[0x1C] + dw[0x36] + dw[0x54] + dw[0x72]),
            14: max(0, dw[0x1C] + dw[0x38] + dw[0x56] + dw[0x74]),
            15: max(0, dw[0x1C] + dw[0x3A] + dw[0x58] + dw[0x76]),
            16: max(0, dw[0x1C] + dw[0x3C] + dw[0x5A] + dw[0x78]),
        }
        wsum = sum(w.values())
        if tot == 0 or wsum <= 2:
            wx, wy = self.def_x[2], self.def_y[2]
        else:
            wx = _tdiv(sum(mean_x[k] * w[k] for k in w), wsum)
            wy = _tdiv(sum(mean_y[k] * w[k] for k in w), wsum)

        denom1 = tot + acc_n[1]
        pct1 = _tdiv(acc_n[1] * 100, denom1) if (acc_n[1] != 0 and denom1 != 0) else 0
        if pct1 < self.z1_a:
            w1 = 0
        elif pct1 > self.z1_b:
            w1 = self.z1_c
        else:
            slope = _tdiv(self.z1_c << 8, self.z1_b - self.z1_a) if self.z1_b != self.z1_a else 0
            w1 = ((pct1 - self.z1_a) * slope) >> 8
        fx = _tdiv(mean_x[1] * w1 + wx * (100 - w1), 100)
        fy = _tdiv(mean_y[1] * w1 + wy * (100 - w1), 100)
        return self.gains_at(fx, fy), (fx, fy)


def sample_windows(H: int, W: int) -> tuple[list[int], list[int], int, int]:
    """The camera's 64 x 64 AWB window lattice over an H x W frame."""
    wy = max(1, H // 64)
    wx = max(1, W // 64)
    ys = [max(0, min(H - wy, (i * H) // 64)) for i in range(64)]
    xs = [max(0, min(W - wx, (i * W) // 64)) for i in range(64)]
    return ys, xs, wy, wx


def blocks_of_means(m10r_means: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(4096, 3) window means of M10-R raw (1.0 = white level) -> rounded 14-bit (R, G, B) counts."""
    counts = np.clip(np.rint(np.asarray(m10r_means, np.float64) * WHITE_LEVEL), 0.0, RAW_MAX).astype(np.int64)
    return counts[:, 0], counts[:, 1], counts[:, 2]
