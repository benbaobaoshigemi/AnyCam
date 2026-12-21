"""Nikon Flexible Color Picture Control (.NP3) TLV parser for the Nikon Z8 engine."""
from dataclasses import dataclass
from pathlib import Path
import struct

COLOR_MIXER_CHANNELS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta")
COLOR_GRADING_ZONES = ("highlights", "midtone", "shadows")


@dataclass(frozen=True)
class ColorMixerEntry:
    hue: int
    chroma: int
    brightness: int


@dataclass(frozen=True)
class ColorGradingEntry:
    hue: int
    chroma: int
    brightness: int


@dataclass(frozen=True)
class NikonPictureControlParams:
    name: str
    version: str
    comment: str | None
    sharpening: float
    mid_range_sharpening: float
    clarity: float
    saturation: int
    contrast: int
    highlights: int
    shadows: int
    white_level: int
    black_level: int
    color_mixer: dict[str, ColorMixerEntry]
    color_grading: dict[str, ColorGradingEntry]
    blending: int
    balance: int
    has_tone_curve: bool
    tone_curve_raw: tuple[int, ...] | None
    tone_curve_points: tuple[tuple[float, float], ...] | None
    tone_curve_gamma: float | None


def _decode_u8_param(val: int, scale: int, default: int = 0) -> int:
    if val in (0, 1, 0xFF):
        return default
    return int((val - 0x80) / max(scale, 1))


def _decode_u16_hue(val: int, scale: int) -> int:
    if val == 0xFFFF:
        return 0
    return int((val - 0x8000) / max(scale, 1))


def parse_np3(data: bytes) -> NikonPictureControlParams:
    """Parse a Nikon Picture Control (.NP3) Big-Endian TLV stream."""
    if len(data) < 8 or data[:4] != b"NCP\x00":
        raise ValueError("Invalid NP3 signature or truncated header")

    tags: dict[int, bytes] = {}
    pos = 4
    while pos + 8 <= len(data):
        tag, length = struct.unpack_from(">II", data, pos)
        pos += 8
        if pos + length > len(data):
            raise ValueError(f"Truncated NP3 TLV tag 0x{tag:X}")
        tags[tag] = data[pos:pos + length]
        pos += length

    version = tags.get(0x0100, b"").split(b"\x00", 1)[0].decode("ascii", errors="replace")

    def _u8_pair(tag: int, default: int = 0) -> int:
        v = tags.get(tag)
        if not v or len(v) < 2:
            return default
        return _decode_u8_param(v[0], v[1], default=default)

    def _f_pair(tag: int, default: float = 0.0) -> float:
        v = tags.get(tag)
        if not v or len(v) < 2 or v[0] in (0, 1, 0xFF):
            return default
        return (v[0] - 0x80) / max(v[1], 1)

    name = tags.get(0x0200, b"").split(b"\x00", 1)[0].decode("ascii", errors="replace")
    comment_raw = tags.get(0x0001)
    comment = None
    if comment_raw:
        z = comment_raw.find(b"\x00")
        comment_bytes = comment_raw[:z] if z >= 0 else comment_raw
        if comment_bytes:
            comment = comment_bytes.decode("utf-8", errors="replace")

    mixer_raw = tags.get(0x1F00)
    if mixer_raw and len(mixer_raw) >= 27:
        sc_h, sc_c, sc_b = mixer_raw[24], mixer_raw[25], mixer_raw[26]
        color_mixer = {
            ch: ColorMixerEntry(
                _decode_u8_param(mixer_raw[i * 3], sc_h),
                _decode_u8_param(mixer_raw[i * 3 + 1], sc_c),
                _decode_u8_param(mixer_raw[i * 3 + 2], sc_b),
            )
            for i, ch in enumerate(COLOR_MIXER_CHANNELS)
        }
    else:
        color_mixer = {ch: ColorMixerEntry(0, 0, 0) for ch in COLOR_MIXER_CHANNELS}

    grade_raw = tags.get(0x2000)
    if grade_raw and len(grade_raw) >= 20:
        sc_h, sc_c, sc_b = grade_raw[12], grade_raw[13], grade_raw[14]
        color_grading = {
            zone: ColorGradingEntry(
                _decode_u16_hue(struct.unpack_from(">H", grade_raw, i * 4)[0], sc_h),
                _decode_u8_param(grade_raw[i * 4 + 2], sc_c),
                _decode_u8_param(grade_raw[i * 4 + 3], sc_b),
            )
            for i, zone in enumerate(COLOR_GRADING_ZONES)
        }
        blending = _decode_u8_param(grade_raw[16], grade_raw[17], default=50)
        balance = _decode_u8_param(grade_raw[18], grade_raw[19], default=0)
    else:
        color_grading = {z: ColorGradingEntry(0, 0, 0) for z in COLOR_GRADING_ZONES}
        blending, balance = 50, 0

    curve_raw = tags.get(0x0002)
    has_curve = curve_raw is not None and len(curve_raw) >= 0x242
    tone_raw = None
    tone_pts = None
    tone_gamma = None
    if has_curve:
        assert curve_raw is not None
        tone_gamma = float(curve_raw[6] + curve_raw[7] * 0.01)
        cnt = min(curve_raw[8], 20)
        tone_pts = tuple((curve_raw[9 + i * 2] / 255.0, curve_raw[10 + i * 2] / 255.0) for i in range(cnt))
        tone_raw = tuple(struct.unpack_from(">257H", curve_raw, 0x40))

    return NikonPictureControlParams(
        name=name,
        version=version,
        comment=comment,
        sharpening=_f_pair(0x0A00),
        mid_range_sharpening=_f_pair(0x1600),
        clarity=_f_pair(0x0B00),
        contrast=_u8_pair(0x1900),
        highlights=_u8_pair(0x1A00),
        shadows=_u8_pair(0x1B00),
        white_level=_u8_pair(0x1C00),
        black_level=_u8_pair(0x1D00),
        saturation=_u8_pair(0x1E00),
        color_mixer=color_mixer,
        color_grading=color_grading,
        blending=blending,
        balance=balance,
        has_tone_curve=has_curve,
        tone_curve_raw=tone_raw,
        tone_curve_points=tone_pts,
        tone_curve_gamma=tone_gamma,
    )


def load_np3(path: str | Path) -> NikonPictureControlParams:
    """Load and parse a .NP3 file from disk."""
    return parse_np3(Path(path).read_bytes())
