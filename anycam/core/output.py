"""Output encoding (sRGB-encoded engine output -> sRGB / Display P3 / Adobe RGB) and image export (including Ultra HDR JPEG)."""
from functools import lru_cache
import io
import math
from pathlib import Path
import struct

import numpy as np
import torch
from PIL import Image
import tifffile

from .color import (
    ADOBE_GAMMA, ADOBE_TO_P3, ADOBE_TO_SRGB, ADOBE_TO_XYZ, P3_TO_XYZ,
    SRGB_TO_ADOBE, SRGB_TO_P3, XYZ_D50, XYZ_D65, cat_bradford,
)
from .gpu import as_t

OUT_SPACES = ("srgb", "p3", "adobe")


def srgb_oetf_t(lin: torch.Tensor) -> torch.Tensor:
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * torch.clamp(lin, min=1e-9) ** (1.0 / 2.4) - 0.055)


def encode_from_srgb_t(enc_srgb: torch.Tensor, out_space: str, dev: torch.device) -> torch.Tensor:
    """Re-encode an sRGB-encoded [0, 1] image into the requested output space."""
    enc = torch.clamp(enc_srgb, 0.0, 1.0)
    if out_space == "srgb":
        return enc
    lin_srgb = torch.where(enc <= 0.04045, enc / 12.92, torch.clamp((enc + 0.055) / 1.055, min=1e-9) ** 2.4)
    if out_space == "p3":
        lin_dst = torch.clamp(lin_srgb @ as_t(SRGB_TO_P3, dev).T, 0.0, 1.0)
        return srgb_oetf_t(lin_dst)
    if out_space == "adobe":
        lin_dst = torch.clamp(lin_srgb @ as_t(SRGB_TO_ADOBE, dev).T, 0.0, 1.0)
        return lin_dst ** (1.0 / ADOBE_GAMMA)
    raise ValueError(f"Unsupported out_space '{out_space}'")


def encode_from_adobe_t(enc_adobe: torch.Tensor, out_space: str, dev: torch.device) -> torch.Tensor:
    """Re-encode an Adobe RGB (1998) [0, 1] image into the requested output space."""
    enc = torch.clamp(enc_adobe, 0.0, 1.0)
    if out_space == "adobe":
        return enc
    lin_adobe = enc ** ADOBE_GAMMA
    if out_space == "srgb":
        return srgb_oetf_t(torch.clamp(lin_adobe @ as_t(ADOBE_TO_SRGB, dev).T, 0.0, 1.0))
    if out_space == "p3":
        return srgb_oetf_t(torch.clamp(lin_adobe @ as_t(ADOBE_TO_P3, dev).T, 0.0, 1.0))
    raise ValueError(f"Unsupported out_space '{out_space}'")


def quantize(img: np.ndarray, bits: int) -> np.ndarray:
    """round-half-up of clip(img, 0, 1) * peak in float32 (in-place on one temporary)."""
    peak = np.float32(255.0 if bits == 8 else 65535.0)
    tmp = np.clip(img, 0.0, 1.0, dtype=np.float32)
    tmp *= peak
    tmp += np.float32(0.5)
    return tmp.astype(np.uint8 if bits == 8 else np.uint16)


def save_png16_cicp(img: np.ndarray, out_path: Path, primaries: int, transfer: int) -> None:
    """16-bit RGB PNG with a cICP chunk (ITU-T H.273 code points, RGB matrix, full range), e.g. P3 D65 (12) + PQ (16)."""
    import struct
    import zlib

    out_path = Path(out_path)
    if out_path.suffix.lower() != ".png":
        raise ValueError("HDR output must be .png (16-bit with cICP)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = img.shape
    raw = np.empty((h, 1 + w * 6), np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = quantize(img, 16).astype(">u2").view(np.uint8).reshape(h, w * 6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
           + chunk(b"cICP", bytes([primaries, transfer, 0, 1]))
           + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b""))
    out_path.write_bytes(png)


def save_output(img: np.ndarray, out_path: Path, *, icc_profile: bytes | None = None) -> None:
    """Write one .png / .jpg / .tif (16-bit) image."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    if ext in (".tif", ".tiff"):
        kw = {"icc_profile": icc_profile} if icc_profile else {}
        tifffile.imwrite(str(out_path), quantize(img, 16), photometric="rgb", **kw)
    elif ext in (".jpg", ".jpeg"):
        kw = {"icc_profile": icc_profile} if icc_profile else {}
        Image.fromarray(quantize(img, 8)).save(str(out_path), quality=95, subsampling=0, **kw)
    elif ext == ".png":
        kw = {"icc_profile": icc_profile} if icc_profile else {}
        Image.fromarray(quantize(img, 8)).save(str(out_path), compress_level=3, **kw)
    else:
        raise ValueError(f"Unsupported output extension '{ext}' (use .png, .jpg or .tif)")


def _build_rgb_icc(desc: str, prim_to_xyz_d65: np.ndarray, trc_lin: np.ndarray) -> bytes:
    """Build a standard ICC v2 RGB profile (D65 adapted to D50 PCS)."""
    def s15f16(v: float) -> int:
        return int(round(v * 65536.0))

    def xyz_tag(xyz: np.ndarray) -> bytes:
        return b"XYZ " + b"\x00\x00\x00\x00" + struct.pack(">3i", *(s15f16(float(c)) for c in xyz))

    def desc_tag(text: str) -> bytes:
        raw = text.encode("ascii") + b"\x00"
        body = b"desc\x00\x00\x00\x00" + struct.pack(">I", len(raw)) + raw
        body += b"\x00" * 4 + b"\x00" * 4  # Unicode count = 0, scriptcode = 0
        body += b"\x00" * 67
        return body

    m_pcs = cat_bradford(XYZ_D65, XYZ_D50) @ prim_to_xyz_d65
    curv = b"curv\x00\x00\x00\x00" + struct.pack(">I", len(trc_lin)) + np.round(trc_lin * 65535.0).astype(">u2").tobytes()

    tags_raw = [
        (b"desc", desc_tag(desc)),
        (b"wtpt", xyz_tag(XYZ_D50)),
        (b"rXYZ", xyz_tag(m_pcs[:, 0])),
        (b"gXYZ", xyz_tag(m_pcs[:, 1])),
        (b"bXYZ", xyz_tag(m_pcs[:, 2])),
        (b"rTRC", curv),
        (b"gTRC", curv),
        (b"bTRC", curv),
        (b"cprt", b"text\x00\x00\x00\x00Public Domain\x00"),
    ]
    data_off = 128 + 4 + 12 * len(tags_raw)
    table = bytearray()
    bodies = bytearray()
    for sig, body in tags_raw:
        off = data_off + len(bodies)
        table += struct.pack(">4sII", sig, off, len(body))
        bodies += body
        pad = (-len(body)) % 4
        if pad:
            bodies += b"\x00" * pad

    total_len = data_off + len(bodies)
    header = bytearray(128)
    struct.pack_into(">I4sI4s4s4s", header, 0, total_len, b"none", 0x02400000, b"mntr", b"RGB ", b"XYZ ")
    struct.pack_into(">6H", header, 24, 2026, 1, 1, 0, 0, 0)
    struct.pack_into(">4s4sII", header, 36, b"acsp", b"none", 0, 0)
    struct.pack_into(">3i", header, 68, s15f16(XYZ_D50[0]), s15f16(XYZ_D50[1]), s15f16(XYZ_D50[2]))
    return bytes(header) + struct.pack(">I", len(tags_raw)) + bytes(table) + bytes(bodies)


@lru_cache(maxsize=1)
def build_p3_icc() -> bytes:
    """Build a standard ICC v2 Display P3 profile (D65 adapted to D50 PCS, sRGB TRC)."""
    x = np.linspace(0.0, 1.0, 1024)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return _build_rgb_icc("Display P3", P3_TO_XYZ, lin)


@lru_cache(maxsize=1)
def build_adobe_icc() -> bytes:
    """Build a standard ICC v2 Adobe RGB (1998) profile (D65 adapted to D50 PCS, 563/256 gamma)."""
    x = np.linspace(0.0, 1.0, 1024)
    return _build_rgb_icc("Adobe RGB (1998)", ADOBE_TO_XYZ, x ** ADOBE_GAMMA)


def _jpeg_insert_segments(jpeg_bytes: bytes, segments: list[tuple[int, bytes]]) -> bytes:
    """Insert JPEG APP segments right after SOI (and APP0 if present)."""
    if jpeg_bytes[:2] != b"\xff\xd8":
        raise ValueError("Invalid JPEG bytes")
    pos = 2
    if jpeg_bytes[pos:pos + 2] == b"\xff\xe0":
        l0 = struct.unpack(">H", jpeg_bytes[pos + 2:pos + 4])[0]
        pos += 2 + l0
    out = bytearray(jpeg_bytes[:pos])
    for marker, payload in segments:
        out += struct.pack(">BBH", 0xFF, marker, len(payload) + 2) + payload
    out += jpeg_bytes[pos:]
    return bytes(out)


def save_uhdr_jpeg(sdr_img: np.ndarray, gainmap_img: np.ndarray, out_path: Path, *,
                   gain_map_max: float = math.log2(5.0), icc_profile: bytes | None = None) -> None:
    """Write an Ultra HDR JPEG (SDR base + 3-channel GainMap with hdrgm XMP, ISO 21496-1 APP2, and MPF)."""
    out_path = Path(out_path)
    if out_path.suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError("Ultra HDR output must be .jpg or .jpeg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Encode GainMap JPEG with hdrgm XMP + ISO 21496-1 APP2
    gm_buf = io.BytesIO()
    Image.fromarray(quantize(gainmap_img, 8)).save(gm_buf, format="JPEG", quality=90, subsampling=0)
    gm_raw = gm_buf.getvalue()

    gm_xmp = (
        'http://ns.adobe.com/xap/1.0/\x00'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" '
        'hdrgm:Version="1.0" '
        'hdrgm:GainMapMin="0" '
        f'hdrgm:GainMapMax="{gain_map_max:.6f}" '
        'hdrgm:Gamma="1" '
        'hdrgm:OffsetSDR="0" '
        'hdrgm:OffsetHDR="0" '
        'hdrgm:HDRCapacityMin="0" '
        f'hdrgm:HDRCapacityMax="{gain_map_max:.6f}" '
        'hdrgm:BaseRenditionIsHDR="False"/>'
        '</rdf:RDF></x:xmpmeta>'
    ).encode("utf-8")

    denom = 1048576
    gmax_num = int(round(gain_map_max * denom))
    iso_gm = (
        b"urn:iso:std:iso:ts:21496:-1\x00"
        + struct.pack(">HHB", 0, 0, 0x40)
        + struct.pack(">14i",
                      0, 1, gmax_num, denom,
                      0, 1, gmax_num, denom,
                      1, 1, 0, 1, 0, 1)
    )
    gm_jpeg = _jpeg_insert_segments(gm_raw, [(0xE1, gm_xmp), (0xE2, iso_gm)])

    # 2. Encode Primary SDR JPEG with Container XMP, ISO 21496-1 header, and MPF
    pri_buf = io.BytesIO()
    kw = {"icc_profile": icc_profile} if icc_profile else {}
    Image.fromarray(quantize(sdr_img, 8)).save(pri_buf, format="JPEG", quality=95, subsampling=0, **kw)
    pri_raw = pri_buf.getvalue()

    pri_xmp = (
        'http://ns.adobe.com/xap/1.0/\x00'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:Container="http://ns.google.com/photos/1.0/container/" '
        'xmlns:Item="http://ns.google.com/photos/1.0/container/item/" '
        'xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" '
        'hdrgm:Version="1.0">'
        '<Container:Directory><rdf:Seq>'
        '<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>'
        f'<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="{len(gm_jpeg)}"/></rdf:li>'
        '</rdf:Seq></Container:Directory>'
        '</rdf:Description></rdf:RDF></x:xmpmeta>'
    ).encode("utf-8")

    iso_pri = b"urn:iso:std:iso:ts:21496:-1\x00\x00\x00\x00\x00"

    # Build MPF APP2 with a placeholder, then patch primary size and gainmap offset
    def build_mpf(pri_size: int, gm_offset_from_tiff: int) -> bytes:
        # TIFF big-endian header (8) + IFD0 (2 + 3*12 + 4 = 42) + 2 MP entries (32) = 82 bytes
        tiff_hdr = b"MM\x00*\x00\x00\x00\x08"
        ifd = struct.pack(">H", 3)
        ifd += struct.pack(">HHII", 0xB000, 7, 4, 0x30313030)  # MPFVersion "0100"
        ifd += struct.pack(">HHII", 0xB001, 4, 1, 2)           # NumberOfImages = 2
        ifd += struct.pack(">HHII", 0xB002, 7, 32, 50)         # MPEntry offset = 8 + 42 = 50
        ifd += struct.pack(">I", 0)
        mp0 = struct.pack(">IIIHH", 0x00030000, pri_size, 0, 0, 0)
        mp1 = struct.pack(">IIIHH", 0x00000000, len(gm_jpeg), gm_offset_from_tiff, 0, 0)
        return b"MPF\x00" + tiff_hdr + ifd + mp0 + mp1

    mpf_dummy = build_mpf(0, 0)
    pri_tmp = _jpeg_insert_segments(pri_raw, [(0xE1, pri_xmp), (0xE2, iso_pri), (0xE2, mpf_dummy)])
    mpf_pos = pri_tmp.index(b"MPF\x00")
    tiff_start = mpf_pos + 4
    mpf_real = build_mpf(len(pri_tmp), len(pri_tmp) - tiff_start)
    assert len(mpf_real) == len(mpf_dummy)
    pri_final = pri_tmp[:mpf_pos] + mpf_real + pri_tmp[mpf_pos + len(mpf_dummy):]
    out_path.write_bytes(pri_final + gm_jpeg)
