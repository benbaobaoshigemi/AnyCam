"""Verification suite for AnyCam core bridge, colour management, and all 8 engines.

Runs standalone in any AnyCam checkout (synthetic DcpProfile & unit checks); when local Adobe
Standard profiles or OmniCam-Muse reference scripts are present, also runs full parity checks.
"""
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ANYCAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANYCAM_ROOT))

from anycam.core.bridge import DualDcpBridge, RealSensor, VirtualSensor
from anycam.core.color import ACR3_GREY_IN, PROPHOTO_TO_XYZ, XYZ_D50, XYZ_D65, XYZ_TO_PROPHOTO, cat_bradford
from anycam.core.dcp import DcpProfile, find_adobe_standard
from anycam.core.gpu import resolve_device
from anycam.core.output import build_adobe_icc, build_p3_icc
from anycam.core.raw import RawFrame, scene_exposure
from anycam.engines import arri, film, fuji, m9, m10r, m240p, x2d
from anycam.engines._leica_enhance import LeicaHighlight
from anycam.engines.film_model import FilmOptions, PreparedFilm, load_fotufilm_data
from anycam.engines.film_spatial import apply_halation_gpu
from anycam.engines.m10r_awb import KELVIN_STEPS, PRESET_NAMES, M10rAwb


def _synthetic_dcp(baseline_ev: float = 0.0, srgb_encoded: bool = False) -> DcpProfile:
    cm = np.array([
        [0.67, -0.19, -0.06],
        [-0.50, 1.30, 0.22],
        [-0.10, 0.21, 0.56],
    ], dtype=np.float64)
    fm = PROPHOTO_TO_XYZ.copy()  # already maps neutral (1,1,1) -> XYZ_D50
    hd, sd = 18, 6
    hsm = np.zeros((hd, sd, 3), dtype=np.float64)
    ang = np.linspace(0.0, 2.0 * math.pi, hd, endpoint=False)[:, None]
    sat_w = np.linspace(0.0, 1.0, sd)[None, :]
    hsm[..., 0] = 5.0 * np.sin(ang) * sat_w
    hsm[..., 1] = 1.0 - 0.08 * sat_w
    hsm[..., 2] = 1.0 + 0.05 * np.cos(ang) * sat_w
    return DcpProfile(
        name="synthetic",
        cm=[cm, cm],
        fm=[fm, fm],
        hsm=[hsm, hsm],
        baseline_ev=baseline_ev,
        srgb_encoded=srgb_encoded,
    )


def test_bridge_srgb_hsm_roundtrip() -> None:
    dev = resolve_device("auto")
    for srgb_flag in (False, True):
        prof = _synthetic_dcp(srgb_encoded=srgb_flag)
        white = XYZ_D65.copy()
        rs = RealSensor(prof, neutral=np.array([0.5, 1.0, 0.7]), name="Src")
        vs = VirtualSensor(prof, name="Dst")
        bridge = DualDcpBridge(rs, vs, white, 1.0, True, dev, inverse="table")
        # Include dark, mid, saturated, and >1.0 HDR values
        rng = np.random.default_rng(11)
        pts = np.vstack([
            np.array([[0.01, 0.01, 0.01], [0.18, 0.18, 0.18], [1.4, 0.6, 0.2], [0.3, 1.6, 0.8]]),
            rng.uniform(0.02, 1.5, size=(128, 3)),
        ]).astype(np.float32)
        with torch.no_grad():
            out = bridge(torch.from_numpy(pts).to(dev)).cpu().numpy()
        err = float(np.max(np.abs(out - pts)))
        assert err < 2e-4, f"DualDcpBridge roundtrip (srgb={srgb_flag}) err={err}"

        # Also test iterative inverse path used by AWB windows
        bridge_it = DualDcpBridge(rs, vs, white, 1.0, True, dev, inverse="iterate", rounds=32)
        with torch.no_grad():
            out_it = bridge_it(torch.from_numpy(pts).to(dev)).cpu().numpy()
        err_it = float(np.max(np.abs(out_it - pts)))
        assert err_it < 2e-4, f"DualDcpBridge iterate roundtrip (srgb={srgb_flag}) err={err_it}"
    print("[PASS] DualDcpBridge round-trip (linear + ProfileHueSatMapEncoding=1 sRGB, table & iterate)")


def test_unified_exposure_and_icc() -> None:
    for be in (-0.75, 0.0, 0.75, 2.0):
        src = _synthetic_dcp(baseline_ev=be)
        fr = RawFrame(np.full((4, 4, 3), 0.1, np.float32), np.ones(3), np.array([0.5, 1.0, 0.6]), 0, None, 0.0, None, None)
        expected = float(2.0 ** (0.25 + be) * (0.18 / ACR3_GREY_IN))
        assert abs(scene_exposure(fr, src.baseline_ev, 0.25) - expected) < 1e-12
        assert abs(arri.exposure(fr, src, 0.25) - expected) < 1e-12
        assert abs(film.exposure(fr, src, 0.25)[0] - expected) < 1e-12
        assert abs(x2d.exposure(fr, src, 0.25) - expected) < 1e-12
        assert abs(m9.exposure(fr, src, 0.25)[0] - expected * (2.0 ** -m9.BE_M9)) < 1e-12
        assert abs(m10r.exposure(fr, src, 0.25) - expected * (2.0 ** -m10r.BE_M10R)) < 1e-12
        assert abs(m240p.exposure(fr, src, 0.25) - expected * (2.0 ** -m240p.BE_M240)) < 1e-12

    # Film pp_clip scales down if a neutral component exceeds 1.0
    fr_hi_b = RawFrame(np.full((4, 4, 3), 0.1, np.float32), np.ones(3), np.array([0.5, 1.0, 1.25]), 0, None, 0.0, None, None)
    k_sc, pp_clip = film.exposure(fr_hi_b, _synthetic_dcp(), 0.0)
    assert abs(pp_clip - k_sc / 1.25) < 1e-12

    for builder in (build_p3_icc, build_adobe_icc):
        icc = builder()
        assert len(icc) > 256 and icc[12:20] == b"mntrRGB " and icc[36:40] == b"acsp"
        total_len = struct.unpack(">I", icc[:4])[0]
        assert total_len == len(icc)
    print("[PASS] Unified scene_exposure across +/- BE & Display P3 / Adobe RGB ICC builders")


def test_m240p_soft_highlight() -> None:
    lk = m240p.decode_m240p_bin()
    x = np.arange(m240p.TONE_LEN, dtype=np.float64)
    t_idx = 2  # standard C=0
    idx = np.clip(np.floor(x * lk["tone_gain"][t_idx]).astype(np.int64), 0, m240p.GAMMA_LEN - 1)
    hl = LeicaHighlight(lk["gamma"][idx], 1.9 * m240p.M240_WHITE_LEVEL)
    assert 1000.0 < hl.knee < 3500.0, f"M240 knee unexpected: {hl.knee}"
    assert hl.bend > 0.0, f"M240 soft shoulder bend should be > 0, got {hl.bend}"
    pts = torch.tensor([hl.knee * 1.1, hl.knee * 1.6, 1.9 * m240p.M240_WHITE_LEVEL], dtype=torch.float32)
    out = hl.soft_t(pts, torch.from_numpy(hl.curve))
    assert float(out[0]) < float(out[1]) < float(out[2]) <= 1.0001
    print(f"[PASS] M240-P soft shoulder (knee={hl.knee:.0f}, bend={hl.bend:.3f})")


def test_fuji_highlights_and_midgrey() -> None:
    dev = resolve_device("auto")
    # 1. Verify fuji_apply_hsm_t & fuji_inverse_hsm_t preserve V > 1.0
    table = torch.zeros((1, 18, 6, 3), device=dev, dtype=torch.float32)
    table[..., 1] = 1.05
    table[..., 2] = 1.10
    pts = torch.tensor([[1.6, 0.8, 0.3], [0.4, 1.8, 0.9], [1.4, 1.4, 1.4]], device=dev, dtype=torch.float32)
    fwd = fuji.fuji_apply_hsm_t(pts, table, srgb_encoded=False)
    assert float(fwd.max()) > 1.5, f"Fuji HSM clipped V > 1.0: max={float(fwd.max())}"
    rec = fuji.fuji_inverse_hsm_t(fwd, table, rounds=20)
    assert float((rec - pts).abs().max()) < 1e-4

    # 2. Verify Provia 18% grey lands at ~118.5/255 on a DNG (matching OmniCam-Muse style_x100vi)
    dcp_x100 = find_adobe_standard(fuji.X100VI_DCP)
    prof = DcpProfile(dcp_x100)
    n_d65, _ = prof.neutral_of_white(XYZ_D65)
    fr = RawFrame(np.broadcast_to(n_d65 * (ACR3_GREY_IN * 0.25), (4, 4, 3)).astype(np.float32).copy(),
                  1.0 / n_d65, n_d65, 0, None, 2.0, None, None)
    m_dng, info = fuji.fuji_scene(fr, dcp_x100)
    lk = fuji.load_film_look("provia", dcp_hint=dcp_x100)
    out = fuji.render_image_gpu(fr.cam_rgb, m_dng, lk, cct=info["cct"], src_hsm_table=info["hsm_table"],
                                out_space="srgb", device=str(dev))
    mid255 = float(out[0, 0].mean() * 255.0)
    assert 117.0 <= mid255 <= 120.0, f"Fuji Provia 18% grey={mid255:.2f}/255 (expected ~118.5)"
    print(f"[PASS] Fuji unclamped V > 1.0 & Provia 18% grey ({mid255:.2f}/255)")


def test_m10r_awb_and_leica_engines() -> None:
    awb = M10rAwb()
    for name in PRESET_NAMES:
        xy = awb.preset(name)
        g = awb.gains_at(*xy)
        assert g[1] == 256 and g[0] > 0 and g[2] > 0
    for k in KELVIN_STEPS[::5]:
        xy = awb.kelvin(float(k))
        assert awb.gains_at(*xy)[1] == 256

    ref_dir = ANYCAM_ROOT.parents[2] / "实验" / "Leica-M10R引擎" / "engine"
    if ref_dir.is_dir():
        sys.path.insert(0, str(ref_dir))
        from m10r_awb import M10rAwb as RefM10rAwb
        ref = RefM10rAwb()
        rng = np.random.default_rng(7)
        for bv in (-200, 400, 1500, 2600):
            r = rng.integers(500, 12000, size=4096)
            g = rng.integers(500, 12000, size=4096)
            b = rng.integers(500, 12000, size=4096)
            gains_c, xy_c = awb.run(r, g, b, bv + 256, mode=1)
            gR, gG, gB, fx, fy, _, _ = ref.run(r, g, b, bv + 256, mode=1)
            assert gains_c == (gR, gG, gB) and xy_c == (fx, fy)
        print("[PASS] M10-R AWB bit-exact parity (presets, Kelvin, auto @ 4 BVs)")
    else:
        print("[PASS] M10-R AWB presets & 63-step Kelvin (external reference skipped)")

    dev = resolve_device("auto")
    src = DcpProfile(find_adobe_standard("Fujifilm X100VI Adobe Standard.dcp"))
    neutral = np.array([0.48, 1.0, 0.62])
    img = np.linspace(0.01, 0.95, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)

    lk_10 = m10r.decode_m10r_bin()
    for wb_s in ("auto", "camera", "daylight", "5200K", "4800K,-0.002"):
        wb = m10r.solve_wb(src, neutral, wb_s, lk_10, cam_rgb=img, k_to_m10r=1.0, bv=1500, device="cpu")
        out = m10r.render(img, src, lk_10, wb, 1.0, device=str(dev))
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0

    lk_240 = m240p.decode_m240p_bin()
    for wb_s in ("daylight", "5200K"):
        wb2 = m240p.solve_wb(src, neutral, wb_s, lk_240, device="cpu")
        for enh in ("off", "soft", "gamut"):
            out2 = m240p.render(img, src, lk_240, wb2, 1.0, enhance=enh, out_space="p3", device=str(dev))
            assert np.isfinite(out2).all() and out2.min() >= 0.0 and out2.max() <= 1.0

    lk_9 = m9.decode_m9_bin()
    wb9 = m9.solve_wb(img, src, neutral, 1.0, 1500, "daylight", lk_9, m9.Awb(), device="cpu")
    for enh, disp in (("off", "sdr"), ("soft", "sdr"), ("range", "sdr"), ("range", "hdr")):
        out9 = m9.render(img, src, lk_9, wb9, 1.0, enhance=enh, display=disp, device=str(dev))
        assert np.isfinite(out9).all() and out9.min() >= 0.0 and out9.max() <= 1.0
    print("[PASS] Leica M9 (--display sdr/hdr), M240-P, and M10-R rendering")


def test_x2d_hncs_and_fotufilm() -> None:
    look_data = x2d.decode_x2d_bin()
    dev = resolve_device("auto")
    rng = np.random.default_rng(123)
    samples = np.concatenate([
        np.full((8, 3), 0.18),
        np.array([[0.05, 0.05, 0.05], [0.0502, 0.05, 0.0499], [0.002, 0.00201, 0.002], [2.5, 0.4, 0.2]]),
        rng.uniform(0.0, 4.0, size=(64, 3)),
    ], axis=0)
    tbl_t = torch.from_numpy(x2d._interp_anchors(look_data["tables"], 5500.0)).to(dev)
    cam_to_hass = x2d.XYZ_D50_TO_HASS @ x2d._interp_anchors(look_data["matrices"], 5500.0)
    cam_to_ycc_t = torch.from_numpy((x2d.RGB_TO_YCC @ cam_to_hass).astype(np.float32)).to(dev).T.contiguous()
    cur_cc = x2d._colormap_t(
        torch.from_numpy(samples.astype(np.float32)).to(dev),
        tbl_t,
        cam_to_ycc_t,
        torch.from_numpy(x2d.YCC_TO_RGB.astype(np.float32)).to(dev),
        look_data["gw"], look_data["gh"],
        look_data["cb_start"], look_data["cr_start"], look_data["div_factor"],
    ).cpu().numpy()
    assert np.isfinite(cur_cc).all() and cur_cc.min() >= 0.0 and cur_cc.max() <= x2d.HDR_MAX_GAIN + 1e-5
    # Neutral sample stays close to input Hasselblad RGB (no artificial gray_w pull in Phocus 4.1.1)
    assert float(np.max(np.abs(cur_cc[0] - (samples[0] @ cam_to_hass.T)))) < 1e-3

    ref_mc = ANYCAM_ROOT.parents[2] / "项目" / "OmniCam-Muse" / "tools" / "mastercolor"
    if ref_mc.is_dir():
        sys.path.insert(0, str(ref_mc))
        import hncs_engine as E
        ref_eng = E.Engine(5500)
        ref_cc = ref_eng._colormap(samples)
        err_cc = float(np.max(np.abs(ref_cc - cur_cc)))
        assert err_cc < 2e-5, f"X2D _colormap parity error {err_cc}"
        # Also verify SDR & HDR tone paths match hncs_engine.py
        ref_sdr = ref_eng.render(samples)
        sdr_enc = x2d._eval_1d_t(torch.from_numpy(look_data["film_std"]).to(dev), torch.from_numpy(cur_cc).to(dev))
        cur_sdr = (x2d._inv_lstar_t(sdr_enc) @ torch.from_numpy(x2d.HASS_TO_P3.astype(np.float32)).to(dev).T).clamp(0.0, 1.0).cpu().numpy()
        err_sdr = float(np.max(np.abs(ref_sdr - cur_sdr)))
        assert err_sdr < 5e-4, f"X2D SDR parity error {err_sdr}"
        _, ref_hdr_p3 = ref_eng.split(ref_cc / (E.TRANSPORT_SCALE + E.TRANSPORT_SLOPE * ref_cc))
        cur_hdr_norm = x2d._apply_hs_t(x2d._eval_1d_t(torch.from_numpy(look_data["hdr_std"]).to(dev), torch.from_numpy(cur_cc).to(dev) / x2d.HDR_MAX_GAIN))
        cur_hdr_p3 = ((cur_hdr_norm * x2d.HDR_MAX_GAIN) @ torch.from_numpy(x2d.HASS_TO_P3.astype(np.float32)).to(dev).T).clamp(0.0, x2d.HNCS_HDR_PEAK).cpu().numpy()
        err_hdr = float(np.max(np.abs(ref_hdr_p3 - cur_hdr_p3)))
        assert err_hdr / x2d.HNCS_HDR_PEAK < 5e-4, f"X2D HDR parity error {err_hdr}"
        extra = f" (ref cc={err_cc:.2e}, sdr={err_sdr:.2e}, hdr={err_hdr:.2e})"
    else:
        extra = " (external ref skipped)"

    src = DcpProfile(find_adobe_standard("Fujifilm X100VI Adobe Standard.dcp"))
    neutral = np.array([0.48, 1.0, 0.62])
    img = rng.uniform(0.01, 0.6, size=(16, 16, 3)).astype(np.float32)
    wb = x2d.solve_wb(src, neutral, look_data)
    for lk in x2d.LOOKS:
        for disp in ("sdr", "hdr"):
            out = x2d.render(img, src, look_data, wb, 1.0, look_name=lk, display=disp, device=str(dev))
            assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    print(f"[PASS] X2D HNCS CColorCorrect & all 6 looks SDR/HDR{extra}")

    # FotuFilm viewing_kelvin validation + halation on zero-blue clipped red core + full pipeline
    data = load_fotufilm_data(film.DEFAULT_FILM_BIN)
    try:
        PreparedFilm(data, FilmOptions(film="portra400", medium="print", viewing_kelvin=4000.0))
        raise AssertionError("Expected ValueError for unsupported viewing_kelvin=4000.0")
    except ValueError:
        pass

    prep = PreparedFilm(data, FilmOptions(film="cinestill800t", medium="print"))
    red_core = torch.full((64, 64, 3), 0.1, device=dev, dtype=torch.float32)
    red_core[28:36, 28:36] = torch.tensor([1.0, 0.0, 0.0], device=dev)
    hal = apply_halation_gpu(red_core * 1.9, prep, 1.9, frame_key="135", boost_name="bold")
    assert torch.isfinite(hal).all() and float(hal.max()) < 50.0

    fimg = rng.uniform(0.01, 0.8, size=(64, 64, 3)).astype(np.float32)
    fimg[20:24, 30:34] = 1.0
    for sid, med in (("cinestill800t", "print"), ("velvia50", "digital-reference"), ("acros100", "print")):
        opts = FilmOptions(film=sid, medium=med)
        out, info = film.render(fimg, src, neutral, 1.9, 1.9, opts, grain=True, halation=True,
                                frame_size="135", device=str(dev), cache_lattice=False)
        assert out.shape == fimg.shape and np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
        assert info["spatial_skipped"] is False
    print("[PASS] FotuFilm GPU 65^3 LUT, viewing_kelvin check, pure-red halation & Poisson clump grain")


def test_nikonz8_engine() -> None:
    from anycam.engines import nikonz8, nikonz8_np3

    dev = resolve_device("auto")
    src = DcpProfile(find_adobe_standard(nikonz8.Z8_DCP))
    look = nikonz8.load_z8_look(dcp_hint=src.path if hasattr(src, "path") else None)
    neutral = np.array([0.54, 1.0, 0.70])
    wb = nikonz8.solve_wb(src, neutral, look, "camera")
    rng = np.random.default_rng(7)
    img = rng.uniform(0.01, 0.8, size=(16, 16, 3)).astype(np.float32)

    for pc in ("standard", "neutral", "vivid", "monochrome", "dream"):
        out = nikonz8.render(img, src, look, wb, 1.0, pc_name=pc, device=str(dev))
        assert out.shape == img.shape and np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
        if pc == "monochrome":
            assert float(np.max(np.abs(out[..., 0] - out[..., 1]))) < 1e-4

    samples_dir = ANYCAM_ROOT.parents[2] / "实验" / "Nikon-Z8引擎" / "samples"
    if samples_dir.exists():
        np3_files = sorted(samples_dir.glob("*.NP3"))
        assert len(np3_files) == 6
        for np3_f in np3_files:
            params = nikonz8_np3.load_np3(np3_f)
            assert params.name
            out = nikonz8.render(img, src, look, wb, 1.0, np3_path=np3_f, device=str(dev))
            assert out.shape == img.shape and np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    print("[PASS] Nikon Z8 built-in Picture Controls & .NP3 Flexible Color")


if __name__ == "__main__":
    test_bridge_srgb_hsm_roundtrip()
    test_unified_exposure_and_icc()
    test_m240p_soft_highlight()
    test_fuji_highlights_and_midgrey()
    test_m10r_awb_and_leica_engines()
    test_x2d_hncs_and_fotufilm()
    test_nikonz8_engine()
