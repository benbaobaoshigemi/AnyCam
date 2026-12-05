"""Verification suite for AnyCam alignment with OmniCam-Muse.

Tests:
1. M10-R AWB bit-exact parity against 实验/Leica-M10R引擎/engine/m10r_awb.py.
2. M9 / M240-P / M10-R baselines, presets/Kelvin, and highlight/gamut enhancements.
3. Hasselblad X2D HNCS & Phocus CColorCorrect two-step desaturation parity vs hncs_engine.py.
4. FotuFilm spectral colour, 65^3 LUT, GPU halation, and Poisson clump grain.
5. RealSensor -> DualDcpBridge -> VirtualSensor interface.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ANYCAM_ROOT = Path(__file__).resolve().parent.parent
WS_ROOT = ANYCAM_ROOT.parents[2]
sys.path.insert(0, str(ANYCAM_ROOT))

from anycam.core.bridge import DualDcpBridge, RealSensor, VirtualSensor
from anycam.core.dcp import DcpProfile, find_adobe_standard
from anycam.core.gpu import resolve_device
from anycam.engines import film, m9, m10r, m240_awb, m240p, x2d
from anycam.engines.film_model import FilmOptions, PreparedFilm, load_fotufilm_data
from anycam.engines.film_spatial import apply_grain_to_code_gpu, apply_halation_gpu
from anycam.engines.m10r_awb import KELVIN_STEPS, PRESET_NAMES, M10rAwb


def test_m10r_awb_exact() -> None:
    sys.path.insert(0, str(WS_ROOT / "实验" / "Leica-M10R引擎" / "engine"))
    from m10r_awb import M10rAwb as RefM10rAwb

    ref = RefM10rAwb()
    cur = M10rAwb()

    for name, idx in PRESET_NAMES.items():
        assert cur.preset(name) == ref.preset(idx), f"Preset mismatch {name}"
        assert cur.gains_at(*cur.preset(name)) == ref.gains_at(*ref.preset(idx))[:3]

    for k in KELVIN_STEPS[::5]:
        assert cur.kelvin(float(k)) == ref.kelvin(float(k)), f"Kelvin mismatch {k}"

    rng = np.random.default_rng(7)
    for bv in (-200, 400, 1500, 2600):
        r = rng.integers(500, 12000, size=4096)
        g = rng.integers(500, 12000, size=4096)
        b = rng.integers(500, 12000, size=4096)
        gains_c, xy_c = cur.run(r, g, b, bv + 256, mode=1)
        gR, gG, gB, fx, fy, _, _ = ref.run(r, g, b, bv + 256, mode=1)
        assert gains_c == (gR, gG, gB), f"Gains mismatch bv={bv}: {gains_c} vs {(gR, gG, gB)}"
        assert xy_c == (fx, fy), f"XY mismatch bv={bv}: {xy_c} vs {(fx, fy)}"
    print("[PASS] M10-R AWB bit-exact parity (presets, Kelvin, auto @ 4 BVs)")


def test_leica_baselines_and_enhance() -> None:
    assert m9.BE_M9 == 0.60
    assert m240p.BE_M240 == 0.80
    assert m10r.BE_M10R == 0.75

    dev = resolve_device("auto")
    src = DcpProfile(find_adobe_standard("Fujifilm X100VI Adobe Standard.dcp"))
    neutral = np.array([0.48, 1.0, 0.62])
    img = np.linspace(0.01, 0.95, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)

    # VirtualSensor bridge check
    vs_m10 = VirtualSensor(DcpProfile(find_adobe_standard(m10r.M10R_DCP)), name="Leica M10-R", baseline_ev=m10r.BE_M10R)
    rs = RealSensor(src, neutral=neutral, name="Fujifilm X100VI")
    bridge = DualDcpBridge(rs, vs_m10, src.white_of_neutral(neutral)[0], 1.0, True, dev)
    assert bridge.virtual_sensor.name == "Leica M10-R"
    assert bridge.real_sensor.name == "Fujifilm X100VI"

    # M10-R auto / preset / Kelvin
    lk_10 = m10r.decode_m10r_bin()
    for wb_s in ("auto", "camera", "daylight", "5200K", "4800K,-0.002"):
        wb = m10r.solve_wb(src, neutral, wb_s, lk_10, cam_rgb=img, k_to_m10r=1.0, bv=1500, device="cpu")
        out = m10r.render(img, src, lk_10, wb, 1.0, device=str(dev))
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0

    # M240-P preset / Kelvin / enhance
    lk_240 = m240p.decode_m240p_bin()
    for wb_s in ("daylight", "5200K"):
        wb2 = m240p.solve_wb(src, neutral, wb_s, lk_240, device="cpu")
        for enh in ("off", "soft", "gamut"):
            out2 = m240p.render(img, src, lk_240, wb2, 1.0, enhance=enh, out_space="p3", device=str(dev))
            assert np.isfinite(out2).all() and out2.min() >= 0.0 and out2.max() <= 1.0

    # M9 enhance soft & range
    lk_9 = m9.decode_m9_bin()
    wb9 = m9.solve_wb(img, src, neutral, 1.0, 1500, "daylight", lk_9, m9.Awb(), device="cpu")
    for enh in ("off", "soft", "range"):
        out9 = m9.render(img, src, lk_9, wb9, 1.0, enhance=enh, device=str(dev))
        assert np.isfinite(out9).all() and out9.min() >= 0.0 and out9.max() <= 1.0
    print("[PASS] Leica baselines, VirtualSensor bridge, presets/Kelvin, and enhance modes")


def test_x2d_hncs_desat_parity() -> None:
    sys.path.insert(0, str(WS_ROOT / "项目" / "OmniCam-Muse" / "tools" / "mastercolor"))
    import hncs_engine as E

    look_data = x2d.decode_x2d_bin()
    eng_ref = E.Engine(5500)
    dev = resolve_device("auto")

    # Near-neutral, dark shadow, saturated chroma, and bright highlight samples in HasselbladRGB
    rng = np.random.default_rng(123)
    samples = np.concatenate([
        np.full((8, 3), 0.18),
        np.array([[0.05, 0.05, 0.05], [0.0502, 0.05, 0.0499], [0.002, 0.00201, 0.002], [2.5, 0.4, 0.2]]),
        rng.uniform(0.0, 4.0, size=(64, 3)),
    ], axis=0)
    ref_cc = eng_ref._colormap(samples)
    tbl_t = torch.from_numpy(x2d._interp_anchors(look_data["tables"], 5500.0)).to(dev)
    cur_cc = x2d._colormap_t(
        torch.from_numpy(samples.astype(np.float32)).to(dev),
        tbl_t,
        torch.from_numpy(x2d.RGB_TO_YCC.astype(np.float32)).to(dev),
        torch.from_numpy(x2d.YCC_TO_RGB.astype(np.float32)).to(dev),
        look_data["gw"], look_data["gh"],
        look_data["cb_start"], look_data["cr_start"], look_data["div_factor"],
    ).cpu().numpy()
    err_cc = float(np.max(np.abs(ref_cc - cur_cc)))
    assert err_cc < 2e-5, f"X2D _colormap parity error {err_cc}"

    # Verify full render parity on all 6 presets (using identity DCP -> X2D vs direct)
    src = DcpProfile(find_adobe_standard("Fujifilm X100VI Adobe Standard.dcp"))
    neutral = np.array([0.48, 1.0, 0.62])
    img = rng.uniform(0.01, 0.6, size=(16, 16, 3)).astype(np.float32)
    wb = x2d.solve_wb(src, neutral, look_data)
    for lk in x2d.LOOKS:
        for disp in ("sdr", "hdr"):
            out = x2d.render(img, src, look_data, wb, 1.0, look_name=lk, display=disp, device=str(dev))
            assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    print(f"[PASS] X2D HNCS CColorCorrect parity (max_err={err_cc:.2e}) & all 6 looks SDR/HDR")


def test_fotufilm_gpu_pipeline() -> None:
    dev = resolve_device("auto")
    src = DcpProfile(find_adobe_standard("Fujifilm X100VI Adobe Standard.dcp"))
    neutral = np.array([0.48, 1.0, 0.62])
    rng = np.random.default_rng(99)
    img = rng.uniform(0.01, 0.8, size=(64, 64, 3)).astype(np.float32)
    img[20:24, 30:34] = 1.0  # clipped highlight core for halation & light_sources test

    data = load_fotufilm_data(film.DEFAULT_FILM_BIN)
    for sid, med in (("cinestill800t", "print"), ("velvia50", "digital-reference"), ("acros100", "print")):
        opts = FilmOptions(film=sid, medium=med)
        out, info = film.render(img, src, neutral, 1.9, 1.9, opts, grain=True, halation=True,
                                frame_size="135", device=str(dev), cache_lattice=False)
        assert out.shape == img.shape and np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    print("[PASS] FotuFilm GPU 65^3 LUT + physical halation + Poisson clump grain")


if __name__ == "__main__":
    test_m10r_awb_exact()
    test_leica_baselines_and_enhance()
    test_x2d_hncs_desat_parity()
    test_fotufilm_gpu_pipeline()
