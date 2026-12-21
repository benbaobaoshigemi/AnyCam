"""AnyCam command line: anycam {fuji,m9,m10r,m240p,x2d,film,arri,llog,oppo} --raw RAW --dcp DCP [options]."""
import argparse
import time
from pathlib import Path

from .core.dcp import DcpProfile
from .core.denoise import DENOISE_LEVELS, denoise_np
from .core.gpu import device_name, resolve_device
from .core.output import OUT_SPACES, build_adobe_icc, build_p3_icc, save_output, save_png16_cicp, save_uhdr_jpeg
from .core.bokeh import LENSES, LOOKS, at_aperture
from .core.light_sources import BOOSTS
from .core.raw import load_raw, orient_np


def _common(p: argparse.ArgumentParser, raw_required: bool = True, default_out_space: str | None = "srgb") -> None:
    g = p.add_argument_group("input / output")
    g.add_argument("--raw", type=Path, required=raw_required, help="Input RAW (.DNG, .RAF, .ARW, .CR3, .NEF, ...)")
    g.add_argument("--dcp", type=Path, required=raw_required, help="Adobe Standard .dcp of the RealSensor (the camera that shot the RAW)")
    g.add_argument("--out", "-o", type=Path, help="Output image (.png, .jpg, .tif = 16-bit); default next to the RAW")
    g.add_argument("--out-space", choices=OUT_SPACES, default=default_out_space,
                   help=f"Output colour space (default: {default_out_space or 'auto'})")
    g = p.add_argument_group("processing")
    g.add_argument("--ev", type=float, default=0.0, help="Exposure compensation in EV (default: 0)")
    g.add_argument("--denoise", choices=DENOISE_LEVELS, default="off",
                   help="Noise-adaptive RAW denoise before the engine: luma bilateral + strong chroma (default: off)")
    g = p.add_argument_group("bokeh (depth of field in linear light, before the engine)")
    g.add_argument("--bokeh", choices=["off"] + list(LOOKS), default="off",
                   help="Aperture character: " + "; ".join(f"{k} = {v.label}" for k, v in LOOKS.items()))
    g.add_argument("--bokeh-lens", choices=list(LENSES), default="50",
                   help="Virtual lens, full-frame equivalent mm: " + ", ".join(f"{k} = {v.label}" for k, v in LENSES.items()) + " (default: 50); summilux, swirl, soft and stf are lenses of their own")
    g.add_argument("--bokeh-fnum", type=float, default=None,
                   help="Aperture of the virtual lens, any f-number from 0.7 to 22, e.g. 1.0 (default: the lens's own)")
    g.add_argument("--bokeh-depth", default="l",
                   help="Depth source: Depth Pro 2 size s / b / l / h (weights in $ANYCAM_DEPTH_DIR), or a metric depth .npy in metres, upright")
    g.add_argument("--bokeh-boost", choices=["off"] + list(BOOSTS), default="moderate",
                   help="Light-source compensation for clipped lights, as in the film engine: " + "; ".join(f"{k} = {v.label}" for k, v in BOOSTS.items()) + " (default: moderate)")
    g.add_argument("--bokeh-focus", type=float, default=None, help="Focus distance in metres (default: where the frame is sharpest)")
    g.add_argument("--bokeh-focus-at", default=None, metavar="X,Y",
                   help="Focus on this point of the upright picture, X and Y from 0 (left, top) to 1, e.g. 0.3,0.6")
    g = p.add_argument_group("processing (cont.)")
    g.add_argument("--no-hsm", action="store_true", help="Skip HueSatMap alignment (ForwardMatrix only)")
    g.add_argument("--half-size", action="store_true", help="Half-resolution demosaic for fast preview")
    g.add_argument("--no-raw-cache", action="store_true", help="Decode the RAW anew instead of reusing the cached decode ($ANYCAM_CACHE_DIR, default ~/.cache/anycam/raw)")
    g.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Compute device (default: auto = CUDA when available)")


def build_parser() -> argparse.ArgumentParser:
    from .engines.m9_awb import PRESET_NAMES as M9_PRESETS
    from .engines.m10r_awb import PRESET_NAMES as M10R_PRESETS
    from .engines.film_model import PRINT_CODES
    from .engines.film_spatial import FRAMES

    p = argparse.ArgumentParser(
        prog="anycam",
        description="AnyCam: GPU camera & film engines via RealSensor -> VirtualSensor bridge (X100VI, Leica M9 / M10-R / M240, Hasselblad X2D HNCS, FotuFilm, ARRI LogC3, Leica L-Log, OPPO Master).",
    )
    sub = p.add_subparsers(dest="engine", required=True, metavar="{fuji,m9,m10r,m240p,x2d,film,arri,llog,oppo}")

    f = sub.add_parser("fuji", help="Virtual Fujifilm X100VI sensor: 20 film simulations + film grain")
    _common(f, raw_required=False)
    g = f.add_argument_group("Fujifilm X100VI")
    g.add_argument("--film", default="provia", help="Film simulation (default: provia); see --list-films")
    g.add_argument("--list-films", action="store_true", help="List the 20 film simulations and exit")
    g.add_argument("--dr", type=int, choices=[100, 200], default=100, help="Dynamic range DR100 / DR200 (default: 100)")
    g.add_argument("--highlight", type=float, default=0.0, help="Highlight tone -2 .. +4 (default: 0)")
    g.add_argument("--shadow", type=float, default=0.0, help="Shadow tone -2 .. +4 (default: 0)")
    g.add_argument("--color", type=int, default=0, help="Color -4 .. +4 (default: 0)")
    g.add_argument("--wb-r", type=int, default=0, help="WB shift red -9 .. +9 (default: 0)")
    g.add_argument("--wb-b", type=int, default=0, help="WB shift blue -9 .. +9 (default: 0)")
    g.add_argument("--cce", type=int, choices=[0, 1, 2], default=0, help="Color Chrome Effect: 0 off, 1 weak, 2 strong")
    g.add_argument("--fxb", type=int, choices=[0, 1, 2], default=0, help="Color Chrome FX Blue: 0 off, 1 weak, 2 strong")
    g.add_argument("--grain", choices=["off", "weak", "strong"], default="off", help="Grain effect (default: off)")
    g.add_argument("--grain-size", choices=["small", "large"], default="small", help="Grain size (default: small)")
    g.add_argument("--grain-seed", type=int, default=0, help="Grain random seed (default: 0)")
    g.add_argument("--native-grain", action="store_true", help="1:1 pixel grain instead of 48 um resolution-invariant scaling")
    g.add_argument("--cct", type=float, default=None, help="Override the frame CCT in Kelvin (default: solved from camera WB)")

    m = sub.add_parser("m9", help="Virtual Leica M9 sensor: 5x5 colour, B&W, the camera's AWB")
    _common(m)
    g = m.add_argument_group("Leica M9")
    g.add_argument("--wb", default="auto",
                   help=f"auto (M9 AWB, default), camera (RAW WB), preset ({', '.join(M9_PRESETS)}) or Kelvin e.g. 5200K")
    g.add_argument("--contrast", type=int, choices=[-2, -1, 0, 1, 2], default=0, help="Contrast -2 .. +2 (default: 0)")
    g.add_argument("--saturation", type=int, choices=[-2, -1, 0, 1, 2], default=0, help="Saturation -2 .. +2 (default: 0)")
    g.add_argument("--mono", action="store_true", help="The camera's B&W (luminance of the camera RGB, its own five tone curves)")
    g.add_argument("--enhance", choices=["off", "soft", "range"], default="off",
                   help="Highlight handling: off (default clip), soft (smooth shoulder), range (HDR extended dynamic range)")
    g.add_argument("--display", choices=["sdr", "hdr"], default="sdr", help="hdr writes 16-bit HLG P3 PNG (for --enhance range)")
    g.add_argument("--bv", type=int, default=None, help="Override metered BV (APEX BV x 256) for --wb auto")
    g.add_argument("--iso-gate", default="off", help="AWB ISO block gate: off (default, thr 100), raw (EXIF ISO) or an ISO value")
    g.add_argument("--ref", choices=["reference", "factory"], default="reference", help="M9 body calibration (default: reference)")

    r = sub.add_parser("m10r", help="Virtual Leica M10-R sensor: 3x3 colour, Monochrome, the camera's AWB")
    _common(r)
    g = r.add_argument_group("Leica M10-R")
    g.add_argument("--wb", default="auto",
                   help=f"auto (M10-R AWB, default), camera (RAW WB), preset ({', '.join(M10R_PRESETS)}), Kelvin 5200K, or <CCT>K,<Duv>")
    g.add_argument("--bv", type=int, default=None, help="Override metered BV (APEX BV x 256) for --wb auto")
    g.add_argument("--contrast", type=int, choices=[-1, 0, 1], default=0, help="Contrast -1 Low / 0 Medium / +1 High")
    g.add_argument("--saturation", type=int, choices=[-1, 0, 1], default=0, help="Saturation -1 Low / 0 Medium / +1 High")
    g.add_argument("--mono", action="store_true", help="Monochrome")

    t = sub.add_parser("m240p", help="Virtual Leica M (Typ 240) / M-P sensor: Film Modes, Monochrome, AWB")
    _common(t)
    g = t.add_argument_group("Leica M (Typ 240)")
    g.add_argument("--wb", default="camera",
                   help=f"camera (RAW WB, default), auto (M240 AWB), preset ({', '.join(M10R_PRESETS)}), Kelvin 5200K, or <CCT>K,<Duv>")
    g.add_argument("--bv", type=int, default=None, help="Override metered BV (APEX BV x 256) for --wb auto")
    g.add_argument("--mode", choices=["standard", "vivid", "natural", "smooth"], default="standard", help="Film Mode (default: standard)")
    g.add_argument("--contrast", type=int, choices=[-2, -1, 0, 1, 2], default=0, help="Standard contrast -2 .. +2 (default: 0)")
    g.add_argument("--saturation", type=int, choices=[-2, -1, 0, 1, 2], default=0, help="Standard saturation -2 .. +2 (default: 0)")
    g.add_argument("--enhance", choices=["off", "soft", "gamut"], default="off",
                   help="off (default clip), soft (soft shoulder & gamut fold), gamut (Display P3 wider gamut)")
    g.add_argument("--mono", action="store_true", help="BT.601 Monochrome")

    x = sub.add_parser("x2d", help="Virtual Hasselblad X2D 100C sensor: HNCS 2D colour map + HDR film curve")
    _common(x, default_out_space="p3")
    g = x.add_argument_group("Hasselblad X2D HNCS")
    g.add_argument("--look", choices=["standard", "saturated", "extra_contrast", "lighten", "old_standard", "reproduction"],
                   default="standard", help="HNCS preset (default: standard)")
    g.add_argument("--wb", default="camera", help="camera (RAW WB, default) or <CCT>[K][,<Duv>]")
    g.add_argument("--wb-temp", type=float, default=0.0, help="Phocus temperature trim in K (-800 .. +800)")
    g.add_argument("--wb-tint", type=float, default=0.0, help="Phocus tint trim (-50 .. +50)")
    g.add_argument("--no-hs", action="store_true", help="Disable HighlightStrength(50, 50) rolloff")
    g.add_argument("--display", choices=["sdr", "hdr"], default="sdr", help="sdr (--out-space) or hdr (16-bit HLG P3 PNG)")

    fl = sub.add_parser("film", help="Virtual colorimetric scene (ProPhoto D50) -> FotuFilm spectral colour, print, halation & grain")
    _common(fl, raw_required=False)
    g = fl.add_argument_group("FotuFilm")
    g.add_argument("--film", default="portra400", help="Film stock id (default: portra400); see --list-films")
    g.add_argument("--list-films", action="store_true", help="List available film stocks and exit")
    g.add_argument("--medium", default="print", choices=["print", "match-film", "digital-reference", "negative"] + list(PRINT_CODES),
                   help="Output medium or print stock key (default: print = Match Film)")
    g.add_argument("--print-stock", default="", help="Override print stock when --medium print")
    g.add_argument("--style", choices=["reference", "graded"], default="reference", help="Digital reference style (default: reference)")
    g.add_argument("--grade", type=float, default=2.0, help="Paper grade 0..5 for graded digital reference (default: 2.0)")
    g.add_argument("--push", type=float, default=0.0, help="Development push/pull in stops (stock dependent)")
    g.add_argument("--expired", type=float, default=0.0, help="Expired age in years 0..40 (default: 0)")
    g.add_argument("--filter", default="", help="Lens filter id (e.g. yellow-8, orange-21, red-25, 80a, 85b)")
    g.add_argument("--shutter", type=float, default=0.0, help="Shutter duration in seconds for reciprocity failure (0 = off)")
    g.add_argument("--dir", type=float, default=1.0, dest="dir_strength", help="DIR coupler strength 0..3 (default: 1.0)")
    g.add_argument("--bleach", type=float, default=0.0, help="Bleach bypass retained silver 0..1 (default: 0)")
    g.add_argument("--viewing-kelvin", type=float, default=0.0, help="Print viewing light in K: 0 (default D50 / Xenon), 2856, 5003, or 6504")
    g.add_argument("--camera-preflash", type=float, default=0.0, help="Camera film pre-exposure 0..0.25")
    g.add_argument("--printer-preflash", type=float, default=0.0, help="Printer paper preflash 0..0.2")
    g.add_argument("--head-y", type=float, default=0.0, help="Enlarger yellow head trim -0.3..+0.3")
    g.add_argument("--head-m", type=float, default=0.0, help="Enlarger magenta head trim -0.3..+0.3")
    g.add_argument("--printer-lights", default="25,25,25", metavar="R,G,B", help="Release printer RGB lights 1..50 (default: 25,25,25)")
    g.add_argument("--scanner", action="store_true", help="Negative medium: scanner look instead of light box")
    g.add_argument("--shadow", type=float, default=0.0, help="Shadow detail recovery 0..1")
    g.add_argument("--highlight", type=float, default=0.0, help="Highlight detail recovery 0..1")
    g.add_argument("--no-grain", action="store_true", help="Disable Poisson clump film grain")
    g.add_argument("--no-halation", action="store_true", help="Disable physical acetate-base halation")
    g.add_argument("--frame", choices=list(FRAMES), default="135", help="Film format frame size for grain/halation scale (default: 135)")
    g.add_argument("--light-boost", choices=["off", "gentle", "moderate", "bold"], default="moderate",
                   help="Clipped light-source highlight boost for halation (default: moderate)")
    g.add_argument("--grain-seed", type=int, default=0, help="Grain random seed (default: 0)")
    g.add_argument("--no-film-cache", action="store_true", help="Rebuild 65^3 film LUT instead of reading disk cache")

    a = sub.add_parser("arri", help="Virtual colorimetric scene -> ARRI LogC3 + Look Library, SDR (K1S1) or HDR (PQ 2000 nit P3)")
    _common(a, raw_required=False)
    g = a.add_argument_group("ARRI LogC3")
    g.add_argument("--arri-dir", type=Path, default=None,
                   help="Folder with LUTs/ (ARRI LogC3 LUT Package) and LookLibrary/ (default: $ANYCAM_ARRI_DIR)")
    g.add_argument("--look", default=None, help="Look Library number, e.g. 3110 (default: none, display transform only)")
    g.add_argument("--list-looks", action="store_true", help="List the Look Library and exit")
    g.add_argument("--display", choices=["sdr", "hdr"], default="sdr",
                   help="sdr: K1S1 Rec.709 -> --out-space; hdr: PQ 2000 nit P3 D65, 16-bit PNG with cICP (default: sdr)")

    l = sub.add_parser("llog", help="Virtual colorimetric scene -> Leica L-Log (BT.2020) + L-Log 3D LUT -> Rec.709")
    _common(l, raw_required=False)
    g = l.add_argument_group("Leica L-Log")
    g.add_argument("--llog-dir", type=Path, default=None,
                   help="Folder containing L-Log .CUBE/.cube files (default: $ANYCAM_LLOG_DIR)")
    g.add_argument("--look", default="pure", help="Look name, e.g. pure or cine (default: pure); see --list-looks")
    g.add_argument("--lut", type=Path, default=None, help="Explicit path to an L-Log-to-Rec.709 .CUBE/.cube file (overrides --look)")
    g.add_argument("--size", type=int, choices=[33, 65], default=65, help="Preferred LUT grid size when resolving --look (default: 65)")
    g.add_argument("--list-looks", action="store_true", help="List available LUTs in --llog-dir and exit")

    o = sub.add_parser("oppo", help="Virtual OPPO Find X9 Ultra Master sensor + HDRTransform GainMap (Ultra HDR)")
    _common(o, default_out_space=None)
    g = o.add_argument_group("OPPO Master Mode")
    g.add_argument("--wb", default="camera", help="camera (RAW WB, default) or <CCT>[K][,<Duv>] e.g. 5200K or 5200K,-0.002")
    g.add_argument("--look", choices=["x9u", "x8u", "x7u"], default="x9u",
                   help="Master LMT set: x9u (default, with tone/saturation/warmth/tint), x8u (Find X8 Ultra stock LMTs), x7u (Find X7 Ultra master look)")
    g.add_argument("--lmt", default="auto", help="auto (TriggerBIN scene-adaptive LMTLut0..5, default) or 0..5")
    g.add_argument("--tone", type=float, default=0.0, help="Master tone -100 .. +100 (default: 0)")
    g.add_argument("--saturation", type=float, default=0.0, help="Master saturation -100 .. +100 (default: 0)")
    g.add_argument("--warmth", type=float, default=0.0, help="Master warmth (cool/warm) -100 .. +100 (default: 0)")
    g.add_argument("--tint", type=float, default=0.0, help="Master tint (cyan/magenta) -100 .. +100 (default: 0)")
    g.add_argument("--lux", type=float, default=200.0, help="Scene lux index for CCM & >280 chroma blend (default: 200)")
    g.add_argument("--display", choices=["uhdr", "sdr", "hdr"], default=None,
                   help="uhdr: Display P3 JPEG + GainMap (default for .jpg); sdr: --out-space (default for .png/.tif); hdr: 16-bit HLG P3 PNG with cICP")

    z8 = sub.add_parser("nikonz8", help="Virtual Nikon Z8 Picture Controls & .NP3 Flexible Color")
    _common(z8)
    g = z8.add_argument_group("Nikon Z8")
    g.add_argument("--pc", default="standard", help="Built-in or Creative Picture Control (default: standard)")
    g.add_argument("--np3", type=Path, default=None, help="Path to Nikon Flexible Color .NP3 file (overrides --pc)")
    g.add_argument("--wb", default="camera", help="camera (RAW WB, default) or <CCT>[K][,<Duv>]")
    return p


def _parse_iso_gate(spec: str, raw_iso: float | None) -> float | None:
    s = spec.strip().lower()
    if s in ("off", "none", "0", "false"):
        return None
    if s == "raw":
        return raw_iso
    return float(s)


def run_fuji(args, frame, dev):
    from .engines import fuji
    from .engines.fuji_grain import apply_grain_gpu

    cam_to_pp, info = fuji.fuji_scene(frame, args.dcp, ev=args.ev, cct_override=args.cct)
    look = fuji.load_film_look(args.film, dcp_hint=args.dcp)
    out = fuji.render_image_gpu(
        frame.cam_rgb, cam_to_pp, look, cct=info["cct"],
        src_hsm_table=info["hsm_table"], src_hsm_srgb=info["hsm_srgb"], use_hsm=not args.no_hsm,
        dr=args.dr, highlight=args.highlight, shadow=args.shadow, color_step=args.color,
        wb_r=args.wb_r, wb_b=args.wb_b, color_chrome=args.cce, color_chrome_blue=args.fxb,
        out_space=args.out_space, device=args.device,
    )
    out = orient_np(out, frame.flip)
    out = apply_grain_gpu(
        out, strength=args.grain, size=args.grain_size, is_acros=args.film.strip().lower().startswith("acros"),
        seed=args.grain_seed, resolution_invariant=not args.native_grain, device=args.device,
    )
    desc = (f"film={args.film} dr={args.dr} hl={args.highlight:+.1f} sh={args.shadow:+.1f} col={args.color:+d} "
            f"cce={args.cce} fxb={args.fxb} grain={args.grain}/{args.grain_size} | CCT={info['cct']:.0f}K")
    return out, desc, f"fuji_{args.film}"


def run_m9(args, frame, dev):
    from .engines import m9
    from .engines.m9_awb import REF_FACTORY, REF_REFERENCE_BODY, Awb

    src = DcpProfile(args.dcp)
    look = m9.decode_m9_bin(dcp_hint=args.dcp)
    k, bv_meter = m9.exposure(frame, src, args.ev)
    bv = args.bv if args.bv is not None else bv_meter
    wb = m9.solve_wb(
        frame.cam_rgb, src, frame.neutral, k, bv, args.wb, look, Awb(),
        ref=REF_REFERENCE_BODY if args.ref == "reference" else REF_FACTORY,
        iso=_parse_iso_gate(args.iso_gate, frame.iso), use_hsm=not args.no_hsm, device=args.device,
    )
    out = m9.render(frame.cam_rgb, src, look, wb, k, contrast=args.contrast, saturation=args.saturation, mono=args.mono,
                    enhance=args.enhance, display=args.display, use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device)
    out = orient_np(out, frame.flip)
    desc = (f"sensor=Leica-M9 wb={wb['mode']} xy={wb['xy']} CCT={wb['cct']:.0f}K Duv={wb['duv']:+.4f} bv={bv} | "
            f"C={args.contrast:+d} " + ("B&W" if args.mono else f"S={args.saturation:+d}") +
            (f" enhance={args.enhance}" if args.enhance != "off" else ""))
    tag = f"m9_{args.wb}_c{args.contrast:+d}_" + ("mono" if args.mono else f"s{args.saturation:+d}") + (f"_{args.enhance}" if args.enhance != "off" else "")
    return out, desc, tag


def run_m10r(args, frame, dev):
    from .engines import m10r

    src = DcpProfile(args.dcp)
    look = m10r.decode_m10r_bin(dcp_hint=args.dcp)
    k = m10r.exposure(frame, src, args.ev)
    bv = args.bv if args.bv is not None else m10r.metered_bv(frame)
    wb = m10r.solve_wb(src, frame.neutral, args.wb, look, cam_rgb=frame.cam_rgb, k_to_m10r=k, bv=bv,
                       use_hsm=not args.no_hsm, device=args.device)
    out = m10r.render(frame.cam_rgb, src, look, wb, k, contrast=args.contrast, saturation=args.saturation,
                      mono=args.mono, use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device)
    out = orient_np(out, frame.flip)
    sat = "mono" if args.mono else f"s{args.saturation:+d}"
    awb = f" xy={wb['xy']} bv={bv}" if wb["mode"] == "auto" else ""
    desc = (f"sensor=Leica-M10R wb={wb['mode']}{awb} cam={wb['cct_fw']:.0f}K({wb['duv_fw']:+.4f}) "
            f"scene={wb['cct_scene']:.0f}K({wb['duv_scene']:+.4f}) | C={args.contrast:+d} S={sat}")
    return out, desc, f"m10r_{args.wb}_c{args.contrast:+d}_{sat}"


def run_m240p(args, frame, dev):
    from .engines import m240p

    src = DcpProfile(args.dcp)
    look = m240p.decode_m240p_bin(dcp_hint=args.dcp)
    k = m240p.exposure(frame, src, args.ev)
    bv = args.bv if args.bv is not None else m240p.metered_bv(frame)
    wb = m240p.solve_wb(src, frame.neutral, args.wb, look, cam_rgb=frame.cam_rgb, k_to_m240=k, bv=bv,
                        use_hsm=not args.no_hsm, device=args.device)
    out = m240p.render(frame.cam_rgb, src, look, wb, k, mode=args.mode, contrast=args.contrast,
                       saturation=args.saturation, mono=args.mono, enhance=args.enhance,
                       use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device)
    out = orient_np(out, frame.flip)
    style = f"{args.mode} C={args.contrast:+d} S={args.saturation:+d}" if args.mode == "standard" else args.mode
    if args.mono:
        style += " mono"
    if args.enhance != "off":
        style += f" enhance={args.enhance}"
    awb = f" xy={wb['xy']} bv={bv}" if wb["mode"] == "auto" else ""
    desc = f"sensor=Leica-M240 wb={wb['mode']}{awb} scene={wb['cct_scene']:.0f}K({wb['duv_scene']:+.4f}) | {style}"
    tag = f"m240p_{args.wb}_{args.mode}" + (f"_c{args.contrast:+d}_s{args.saturation:+d}" if args.mode == "standard" else "")
    if args.enhance != "off":
        tag += f"_{args.enhance}"
    return out, desc, tag + ("_mono" if args.mono else "")


def run_x2d(args, frame, dev):
    from .engines import x2d

    src = DcpProfile(args.dcp)
    look = x2d.decode_x2d_bin(dcp_hint=args.dcp)
    k = x2d.exposure(frame, src, args.ev)
    wb = x2d.solve_wb(src, frame.neutral, look, wb_spec=args.wb, wb_temp=args.wb_temp, wb_tint=args.wb_tint)
    out = x2d.render(
        frame.cam_rgb, src, look, wb, k, look_name=args.look,
        apply_hs=(False if args.no_hs else None), display=args.display,
        use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device,
    )
    out = orient_np(out, frame.flip)
    desc = (f"sensor=Hasselblad-X2D look={args.look} wb={wb['mode']} "
            f"phocus={wb['cct_phocus']:.0f}K display={args.display}")
    return out, desc, f"x2d_{args.look}_{args.display}"


def run_film(args, frame, dev):
    from .engines import film
    from .engines.film_model import FilmOptions

    src = DcpProfile(args.dcp)
    k_scene, pp_clip = film.exposure(frame, src, args.ev)
    lights = tuple(float(v) for v in args.printer_lights.split(","))
    opts = FilmOptions(
        film=args.film, medium=args.medium, print_stock=args.print_stock,
        style=(1 if args.style == "graded" else 0), grade=args.grade,
        push=args.push, expired_years=args.expired, filter_id=args.filter,
        shutter_seconds=args.shutter, dir_strength=args.dir_strength, bleach=args.bleach,
        viewing_kelvin=args.viewing_kelvin, camera_preflash=args.camera_preflash,
        printer_preflash=args.printer_preflash,
        printer_filter=(abs(args.head_y) > 1e-6 or abs(args.head_m) > 1e-6),
        magenta=0.4 + args.head_m, yellow=0.5 + args.head_y,
        printer_lights=(lights[0], lights[1], lights[2]),
        negative_scanner=args.scanner, shadow_detail=args.shadow, highlight_detail=args.highlight,
    )
    out, info = film.render(
        frame.cam_rgb, src, frame.neutral, k_scene, pp_clip, opts,
        flip=frame.flip, grain=not args.no_grain, halation=not args.no_halation,
        frame_size=args.frame, light_boost=args.light_boost, grain_seed=args.grain_seed,
        use_hsm=not args.no_hsm, cache_lattice=not args.no_film_cache,
        out_space=args.out_space, device=args.device,
    )
    desc = (f"sensor=VirtualScene film={info['stock']} medium={args.medium} frame={args.frame} "
            f"grain={'off' if args.no_grain else 'on'} halo={'off' if args.no_halation else 'on'} | CCT={info['cct']:.0f}K"
            + (" (spatial skipped >80MP)" if info.get("spatial_skipped") else ""))
    return out, desc, f"film_{info['stock']}_{args.medium}"


def run_arri(args, frame, dev):
    from .engines import arri

    root = arri.arri_dir(args.arri_dir)
    src = DcpProfile(args.dcp)
    look = arri.find_look(root, args.look) if args.look else None
    k = arri.exposure(frame, src, args.ev)
    out, info = arri.render(frame.cam_rgb, src, frame.neutral, k, look=look, display=args.display, root=root,
                            use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device)
    out = orient_np(out, frame.flip)
    desc = f"look={look.stem if look else 'none'} display={args.display} k={k:.3f} CCT={info['cct']:.0f}K"
    if args.display == "hdr":
        desc += f" peak={info['peak_nits']:.0f}nit median={info['median_nits']:.1f}nit"
    return out, desc, f"arri_{args.look or 'k1s1'}_{args.display}"


def run_llog(args, frame, dev):
    from .engines import llog

    lut_path = llog.find_lut(args.llog_dir, args.look, args.size, args.lut)
    src = DcpProfile(args.dcp)
    k = llog.exposure(frame, src, args.ev)
    out, info = llog.render(frame.cam_rgb, src, frame.neutral, k, lut_path=lut_path,
                            use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device)
    out = orient_np(out, frame.flip)
    desc = f"lut={lut_path.stem} k={k:.3f} CCT={info['cct']:.0f}K"
    return out, desc, f"llog_{lut_path.stem}"


def run_oppo(args, frame, dev):
    from .engines import oppo

    src = DcpProfile(args.dcp)
    look = oppo.decode_oppo_bin(dcp_hint=args.dcp)
    k = oppo.exposure(frame, src, look, args.ev)
    wb = oppo.solve_wb(src, frame.neutral, args.wb, look)
    out, gm, info = oppo.render(
        frame.cam_rgb, src, look, wb, k, flip=frame.flip, lux=args.lux, look_name=args.look, lmt_mode=args.lmt,
        tone=args.tone, saturation=args.saturation, warmth=args.warmth, tint=args.tint,
        display=args.display, use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device,
    )
    lmt_tag = args.lmt if args.lmt != "auto" else "auto"
    desc = (f"look={args.look} wb={wb['mode']} CCT={info['cct_ccm']:.0f}K lux={info['lux']:.0f} lmt={lmt_tag}({info['lmt_weights']}) "
            f"display={args.display}")
    tag = f"oppo_{args.look}_{args.wb}_lmt{lmt_tag}_{args.display}"
    return (out, gm), desc, tag


def run_nikonz8(args, frame, dev):
    from .engines import nikonz8

    src = DcpProfile(args.dcp)
    look = nikonz8.load_z8_look(dcp_hint=args.dcp)
    k = nikonz8.exposure(frame, src, args.ev)
    wb = nikonz8.solve_wb(src, frame.neutral, look, args.wb)
    out = nikonz8.render(
        frame.cam_rgb, src, look, wb, k,
        pc_name=args.pc, np3_path=args.np3,
        use_hsm=not args.no_hsm, out_space=args.out_space, device=args.device,
    )
    out = orient_np(out, frame.flip)
    pc_tag = args.np3.stem if args.np3 else args.pc
    desc = f"sensor=Nikon-Z8 pc={pc_tag} wb={wb['mode']} | CCT={wb['cct_scene']:.0f}K"
    return out, desc, f"nikonz8_{pc_tag}"


RUNNERS = {
    "fuji": run_fuji, "m9": run_m9, "m10r": run_m10r, "m240p": run_m240p,
    "x2d": run_x2d, "film": run_film, "arri": run_arri, "llog": run_llog, "oppo": run_oppo,
    "nikonz8": run_nikonz8,
}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.engine == "fuji":
        from .engines.fuji import X100VI_FILMS
        if args.list_films:
            print("Film simulations:")
            for name in X100VI_FILMS:
                print(" ", name)
            return 0
        if not args.raw or not args.dcp:
            parser.error("fuji: --raw and --dcp are required (unless --list-films)")
        if args.film.strip().lower().replace("-", "_").replace(" ", "_") not in X100VI_FILMS:
            parser.error(f"fuji: unknown --film '{args.film}'; see --list-films")

    if args.engine == "film":
        from .engines import film
        cat = film.load_catalog()
        if args.list_films:
            print("Film stocks:")
            for entry in cat:
                pushes = f" push={entry['pushes']}" if entry.get("pushes") else ""
                print(f"  {entry['id']:22s} {entry['label']:24s} [{entry.get('group', '')}]{pushes}")
            return 0
        if not args.raw or not args.dcp:
            parser.error("film: --raw and --dcp are required (unless --list-films)")
        valid_ids = {e["id"] for e in cat}
        if args.film not in valid_ids:
            parser.error(f"film: unknown --film '{args.film}'; see --list-films")
        if len(args.printer_lights.split(",")) != 3:
            parser.error("film: --printer-lights must be R,G,B")

    if args.engine == "m9":
        if args.display == "hdr":
            if args.enhance != "range":
                parser.error("m9: --display hdr requires --enhance range")
            if args.out and args.out.suffix.lower() != ".png":
                parser.error("m9: --display hdr output must be .png")

    if args.engine == "x2d":
        if args.display == "hdr" and args.out and args.out.suffix.lower() != ".png":
            parser.error("x2d: --display hdr output must be .png")

    if args.engine == "arri":
        if args.list_looks:
            from .engines import arri
            for name in arri.list_looks(arri.arri_dir(args.arri_dir)):
                print(name)
            return 0
        if not args.raw or not args.dcp:
            parser.error("arri: --raw and --dcp are required (unless --list-looks)")
        if args.display == "hdr" and args.out_space != "srgb":
            parser.error("arri: --out-space applies to --display sdr only (HDR is PQ P3 D65)")

    if args.engine == "llog":
        if args.list_looks:
            from .engines import llog
            for name in llog.list_looks(llog.llog_dir(args.llog_dir)):
                print(name)
            return 0
        if not args.raw or not args.dcp:
            parser.error("llog: --raw and --dcp are required (unless --list-looks)")

    if args.engine == "oppo":
        if args.display is None:
            ext = args.out.suffix.lower() if args.out else ".jpg"
            args.display = "sdr" if ext in (".png", ".tif", ".tiff") else "uhdr"
        if args.out_space is None:
            args.out_space = "srgb" if args.display == "sdr" else "p3"
        if args.display == "uhdr":
            if args.out_space == "adobe":
                parser.error("oppo: --display uhdr supports --out-space p3 or srgb")
            if args.out and args.out.suffix.lower() not in (".jpg", ".jpeg"):
                parser.error("oppo: --display uhdr output must be .jpg or .jpeg")
        elif args.display == "hdr":
            if args.out_space != "p3":
                parser.error("oppo: --display hdr outputs HLG Display P3 only")
            if args.out and args.out.suffix.lower() != ".png":
                parser.error("oppo: --display hdr output must be .png")

    dev = resolve_device(args.device)
    t0 = time.perf_counter()
    frame = load_raw(args.raw, half_size=args.half_size, cache=not args.no_raw_cache)
    t_raw = time.perf_counter()
    frame.cam_rgb = denoise_np(frame.cam_rgb, args.denoise, dev)
    t_dn = time.perf_counter()
    if args.bokeh != "off":
        try:
            at_aperture(LOOKS[args.bokeh], LENSES[args.bokeh_lens], args.bokeh_fnum)
        except ValueError as e:
            raise SystemExit(f"--bokeh-fnum: {e}")
        from .core import bokeh as _bokeh
        import numpy as _np
        from .core.depth import read_fnum_35mm, read_focal_35mm
        photo_focal = read_focal_35mm(args.raw)
        photo_fnum = read_fnum_35mm(args.raw)
        if args.bokeh_depth.lower() in ("s", "b", "l", "h"):
            from .core.depth import estimate_depth
            from .core.raw import orient_np as _orient
            focal = photo_focal or 23.0
            depth_m = estimate_depth(_orient(frame.cam_rgb, frame.flip), frame.wb, focal, args.bokeh_depth.lower(), dev)
        else:
            depth_m = _np.load(args.bokeh_depth)
        frame.cam_rgb, binfo = _bokeh.apply(frame.cam_rgb, frame.flip, frame.wb, depth_m, args.bokeh,
                                            args.bokeh_lens, args.bokeh_focus, dev, args.bokeh_fnum, photo_focal, args.bokeh_boost,
                                            tuple(map(float, args.bokeh_focus_at.split(","))) if args.bokeh_focus_at else None, photo_fnum)
        print(f"[bokeh] {args.bokeh} {binfo['lens']} focus={binfo['focus_m']:.2f}m coc={binfo['coc_range'][0]:.0f}..{binfo['coc_range'][1]:.0f}px")
    t_bk = time.perf_counter()
    res, desc, tag = RUNNERS[args.engine](args, frame, dev)
    if args.engine == "oppo":
        out, gm = res
    else:
        out, gm = res, None
    t_eng = time.perf_counter()
    default_ext = ".jpg" if (args.engine == "oppo" and args.display == "uhdr") else ".png"
    out_path = args.out or args.raw.with_name(f"{args.raw.stem}_{tag}{default_ext}")
    if args.engine == "arri" and args.display == "hdr":
        save_png16_cicp(out, out_path, primaries=12, transfer=16)  # Display P3 (SMPTE EG 432-1) + PQ
    elif (args.engine in ("oppo", "x2d", "m9")) and getattr(args, "display", "sdr") == "hdr":
        save_png16_cicp(out, out_path, primaries=12, transfer=18)  # Display P3 + HLG
    elif args.engine == "oppo" and args.display == "uhdr":
        from .engines import oppo
        icc = build_p3_icc() if args.out_space == "p3" else (build_adobe_icc() if args.out_space == "adobe" else None)
        save_uhdr_jpeg(out, gm, out_path, gain_map_max=oppo.GAIN_MAP_MAX_LOG2, icc_profile=icc)
    else:
        icc = build_p3_icc() if args.out_space == "p3" else (build_adobe_icc() if args.out_space == "adobe" else None)
        save_output(out, out_path, icc_profile=icc)
    t_save = time.perf_counter()

    H, W = out.shape[:2]
    print(f"[anycam {args.engine}] {W}x{H} | {desc} | denoise={args.denoise} | space={args.out_space} | device={device_name(dev)}")
    print(f"  timing: raw={t_raw - t0:.3f}s denoise={t_dn - t_raw:.3f}s bokeh={t_bk - t_dn:.3f}s engine={t_eng - t_bk:.3f}s "
          f"save={t_save - t_eng:.3f}s total={t_save - t0:.3f}s -> {out_path}")
    return 0
