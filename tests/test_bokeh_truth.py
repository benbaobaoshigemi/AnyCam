"""The bokeh renderer against ground truth and invariants, on synthetic scenes small enough to run in seconds.

Truth: every scene is a stack of fully known flat objects; the exact picture is the mean over many pupil points of the stack
seen from there (each object shifted by its circle of confusion times the pupil point). The renderer only gets what a camera
gets: the all-in-focus picture and its depth.

python tests/test_bokeh_truth.py [module file] [sheet.jpg]   prints one line per check; exit code 1 when a limit is broken."""
import importlib.util, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if len(sys.argv) > 1 and sys.argv[1].endswith(".py"):
    spec = importlib.util.spec_from_file_location("anycam.core.bokeh_x", sys.argv.pop(1)); K = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = K; spec.loader.exec_module(K)
else:
    from anycam.core import bokeh as K
H, W, N = 768, 1024, 700
DEV = "cuda"
LENS, ZF = K.LENSES["50"], 0.5
KMAX = LENS.focal_mm ** 2 / (2 * LENS.fnum) / (ZF * 1000 - LENS.focal_mm) * W / 36      # px of blur at infinity
DISC = K.Look("test", cat=0.0)
yy, xx = torch.meshgrid(torch.arange(H, device=DEV).float(), torch.arange(W, device=DEV).float(), indexing="ij")


def depth_of(c):
    """Metres at which the blur is c px."""
    return ZF / (1 - torch.as_tensor(c, device=DEV) / KMAX).clamp_min(1e-3)


def tex(seed, rgb, amp=0.5, size=6):
    g = torch.Generator(DEV).manual_seed(seed)
    n = F.interpolate(torch.rand(1, 1, H // size, W // size, device=DEV, generator=g), size=(H, W), mode="bicubic")[0, 0].clamp(0, 1)
    return torch.tensor(rgb, device=DEV)[:, None, None] * (1 - amp + 2 * amp * n)


def shot(objs):
    """objs near -> far: (rgb (3,H,W), mask (H,W) 0..1, blur px). Returns the sharp photo, its depth and the true picture."""
    photo, rem, dep = torch.zeros(3, H, W, device=DEV), torch.ones(H, W, device=DEV), torch.zeros(H, W, device=DEV)
    for rgb, m, c in objs:
        photo += rem * m * rgb; dep = torch.where((rem > 0.5) & (m > 0.5), depth_of(c), dep); rem = rem * (1 - m)
    true, k = torch.zeros(3, H, W, device=DEV), torch.arange(N, device=DEV) + 0.5
    r, a = torch.sqrt(k / N), k * 2.399963
    base = torch.stack([xx / (W - 1) * 2 - 1, yy / (H - 1) * 2 - 1], -1)
    for u, v in zip((r * torch.cos(a)).tolist(), (r * torch.sin(a)).tolist()):
        rem = torch.ones(H, W, device=DEV)
        for rgb, m, c in objs:
            q = F.grid_sample(torch.cat([rgb, m[None]])[None], (base + torch.tensor([2 * u * c / (W - 1), 2 * v * c / (H - 1)], device=DEV))[None],
                              padding_mode="reflection", align_corners=True)[0]
            true += rem * q[3] * q[:3]; rem = rem * (1 - q[3])
    return photo, dep, true / N


def render(photo, dep, look=DISC):
    out, _ = K.render(photo.permute(1, 2, 0).cpu().numpy().copy(), dep.cpu().numpy(), look, LENS, ZF, boost="off")          # the scenes record their lights unclipped
    return torch.from_numpy(out).to(DEV).permute(2, 0, 1)


gam = lambda x: x.clamp(0, 1) ** (1 / 2.2)
one = torch.ones(H, W, device=DEV)
soft = lambda d: (d + 0.5).clamp(0, 1)                                         # antialiased mask from a signed distance in px
stem = lambda x0, y0, ang, half: soft(half - ((xx - x0) * np.sin(ang) - (yy - y0) * np.cos(ang)).abs())
disc = lambda x0, y0, r: soft(r - torch.sqrt((xx - x0) ** 2 + (yy - y0) ** 2))
lights = tex(1, (.06, .07, .10))
for i, (x, y) in enumerate(((200, 150), (430, 300), (520, 310), (700, 200), (820, 520), (300, 560), (560, 600))):
    lights = torch.where(disc(x, y, 5) > .5, torch.tensor([(6., 4, 2), (3, 4, 6), (6, 2, 2)][i % 3], device=DEV)[:, None, None] * .15, lights)
tube = torch.where(soft(14 - (yy - 300).abs()) * (xx < 800) > .5, torch.ones(3, H, W, device=DEV), tex(2, (.05, .05, .06)))
leaf = lambda x, y, r: disc(x, y, r) * disc(x + r * .9, y, r)
SCENES = {
    "thin sharp stems over blurred lights": ([(tex(3, (.2, .4, .1)), torch.maximum(stem(430, 300, 1.1, 4), stem(600, 400, .3, 3)), 0.), (lights, one, 30.)], .020),
    "stems off focus, two depths": ([(tex(3, (.2, .4, .1)), stem(430, 300, 1.1, 5), 5.), (tex(4, (.5, .3, .1)), stem(600, 400, .3, 5), 8.), (lights, one, 30.)], .020),
    "blurred leaves before a sharp page": ([(tex(5, (.1, .3, .05)), torch.maximum(leaf(400, 350, 130), disc(800, 500, 90)), -25.), (tex(6, (.6, .6, .55), .8), one, 0.)], .026),
    "leaves at three depths": ([(tex(5, (.1, .3, .05)), leaf(350, 350, 130), -18.), (tex(7, (.3, .5, .1)), leaf(560, 420, 150), 0.), (tex(8, (.15, .35, .2)), leaf(760, 330, 150), 12.), (lights, one, 33.)], .020),
    "tube behind a pole": ([(tex(9, (.4, .4, .42)), stem(500, 300, np.pi / 2, 22), 0.), (tube, one, 28.)], .020),
    "wall before a shop and a bright sign farther back": ([(tex(13, (.05, .045, .04)), (xx < 500).float(), 12.), (tex(14, (.03, .04, .03)), soft((yy - 380).abs() - 60), 32.), (torch.full((3, H, W), .9, device=DEV), one, 38.)], .020),
    "slanted board, its edge before a bright wall": ([(tex(15, (.12, .08, .04)), soft(520 - xx), 14.), (torch.full((3, H, W), .7, device=DEV), one, 36.)], .020),
    "blurred pole before a blurred tube": ([(tex(9, (.4, .4, .42)), stem(500, 300, np.pi / 2, 22), 8.), (tube, one, 30.)], .025),
}

if __name__ == "__main__":
    bad, tiles = 0, []

    def check(name, v, lim):
        global bad
        bad += v > lim; print(f"{'ok ' if v <= lim else 'BAD'} {v:.4f} (<= {lim}) {name}", flush=True)
    for name, (objs, lim) in SCENES.items():
        p, d, t = shot(objs); o = render(p, d); e = (gam(o) - gam(t)).abs().amax(0)
        near = F.max_pool2d((F.max_pool2d(d[None, None], 3, 1, 1) / -F.max_pool2d(-d[None, None], 3, 1, 1) > 1.02).float(), 41, 1, 20)[0, 0] > 0
        check(name + ": mean error at the edges", float(e[near].mean()), lim)
        tiles.append(torch.cat([gam(p), gam(t), gam(o), (e * 4).clamp(0, 1).expand(3, -1, -1)], 2))
    # a model's depth is never a clean step: the same scenes with the depth blurred across the edges, and a glaring sign at a wall's edge
    sign = torch.where((((xx // 24) + (yy // 18)) % 2 > 0) & ((yy - 380).abs() < 90), torch.tensor((.3, .6, 1.), device=DEV)[:, None, None], torch.tensor((.02, .05, .12), device=DEV)[:, None, None])
    ramp = dict(SCENES, **{"glaring sign beyond a wall": ([(tex(12, (.05, .045, .04)), (xx < 500).float(), 9.), (sign, one, 36.)], 0)})
    for name, (objs, _) in ramp.items():
        p, d, t = shot(objs); z = torch.log(d)[None, None]
        o = render(p, torch.exp(F.avg_pool2d(F.pad(F.avg_pool2d(F.pad(z, (2,) * 4, mode="replicate"), 5, 1), (1,) * 4, mode="replicate"), 3, 1))[0, 0])
        e = (gam(o) - gam(t)).abs().amax(0); near = F.max_pool2d((F.max_pool2d(d[None, None], 3, 1, 1) / -F.max_pool2d(-d[None, None], 3, 1, 1) > 1.02).float(), 41, 1, 20)[0, 0] > 0
        check("soft depth steps, " + name, float(e[near].mean()), .04); tiles.append(torch.cat([gam(p), gam(t), gam(o), (e * 4).clamp(0, 1).expand(3, -1, -1)], 2))
    # a surface without texture stays what it is, whatever its shape
    g = torch.Generator(DEV).manual_seed(3); flat = torch.full((3, H, W), .3, device=DEV)
    bumps = F.interpolate(torch.rand(1, 1, 9, 12, device=DEV, generator=g), size=(H, W), mode="bicubic")[0, 0]
    shapes = {"slope": -30 + 60 * xx / W, "bumps": -25 + 55 * bumps, "steps": torch.where(bumps > .5, 25., -10.) + 8 * xx / W, "noise": 10 * bumps + torch.randn(H, W, device=DEV, generator=g)}
    for ln in ("clean", "soap", "cateye", "summilux", "soft"):
        lk = K.LOOKS[ln]
        for sn, c in shapes.items():
            o = render(flat, depth_of(c.clamp(-40, KMAX - 1)), lk); check(f"even grey stays even, {ln}, {sn}", float((gam(o) - gam(flat)).abs().quantile(.999) if o.numel() < 1.6e7 else (gam(o) - gam(flat)).abs()[:, ::2, ::2].flatten().quantile(.999)), .025 if sn == "noise" else .02)
    # a slanted edge-free picture: colour must not come from elsewhere
    dark = torch.where(xx < W / 2, .02, .6)[None].expand(3, -1, -1).contiguous(); o = render(dark, depth_of(20 * yy / H + 4))
    check("slanted half dark half bright: dark part stays dark", float(o[:, :, :W // 2 - 40].max() - .02), .004)
    # an opaque slanted wall hides what is behind it, however bright: the worst pixel counts, not the mean
    for ln in ("clean", "summilux"):
        for lo_, hi_ in ((9, 22), (3, 9), (-24, -8), (-4, 6)):
            c = lo_ + (hi_ - lo_) * xx / 600; wall = torch.full((3, H, W), .02, device=DEV); p = torch.where(xx < 600, wall, torch.full_like(wall, 1.)); d = depth_of(torch.where(xx < 600, c, 44. + 0 * c))
            o = render(p, d, K.LOOKS[ln]); m = int(600 - 1.6 * abs(hi_) - 14); check(f"nothing shines through a slanted wall, {ln}, blur {lo_}..{hi_}", float((o[1, 40:-40, 20:m] - .02).max()), .004)
    # light is neither lost nor made
    pt = torch.zeros(3, H, W, device=DEV) + .001; pt[:, 380:386, 500:506] = .7; o = render(pt, depth_of(one * 30)); check("energy of a point of light", abs(float((o - .001).sum() / (pt - .001).sum()) - 1), .02)
    # light-source compensation (the film engine's): nothing where nothing clips, little for a clipped sheet, much for a small lamp,
    # and a white-clipped coloured lamp gets its colour from its glare
    from anycam.core.light_sources import BOOSTS, extra_light
    sc = torch.full((1, 3, H, W), .05, device=DEV); sc[..., :, :] += .02 * torch.rand(1, 3, H, W, device=DEV, generator=torch.Generator(DEV).manual_seed(1))
    glare = torch.exp(-((xx - 500) ** 2 + (yy - 380) ** 2) / (2 * 14 ** 2))
    lamp = sc + torch.tensor([.9, .35, .12], device=DEV).view(1, 3, 1, 1) * glare * 2.2
    lamp[..., (xx - 500) ** 2 + (yy - 380) ** 2 < 36] = 1.0
    lamp = lamp.clamp(max=1.0)
    sheet = sc.clone(); sheet[..., 100:600, 200:900] = 1.0
    for name, pic, test in (("nothing clipped, nothing added", sc, lambda e: float(e.sum()) == 0),
                            ("a clipped white sheet gets little", sheet, lambda e: float(e.sum() / 3 / (sheet.amin(1) >= 1).sum()) < 0.5),
                            ("a small clipped lamp gets several times its energy", lamp, lambda e: float(e.sum() / 3 / (lamp.amin(1) >= 1).sum()) > 3),
                            ("its colour comes from the glare", lamp, lambda e: float(e[0, 0].sum() / e[0, 2].sum()) > 2)):
        ok = all(test(extra_light(pic, BOOSTS[k])) for k in BOOSTS); bad += not ok; print(("ok  " if ok else "BAD ") + name)
    if len(sys.argv) > 1:
        import cv2
        s = F.interpolate(torch.cat(tiles, 1)[None], scale_factor=.25, mode="area")[0].permute(1, 2, 0).cpu().numpy()[..., ::-1]
        cv2.imencode(".jpg", (s * 255).astype(np.uint8))[1].tofile(sys.argv[1])
    raise SystemExit(bool(bad))
