"""Fit RULE of anycam/core/bokeh.py on random scenes with known truth; a second set of scenes, never fitted on, judges it.

Scenes: 2 to 5 random objects (stems, discs, boards, some slanted in depth) before a background that may be glaring, random
blur from before to behind the focus, in half of them the depth is smeared across the edges as a model's is.
python tests/fit_bokeh.py fit|judge [other bokeh.py ...]"""
import importlib.util, math, sys, time
import torch, torch.nn.functional as F
args = sys.argv[1:]; sys.argv = sys.argv[:1]
import test_bokeh_truth as T
H, W, DEV, K = T.H, T.W, T.DEV, T.K
N = 300


def scene(seed):
    g = torch.Generator().manual_seed(seed); u = lambda a, b: a + (b - a) * float(torch.rand(1, generator=g))
    objs, lo = [], u(-28, 4)
    for i in range(int(u(2, 5.99)) - 1):
        kind, x, y, hi = int(u(0, 4)), u(150, W - 150), u(120, H - 120), None
        m = [T.stem(x, y, u(0, math.pi), u(3, 16)), T.disc(x, y, u(25, 150)), T.soft((T.xx - x) * (1 if u(0, 1) > .5 else -1)), T.leaf(x, y, u(60, 160))][kind]
        tilt = u(-14, 14) if u(0, 1) < .45 else 0.0
        c = (lo + tilt * (T.xx / W - .5) * 2 + (tilt and u(-8, 8)) * (T.yy / H - .5)).clamp(-34, 44)
        objs.append((T.tex(seed * 10 + i, [u(.02, .6) for _ in range(3)], u(0, .8), int(u(4, 20))), m, c)); lo += u(3, 18)
    bg = T.tex(seed * 10 + 9, [u(.01, .2) for _ in range(3)], .5, int(u(6, 30)))
    if u(0, 1) < .7:
        for _ in range(int(u(1, 9))):
            x, y, r = u(0, W), u(0, H), u(3, 60); bg = torch.where(T.disc(x, y, r) > .5, torch.tensor([u(.4, 1.) for _ in range(3)], device=DEV)[:, None, None], bg)
    objs.append((bg, T.one, torch.full((H, W), min(max(lo, 6.) + u(0, 12), 46.), device=DEV)))
    # the far objects must be far: sort near -> far already holds in the mean; photo, depth and truth as in T.shot, with blur per pixel
    photo, rem, cm = torch.zeros(3, H, W, device=DEV), T.one.clone(), torch.zeros(H, W, device=DEV)
    for rgb, m, c in objs:
        photo += rem * m * rgb; cm = torch.where((rem > .5) & (m > .5), c, cm); rem = rem * (1 - m)
    true = torch.zeros(3, H, W, device=DEV); base = torch.stack([T.xx / (W - 1) * 2 - 1, T.yy / (H - 1) * 2 - 1], -1); sc = torch.tensor([2 / (W - 1), 2 / (H - 1)], device=DEV)
    for k in range(N):
        r, a = math.sqrt((k + .5) / N), k * 2.399963; uv = torch.tensor([r * math.cos(a), r * math.sin(a)], device=DEV) * sc; rem = T.one.clone()
        for rgb, m, c in objs:
            cc = c
            for _ in range(2 if float(c.max() - c.min()) > .01 else 0):
                cc = F.grid_sample(c[None, None], (base + cc[..., None] * uv)[None], padding_mode="border", align_corners=True)[0, 0]
            q = F.grid_sample(torch.cat([rgb, m[None]])[None], (base + cc[..., None] * uv)[None], padding_mode="reflection", align_corners=True)[0]
            true += rem * q[3] * q[:3]; rem = rem * (1 - q[3])
    d = T.depth_of(cm)
    if seed % 2:
        d = torch.exp(F.avg_pool2d(F.pad(torch.log(d)[None, None], (1,) * 4, mode="replicate"), 3, 1)[0, 0])
    return photo, d, true / N


def score(mod, data):
    """mean error over the scenes: the plain mean plus the worst thousandth, which is what one sees as a flaw."""
    res = []
    for p, d, t in data:
        o = torch.from_numpy(mod.render(p.permute(1, 2, 0).cpu().numpy().copy(), d.cpu().numpy(), T.DISC, T.LENS, T.ZF, boost="off")[0]).to(DEV).permute(2, 0, 1)
        e = (T.gam(o) - T.gam(t)).abs().amax(0).flatten(); res.append((float(e.mean()), float(e.kthvalue(int(e.numel() * .999))[0])))
    m = torch.tensor(res); return float(m[:, 0].mean()), float(m[:, 1].mean())


total = lambda s: s[0] * 10 + s[1]
if args[0] == "fit":
    data = [scene(s) for s in range(100, 116)]; best = dict(K.RULE); s0 = score(K, data); b = total(s0); print("start", best, s0, flush=True)
    lim = dict(keep=(.02, .95), link=(.01, .8), gap=(.5, 6), close=(.06, .3)); g = torch.Generator().manual_seed(0); step, t0 = .35, time.time()
    for it in range(70):
        c = {k: min(max(v + step * (lim[k][1] - lim[k][0]) * float(torch.randn(1, generator=g)) * (float(torch.rand(1, generator=g)) < .5), lim[k][0]), lim[k][1]) for k, v in best.items()}
        K.RULE.update(c); s = score(K, data)
        if total(s) < b: best, b = c, total(s); print(it, "%.0fs" % (time.time() - t0), {k: round(v, 3) for k, v in c.items()}, s, flush=True)
        step = max(.06, step * .97)
    print("best", {k: round(v, 3) for k, v in best.items()})
else:
    data = [scene(s) for s in range(900, 924)]; print("this one", K.RULE, score(K, data), flush=True)
    for f in args[1:]:
        sp = importlib.util.spec_from_file_location("anycam.core.x", f); m = importlib.util.module_from_spec(sp); sys.modules[sp.name] = m; sp.loader.exec_module(m); print(f[-16:], score(m, data), flush=True)
