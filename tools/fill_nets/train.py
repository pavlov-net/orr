"""Teaches the pixel fill's network on kept runs of many scenes and compares them on others.

    train.py teach DATA --out NETS [--steps N] [--width 32] [--layers 2] [--match REGEX] ...
    train.py score DATA --nets NAME=DIR,NAME=DIR,... [--match REGEX]

DATA holds a directory for each view, `NAME-CAMERA`, with `taught.bin` and `RUN.frames`. `teach`
writes `fill.net`, which `ORR_FILL_NETS` takes, and `state.pt` to NETS. REGEX searches "NAME-CAMERA
FINISH". Every fifth scene is held out: `teach` leaves it, and `score` takes no other.
"""

import argparse
import json
import pathlib
import random
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

import frames as kept
from filter import Filter, Net, frame_of, luminance, target_of

FLOOR = 0.01
TILE = 16
MAGIC = b"ORNN"


def held_out(name):
    return int(name.split("-")[2]) % 5 == 4


def load(data, match, held, only=""):
    runs = []
    for view in sorted(p for p in data.iterdir() if (p / "done").exists()):
        finish = json.loads((view / "done").read_text())["finish"]
        if not re.search(match, f"{view.name} {finish}") or held_out(view.name) != held:
            continue
        for path in sorted(view.glob("*.frames")):
            if only and (path.stem == "0") != (only == "still"):
                continue
            runs.append(kept.read_run(path, view / "taught.bin", f"{view.name}/{path.stem}"))
    assert runs, "no runs"
    return runs


def flat(f):
    """Pixels off edges, where a frame shows what the reference does."""
    ok = f.z > 0
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        z, n = torch.roll(f.z, (dy, dx), (1, 2)), torch.roll(f.world, (dy, dx), (1, 2))
        ok = ok & ((z - f.z).abs() < 0.03 * f.z) & ((n * f.world).sum(-1) > 0.95)
    ok[:, 0], ok[:, -1], ok[:, :, 0], ok[:, :, -1] = False, False, False, False
    return ok


def tiles(image):
    return F.avg_pool2d(image.movedim(-1, 1), TILE, TILE)


def loss_of(shown, fs, target, home, weights):
    """Of the filled pixels of `shown` radiance, a list of frames: single pixels off edges; the mean
    over the frames, which is what a denoiser after the fill gathers; and the signed error of
    tiles, which a filter that picks the darker or brighter of its lights can't lower."""
    scale = luminance(target).mean((1, 2))[:, None, None].clamp_min(1e-6)
    level = luminance(target)[..., None] + 0.05 * scale[..., None]
    pixel, count = 0, 0
    total, number = 0, 0
    for s, f, h in zip(shown, fs, home):
        e = (s - target) / level
        e = (torch.sqrt(1 + (e / 2) ** 2) - 1) * 4  # squared, and linear far off
        w = (flat(f) & ~f.traced & h[:, None, None])[..., None].float()
        pixel = pixel + (e * w).sum()
        count = count + w.sum() * 3
        q = (h[:, None, None] & (f.z > 0) & ~f.traced)[..., None].float()
        total = total + s * q
        number = number + q
    mean = total / number.clamp_min(1)
    seen = (number > 0).float()
    e = (mean - target) / level
    steady = (((torch.sqrt(1 + (e / 2) ** 2) - 1) * 4) * seen).sum() / (seen.sum() * 3).clamp_min(1)
    a, b = tiles(mean * seen), tiles(target * seen)
    # The batch's halves show the same frames with other pixels traced, so their noise differs, and what
    # their errors share is bias. A square would also hold the noise, which picking darker lights lowers.
    t, other = ((a - b) / (tiles(level * 1.0) + 1e-6)).chunk(2)
    tile = (t * other).mean()
    return weights[0] * pixel / count.clamp_min(1) + weights[1] * steady + weights[2] * tile, (pixel / count.clamp_min(1)).item(), steady.item(), tile.item()


def unroll(net, runs, first, last, grads, places, size, seeds, device):
    """Shown radiance of frames `first` to `last`, the last `grads` of them with slopes."""
    state, shown, fs, home = None, [], [], []
    for at in range(first, last + 1):
        f = frame_of(runs, at, net.side, places, size, seeds, device)
        learns = at > last - grads
        with torch.set_grad_enabled(learns and torch.is_grad_enabled()):
            if state is not None and at == last - grads + 1:
                state = state.detach()
            light, state = net(f, state)
        if learns:
            shown.append(light * f.albedo)
            fs.append(f)
            home.append(f.home)
    return shown, fs, home


def build(a, device):
    fill = Net(40 if a.angles else 32, 12, a.width, a.layers)
    if a.start:
        s = torch.load(a.start / "state.pt", map_location="cpu")
        fill.load_state_dict(s["fill"])
    return Filter(fill, a.side, not a.no_limit, a.signed, a.angles, a.even).to(device)


def read(path):
    s = torch.load(pathlib.Path(path) / "state.pt", map_location="cpu")
    fill = Net(40 if s["angles"] else 32, 12, s["width"], s["layers"])
    fill.load_state_dict(s["fill"])
    return Filter(fill, s["side"], s.get("limit", True), s["signed"], s["angles"], s.get("even", False))


def teach(a):
    device = a.device
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    runs = load(a.data, a.match, False, a.runs)
    print(len(runs), "runs", flush=True)
    net = build(a, device)
    opt = torch.optim.AdamW(net.parameters(), a.rate, betas=(0.9, 0.98), weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.rate, total_steps=a.steps, pct_start=0.1)
    mean = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99))
    a.out.mkdir(parents=True, exist_ok=True)
    started, log = time.time(), []
    for step in range(a.steps):
        batch = [rng.choice(runs) for _ in range(a.batch // 2)]
        size = [min(a.crop, min(r.size[k] for r in batch)) // TILE * TILE for k in (0, 1)]
        places = [tuple(rng.randrange(0, (r.size[k] - size[k]) // 16 + 1) * 16 for k in (0, 1)) for r in batch]
        batch, places = batch * 2, places * 2
        # Ends where all show the reference's view, after a short or a long history.
        homes = [set(np.flatnonzero(r.heads["home"]).tolist()) for r in batch]
        ends = sorted(set.intersection(*homes) - set(range(3)))
        last = rng.choice(ends)
        first = max(0, last - rng.choice([4, 8, 16, 32]))
        grads = min(a.grads, last - first + 1)
        seeds = [rng.randrange(1 << 32) for _ in batch]
        shown, fs, home = unroll(net, batch, first, last, grads, places, size, seeds, device)
        loss, *parts = loss_of(shown, fs, target_of(batch, places, size, device), home, a.weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        plan.step()
        mean.update_parameters(net)
        log.append(parts)
        if (step + 1) % a.every == 0 or step + 1 == a.steps:
            recent = np.mean(log[-a.every :], 0)
            print(f"{step + 1} {time.time() - started:.0f}s pixel {recent[0]:.4f} steady {recent[1]:.4f} tile {recent[2]:.5f}", flush=True)
            m = mean.module
            m.fill.save(a.out / "fill.net", MAGIC)
            settings = dict(width=a.width, layers=a.layers, signed=a.signed, angles=a.angles, side=a.side, limit=not a.no_limit, even=a.even)
            torch.save(dict(settings, fill=m.fill.state_dict()), a.out / "state.pt")
            (a.out / "settings.json").write_text(json.dumps(settings))


def figures(shown, fs, target, flip):
    """Of the filled pixels of single frames, and of the mean of all frames: what a denoiser that
    gathers light over frames gets to see."""
    truth = luminance(target)
    floor = FLOOR * truth.mean()

    def error(image, where):
        e = ((luminance(image) - truth).abs() / (truth + floor)).clamp(max=1)
        return (e * where).sum() / where.sum().clamp_min(1)

    filled = [((f.z > 0) & ~f.traced)[0].float() for f in fs]
    total = sum(w[..., None] * s for w, s in zip(filled, shown))
    count = sum(filled)
    seen = (count > 0).float()
    mean = total / count.clamp_min(1)[..., None]
    bias = (luminance(mean) * seen).sum() / (truth * seen).sum() - 1
    a, b = tiles((mean * seen[..., None])[None]), tiles((target * seen[..., None])[None])
    level = tiles(((truth + floor) * seen)[None, ..., None])
    tile = ((((a - b) / level.clamp_min(1e-9)) ** 2) * (level > 0)).mean().sqrt()
    out = dict(error=np.mean([error(s, w).item() for s, w in zip(shown, filled)]), mean_error=error(mean, seen).item(), bias=bias.item(), tile_bias=tile.item())
    if flip:
        from flip_evaluator import evaluate

        whole = torch.stack(shown).mean(0)
        for name, image in (("flip", shown[-1]), ("mean_flip", whole)):
            pair = [np.ascontiguousarray((i / truth.mean()).clamp_min(0).cpu().numpy(), np.float32) for i in (target, image)]
            out[name] = float(evaluate(pair[0], pair[1], "HDR")[1])
    return out


@torch.no_grad()
def score(a):
    device = a.device
    filters = {"fixed": Filter(side=a.side), "fixed, no limit": Filter(side=a.side, limit=False)}
    for item in filter(None, a.nets.split(",")):
        name, path = item.split("=")
        filters[name] = read(path)
    rows = []
    kinds = {}
    for run in load(a.data, a.match, True, a.runs):
        done = json.loads((a.data / run.name.split("/")[0] / "done").read_text())
        kinds[run.name] = done["kind"], done["finish"]
        size = [s // TILE * TILE for s in run.size]
        last = int(np.flatnonzero(run.heads["home"]).max())
        still = run.heads["home"].all()
        target = target_of([run], [(0, 0)], size, device)[0]
        for name, net in filters.items():
            shown, fs, home = unroll(net.to(device), [run], 0, last, 8 if still else 1, [(0, 0)], size, [None], device)
            row = dict(run=run.name, still=bool(still), net=name, **figures([s[0] for s, h in zip(shown, home) if h[0]], [f for f, h in zip(fs, home) if h[0]], target, not a.no_flip))
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows))
    keys = [k for k in rows[0] if k not in ("run", "still", "net")]
    # Of a net chosen for each run by its error there: the most a choice for each scene can give.
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)
    rows += [dict(min(of, key=lambda r: r["error"]), net="best a run") for of in runs.values()]
    for group in ["", *sorted({k for pair in kinds.values() for k in pair})]:
        for still in (True, False):
            for name in [*filters, "best a run"]:
                of = [r for r in rows if r["net"] == name and r["still"] == still and (not group or group in kinds[r["run"]])]
                if of:
                    print(f"{group or 'all':8}", "still " if still else "moving", f"{name:12}", " ".join(f"{k} {np.mean([abs(r[k]) for r in of]):.4f}" for k in keys), f"({len(of)} runs)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["teach", "score"])
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--nets", default="")
    p.add_argument("--start", type=pathlib.Path)
    p.add_argument("--match", default="")
    p.add_argument("--runs", default="", choices=["", "still", "moving"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--grads", type=int, default=6)
    p.add_argument("--rate", type=float, default=3e-3)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--side", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--weights", type=float, nargs=3, default=[1.0, 1.0, 4.0], help="of pixels, their mean over frames, and tiles")
    p.add_argument("--signed", action="store_true", help="tell the networks which lights are brighter")
    p.add_argument("--even", action="store_true", help="don't tell the network which of two lights is brighter")
    p.add_argument("--angles", action="store_true", help="tell the network how far neighbors' normals turn")
    p.add_argument("--no-limit", action="store_true", help="keep rare bright samples whole")
    p.add_argument("--no-flip", action="store_true")
    a = p.parse_args()
    (teach if a.what == "teach" else score)(a)


if __name__ == "__main__":
    main()
