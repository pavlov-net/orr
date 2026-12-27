"""Teaches the pixel fill on kept runs of many scenes and compares fills on others.

    train.py teach DATA --out NET [--kind net] [--width 32] [--layers 2] [--minutes N] [--match REGEX] ...
    train.py score DATA --nets NAME=DIR,NAME=DIR,... [--match REGEX]

DATA holds a directory for each view, `NAME-CAMERA`, with `taught.bin` and `RUN.frames`. `teach`
goes on until its error on scenes it isn't taught on stops falling, and from where it was if it is
stopped and started again. It leaves in NET: `curve.jsonl`, a line for each time it was checked;
`state.pt`, the best so far; `last.pt`, to go on from; `finished`; and `fill.net` or
`fill.tuned`, which `ORR_FILL_NETS` takes. REGEX searches "NAME-CAMERA FINISH".

One scene in ten is for those checks and one in ten for `score`, neither ever taught on.
"""

import argparse
import dataclasses
import json
import os
import pathlib
import random
import re
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

import frames as kept
from filter import Design, Filter, frames_of, luminance, target_of

FLOOR = 0.01
TILE = 16
MOST = 4
MAGIC = b"ORNN"


def use_of(name):
    """What a scene is for. The kinds of scenes take turns, so four held out in a row are of each."""
    number = int(name.split("-")[2])
    return "teach" if number % 5 != 4 else ("check", "score")[number // 20 % 2]


def load(data, match, use, only=""):
    runs = []
    for view in sorted(p for p in data.iterdir() if (p / "done").exists()):
        finish = json.loads((view / "done").read_text())["finish"]
        if not re.search(match, f"{view.name} {finish}") or use_of(view.name) not in use:
            continue
        for path in sorted(view.glob("*.frames")):
            if only and (path.stem == "0") != (only == "still"):
                continue
            runs.append(kept.read_run(path, view / "taught.bin", f"{view.name}/{path.stem}"))
    assert runs, f"no runs to {use}"
    return runs


class Pool:
    """As many of `runs` as fit, in the device's memory, with others brought in behind the steps."""

    def __init__(self, runs, room, device, seed):
        self.runs, self.device = runs, device
        self.rng = random.Random(seed)
        self.order = []
        self.held = [self.next() for _ in range(min(room, len(runs)))]
        self.stop = threading.Event()
        self.thread = None
        if len(self.held) < len(runs):
            self.thread = threading.Thread(target=self.fill, daemon=True)
            self.thread.start()

    def next(self):
        if not self.order:
            self.order = self.rng.sample(self.runs, len(self.runs))
        run = self.order.pop()
        return dataclasses.replace(run, pixels=kept.raw_of(run.pixels, self.device))

    def fill(self):
        at = 0
        # Slow enough to leave the steps the disk's and the interpreter's time.
        while not self.stop.wait(0.25):
            self.held[at] = self.next()
            at = (at + 1) % len(self.held)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()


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


def soft(e):
    """Squared, and linear far off."""
    return (torch.sqrt(1 + (e / 2) ** 2) - 1) * 4


def loss_of(shown, fs, target, weights, noise):
    """Of the filled pixels of `shown` radiance, a list of frames whose batch's halves show the same
    frames with other pixels traced: single pixels off edges; their mean over the frames, which is
    what a denoiser after the fill gathers; and tiles.

    The halves' noise differs, so what their errors share is bias, and what they don't is noise. A
    plain error holds both, and picking the darker lights lowers its noise at the cost of bias.
    `noise` is what noise counts for beside bias, None for plain errors of pixels. Of a pixel, a few
    rare bright samples would outweigh all others in both, so its error ends at `MOST`, and past it
    only the tiles tell."""
    scale = luminance(target).mean((1, 2))[:, None, None].clamp_min(1e-6)
    level = luminance(target)[..., None] + 0.05 * scale[..., None]

    def off(image, where):
        e = (image - target) / level
        if noise is None:
            return (soft(e) * where).sum(), where.sum() * 3
        both = torch.stack(where.chunk(2)).prod(0)
        (a, b), (c, d) = e.chunk(2), e.clamp(max=MOST).chunk(2)
        return ((c * d + noise * soft(a - b) / 2) * both).sum(), both.sum() * 3

    pixel, count, total, number = 0, 0, 0, 0
    for s, f in zip(shown, fs):
        q = (f.home[:, None, None] & (f.z > 0) & ~f.traced)[..., None].float()
        one, many = off(s, q * flat(f)[..., None])
        pixel, count = pixel + one, count + many
        total, number = total + s * q, number + q
    pixel = pixel / count.clamp_min(1)
    mean, seen = total / number.clamp_min(1), (number > 0).float()
    steady, many = off(mean, seen)
    steady = steady / many.clamp_min(1)
    t, other = ((tiles(mean * seen) - tiles(target * seen)) / (tiles(level) + 1e-6)).chunk(2)
    tile = (t * other).mean()
    return weights[0] * pixel + weights[1] * steady + weights[2] * tile, torch.stack([pixel, steady, tile]).detach()


def unroll(net, runs, first, last, grads, places, size, seeds, device, others=None):
    """Shown radiance of frames `first` to `last`, the last `grads` of them with slopes."""
    state, shown, fs = None, [], []
    # A few frames at a time, so that a long history doesn't fill the device's memory.
    for start in range(first, last + 1, 8):
        for at, f in enumerate(frames_of(runs, start, min(start + 7, last), net.side, places, size, seeds, device, others), start):
            learns = at > last - grads
            with torch.set_grad_enabled(learns and torch.is_grad_enabled()):
                light, state = net(f, state)
            if learns:
                shown.append(light * f.albedo)
                fs.append(f)
    return shown, fs


def read(path):
    """A fill that `teach` left, or one from before there were designs."""
    s = torch.load(pathlib.Path(path) / "state.pt", map_location="cpu")
    known = {f.name for f in dataclasses.fields(Design)}
    old = {"limit": True, "even": False, **s}
    assert not old.get("signed") and not old.get("angles"), "taught with inputs that are gone"
    net = Design(**{k: v for k, v in old.items() if k in known}).build()
    if net.fill is not None:
        net.fill.load_state_dict(s["fill"])
    return net


@dataclasses.dataclass
class Clip:
    """A batch: the same crops of the same frames twice, with other pixels traced."""

    runs: list
    places: list
    size: list
    first: int
    last: int
    seeds: list
    others: list


def draw(runs, rng, a, side):
    batch = [rng.choice(runs) for _ in range(a.batch // 2)]
    size = [min(a.crop, min(r.size[k] for r in batch)) // TILE * TILE for k in (0, 1)]
    places = [tuple(rng.randrange(0, (r.size[k] - size[k]) // 16 + 1) * 16 for k in (0, 1)) for r in batch]
    # Ends where all show the reference's view, after a short or a long history.
    homes = [set(np.flatnonzero(r.heads["home"]).tolist()) for r in batch]
    last = rng.choice(sorted(set.intersection(*homes) - set(range(3))))
    seeds = [rng.randrange(1 << 32) for _ in batch]
    others = [0] * len(batch) + [rng.randrange(1, side * side) for _ in batch]
    return Clip(batch * 2, places * 2, size, max(0, last - rng.choice([4, 8, 16, 32])), last, seeds * 2, others)


def loss_on(net, clip, a):
    grads = min(a.grads, clip.last - clip.first + 1)
    shown, fs = unroll(net, clip.runs, clip.first, clip.last, grads, clip.places, clip.size, clip.seeds, a.device, clip.others)
    return loss_of(shown, fs, target_of(clip.runs, clip.places, clip.size, a.device), a.weights, a.noise)


def write(path, thing):
    """All of it or nothing, if the program stops here."""
    part = path.with_suffix(".part")
    torch.save(thing, part)
    os.replace(part, path)


def keep_state(out, design, fill):
    """What `read` takes, and orr where it has a kernel for it."""
    settings = dataclasses.asdict(design)
    write(out / "state.pt", dict(settings, fill=fill.state_dict()))
    (out / "settings.json").write_text(json.dumps(settings))
    if design.kind in ("net", "block"):
        fill.save(out / "fill.net", MAGIC)
    if design.kind == "tuned":
        torch.cat([fill.neighbor, fill.last]).detach().cpu().numpy().astype("<f4").tofile(out / "fill.tuned")


def teach(a):
    if (a.out / "finished").exists():
        return
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.share)
    design = Design(a.kind, a.width, a.layers, a.reach, a.side, a.limit, not a.uneven)
    net = design.build().to(a.device)
    if a.start:
        net.load_state_dict(read(a.start).state_dict())
    opt = torch.optim.AdamW(net.parameters(), a.rate, betas=(0.9, 0.98), weight_decay=1e-4)
    # Of the last 200 steps or so, and of fewer at first.
    mean = torch.optim.swa_utils.AveragedModel(net, avg_fn=lambda old, new, n: old + (new - old) * (4 / (4 + n)).clamp_min(0.005))
    if a.compile:
        net.forward = torch.compile(net.forward)
    # `cut`: how often the rate was cut; `waited`: checks since the best.
    at = dict(step=0, seconds=0.0, cut=0, waited=0, best=float("inf"), skipped=0)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "last.pt").exists():
        s = torch.load(a.out / "last.pt", map_location=a.device)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        mean.load_state_dict(s["mean"])
        at = s["at"]
    rng = random.Random(a.seed * 1000003 + at["step"])
    pool = Pool(load(a.data, a.match, ("teach",), a.runs), a.room, a.device, rng.random())
    # The same clips each time.
    fixed = random.Random(7)
    checks = load(a.data, a.match, ("check",), a.runs)
    checks = [dataclasses.replace(r, pixels=kept.raw_of(r.pixels, a.device)) for r in fixed.sample(checks, min(a.checks, len(checks)))]
    checks = [draw(checks, fixed, a, a.side) for _ in range(a.check_batches)]
    print(f"{len(pool.runs)} runs, {design}, {sum(p.numel() for p in net.parameters())} numbers", flush=True)
    before, recent = at["seconds"], []
    started = time.time()

    @torch.no_grad()
    def check():
        """Of what is kept if this is the best yet; whether to stop."""
        parts = torch.stack([loss_on(mean.module, c, a)[1] for c in checks]).mean(0).tolist()
        now = sum(w * p for w, p in zip(a.weights, parts))
        at["seconds"] = before + time.time() - started
        taught = torch.stack(recent).mean(0).tolist() if recent else None
        better = now < at["best"] - 0.002 * abs(at["best"]) if at["best"] < float("inf") else True
        line = dict(step=at["step"], seconds=round(at["seconds"]), rate=a.rate * 0.3 ** at["cut"], unseen=now, parts=parts, taught=taught, skipped=at["skipped"])
        with open(a.out / "curve.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        recent.clear()
        if now < at["best"]:
            at["best"] = now
            keep_state(a.out, design, mean.module.fill)
        at["waited"] = 0 if better else at["waited"] + 1
        if at["waited"] >= a.patience:
            at["cut"], at["waited"] = at["cut"] + 1, 0
        write(a.out / "last.pt", dict(net=net.state_dict(), opt=opt.state_dict(), mean=mean.state_dict(), at=dict(at)))
        if at["cut"] > a.cuts:
            return "flat"
        return "out of time" if at["seconds"] > 60 * a.minutes else ""

    done = check() if at["step"] == 0 else ""
    while not done:
        for group in opt.param_groups:
            group["lr"] = a.rate * 0.3 ** at["cut"] * min(1, (at["step"] + 1) / 200)
        loss, parts = loss_on(net, draw(pool.held, rng, a, a.side), a)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
            mean.update_parameters(net)
            recent.append(parts)
        else:
            at["skipped"] += 1
        at["step"] += 1
        if at["step"] % a.every == 0:
            done = check()
    pool.close()
    (a.out / "finished").write_text(done)
    print(done, flush=True)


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
    filters = {"fixed": Filter(Design("fixed", side=a.side, limit=True)), "fixed, no limit": Filter(Design("fixed", side=a.side))}
    for item in filter(None, a.nets.split(",")):
        name, path = item.split("=")
        filters[name] = read(path)
    rows = []
    kinds = {}
    for run in load(a.data, a.match, a.use.split(","), a.runs):
        done = json.loads((a.data / run.name.split("/")[0] / "done").read_text())
        kinds[run.name] = done["kind"], done["finish"]
        size = [s // TILE * TILE for s in run.size]
        last = int(np.flatnonzero(run.heads["home"]).max())
        still = run.heads["home"].all()
        target = target_of([run], [(0, 0)], size, device)[0]
        for name, net in filters.items():
            shown, fs = unroll(net.to(device), [run], 0, last, 8 if still else 1, [(0, 0)], size, [None], device)
            row = dict(run=run.name, still=bool(still), net=name, **figures([s[0] for s, f in zip(shown, fs) if f.home[0]], [f for f in fs if f.home[0]], target, not a.no_flip))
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
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--use", default="score", help="the scenes to score on: score, check or score,check")
    p.add_argument("--kind", default="net", choices=["tuned", "table", "net", "block"])
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--reach", type=int, default=1)
    p.add_argument("--side", type=int, default=2)
    p.add_argument("--limit", action="store_true", help="limit rare bright samples")
    p.add_argument("--uneven", action="store_true", help="tell the network which of two lights is brighter")
    p.add_argument("--noise", type=float, help="teach on bias and this much of the noise, not on plain errors")
    p.add_argument("--weights", type=float, nargs=3, default=[1.0, 1.0, 5.0], help="of pixels, their mean over frames, and tiles")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--grads", type=int, default=6)
    p.add_argument("--rate", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--room", type=int, default=30, help="runs in the device's memory")
    p.add_argument("--every", type=int, default=250, help="steps between checks")
    p.add_argument("--checks", type=int, default=32, help="runs to check on")
    p.add_argument("--check-batches", type=int, default=8)
    p.add_argument("--patience", type=int, default=6, help="checks with no gain before the rate is cut")
    p.add_argument("--cuts", type=int, default=2, help="cuts before it counts as flat")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--share", type=float, default=1, help="the most of the device's memory to take")
    p.add_argument("--minutes", type=float, default=60)
    a = p.parse_args()
    (teach if a.what == "teach" else score)(a)


if __name__ == "__main__":
    main()
