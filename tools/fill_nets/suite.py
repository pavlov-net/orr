"""A long run alone: keeps views of generated scenes, teaches a set of fills on them, goes on with
the best, and scores all on scenes none was taught on.

    suite.py VIEWER SCENES DATA NETS [--lock FILE] [--hours 7] [--jobs 3] [--only REGEX]

SCENES is what `scenes.py` wrote. Stopped and started again, it goes on from where it was. The GPU
is shared with others who hold FILE while they use it: this waits for it, and holds it for all the
views or all the teaching of a round. A file `stop` in NETS ends it at the next chance. NETS gets
`board.md` with the scores, `log.txt`, and for each fill what `train.py` leaves.
"""

import argparse
import contextlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).parent
CONSTANTS = "--rate 0.02"
FILLS = {
    "tuned": f"--kind tuned {CONSTANTS} --noise 0.3",
    "table": f"--kind table {CONSTANTS} --noise 0.3",
    "pixel-32x2": "--noise 0.3",
    "pixel-64x2": "--width 64 --noise 0.3",
    "block-64x2": "--kind block --width 64 --noise 0.3",
    "block-128x3": "--kind block --width 128 --layers 3 --noise 0.3",
    "block-96x4": "--kind block --width 96 --layers 4 --noise 0.3",
    "block-128x4": "--kind block --width 128 --layers 4 --noise 0.3",
    "block-128x3-far": "--kind block --width 128 --layers 3 --reach 2 --noise 0.3",
    "pixel-64x3-far": "--width 64 --layers 3 --reach 2 --noise 0.3",
    # What to teach on: more or less of the noise, or plain errors.
    "pixel-64x2-bias": "--width 64 --noise 0.1",
    "pixel-64x2-noise": "--width 64 --noise 1",
    "pixel-64x2-plain": "--width 64 --weights 1 1 20",
    "pixel-64x2-limit": "--width 64 --noise 0.3 --limit",
    # One path in 16 pixels.
    "tuned-16th": f"--kind tuned {CONSTANTS} --noise 0.3 --side 4",
    "pixel-64x2-16th": "--width 64 --noise 0.3 --side 4",
    "block-128x3-16th": "--kind block --width 128 --layers 3 --noise 0.3 --side 4 --reach 2",
    # Of one finish alone, for a choice by scene.
    "matte-64x2": "--width 64 --noise 0.3 --match \\bmatte",
    "glossy-64x2": "--width 64 --noise 0.3 --match \\bglossy",
}


class Stop(Exception):
    pass


class Views:
    """Keeps a camera's views of the scenes, a few at a time, of those that aren't kept yet."""

    def __init__(self, suite, camera):
        self.a, self.say, self.camera = suite.a, suite.say, camera
        self.running, self.lost = {}, 0
        scenes = json.loads((self.a.scenes / "manifest.json").read_text()) if camera is not None else []
        self.todo = [s["name"] for s in scenes if camera < s["cameras"] and re.search(self.a.record, s["name"]) and not (self.a.data / f"{s['name']}-{camera}" / "done").exists()]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        # Those that run come to their end: a viewer killed at work may fault the GPU.
        for r in self.running.values():
            r.wait()

    def step(self, most):
        """Starts what fits and files what ended; whether any are left."""
        while self.todo and len(self.running) < most:
            name = self.todo.pop(0)
            command = [sys.executable, HERE / "record.py", self.a.viewer, self.a.scenes, self.a.data, "--match", f"^{name}$", "--camera", self.camera, "--crop", self.a.crop]
            self.running[name] = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for name in [n for n, r in self.running.items() if r.poll() is not None]:
            self.say(self.running.pop(name).stdout.read().strip()[-300:])
            view = self.a.data / f"{name}-{self.camera}"
            if (view / "done").exists():
                self.lost = 0
                continue
            log = view / "log.txt"
            if log.exists() and re.search(r"device.{0,3}lost|gpu fault", log.read_text(errors="replace"), re.IGNORECASE):
                raise Stop(f"the GPU faulted, see {log}")
            self.lost += 1
            if self.lost == 3:
                raise Stop("three views in a row failed")
        return bool(self.todo or self.running)


class Suite:
    def __init__(self, a):
        self.a = a
        self.ends = time.time() + 3600 * a.hours
        a.nets.mkdir(parents=True, exist_ok=True)

    def say(self, *what):
        line = " ".join([time.strftime("%H:%M:%S"), *map(str, what)])
        print(line, flush=True)
        with open(self.a.nets / "log.txt", "a") as f:
            f.write(line + "\n")

    def left(self):
        return (self.ends - time.time()) / 60

    def check(self):
        if (self.a.nets / "stop").exists():
            raise Stop("asked to stop")

    @contextlib.contextmanager
    def gpu(self):
        if not self.a.lock:
            yield
            return
        waited = False
        while True:
            self.check()
            try:
                os.close(os.open(self.a.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except (FileExistsError, PermissionError):
                if not waited:
                    self.say("waiting for the GPU")
                waited = True
                time.sleep(10)
        try:
            yield
        finally:
            os.remove(self.a.lock)

    def record(self, camera):
        """Keeps this camera's view of every scene."""
        views = Views(self, camera)
        if not views.todo:
            return
        with self.gpu(), views:
            while views.step(self.a.views):
                self.check()
                time.sleep(0.2)

    def teach(self, fills, minutes, jobs, camera=None):
        """`fills` is names and arguments, `jobs` at a time; beside them views of `camera` are kept."""
        todo, running = [(n, v) for n, v in fills.items() if not (self.a.nets / n / "finished").exists()], {}
        if not todo:
            return
        with self.gpu(), Views(self, camera) as views:
            try:
                while todo or running:
                    self.check()
                    while todo and len(running) < jobs:
                        name, arguments = todo.pop(0)
                        # Less for each when time runs out, so that each gets some.
                        rounds = -(-(len(todo) + 1 + len(running)) // jobs)
                        each = min(minutes, max(self.left() / rounds, 5))
                        command = [sys.executable, HERE / "train.py", "teach", self.a.data, "--out", self.a.nets / name, "--minutes", f"{each:.1f}", "--share", f"{0.8 / jobs:.2f}", *arguments.split(), *self.a.teach.split()]
                        with open(self.a.nets / f"{name}.log", "a") as log:
                            running[name] = subprocess.Popen([str(c) for c in command], stdout=log, stderr=log)
                        self.say("teaching", name, f"for {each:.0f} minutes at most")
                    views.step(1)
                    time.sleep(1)
                    for name in [n for n, r in running.items() if r.poll() is not None]:
                        code = running.pop(name).returncode
                        end = self.a.nets / name / "finished"
                        self.say(name, end.read_text() if code == 0 else f"FAILED ({code}), see {name}.log")
            finally:
                for r in running.values():
                    r.kill()
                    r.wait()

    def score(self, use, flip):
        """Rows of figures for every fill, and their means over still and moving runs."""
        names = [p.parent.name for p in sorted(self.a.nets.glob("*/finished"))]
        out = self.a.nets / f"rows-{use}.json"
        command = [sys.executable, HERE / "train.py", "score", self.a.data, "--use", use, "--out", out, "--nets", ",".join(f"{n}={self.a.nets / n}" for n in names), *([] if flip else ["--no-flip"])]
        with self.gpu(), open(self.a.nets / f"score-{use}.log", "w") as log:
            subprocess.run([str(c) for c in command], stdout=log, stderr=log, check=True)
        rows = json.loads(out.read_text())
        keys = [k for k in rows[0] if k not in ("run", "still", "net")]
        return {n: {(s, k): np.mean([abs(r[k]) for r in rows if r["net"] == n and r["still"] == s]) for s in (True, False) for k in keys} for n in dict.fromkeys(r["net"] for r in rows)}

    def best(self):
        """The best fill of one path in four, and the best of those that cost little: by their error in
        a frame, in the mean of frames and of tiles, each against the fixed weights'."""
        means = self.score("check", False)
        plain = means["fixed, no limit"]
        ranks = {n: float(np.mean([m[k] / plain[k] for k in m if k[1] in ("error", "mean_error", "tile_bias")])) for n, m in means.items() if n in FILLS and "16th" not in n and "--match" not in FILLS[n]}
        self.say("errors against the fixed weights':", json.dumps({n: round(r, 3) for n, r in sorted(ranks.items(), key=lambda i: i[1])}))
        order = sorted(ranks, key=ranks.get)
        from filter import Design

        def cost(name):
            told = json.loads((self.a.nets / name / "settings.json").read_text())
            return Design(**told).cost()

        cheap = [n for n in order if cost(n) < 3000]
        return list(dict.fromkeys(order[:2] + cheap[:1]))

    def board(self):
        means = self.score("score", True)
        with open(self.a.nets / "board.md", "w") as f:
            keys = list(next(iter(means.values())))
            f.write("| fill | " + " | ".join(f"{'still' if s else 'moving'} {k}" for s, k in keys) + " |\n|" + "---|" * (len(keys) + 1) + "\n")
            for name, m in means.items():
                f.write(f"| {name} | " + " | ".join(f"{m[k]:.4f}" for k in keys) + " |\n")
        self.say("scores in", self.a.nets / "board.md")

    def finish(self, fills, minutes, camera=None):
        self.teach(fills, minutes, self.a.jobs, camera)
        # What didn't fit in memory beside the others may alone.
        short = {n: v for n, v in fills.items() if not (self.a.nets / n / "finished").exists() and "out of memory" in (self.a.nets / f"{n}.log").read_text(errors="replace")}
        self.teach(short, minutes, 1)

    def run(self):
        fills = {n: v for n, v in FILLS.items() if re.search(self.a.only, n)}
        self.record(0)
        self.finish(fills, min(self.a.minutes, max(self.left() * 0.65 * self.a.jobs / len(fills), 5)), 1)
        # The board early, in case the rest doesn't come to an end.
        self.board()
        if self.left() > 45:
            chosen = self.best()
            self.record(1)
            self.finish({f"{n}-long": f"{FILLS[n]} --start {self.a.nets / n} --rate {0.007 if CONSTANTS in FILLS[n] else 0.001}" for n in chosen}, self.left() - 20)
            self.board()
        self.say("done")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("viewer")
    p.add_argument("scenes", type=pathlib.Path)
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("nets", type=pathlib.Path)
    p.add_argument("--lock")
    p.add_argument("--hours", type=float, default=7)
    p.add_argument("--minutes", type=float, default=45, help="the most for one fill, the first time")
    p.add_argument("--jobs", type=int, default=3, help="fills taught side by side")
    p.add_argument("--views", type=int, default=5, help="views kept side by side")
    p.add_argument("--crop", type=int, default=192)
    p.add_argument("--only", default="", help="of the fills")
    p.add_argument("--record", default="", help="of the scenes to keep here, if another machine keeps the rest")
    p.add_argument("--teach", default="", help="more arguments for train.py")
    a = p.parse_args()
    a.scenes, a.data, a.nets = a.scenes.absolute(), a.data.absolute(), a.nets.absolute()
    suite = Suite(a)
    # So that the GPU is given back.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        suite.run()
    except Stop as why:
        suite.say("stopped:", why)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
