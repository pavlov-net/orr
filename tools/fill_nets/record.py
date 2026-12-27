"""Keeps frames of every camera of generated scenes, or of any program's own view, and the mean of
many that run every pixel's path: what a fill of the others should come to.

    record.py VIEWER SCENES DATA [--width 1920] [--crop 256] [--reference 1024] [--match REGEX]
    record.py PROGRAM DATA/NAME-0 --one [--width 1920] ... -- ARGUMENTS

The program is one of orr's examples, built with the recorder (`ORR_REC`).
"""

import argparse
import json
import os
import pathlib
import random
import re
import subprocess
import time

import numpy as np


def record(command, out, a, extent, seed, aim=None):
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    w, h = extent
    cw, ch = min(a.crop, w) // 16 * 16, min(a.crop, h) // 16 * 16
    # The part of the picture the scene says has most in it, or any.
    x, y = (min(max(int(at * whole - part / 2), 0), whole - part) // 16 * 16 for at, whole, part in zip(aim or (rng.random(), rng.random()), (w, h), (cw, ch)))
    moves = [f"yaw={rng.choice([5, 20, 40])},slide={rng.choice([0, 2, 5, 15])}" for _ in range(a.moving)]
    runs = ["still:keep=33,frames=32,rr=0"] + [f"moving{i}:keep=33,frames=2,rr=0,{m}" for i, m in enumerate(moves)]
    env = dict(
        os.environ,
        ORR_REC=str(out / "record"),
        ORR_REC_WARM=str(a.warm),
        # The mean waits for the light that settles over frames, which a fill can't give back.
        ORR_REC_VARIANTS="|".join([f"mean:frames={a.reference + 2},warm={a.settle},mean=1,fill=0,rr=0"] + runs),
        ORR_FILL_TAUGHT=str(out / "taught.bin"),
        ORR_FILL_KEEP=str(out),
        ORR_FILL_CROP=f"{x},{y},{cw},{ch}",
    )
    started = time.time()
    with open(out / "log.txt", "w") as log:
        code = subprocess.run(command, env=env, stdout=log, stderr=log).returncode
    good = code == 0 and len(list(out.glob("*.frames"))) == len(runs)
    lost = ""
    if good:
        frames = np.fromfile(out / "taught.bin", "<f4")[3::4]
        lost = f"{1e6 * (1 - frames.mean() / frames.max()):.0f} in a million samples not numbers "
    print(f"{out.name} {time.time() - started:.0f}s {lost}{'' if good else f'FAILED ({code}), see {out / "log.txt"}'}", flush=True)
    return good


def main():
    p = argparse.ArgumentParser()
    p.add_argument("program", nargs="+")
    p.add_argument("--one", action="store_true")
    p.add_argument("--run-under", help="a program to start the viewer with")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--reference", type=int, default=1024)
    p.add_argument("--settle", type=int, default=256, help="frames before the mean's first")
    p.add_argument("--warm", type=int, default=32)
    p.add_argument("--moving", type=int, default=1)
    p.add_argument("--cameras", type=int, default=99)
    p.add_argument("--camera", type=int, help="this one alone of each scene")
    p.add_argument("--match", default="")
    a = p.parse_args()
    under = [a.run_under] if a.run_under else []
    extent = [a.width, round(a.width * 9 / 16)]
    if a.one:
        program, out, *rest = a.program
        raise SystemExit(not record(under + [program, *rest], pathlib.Path(out).absolute(), a, extent, out))
    viewer, scenes, data = a.program
    scenes, data = pathlib.Path(scenes).absolute(), pathlib.Path(data).absolute()
    failed = 0
    for i in [a.camera] if a.camera is not None else range(a.cameras):
        for scene in json.loads((scenes / "manifest.json").read_text()):
            name = scene["name"]
            out = data / f"{name}-{i}"
            if i >= scene["cameras"] or not re.search(a.match, name) or (out / "done").exists():
                continue
            command = [viewer, str(scenes / f"{name}.usda"), "--camera", f"C{i}", "--width", str(a.width), "--headless", "--frames", "100000", "--no-reconstruction"]
            if record(under + command, out, a, extent, f"{name}-{i}", scene.get("aims", {i: None})[i]):
                (out / "done").write_text(json.dumps(scene))
                failed = 0
            else:
                failed += 1
            # A fault may have hurt the GPU: don't go on.
            if failed == 2:
                raise SystemExit("two in a row failed")


if __name__ == "__main__":
    main()
