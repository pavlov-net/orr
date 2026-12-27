"""Checks each fill that orr runs against its PyTorch copy, with nets of large random weights.

    match.py VIEWER SCENE.usda OUT [--only REGEX]

Prints how far orr's filled pixels are from the copy's in the last frame of a still run and of a
moving one: under 1% at 99 of 100 pixels, but for rare pixels on the edges of surfaces.
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys

import torch

from filter import Design
from train import keep_state

FILLS = {
    "tuned": Design("tuned"),
    "pixel-32x2": Design(),
    "pixel-64x2": Design("net", 64, 2),
    "pixel-64x3": Design("net", 64, 3),
    "pixel-64x2-16th": Design("net", 64, 2, side=4),
    "block-64x2": Design("block", 64, 2),
    "block-128x2": Design("block", 128, 2),
    "block-128x3": Design("block", 128, 3),
    "block-96x4": Design("block", 96, 4),
    "block-128x4": Design("block", 128, 4),
    "block-128x3-far": Design("block", 128, 3, 2),
    "block-128x3-16th": Design("block", 128, 3, 2, 4),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("viewer")
    p.add_argument("scene")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--only", default="")
    p.add_argument("--width", type=int, default=640)
    a = p.parse_args()
    for name, design in FILLS.items():
        if not re.search(a.only, name):
            continue
        out = a.out.absolute() / name
        out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(3)
        net = design.build()
        with torch.no_grad():
            if design.kind == "tuned":
                net.fill.neighbor[:] = torch.tensor([0.5, 1.0, -2.0])
                net.fill.last[:] = torch.tensor([-0.5, 1.0, -0.7, 0.6, 0.3, -1.5])
            else:
                net.fill.layers[-1].weight *= 100
        keep_state(out, design, net.fill)
        keys = f"keep=20,pixels={1 / design.side**2},fill=16674,warm=0,rr=0"
        env = dict(
            os.environ,
            ORR_REC=str(out / "record"),
            ORR_REC_WARM="0",
            ORR_REC_VARIANTS=f"still:{keys},frames=10|moving:{keys},frames=2,yaw=20,slide=5",
            ORR_FILL_NETS=str(out),
            ORR_FILL_KEEP=str(out),
        )
        command = [a.viewer, a.scene, "--camera", "C0", "--width", str(a.width), "--headless", "--frames", "100000", "--no-reconstruction"]
        with open(out / "log.txt", "w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=log, check=True)
        for run, move in enumerate(("still", "moving")):
            done = subprocess.run([sys.executable, pathlib.Path(__file__).with_name("check.py"), out / f"{run}.frames", "--nets", out], capture_output=True, text=True)
            print(f"{name} {move}:", (done.stdout or done.stderr).strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
