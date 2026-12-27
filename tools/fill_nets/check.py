"""Checks the PyTorch fill against orr's own: a run whose frames each hold what the fill was given
and then what it left, as `keep=N,pixels=0.25,fill=F,warm=0` keeps them.

    check.py RUN.frames REFERENCE [--nets DIR]
"""

import argparse
import copy

import numpy as np
import torch

import frames as kept
from filter import Design, Filter, frame_of, luminance


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("reference")
    p.add_argument("--nets")
    a = p.parse_args()
    run = kept.read_run(a.run, a.reference)
    given, left = copy.copy(run), copy.copy(run)
    given.heads, given.pixels = run.heads[::2], np.array(run.pixels[::2])
    left.heads, left.pixels = run.heads[1::2], run.pixels[1::2]
    net = None
    if a.nets:
        from train import read

        net = read(a.nets)
    f = net or Filter(Design("fixed", limit=True))
    state = None
    size = [s // 4 * 4 for s in run.size]
    for at in range(len(left.heads)):
        if not (given.pixels[at]["z"] > 0).any():
            continue  # from before the view had its shaders
        head = given.heads[at]
        alpha = given.pixels[at]["radiance"][..., 3]
        frame = frame_of([given], at, 2, [(0, 0)], size, [None], "cpu")
        # Here layers show 1, as every pixel that ran a path does.
        frame.traced = torch.from_numpy(alpha[: size[0], : size[1]] == 1)[None] & (frame.z > 0)
        assert not (frame.turn & ~frame.traced).any(), "the pixels whose turn it is ran no path"
        with torch.no_grad():
            light, state = f(frame, state)
        mine = (light * frame.albedo)[0]
        scale = given.heads[-1]["pre_exposure"] / head["pre_exposure"]
        orrs = torch.from_numpy(left.pixels[at]["radiance"][: size[0], : size[1], :3].astype(np.float32)) * scale
        where = (frame.z[0] > 0) & ~frame.traced[0]
        off = (luminance(mine) - luminance(orrs)).abs() / (luminance(orrs) + 0.01 * luminance(orrs)[where].mean())
        q = torch.quantile(off[where], torch.tensor([0.5, 0.9, 0.99]))
        print(f"frame {at}: filled pixels differ by {q[0]:.4f} median, {q[1]:.4f} at 90%, {q[2]:.4f} at 99%; mean light {luminance(mine)[where].mean() / luminance(orrs)[where].mean():.4f}")


if __name__ == "__main__":
    main()
