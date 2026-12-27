"""Compares fills in orr itself, ahead of the platform's denoiser, in scenes no network was taught on.

    compare.py OUT --nets NAME=DIR,... --program sponza=PATH --program cornell-box=PATH --program bench=PATH

Each program is one of orr's examples, built with its platform's denoiser. Each setting runs with a
still camera and a moving one, and OUT/SCENE keeps the recorder's results and pictures.
"""

import argparse
import json
import os
import pathlib
import subprocess

from filter import Design

SCENES = {
    "sponza": ("sponza", ["--headless", "--extent", "EXTENT"], {}),
    "cornell": ("cornell-box", ["--headless"], {"ORR_REC_EXTENT": "EXTENT"}),
    "lakeside": ("bench", ["--headless", "--script", "lakeside", "--synthetic", "--extent", "EXTENT", "--ev100", "9"], {"ORR_REC_TIME": "6"}),
}
# One path in each 2 x 2 pixels, side by side in the launch, and rare bright samples limited.
QUARTER = "pixels=0.25,fill="
PACKED, LIMIT, EVEN = 16, 4096, 16384
PLAIN = {
    "all": "",
    "dark": f"{QUARTER}{PACKED}",
    "fixed": f"{QUARTER}{1 + PACKED + LIMIT}",
    "fixed-unlimited": f"{QUARTER}{1 + PACKED}",
    "in-frame": f"{QUARTER}{2 + 32 + PACKED + LIMIT}",
}
TAUGHT = 2 + 32 + PACKED + 256
MOVES = {"still": "", "moving": "yaw=20,slide=5,frames=16"}


def run(program, scene, out, variants, frames, extent, extra):
    _, arguments, env = SCENES[scene]
    arguments = [extent if v == "EXTENT" else v for v in arguments]
    env = {k: extent if v == "EXTENT" else v for k, v in env.items()}
    listed = [f"ref:frames={frames}"]
    for name, keys in variants.items():
        for move, along in MOVES.items():
            both = ",".join(k for k in (keys, along, "rr=1,stages=1") if k)
            listed.append(f"{name}-{move}:{both}")
    env = dict(os.environ, **env, **extra, ORR_REC=str(out), ORR_REC_REF=str(out.parent / f"{scene}.ref"), ORR_REC_WARM="96", ORR_REC_FRAMES="32", ORR_REC_VARIANTS="|".join(listed))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.txt", "w") as log:
        subprocess.run([program, *arguments], env=env, stdout=log, stderr=log, check=True)
    return [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--nets", default="")
    p.add_argument("--program", action="append", default=[])
    p.add_argument("--scenes", default=",".join(SCENES))
    p.add_argument("--reference", type=int, default=2048)
    p.add_argument("--extent", default="1920x1080")
    a = p.parse_args()
    out = a.out.absolute()
    programs = dict(item.split("=", 1) for item in a.program)
    nets = dict(item.split("=", 1) for item in a.nets.split(",") if item)
    for scene in a.scenes.split(","):
        program = programs[SCENES[scene][0]]
        rows = run(program, scene, out / scene, PLAIN, a.reference, a.extent, {})
        for name, path in nets.items():
            told = Design(**json.loads((pathlib.Path(path) / "settings.json").read_text()))
            assert (told.kind, told.width, told.layers, told.reach, told.side) == ("net", 32, 2, 1, 2), f"orr can't run {name}"
            fill = TAUGHT + LIMIT * told.limit + EVEN * told.even
            rows += run(program, scene, out / f"{scene}-{name}", {name: f"{QUARTER}{fill}"}, a.reference, a.extent, {"ORR_FILL_NETS": str(pathlib.Path(path).absolute())})
        print(scene)
        for r in rows:
            if r["variant"] != "ref":
                print(f"  {r['variant']:22} FLIP {r['flip_frame']:.4f} error {r['error_frame']:.4f} bias {r['bias']:+.4f} tile bias {r['tile_bias_rms']:.4f} noise {r['noise']:.4f} {r['gpu_ms']:.2f} ms", flush=True)


if __name__ == "__main__":
    main()
