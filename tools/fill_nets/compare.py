"""Compares fills in orr itself, ahead of the platform's denoiser, in scenes no network was taught on.

    compare.py OUT --nets NAME=DIR,... --program sponza=PATH --program cornell-box=PATH --program bench=PATH

Each program is one of orr's examples, built with its platform's denoiser. Each setting runs with a
still camera and a moving one, and OUT/SCENE keeps the recorder's results and pictures.
"""

import argparse
import itertools
import json
import os
import pathlib
import subprocess

# Programs without a window end after a few frames unless told otherwise; the recorder ends them.
LONG = ["--frames", "100000000"]
SCENES = {
    "sponza": ("sponza", ["--headless", *LONG, "--extent", "EXTENT", "--reconstruction", "upscale"], {}),
    "cornell": ("cornell-box", ["--headless", *LONG], {"ORR_REC_EXTENT": "EXTENT"}),
    "lakeside": ("bench", ["--headless", "--script-frames", LONG[1], "--script", "lakeside", "--synthetic", "--extent", "EXTENT", "--ev100", "9"], {"ORR_REC_TIME": "6"}),
}
# One path in each 2 x 2 pixels, side by side in the launch, and rare bright samples limited.
QUARTER = "pixels=0.25,fill="
PACKED, LIMIT, EVEN = 16, 4096, 16384
PLAIN = {
    "all": "",
    "sparse": "sparse=1",
    "fixed": f"{QUARTER}{1 + PACKED + LIMIT}",
    "fixed-unlimited": f"{QUARTER}{1 + PACKED}",
}
TAUGHT = 2 + 32 + PACKED + 256
# The platform's denoiser upscales, or takes every pixel of the output. A quarter of the paths at the
# output's size is as many as all of them at half of it.
SIZES = {"upscaled": "rr=1", "native": "rr=dlaa"}
MOVES = {"still": "", "moving": "yaw=20,slide=5,frames=16"}


def run(program, scene, out, variants, frames, extent, extra):
    _, arguments, env = SCENES[scene]
    arguments = [extent if v == "EXTENT" else v for v in arguments]
    env = {k: extent if v == "EXTENT" else v for k, v in env.items()}
    listed = [f"ref:frames={frames}"]
    for name, keys in variants.items():
        for (size, mode), (move, along) in itertools.product(SIZES.items(), MOVES.items()):
            listed.append(f"{name}-{size}-{move}:{','.join(k for k in (keys, along, mode, 'stages=1') if k)}")
    env = dict(os.environ, **env, **extra, ORR_REC=str(out), ORR_REC_REF=str(out.parent / f"{scene}.ref"), ORR_REC_WARM="160", ORR_REC_FRAMES="32", ORR_REC_VARIANTS="|".join(listed))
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
            told = json.loads((pathlib.Path(path) / "settings.json").read_text())
            sizes = {("tuned", 1): [(32, 2)], ("net", 1): [(32, 2), (64, 2), (64, 3)], ("block", 1): [(64, 2), (128, 2), (128, 3), (96, 4), (128, 4)], ("block", 2): [(128, 3)]}
            assert (told["width"], told["layers"]) in sizes.get((told["kind"], told["reach"]), []), f"orr has no kernel for {name}"
            part = QUARTER if told["side"] == 2 else QUARTER.replace("0.25", "0.0625")
            fill = TAUGHT + LIMIT * told["limit"] + EVEN * told["even"]
            rows += run(program, scene, out / f"{scene}-{name}", {name: f"{part}{fill}"}, a.reference, a.extent, {"ORR_FILL_NETS": str(pathlib.Path(path).absolute())})
        print(scene)
        for r in rows:
            if r["variant"] != "ref":
                if not any("reconstruction" in p or "metalfx" in p.lower() for p in r["passes"]):
                    print("  NOT VALID, no denoiser ran:")
                print(f"  {r['variant']:32} FLIP {r['flip_frame']:.4f} error {r['error_frame']:.4f} bias {r['bias']:+.4f} tile bias {r['tile_bias_rms']:.4f} noise {r['noise']:.4f} {r['frame_ms']:.2f} ms a frame, {r['gpu_ms']:.2f} in passes", flush=True)


if __name__ == "__main__":
    main()
