#!/usr/bin/env python3
"""Renders the shots in this directory by name with the earth example.

    render.py                       lists the shots
    render.py NAME...               renders each to OUT/NAME.mp4, or OUT/NAME.png for a still view
    render.py NAME --draft          fewer and smaller frames, to see how it moves

`ORR_REGIONS` names the directory that holds the regions, each under the name its shots give it.
What follows `--` goes to the example, such as `-- --sun 20,250`. Encoding takes `ffmpeg`.
"""

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# `orr_examples::flight::RATE`.
RATE = 30
BT709 = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]


def read(name):
    """The shot's file over those of the shots it is like, but for what it changes of its region."""
    path = HERE / f"{name}.json"
    if not path.exists():
        sys.exit(f"no shot {name}: run {Path(__file__).name} for their names")
    shot = json.loads(path.read_text())
    shot = {**(read(shot["like"]) if "like" in shot else {"flies": False}), **shot}
    flight = shot.pop("changes").get("flight", {})
    shot["flies"] |= bool(flight)
    if "path" in flight and "frames" not in shot:
        shot["frames"] = [0, int(flight["path"][-1][0] * RATE)]
    return shot


def listing():
    shots = {path.stem: read(path.stem) for path in sorted(HERE.glob("*.json"))}
    wide = max(map(len, shots))
    for name, shot in shots.items():
        print(f"{name:{wide}}  {'film ' if shot['flies'] else 'still'}  {shot['about']}")


def encode(frames, out, fade):
    """Encodes the numbered pictures `frames` into `out`, with its fades from and to black."""
    into, away = fade
    filters = [f"fade=t=in:d={into}"] if into else []
    if away:
        filters.append(f"fade=t=out:st={len(frames) / RATE - away}:d={away}")
    filters.append("scale=out_color_matrix=bt709")
    pictures = str(frames[0].parent / "frame.*.png")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", str(RATE)]
        + ["-pattern_type", "glob", "-i", pictures, "-vf", ",".join(filters)]
        + ["-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p"]
        + [*BT709, "-movflags", "+faststart", str(out)],
        check=True,
    )


def render(name, args, more):
    shot = read(name)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    picture = out / f"{name}.png"
    if shot["flies"]:
        folder = out / f"{name}.frames"
        folder.mkdir(exist_ok=True)
        for old in folder.glob("frame.*.png"):
            old.unlink()
        picture = folder / "frame.png"
    command = ["--shot", name, "--headless", "--out", str(picture), "--photons", "0"]
    command += ["--extent", args.extent or ("960x540" if args.draft else "1920x1080")]
    if platform.system() != "Darwin":
        command.append("--dlss")
    if shot["flies"]:
        command += ["--samples", str(args.samples or (2 if args.draft else 8))]
    subprocess.run([*args.earth, *command, *more], check=False)
    if not shot["flies"]:
        return picture if picture.exists() else None
    # The number after `frame.` tells a film's pictures from the run's last.
    frames = sorted(folder.glob("frame.*.png"))
    if not frames:
        return None
    numbers = [int(frame.name.split(".")[1]) for frame in frames]
    whole = numbers == list(range(*shot["frames"]))
    if "--film" not in more and not whole:
        print(f"{name}: some frames are missing; the others are in {folder}")
        return None
    film = out / f"{name}.mp4"
    encode(frames, film, shot.get("fade", (0, 0)) if whole else (0, 0))
    if not args.keep:
        for path in folder.glob("frame*.png"):
            path.unlink()
        folder.rmdir()
    return film


def main():
    ours, more = sys.argv[1:], []
    if "--" in ours:
        at = ours.index("--")
        ours, more = ours[:at], ours[at + 1 :]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", metavar="NAME")
    parser.add_argument("--out", type=Path, default=Path("shots"), help="where to (./shots)")
    parser.add_argument("--extent", metavar="WxH", help="the pictures' size (1920x1080)")
    parser.add_argument("--samples", type=int, help="rendered frames for each of a film's (8)")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--keep", action="store_true", help="keep a film's frames")
    parser.add_argument(
        "--earth",
        type=shlex.split,
        help="the command that runs the example, instead of building it with bazelisk",
    )
    args = parser.parse_args(ours)
    args.out = args.out.resolve()
    if not args.names:
        listing()
        return
    for name in args.names:
        read(name)
    if args.earth is None:
        flags = ["--config=release"] + (["--dlss"] if platform.system() != "Darwin" else [])
        args.earth = ["bazelisk", "run", *flags, "//examples:earth", "--"]
        os.chdir(HERE)
    failed = []
    for name in args.names:
        made = render(name, args, more)
        print(f"{name}: {made or 'failed'}", flush=True)
        if made is None:
            failed.append(name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
