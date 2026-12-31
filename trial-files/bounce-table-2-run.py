"""Runs one build's rows of the bounce table: main's, or the table's switched off and with a quarter of the bounces traced.

run20.py --name main|table --bin DIR --out DIR --refs DIR [--assets SPONZA_DIR] [--lock FILE] [--jobs a,b] [--extent 1920x1080] [--dry] [--large]

--large: 3840x2160 from 1920x1080, for the times alone (no reference, fewer images)

DIR holds the programs beside their runfiles. A kept reference in --refs is used again.
"""

import argparse, os, subprocess, sys, time

p = argparse.ArgumentParser()
for a in ("bin", "out", "refs"):
    p.add_argument("--" + a, required=True)
p.add_argument("--assets", default="", help="Sponza's glTF, downloaded without")
p.add_argument("--jobs", default="")
p.add_argument("--lock", default="", help="a file made for each run and removed after it; waits while it exists")
p.add_argument("--minutes", type=float, default=25, help="the longest one scene takes")
p.add_argument("--extent", default="1920x1080")
p.add_argument("--name", required=True, help="which rows: main, table or try")
p.add_argument("--repo", default=".", help="a checkout, for the bar's scene")
p.add_argument("--large", action="store_true")
p.add_argument("--dry", action="store_true")
a = p.parse_args()

KEYS = {
    "main": {"main": ""},
    "table": {"off": "", "table": "traced=25"},
}[a.name]
if a.large:
    a.extent = "3840x2160"
SPONZA = [*(["--assets", os.path.abspath(a.assets)] if a.assets else []), "--ev100", "5"]
LAKE = ["--synthetic", "--no-grass", "--script", "lakeside", "--script-frames", "100000000", "--ev100", "9"]
# bench takes this for MetalFX too: without it rr=1 changes nothing there.
UPSCALED = ["--dlss"]


def rows(extras):
    return [(f"{n}{suffix}", ",".join(k for k in (v, e) if k)) for suffix, e in extras.items() for n, v in KEYS.items()]


RR = "rr=performance" if a.large else "rr=1"
# rr=1: MetalFX's or DLSS's denoiser. Each kind of row runs twice, so that drift shows.
MOVING = {f"-moving{k}": f"{RR},yaw=20,slide=5,frames=16,warm=600,seed={k}" for k in range(2)}
STILL = {f"-still{k}": f"{RR},warm=600,seed={k}" for k in range(2)}
RAW = {} if a.large else {"-raw": "rr=0,warm=600"}
PLAY = {f"-play{k}": f"rr=1,seed={k}" for k in range(2)}
DOOR = {"ORR_REC_SCRIPT": "move:objects", "ORR_REC_KEYS": "10,30,60,90,120,160,220"}
SUN = {"ORR_REC_SCRIPT": "step:sun", "ORR_REC_KEYS": "2,5,10,20,40,70,120"}
# name: program, arguments, environment, rows, frames of a reference
JOBS = {
    "cornell": ("cornell-box", [], {}, rows({**MOVING, **STILL, **RAW}), 128),
    "lakeside": ("bench", [*UPSCALED, *LAKE], {"ORR_REC_TIME": "2"}, rows({**MOVING, **RAW}), 128),
    "caustics": ("cornell-box", ["--camera", "camera_caustics"], {}, rows(MOVING), 128),
    "glass": ("dielectrics", [], {}, rows({**MOVING, **RAW}), 128),
    "sponza": ("sponza", SPONZA, {}, rows({**MOVING, **RAW}), 128),
    "bar": ("orr", [os.path.abspath(os.path.join(a.repo, "examples/usd/glass_bar.usda")), "--camera", "Bar", "--ev100", "9", "--size", a.extent], {}, rows(MOVING), 128),
    "market": ("night-scenes", ["--view", "market"], {}, rows(MOVING), 128),
    "door-moves": ("night-scenes", ["--view", "door"], DOOR, rows(PLAY), 128),
    "sun-steps": ("sponza", SPONZA, SUN, rows(PLAY), 128),
}


for name, (program, args, env, settings, frames) in JOBS.items():
    if a.jobs and name not in a.jobs.split(","):
        continue
    out = os.path.abspath(os.path.join(a.out, name))
    env = {
        **env,
        "ORR_REC": out,
        "ORR_REC_REF": os.path.abspath(os.path.join(a.refs, f"new-{name.replace('spots', 'moves').replace('steps', 'follows')}-{a.extent}")),
        "ORR_REC_WARM": "192",
        "ORR_REC_FRAMES": "16" if a.large else "64",
        "ORR_REC_VARIANTS": "|".join([*([f"ref:frames={frames}"] if name != "bar" and not a.large else []), "first:rr=0", *(f"{n}:{v}" for n, v in settings)]),
        "ORR_SHADER_NEURAL": "0",
        "ORR_GPU_TIMEOUT": "590",
    }
    exe = os.path.join(os.path.abspath(a.bin), program)
    # A program that Bazel built finds its files from its runfiles.
    home = f"{exe}.runfiles/_main"
    command = [exe, *(["bench", "--frames", "100000000"] if program == "orr" else ["--headless", *([] if program == "bench" else ["--frames", "100000000"]), "--extent", a.extent]), *args]
    print(name, flush=True)
    if a.dry:
        print(env, command)
        continue
    os.makedirs(out, exist_ok=True)
    os.makedirs(a.refs, exist_ok=True)
    if a.lock:
        while True:
            try:
                os.close(os.open(a.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except FileExistsError:
                time.sleep(5)
    begun = time.time()
    try:
        with open(os.path.join(out, "log.txt"), "w") as log:
            code = subprocess.run(command, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT, cwd=home if os.path.isdir(home) else None, timeout=60 * a.minutes).returncode
    except subprocess.TimeoutExpired:
        code = "timeout"
    finally:
        if a.lock:
            os.remove(a.lock)
    print(f"  {time.time() - begun:.0f} s, exit {code}", flush=True)
    done = os.path.join(out, "results.jsonl")
    count = sum(1 for _ in open(done)) if os.path.exists(done) else 0
    if count < len(settings):
        sys.exit(f"{count} of {len(settings) + 1} rows in {name}: look at its log before running anything else")
