"""Runs the light cache trials: unused cells that stay longer, and start over when they come back.

run2.py --bin DIR --out DIR --refs DIR [--assets SPONZA_DIR] [--lock FILE] [--jobs a,b] [--extent 1920x1080] [--dry]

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
p.add_argument("--dry", action="store_true")
a = p.parse_args()

KEYS = {
    "main": "",
    "life30": "life=30",
    "life": "life=60",
    "fresh": "life=60,fresh=10",
}
SPONZA = [*(["--assets", os.path.abspath(a.assets)] if a.assets else []), "--ev100", "5"]


def rows(names, extras):
    return [(f"{n}{suffix}", ",".join(k for k in (KEYS[n], e) if k)) for suffix, e in extras.items() for n in names]


RAW = {f"-raw{k}": f"rr=0,seed={k}" for k in range(3)}
MOVING = {f"-dlss{k}": f"rr=1,seed={k}" for k in range(3)}
SWING = {f"-swing{k}": f"rr=1,slide=8,seed={k}" for k in range(3)}
# Paths of the view that end in no cell before their twelfth bounce: what is left is not the cache's.
NONE = [("none-raw", "rr=0,sum=4,bounces=12"), ("none-dlss", "rr=1,sum=4,bounces=12")]
# name: program, arguments, environment, rows, frames of a reference
JOBS = {
    "door-moves": ("night-scenes", ["--view", "door"], {"ORR_REC_SCRIPT": "move:objects", "ORR_REC_KEYS": "10,30,60,90,160"}, rows(KEYS, RAW) + NONE + rows(KEYS, MOVING), 512),
    "torch-moves": ("night-scenes", ["--view", "torch"], {"ORR_REC_SCRIPT": "move:objects", "ORR_REC_KEYS": "40,60,90"}, rows(KEYS, {**RAW, **MOVING}), 512),
    "sponza": ("sponza", SPONZA, {}, rows(KEYS, SWING), 1024),
}
for name, (program, args, env, settings, frames) in JOBS.items():
    if a.jobs and name not in a.jobs.split(","):
        continue
    out = os.path.abspath(os.path.join(a.out, name))
    env = {
        **env,
        "ORR_REC": out,
        "ORR_REC_REF": os.path.abspath(os.path.join(a.refs, f"nvidia2-{name}-{a.extent}")),
        "ORR_REC_WARM": "192",
        "ORR_REC_FRAMES": "64",
        "ORR_REC_VARIANTS": "|".join([f"ref:frames={frames}", "first:rr=0", *(f"{n}:{v}" for n, v in settings)]),
        "ORR_SHADER_NEURAL": "0",
        "ORR_GPU_TIMEOUT": "590",
        "ORR_CELLS_FED": "1",
    }
    exe = os.path.join(os.path.abspath(a.bin), program + (".exe" if os.name == "nt" else ""))
    # A program that Bazel built finds its files from its runfiles.
    home = f"{exe}.runfiles/_main"
    command = [exe, "--headless", "--frames", "100000000", "--extent", a.extent, *args]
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
