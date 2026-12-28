"""Runs the light cache trials: cells that keep frames of samples, and paths that add up their length.

run.py --bin DIR --out DIR --refs DIR --assets SPONZA_DIR [--lock FILE] [--jobs a,b] [--extent 1920x1080] [--dry]

DIR holds the programs beside their runfiles. A kept reference in --refs is used again.
"""

import argparse, os, subprocess, sys, time

p = argparse.ArgumentParser()
for a in ("bin", "out", "refs", "assets"):
    p.add_argument("--" + a, required=True)
p.add_argument("--jobs", default="")
p.add_argument("--lock", default="", help="a file made for each run and removed after it; waits while it exists")
p.add_argument("--minutes", type=float, default=25, help="the longest one scene takes")
p.add_argument("--extent", default="1920x1080")
p.add_argument("--dry", action="store_true")
a = p.parse_args()

CACHE = {
    "main": "",
    "keep": "keep=20",
    "keeplife": "keep=20,life=60",
    "life": "life=60",
    "sum": "sum=1",
}
SPARSE = {"sparse": "sparse=1", "sparsesum": "sparse=1,sum=2"}


def rows(names, extras):
    return [
        (f"{n}{suffix}", ",".join(k for k in (v, e) if k))
        for suffix, e in extras.items()
        for n, v in names.items()
    ]


# Noise and light are read without the denoiser, and the picture with it, in motion.
STILL = rows({**CACHE, **SPARSE}, {"-raw": "rr=0", "-moving": "rr=1,slide=8"})
KEEPS = {k: CACHE[k] for k in ("main", "keep", "keeplife")}
MOVES = rows(KEEPS, {"-raw": "rr=0", "-raw2": "rr=0,seed=1", "-raw3": "rr=0,seed=2", "": "rr=1"})
STEPS = rows(KEEPS, {"-raw": "rr=0", "": "rr=1"})
SPONZA = ["--assets", a.assets, "--ev100", "5"]
TIMES = "40,60,90"
# The torch and the lamps that switch come last. name: program, arguments, environment, rows, frames of a reference
JOBS = {
    "cornell": ("cornell-box", [], {}, STILL, 1024),
    "sponza": ("sponza", SPONZA, {}, STILL, 1024),
    "sponza-step": ("sponza", SPONZA, {"ORR_REC_SCRIPT": "step:sun"}, STEPS, 512),
    "door-moves": ("night-scenes", ["--view", "door"], {"ORR_REC_SCRIPT": "move:objects", "ORR_REC_KEYS": TIMES}, MOVES, 512),
    "town-step": ("many-lights", [], {"ORR_REC_SCRIPT": "step:lamps"}, STEPS, 512),
    "torch-moves": ("night-scenes", ["--view", "torch"], {"ORR_REC_SCRIPT": "move:objects", "ORR_REC_KEYS": TIMES}, MOVES, 512),
    "torch-lamps": ("night-scenes", ["--view", "torch"], {"ORR_REC_SCRIPT": "switch:lamps"}, STEPS, 512),
}
for name, (program, args, env, settings, frames) in JOBS.items():
    if a.jobs and name not in a.jobs.split(","):
        continue
    out = os.path.abspath(os.path.join(a.out, name))
    env = {
        **env,
        "ORR_REC": out,
        "ORR_REC_REF": os.path.abspath(os.path.join(a.refs, f"nvidia-{name}-{a.extent}")),
        "ORR_REC_WARM": "192",
        "ORR_REC_FRAMES": "64",
        "ORR_REC_VARIANTS": "|".join([f"ref:frames={frames}", "first:rr=0", *(f"{n}:{v}" for n, v in settings)]),
        "ORR_SHADER_NEURAL": "0",
        "ORR_GPU_TIMEOUT": "590",
        "ORR_CELLS_FED": "1",
    }
    exe = os.path.join(os.path.abspath(a.bin), program + (".exe" if os.name == "nt" else ""))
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
                os.close(os.open(a.lock, os.O_CREAT | os.O_EXCL))
                break
            except FileExistsError:
                time.sleep(5)
    begun = time.time()
    try:
        with open(os.path.join(out, "log.txt"), "w") as log:
            code = subprocess.run(command, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT, timeout=60 * a.minutes).returncode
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
