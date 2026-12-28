"""Scores and times the caustics of several builds, each with its own defaults.

patches.py --builds main=DIR,one=DIR,two=DIR --out DIR --refs DIR [--cornell DIR] [--bar FILE] [--jobs a,b] [--wrap COMMAND] [--minutes N] [--dry]

Each DIR holds that build's dielectrics, cornell-box and scene-viewer. Every job runs the builds in this order and then the first again.
"""

import argparse, json, os, shlex, subprocess, sys, time

p = argparse.ArgumentParser()
for a in ("builds", "out", "refs"):
    p.add_argument("--" + a, required=True)
p.add_argument("--cornell", default="", help="the folder of the Cornell box's files, which else download")
p.add_argument("--bar", default="", help="glass_bar.usda, for the bar jobs")
p.add_argument("--jobs", default="", help="only these in this order, by the start of their names")
p.add_argument("--extent", default="1920x1080")
p.add_argument("--ref-frames", type=int, default=1024)
p.add_argument("--warm", type=int, default=240)
p.add_argument("--frames", type=int, default=64)
p.add_argument("--extra", default="rr=1")
p.add_argument("--wrap", default="", help="command that the program and its arguments follow")
p.add_argument("--seconds", type=int, default=590, help="the longest one run takes")
p.add_argument("--minutes", type=float, default=0, help="starts nothing after these")
p.add_argument("--dry", action="store_true")
a = p.parse_args()

CAMERA = "yaw=20,slide=5"
STILL = {"ORR_REC_TIME": "2"}
VIEW = ["--camera", "camera_caustics"]
BAR = ["--camera", "Bar", "--ev100", "9"]
# Pixels at 1920x1080: the glow at the pool's left corner, and a wider crop of it.
BOXES = [(385, 502, 435, 540), (320, 440, 480, 580)]
# name: program, arguments, environment, script or keys, its reference; none where the water runs on its own clock.
JOBS = {
    "glass-corner": ("dielectrics", [], STILL, "", "dielectrics-still-front"),
    "glass-moving-corner": ("dielectrics", [], STILL, CAMERA, "dielectrics-still-front"),
    "glass-water-corner": ("dielectrics", [], {}, "", ""),
    "cornell-still": ("cornell-box", VIEW, {}, "", "cornell-box-still---camera-camera_caustics"),
    "bar-still": ("scene-viewer", BAR, {}, "", "bar-still-Bar"),
    "glass-ball": ("dielectrics", [], {}, "move:glass", "dielectrics-move-glass-front"),
    "glass-sun-step": ("dielectrics", [], {}, "step:sun", "dielectrics-step-sun-front"),
}
builds = [b.split("=", 1) for b in a.builds.split(",")]
builds.append([builds[0][0] + "-again", builds[0][1]])
w, h = map(int, a.extent.split("x"))
failed = []
started = time.time()


def run(name, build, folder, ref, reference_only):
    program, args, env, script, _ = JOBS[name]
    scripted = ":" in script
    out = os.path.abspath(os.path.join(a.out, name, "refs" if reference_only else build))
    keys = ",".join(k for k in (a.extra, "" if scripted else script, f"warm={a.warm}", "" if scripted else f"frames={a.frames}") if k)
    # Nobody reads the first three: a program's first rows are slow, and its third has slow frames.
    rows = [f"none:{a.extra},warm=64,frames=1"] if reference_only else [f"{r}:{keys}" for r in ("first", "second", "third", "row", "row2", "row3", "row4")]
    e = {**env, "ORR_REC": out, "ORR_SHADER_NEURAL": "0", "ORR_GPU_TIMEOUT": str(a.seconds)}
    if ref:
        e["ORR_REC_REF"] = ref
        rows.insert(0, f"ref:frames={a.ref_frames}")
    if program == "scene-viewer":
        e["ORR_REC_BOX"] = f"0,0,{w},{h}"
    elif program == "dielectrics" and not scripted:
        e["ORR_REC_BOX"] = ";".join(",".join(str(v * s // t) for v, s, t in zip(b, (w, h, w, h), (1920, 1080, 1920, 1080))) for b in BOXES)
    if scripted:
        e |= {"ORR_REC_SCRIPT": script, "ORR_REC_KEYS": "60,90,120"}
    e["ORR_REC_VARIANTS"] = "|".join(rows)
    if program == "cornell-box" and a.cornell:
        args = [*args, "--assets", os.path.abspath(a.cornell)]
    if program == "scene-viewer":
        args = [os.path.abspath(a.bar), *args]
    exe = program + (".exe" if os.name == "nt" else "")
    # Bazel puts a program in a folder of its own.
    apart = os.path.join(os.path.abspath(folder), program + "_", exe)
    exe = apart if os.path.exists(apart) else os.path.join(os.path.abspath(folder), exe)
    # A program that Bazel built reads its shaders by paths in its own folder of files.
    files = os.path.join(os.path.abspath(folder), program + "_", program + ".runfiles", "_main")
    size = ["--width", str(w)] if program == "scene-viewer" else ["--extent", a.extent]
    command = [*shlex.split(a.wrap), exe, "--headless", *size, "--frames", "100000000", *args]
    print(name, "reference" if reference_only else build, flush=True)
    if a.dry:
        print(e, command)
        return 0
    os.makedirs(out, exist_ok=True)
    os.makedirs(a.refs, exist_ok=True)
    done = os.path.join(out, "results.jsonl")
    for f in (done, os.path.join(out, "caustics.csv")):
        if os.path.exists(f):
            os.remove(f)
    begun = time.time()
    with open(os.path.join(out, "log.txt"), "w") as log:
        code = subprocess.run(command, env={**os.environ, **e}, stdout=log, stderr=subprocess.STDOUT, cwd=files if os.path.isdir(files) else None).returncode
    print(f"  {time.time() - begun:.0f} s, exit {code}", flush=True)
    for line in open(done) if os.path.exists(done) else []:
        r = json.loads(line)
        if r["variant"] in ("row", "row2", "row3", "row4"):
            print("  ", r["variant"], *(f"{k}={r[k]}" for k in ("frame_ms", "slowest_ms", "busy_ms", "shots", "photons_mean", "bias", "noise", "flip_frame", "flip_mean", "flip", "error", "grain", "brightest_tiles") if k in r), {k: v for k, v in r["passes"].items() if "caustic" in k or k == "lighting scene"})
    if code == 125:
        sys.exit(f"the GPU faulted in {name} {build}: stopping")
    return code


for name in dict.fromkeys(n for j in a.jobs.split(",") for n in JOBS if n.startswith(j)):
    program, _, env, _, truth = JOBS[name]
    if program == "scene-viewer" and not a.bar:
        print("no --bar: skipping", name)
        continue
    water = f"-water{env['ORR_REC_TIME']}" if "ORR_REC_TIME" in env else ""
    ref = os.path.abspath(os.path.join(a.refs, f"{truth}-{a.extent}{water}")) if truth else ""
    if ref and not os.path.exists(ref) and not os.path.exists(ref + ".done"):
        # References that ran out of time go on after those they have.
        kept = lambda: sorted(n for n in os.listdir(a.refs) if n.startswith(os.path.basename(ref))) if os.path.isdir(a.refs) else []
        while True:
            had = kept()
            code = run(name, *builds[0], ref, True)
            if a.dry or code == 0 or kept() == had:
                break
        if not a.dry and code == 0:
            open(ref + ".done", "w").close()
    for build, folder in builds:
        if a.minutes and time.time() - started > 60 * a.minutes:
            print(name, build, "skipped: out of time", flush=True)
        elif code := run(name, build, folder, ref, False):
            failed.append((name, build, code))
print("failed:", failed)
