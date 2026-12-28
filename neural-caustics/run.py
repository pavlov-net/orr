"""Scores and times caustic photons that run only in frames that need them.

run.py --bin DIR --out DIR --refs DIR [--clean DIR] [--cornell DIR] [--jobs a,b] [--rows a,b] [--extent 1920x1080] [--ref-frames N] [--wrap COMMAND] [--dry]

--bin holds the branch's dielectrics and cornell-box, --clean the same programs built with keep-caustics/clean.patch, which has a
quarter of the photons in every frame and none of the new code: only those give the time to compare with.
"""

import argparse, array, json, os, shlex, subprocess, sys, time

p = argparse.ArgumentParser()
for a in ("bin", "out", "refs"):
    p.add_argument("--" + a, required=True)
p.add_argument("--clean", default="")
p.add_argument("--cornell", default="", help="the folder of the Cornell box's files, which else download")
p.add_argument("--bar", default="", help="glass_bar.usda, for the bar jobs")
p.add_argument("--jobs", default="", help="only these in this order, by the start of their names")
p.add_argument("--rows", default="", help="only these settings")
p.add_argument("--extra", default="rr=1", help="keys added to every setting")
p.add_argument("--extent", default="1920x1080")
p.add_argument("--ref-frames", type=int, default=1024)
p.add_argument("--warm", type=int, default=240)
p.add_argument("--frames", type=int, default=64)
p.add_argument("--wrap", default="", help="command that the program and its arguments follow")
p.add_argument("--seconds", type=int, default=590, help="the longest one run takes")
p.add_argument("--dry", action="store_true")
p.add_argument("--minutes", type=float, default=0, help="starts nothing after these")
a = p.parse_args()

# Every frame; at rest every 8th; and moving casters in every 2nd or 3rd.
S = {
    "every": "",
    "hold": "hold=8",
    "hold2": "hold=8,hold_moving=2",
    "hold3": "hold=8,hold_moving=3",
    "hold16": "hold=16",
    # As many photons, but a part of them in each frame, so that no frame takes longer than others.
    "spread": "hold=8,hold_spread=1",
    "spread16": "hold=16,hold_spread=1",
    "spread3": "hold=8,hold_moving=3,hold_spread=1",
    # A fifth of the photons (5% of what main has): in every frame (its time counts launches that end at once), spread over 8 frames
    # at rest, and with 8,192 a frame or more for casters that move.
    "few": "hold_photons=20",
    "few-spread": "hold=8,hold_spread=1,hold_photons=20",
    "few-least": "hold=8,hold_spread=1,hold_photons=20,hold_least=8192",
    "hold4": "hold=4",
    # The glow at the pool's corner, of main's 262,144 photons: all, half and a quarter in every frame, and a quarter kept between frames.
    # Quiet: photons run in every frame until each cell has 64 frames of them, as many photons as main's 16 frames.
    "all": "hold_photons=100",
    "half": "hold_photons=50",
    "quarter": "hold_photons=25",
    # Faint: a cell that few photons reach remembers 64 frames in place of 16, except while glass moves from place to place, whose light
    # would leave a trail. Wide: reads of such cells also spread over four cells each way.
    "faint": "hold_faint=64",
    "faint-wide": "hold_faint=64,hold_wide=4",
    "half-faint": "hold_photons=50,hold_faint=64",
    "quarter-faint": "hold_photons=25,hold_faint=64",
    "quarter-faint128": "hold_photons=25,hold_faint=128",
    "quarter-wide": "hold_photons=25,hold_wide=4",
    "quarter-faint-wide": "hold_photons=25,hold_faint=128,hold_wide=4",
    "kept-faint": "hold=8,hold_photons=25,hold_settled=64,hold_faint=128",
    # The same between frames.
    "kept-wide": "hold=8,hold_photons=25,hold_settled=64,hold_faint=128,hold_wide=4",
    "kept-wide3": "hold=8,hold_moving=3,hold_photons=25,hold_settled=64,hold_faint=128,hold_wide=4",
    "kept": "hold=8,hold_photons=25",
    "kept-quiet": "hold=8,hold_photons=25,hold_settled=64",
    "kept-quiet-spread": "hold=8,hold_photons=25,hold_settled=64,hold_spread=1",
    # All of main's photons after a change, and an eighth of them at rest.
    "kept-all-spread": "hold=8,hold_photons=100,hold_spread=1",
    "kept-few": "hold=8,hold_photons=5,hold_settled=240,hold_steady=1200,hold_spread=1",
}
CAUSTICS = ["--camera", "camera_caustics"]
STILL = "every hold spread spread16 few few-spread"
MOVES = "every hold hold3 spread spread3 few-least faint faint-wide"
# All of main's photons, a quarter of them, and a quarter with the longer memory and wider reads, in every frame and between frames.
SMALL = "every quarter quarter-faint-wide kept-wide"
CAMERA = "yaw=20,slide=5"
CORNER = "all half quarter half-faint quarter-faint quarter-faint128 quarter-faint-wide kept-quiet kept-faint kept-wide all2:all quarter2:quarter half-faint2:half-faint quarter-faint1282:quarter-faint128 quarter-faint-wide2:quarter-faint-wide kept-wide2:kept-wide"
BAR = "all half quarter half-faint quarter-faint128 quarter-faint-wide kept-faint kept-wide all2:all quarter-faint1282:quarter-faint128 quarter-faint-wide2:quarter-faint-wide"
MAIN = ["--photons", "262144"]
# Pixels at 1920x1080: the glow at the pool's left corner, and a wider crop of it.
BOXES = [(385, 502, 435, 540), (320, 440, 480, 580)]
# name: program, arguments, environment, script or keys, rows, whether the clean build runs it
JOBS = {
    "glass-still": ("dielectrics", [], {"ORR_REC_TIME": "2"}, "", STILL, True),
    "glass-camera": ("dielectrics", [], {"ORR_REC_TIME": "2"}, CAMERA, STILL, True),
    "cornell-still": ("cornell-box", CAUSTICS, {}, "", STILL, True),
    "cornell-camera": ("cornell-box", CAUSTICS, {}, CAMERA, STILL, True),
    "glass-corner": ("dielectrics", MAIN, {"ORR_REC_TIME": "2"}, "", CORNER, False),
    "glass-moving-corner": ("dielectrics", MAIN, {"ORR_REC_TIME": "2"}, CAMERA, CORNER, False),
    # The same with moving water, whose photons no memory of light at rest helps.
    "glass-water-corner": ("dielectrics", MAIN, {}, "", CORNER, False),
    "bar-still": ("scene-viewer", ["--camera", "Bar", "--ev100", "9", *MAIN], {}, "", BAR, False),
    "bar-moving": ("scene-viewer", ["--camera", "Bar", "--ev100", "9", *MAIN], {}, "yaw=20", BAR, False),
    "counter-still": ("scene-viewer", ["--camera", "Counter", "--ev100", "10", *MAIN], {}, "", BAR, False),
    "counter-moving": ("scene-viewer", ["--camera", "Counter", "--ev100", "10", *MAIN], {}, "yaw=20", BAR, False),
    # The waves on their own clock: times alone count.
    "glass-water": ("dielectrics", [], {}, "", MOVES, True),
    "under-water": ("dielectrics", ["--from", "under"], {}, "", MOVES, True),
    "glass-waves": ("dielectrics", [], {}, "move:waves", MOVES, False),
    "under-waves": ("dielectrics", ["--from", "under"], {}, "move:waves", MOVES, False),
    "glass-ball": ("dielectrics", MAIN, {}, "move:glass", SMALL, False),
    "cornell-ball": ("cornell-box", [*CAUSTICS, *MAIN], {}, "move:glass", SMALL, False),
    # Moves for half a second, stands for one and a half, and goes on.
    "glass-carried": ("dielectrics", MAIN, {}, "move:carried", SMALL, False),
    "cornell-carried": ("cornell-box", [*CAUSTICS, *MAIN], {}, "move:carried", SMALL, False),
    # A glass ball a third as large, whose caustic is small and new wherever it goes.
    "glass-small": ("dielectrics", MAIN, {}, "move:small", SMALL, False),
    "cornell-small": ("cornell-box", [*CAUSTICS, *MAIN], {}, "move:small", SMALL, False),
    "glass-sun-blinks": ("dielectrics", [], {}, "blink:sun", "every hold spread faint", False),
    "glass-sun-step": ("dielectrics", MAIN, {}, "step:sun", SMALL, False),
    "glass-sun-moves": ("dielectrics", [], {}, "move:sun-moves", "every hold hold3 spread3", False),
}

def motion(out, rows, extent):
    """How far each setting's frames lag behind those with photons in every frame, and how much they jump: the light of a block
    against the mean of the frames before and after it, which motion leaves small. Both over blocks of 24 pixels, from frame 20 on."""
    w, h = (-(-int(v) // 24) for v in extent.split("x"))
    n = w * h
    load = {}
    for r in rows:
        path = os.path.join(out, r + ".blocks")
        if os.path.exists(path):
            v = array.array("f", open(path, "rb").read())
            load[r] = [v[i : i + n] for i in range(0, len(v), n)]
    if "every" not in load:
        return
    base = load["every"]
    frames = range(20, len(base) - 1)
    mean = [sum(base[t][i] for t in frames) / len(frames) for i in range(n)]
    floor = 0.1 * sum(mean) / n
    for r, v in load.items():
        jumps = sorted(sum(abs(v[t][i] - (v[t - 1][i] + v[t + 1][i]) / 2) for t in frames) / len(frames) / (mean[i] + floor) for i in range(n))
        text = f"jumps mean {sum(jumps) / n:.5f}, worst hundredth of blocks {jumps[n * 99 // 100]:.5f}"
        if r != "every":
            # The offset at which the setting's frames are nearest to those of every frame.
            far = {}
            for k in range(-4, 13):
                ts = [t for t in frames if 0 <= t - k < len(base) and t >= 32]
                far[k] = sum(((v[t][i] - base[t - k][i]) / (mean[i] + floor)) ** 2 for t in ts for i in range(n)) / len(ts) / n
            k = min(far, key=far.get)
            if -4 < k < 12:
                a_, b_, c_ = far[k - 1], far[k], far[k + 1]
                k += (a_ - c_) / (2 * (a_ - 2 * b_ + c_)) if a_ - 2 * b_ + c_ else 0
            text += f", lag {k:.2f} frames, difference {far[0] ** 0.5:.5f}"
        # The blocks that something moving lights or covers in one of the true frames and not in all.
        truths = {}
        for name in os.listdir(out):
            if name.startswith("truth") and name.endswith(".blocks"):
                truths[int(name[5:-7])] = array.array("f", open(os.path.join(out, name), "rb").read())
        if len(truths) > 1 and max(truths) < len(v):
            low = [min(t[i] for t in truths.values()) for i in range(n)]
            high = [max(t[i] for t in truths.values()) for i in range(n)]
            moved = [i for i in range(n) if high[i] - low[i] > 0.1 * (high[i] + floor)]
            if moved:
                errors = [(v[k][i] - t[i]) / (t[i] + floor) for k, t in truths.items() for i in moved]
                text += f"; in {len(moved)} blocks that things move through: bias {sum(errors) / len(errors):.4f}, error {sum(map(abs, errors)) / len(errors):.4f}"
        print("  ", r, text, flush=True)


failed = []
started = time.time()
# In the order asked for.
asked = [n for j in a.jobs.split(",") for n in ([j] if j in JOBS else JOBS) if n.startswith(j)]
for name in dict.fromkeys(asked):
    program, args, env, script, rows, clean = JOBS[name]
    if program == "cornell-box" and a.cornell:
        args = [*args, "--assets", a.cornell]
    # "name:setting" repeats a setting under a name of its own.
    repeats = dict(r.split(":") for r in rows.split() if ":" in r)
    if program == "scene-viewer":
        if not a.bar:
            print("no --bar: skipping", name)
            continue
        args = [os.path.abspath(a.bar), *args]
    rows = [r.split(":")[0] for r in rows.split() if not a.rows or r.split(":")[0] in a.rows.split(",")]
    scripted = ":" in script
    # Blinks show the sun at the two strengths of a step.
    truth = f"{'bar' if program == 'scene-viewer' else program}-{script.replace('blink', 'step').replace(':', '-') if scripted else 'still'}-{args[2] if program == 'scene-viewer' else '-'.join(args[:2]).strip('-') if args and args != MAIN else 'front'}-{a.extent}"
    # Another moment of the water is another picture.
    truth += f"-water{env['ORR_REC_TIME']}" if "ORR_REC_TIME" in env else ""
    timed = name in ("glass-water", "under-water", "glass-water-corner")
    keys = [k for k in (a.extra, "" if scripted else script, f"warm={a.warm}", "" if scripted else f"frames={a.frames}") if k]
    # A row nobody reads comes first: a program's first rows are slow.
    first = [f"{n}:{','.join(keys)}" for n in (("first", "first2") if program == "scene-viewer" else ("first",))]
    settings = first + [f"{r}:{','.join([k for k in [S[repeats.get(r, r)]] if k] + keys)}" for r in rows]
    runs = [("new", a.bin, settings)]
    if clean and a.clean:
        runs += [("clean", a.clean, first + [f"clean:{','.join(keys)}"]), ("new-again", a.bin, settings), ("clean-again", a.clean, first + [f"clean:{','.join(keys)}"])]
        runs += [("clean-few", a.clean, first + [f"clean-few:{','.join(keys)}"])]
    if not timed:
        runs.insert(0, ("refs", a.bin, []))
    for part, folder, settings in runs:
        out = os.path.abspath(os.path.join(a.out, name, part))
        ref = os.path.abspath(os.path.join(a.refs, truth))
        if part == "refs" and (os.path.exists(ref) or os.path.exists(ref + ".done")):
            continue
        e = {**env, "ORR_REC": out, "ORR_SHADER_NEURAL": "0", "ORR_GPU_TIMEOUT": str(a.seconds)}
        if not timed:
            e["ORR_REC_REF"] = ref
        if program == "scene-viewer":
            e["ORR_REC_BOX"] = "0,0," + a.extent.replace("x", ",")
        if program == "dielectrics" and not scripted:
            w, h = map(int, a.extent.split("x"))
            e["ORR_REC_BOX"] = ";".join(",".join(str(v * s // t) for v, s, t in zip(b, (w, h, w, h), (1920, 1080, 1920, 1080))) for b in BOXES)
        if scripted:
            e |= {"ORR_REC_SCRIPT": script, "ORR_REC_KEYS": "32,60,100,130" if "carried" in script else "60,90,120"}
        reference = [] if timed else [f"ref:frames={a.ref_frames}"]
        # Alone, the references end with a row that takes no time.
        e["ORR_REC_VARIANTS"] = "|".join([*reference, *(settings or [f"none:{a.extra},warm=64,frames=1"])])
        exe = program + (".exe" if os.name == "nt" else "")
        # Bazel puts a program in a folder of its own.
        apart = os.path.join(os.path.abspath(folder), program + "_", exe)
        exe = apart if os.path.exists(apart) else os.path.join(os.path.abspath(folder), exe)
        command = [*shlex.split(a.wrap), exe, "--headless", *(["--width", a.extent.split("x")[0]] if program == "scene-viewer" else ["--extent", a.extent]), "--frames", "100000000", *args, *(["--photons", "13107"] if part == "clean-few" else [])]
        print(name, part, settings, flush=True)
        if a.dry:
            print(e, command)
            continue
        if a.minutes and time.time() - started > 60 * a.minutes:
            print("  out of time: skipped", flush=True)
            continue
        os.makedirs(out, exist_ok=True)
        os.makedirs(a.refs, exist_ok=True)
        done = os.path.join(out, "results.jsonl")
        for f in (done, os.path.join(out, "caustics.csv")):
            if os.path.exists(f):
                os.remove(f)
        begun = time.time()
        kept = lambda: sorted(n for n in os.listdir(a.refs) if n.startswith(truth))
        while True:
            had = kept()
            with open(os.path.join(out, "log.txt"), "w") as log:
                code = subprocess.run(command, env={**os.environ, **e}, stdout=log, stderr=subprocess.STDOUT).returncode
            # References that ran out of time go on after those they have.
            if part != "refs" or code in (0, 125) or kept() == had:
                break
        print(f"  {time.time() - begun:.0f} s, exit {code}", flush=True)
        for line in open(done) if os.path.exists(done) else []:
            r = json.loads(line)
            if r["variant"] not in ("first", "first2", "none") and "ref" not in r["variant"]:
                print("  ", r["variant"], *(f"{k}={r[k]}" for k in ("frame_ms", "slowest_ms", "shots", "photons_mean", "bias", "noise", "flip_frame", "flip_mean", "flip", "grain", "brightest_tiles") if k in r), {k: v for k, v in r["passes"].items() if "caustic" in k or k == "lighting scene"})
        if code:
            failed.append((name, part, code))
            if code == 125:
                sys.exit(f"the GPU faulted in {name} {part}: stopping")
            break
        if scripted and part == "new":
            motion(out, rows, a.extent)
        if part == "refs":
            open(ref + ".done", "w").close()
print("failed:", failed)
