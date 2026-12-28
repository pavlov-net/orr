"""Runs scenes whose lights change or whose things move, with the recorder, and puts the videos side by side.

run.py --bin DIR --out DIR --refs DIR --ffmpeg EXE|none [--codec ARGS] [--wrap COMMAND] [--jobs a,b] [--rows name,name] [--dry]
"""

import argparse, json, os, shlex, subprocess, sys, time

p = argparse.ArgumentParser()
for a in ("bin", "out", "refs", "ffmpeg"):
    p.add_argument("--" + a, required=True)
p.add_argument("--codec", default="-c:v h264_nvenc -preset p5 -rc constqp -qp 14 -bf 0")
p.add_argument("--wrap", default="", help="command that the program and its arguments follow")
p.add_argument("--jobs", default="", help="only these, by the start of their names")
p.add_argument("--rows", default="", help="these settings instead of the job's own; ready: what may go into main")
p.add_argument("--extra", default="rr=1", help="keys added to every setting")
p.add_argument("--extent", default="1920x1080")
p.add_argument("--ref-frames", type=int, default=0)
p.add_argument("--seconds", type=int, default=590, help="the longest one run takes")
p.add_argument("--sponza", default="", help="the folder of Sponza's files, which else download")
p.add_argument("--dry", action="store_true")
a = p.parse_args()

BRIGHT = "regain=32,regain_wide=1"
# The final one, which moves little a frame and forgets when a tile's light changes from the last.
FINAL = BRIGHT + ",regain_frame=400,regain_soft=4,regain_change=35,regain_level=1"
PATHS = "sparse=1,photons=25,exp=128,nrc=2097152"
TABLE = "nrc=2163136,nrc_base=-7,nrc_hides=0,nrc_drift=0,go=10,seen=25"
S = {
    "main": "",
    "photons": "photons=25",
    "sparse": "sparse=1,exp=128",
    "search": "nrc=2097152",
    "depth": "depth=8",
    "bright": BRIGHT,
    "final": FINAL,
    "paths": PATHS,
    "all": PATHS + "," + FINAL,
    # With the table of bounced light.
    "table": PATHS + "," + TABLE + "," + FINAL,
    # Fixes for the light cache's own delay.
    "hint": "hint=60",
    "finalhint": FINAL + ",hint=60",
    "ramp": "hint=16,hint_grow=50",
    # Without the denoiser.
    "main0": "rr=0",
    "hint0": "hint=60,rr=0",
    "ramp0": "hint=16,hint_grow=50,rr=0",
    "snap": "snap=35,changed=4",
    "changed": "changed=4",
    "allhint": PATHS + "," + FINAL + ",hint=60",
    "allramp": PATHS + "," + FINAL + ",hint=16,hint_grow=50",
    "tableramp": PATHS + "," + TABLE + "," + FINAL + ",hint=16,hint_grow=50",
    "sparsefinal": "sparse=1,exp=128," + FINAL,
    # The fix that takes no notice of flicker, and that takes none of lights that matter little where
    # the camera is either.
    "range": "hint=60,hint_gate=1",
    "share": "hint=60,hint_gate=2",
    "share0": "hint=60,hint_gate=2,rr=0",
    "finalshare": FINAL + ",hint=60,hint_gate=2",
    "allshare": PATHS + "," + FINAL + ",hint=60,hint_gate=2",
    # Cheaper for sparse paths while the cache forgets: one path in 16 feeds it, or ordinary paths.
    "allfeed": PATHS + "," + FINAL + ",hint=60,hint_gate=2,hint_feed=4",
    "allplain": PATHS + "," + FINAL + ",hint=60,hint_gate=2,hint_feed=7",
    # And paths that may end in cells of little history then: a view's from its third surface on (2)
    # or its second (1), update paths from their third too (4 more).
    **{f"finalyoung{k}": FINAL + f",hint=60,hint_gate=2,hint_young={k}" for k in (1, 2, 5, 6)},
    **{f"allyoung{k}": PATHS + "," + FINAL + f",hint=60,hint_gate=2,hint_feed=7,hint_young={k}" for k in (1, 2, 5, 6)},
    # Every cell forgets at once instead, and paths end in it as soon as it settled anew.
    "fresh": "hint=60,hint_gate=2,hint_fresh=25",
    "finalfresh": FINAL + ",hint=60,hint_gate=2,hint_fresh=25",
    "allfresh": PATHS + "," + FINAL + ",hint=60,hint_gate=2,hint_fresh=25",
    # And the exposure that the denoiser's input is multiplied by stays while the camera's adapts.
    "hold": "hold=4",
    "freshhold": "hint=60,hint_gate=2,hint_fresh=25,hold=4",
    "finalhold": FINAL + ",hold=4",
    "finalfreshhold": FINAL + ",hint=60,hint_gate=2,hint_fresh=25,hold=4",
    # With a step, which drops the denoiser's history, wherever the exposure moved by a stop.
    "freshhold1": "hint=60,hint_gate=2,hint_fresh=25,hold=1",
    # And the denoiser told to follow its input faster after a change, or to drop its history then.
    "freshdrop": "hint=60,hint_gate=2,hint_fresh=25,hold=4,drop=1",
    "freshquick": "hint=60,hint_gate=2,hint_fresh=25,hold=4,respond=100",
    **{f"freshquick{k}": f"hint=60,hint_gate=2,hint_fresh=25,hold=4,respond=100,respond_for={k}" for k in (8, 30)},
    "freshhalf30": "hint=60,hint_gate=2,hint_fresh=25,hold=4,respond=50,respond_for=30",
    # Cheaper right after a change: cells settle with this many samples then, or view paths end from
    # their third surface on in whatever cell there is, or both.
    **{f"settle{k}": f"hint=60,hint_gate=2,hint_fresh=25,hold=4,hint_settle={k}" for k in (2, 4)},
    "young2": "hint=60,hint_gate=2,hint_fresh=25,hold=4,hint_young=2",
    **{f"young2settle{k}": f"hint=60,hint_gate=2,hint_fresh=25,hold=4,hint_young=2,hint_settle={k}" for k in (2, 4)},
    # At other levels than the exposure's, in stops.
    **{f"freshhold{k:+d}": f"hint=60,hint_gate=2,hint_fresh=25,hold=4,shift={k}" for k in (-4, -2, 2, 4)},
    "fresh0": "hint=60,hint_gate=2,hint_fresh=25,rr=0",
    "tablehint": PATHS + "," + TABLE + "," + FINAL + ",hint=60",
}
EACH = "main sparse bright final hint finalhint all allhint table tablehint photons search depth"
SHORT = "main final hint finalhint all allhint table tablehint"
HARD = "main hint range share final finalhint finalshare all allhint allshare main0 hint0 share0"
# What may go into main, and what stands beside it.
READY = "main hint share final finalshare all allshare"
MOVE = "main photons sparse search bright final hint finalhint all allhint table"

LAKE = ["--script", "lakeside", "--script-frames", "100000000", "--ev100", "9"]
# name: program, arguments, environment, script, rows, frames of a reference
JOBS = {
    "town-step": ("many-lights", [], {}, "step:lamps", EACH + " main0 hint0", 2048),
    "glass-step": ("dielectrics", [], {}, "step:sun", EACH, 2048),
    "sponza-step": ("sponza", [], {}, "step:sun", EACH, 2048),
    "town-moves": ("many-lights", [], {}, "move:objects", MOVE, 1024),
    "sponza-moves": ("sponza", [], {}, "move:objects", MOVE, 1024),
    "glass-moves": ("dielectrics", [], {}, "move:objects", MOVE, 1024),
    "sponza-sun": ("sponza", [], {}, "move:sun-moves", MOVE, 1024),
    "glass-sun": ("dielectrics", [], {}, "move:sun-moves", MOVE, 1024),
    "lake-sun": ("bench", LAKE, {"ORR_REC_TIME": "2"}, "move:sun-moves", MOVE, 512),
    "lake-walk": ("bench", LAKE, {"ORR_REC_TIME": "2"}, "move:walk", MOVE, 512),
    "lake-step": ("bench", LAKE, {"ORR_REC_TIME": "2"}, "step:sun", SHORT, 1024),
    "town-flame": ("many-lights", [], {}, "flame:flame+step:lamps", HARD, 1024),
    "town-gutter": ("many-lights", [], {}, "gutter:flame", HARD, 1024),
    "town-city": ("many-lights", [], {}, "city:city", HARD, 1024),
    "torch-flame": ("night-scenes", ["--view", "torch"], {}, "flame:flame", HARD, 1024),
    # Candles that go out by the wall while the torch burns nearer.
    "torch-lamps": ("night-scenes", ["--view", "torch"], {}, "flame:flame+switch:lamps", HARD, 1024),
    "torch-step": ("night-scenes", ["--view", "torch"], {"ORR_REC_LOW": "50"}, "step:flame", HARD, 1024),
    "town-switch": ("many-lights", [], {}, "switch:some", SHORT, 2048),
    "town-fade": ("many-lights", [], {}, "fade:lamps", SHORT, 2048),
    "town-blink": ("many-lights", [], {}, "blink:some", SHORT, 2048),
}

failed = []
for name, (program, args, env, script, rows, frames) in JOBS.items():
    if a.jobs and not any(name.startswith(j) for j in a.jobs.split(",")):
        continue
    if program == "sponza" and a.sponza:
        args = ["--assets", a.sponza]
    if program != "bench":
        args = ["--frames", "100000000", *args]
    rows = {"ready": READY}.get(a.rows, a.rows.replace(",", " ")).split() if a.rows else rows.split()
    out = os.path.abspath(os.path.join(a.out, name))
    os.makedirs(a.refs, exist_ok=True)
    kind, what = script.split(":", 1)
    keys = (60, 61, 120, 121, 180, 181) if kind == "move" else (0, 1, 2) if "+" in script else (0, 1)
    light = what + {"switch": "-off", "move": "", "flame": "-half", "gutter": "-off"}.get(kind, "-half" if "ORR_REC_LOW" in env else "-dim")
    light = light.replace("+", "-").replace(":", "-")
    if "--view" in args:
        light = args[args.index("--view") + 1] + "-" + light
    env = {
        **env,
        "ORR_REC_SCRIPT": script,
        "ORR_REC_VIDEO": a.ffmpeg,
        "ORR_REC_CODEC": a.codec,
        # Steps, fades and blinks of the same lights share their references.
        "ORR_REC_REF": os.path.abspath(os.path.join(a.refs, f"{program}-{light}-{a.extent}")),
        "ORR_REC_WARM": "96",
        "ORR_SHADER_NEURAL": "0",
        "ORR_GPU_TIMEOUT": str(a.seconds),
    }
    if a.ffmpeg == "none":
        del env["ORR_REC_VIDEO"]
    exe = os.path.join(os.path.abspath(a.bin), program + (".exe" if os.name == "nt" else ""))
    extra = "," + a.extra if a.extra else ""
    most = max(1, -(-len(rows) // -(-len(rows) // 7)))
    # The references in a run of their own, so that neither run is too long.
    runs = [("refs", ["still:" + a.extra])]
    runs += [(f"rows{k // most}", [f"{r}:{(S[r] + (extra if 'rr=' not in S[r] else '')).strip(',')}" for r in rows[k : k + most]]) for k in range(0, len(rows), most)]
    for part, settings in runs:
        if part == "refs" and all(os.path.exists(env["ORR_REC_REF"] + f".{k}") for k in keys):
            continue
        env["ORR_REC"] = os.path.join(out, part)
        env["ORR_REC_VARIANTS"] = "|".join([f"ref:frames={a.ref_frames or frames}", *settings])
        command = [*shlex.split(a.wrap), exe, "--headless", "--extent", a.extent, *args]
        print(name, part, settings, flush=True)
        if a.dry:
            print(env, command)
            continue
        os.makedirs(env["ORR_REC"], exist_ok=True)
        done = os.path.join(env["ORR_REC"], "results.jsonl")
        if os.path.exists(done):
            os.remove(done)
        begun = time.time()
        with open(os.path.join(env["ORR_REC"], "log.txt"), "w") as log:
            code = subprocess.run(command, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"  {time.time() - begun:.0f} s, exit {code}", flush=True)
        lines = sum(1 for _ in open(done)) if os.path.exists(done) else 0
        if lines < len(settings):
            print(f"  only {lines} of {len(settings)} rows")
            code = code or -1
        if code:
            failed.append((name, part, code))
            if code == 125:
                sys.exit(f"the GPU faulted in {name} {part}: stopping")
            break
print("failed:", failed)
