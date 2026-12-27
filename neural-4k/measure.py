"""Measures a list of settings in one scene at one output size, in one process, with the recorder.

measure.py --bin DIR --out DIR --refs DIR --lock FILE --scene NAME --extent WxH --group NAME [--only a,b] [--dry]

Takes the lock (exclusive create) for the run, stops the program if it takes too long or fills the
card, and prints a table. results.jsonl gets a line as each setting is scored.
"""

import argparse, json, os, subprocess, sys, threading, time

p = argparse.ArgumentParser()
for a in ("bin", "out", "refs", "lock", "scene", "extent", "group"):
    p.add_argument("--" + a, required=a not in ("lock",))
p.add_argument("--only", default="")
p.add_argument("--minutes", type=float, default=25)
p.add_argument("--max-gib", type=float, default=27)
p.add_argument("--extra", default="", help="keys added to every setting")
p.add_argument("--ref-frames", type=int, default=0)
p.add_argument("--scored", type=int, default=2, help="settings scored at once, about 6 GB each at 4K")
p.add_argument("--rounds", type=int, default=5, help="times over that a timing group goes through its settings")
p.add_argument("--quiet", action="store_true", help="no log of the card's clocks, to see whether reading them slows a frame")
p.add_argument("--dry", action="store_true")
a = p.parse_args()

# scene: program, arguments, environment, frames of its reference
SCENES = {
    "lakeside": ("bench", ["--script", "lakeside", "--script-frames", "100000000", "--ev100", "9"], {"ORR_REC_TIME": "2"}, 1024),
    "walk": ("bench", ["--script", "walk", "--script-frames", "100000000", "--ev100", "9"], {"ORR_REC_TIME": "50"}, 1024),
    "glass": ("dielectrics", [], {}, 1024),
    "cornell": ("cornell-box", [], {}, 1024),
    "sponza": ("sponza", [], {}, 2048),
}
# Sparse paths cost time in the Cornell box, so everything together goes without them there, and is
# measured both ways.
CORNELL = a.scene == "cornell"
SPARSE = "sparse=1,photons=25,exp=128"
BASE = "photons=25" if CORNELL else SPARSE
S = {
    "main": "",
    "photons": "photons=25",
    "sparse": "sparse=1,photons=25,exp=128",
    "search": "photons=25,nrc=2097152",
    "bright": "regain=1",
    "ALL": f"{BASE},nrc=2097152,regain=1",
    # ALL with the table of bounced light, half of the bounces traced.
    "table": f"{BASE},nrc=2097600,nrc_base=-7,nrc_drift=0,go=50,seen=50,regain=1",
    # The table and the network that answers where the world cache hasn't settled.
    "net": f"{BASE},nrc=2099651,nrc_base=-7,nrc_drift=0,go=50,seen=50,regain=1",
    # A quarter of the pixels traced: fixed weights, then weights a network learns in the frame.
    "fill": "sparse=1,photons=25,exp=128,nrc=2097152,pixels=0.25,fill=4181",
    "fillnet": "sparse=1,photons=25,exp=128,nrc=2097152,pixels=0.25,fill=213",
    # A quarter of the pixels traced and the denoiser left to fill them.
    "quarter": "sparse=1,photons=25,exp=128,nrc=2097152,pixels=0.25,fill=16,regain=1",
}
# ALL without one of its parts, and with one of the small savings set aside.
ALL = S["ALL"]
S |= {
    "no-photons": ALL.replace("photons=25,", ""),
    "no-sparse": ALL.replace(SPARSE, "photons=25"),
    "with-sparse": ALL.replace(BASE, SPARSE),
    "no-search": ALL.replace("nrc=2097152,", ""),
    "no-bright": ALL.replace(",regain=1", ""),
    "roulette": f"{ALL},view_roulette=4",
    "glass-roulette": f"{ALL},bounce_roulette=2",
    "block8": f"{ALL},update_block=8",
    "early": f"{ALL},exp=18",
    # Withdrawn: light through a rough glass ball gets 6.65% too dark. What a sound form would save.
    "straight-8": f"{ALL},depth=8",
    "eighth": ALL.replace("photons=25", "photons=12"),
}
# The ones with no visible cost at 1080p, together.
S["small"] = f"{ALL},view_roulette=4,update_block=8"
MOVE = "yaw=20,slide=5,frames=16"
MODES = {"native": "dlaa", "qual": "quality", "bal": "balanced", "perf": "performance", "ultra": "ultra"}


def rows(mode, names, still=True, moving=True, stages=False):
    out = []
    for motion, on in (("still", still), ("moving", moving)):
        for n in names.split() if on else []:
            again = n.endswith("2")
            keys = [f"rr={MODES[mode]}", S[n.removesuffix("2") if again else n]]
            keys += [MOVE] if motion == "moving" else []
            keys += ["stages=1"] if stages else []
            out.append((f"{mode}-{n}-{motion}", ",".join(k for k in keys if k)))
    return out


def timed(settings):
    """The settings without images, round after round and every other round backwards, so that a drift
    of the clocks falls on all of them alike."""
    out = []
    for i in range(a.rounds):
        for name, keys in settings[:: -1 if i % 2 else 1]:
            out.append((f"{name}@{i}", f"{keys.replace(',frames=16', '')},frames=0"))
    return out


PARTS = f"no-photons {'with' if CORNELL else 'no'}-sparse no-search no-bright"
SMALL = "roulette glass-roulette block8 early eighth small"
GROUPS = {
    # Times alone, to a tenth of a millisecond. budget.py prints them.
    "time": timed(rows("perf", "main ALL") + rows("perf", f"{PARTS} {SMALL} straight-8 table", still=False)),
    "sizes": timed([v for m in ("ultra", "bal", "qual", "native") for v in rows(m, "main ALL", still=False)]),
    # Pictures of the small savings.
    "small": rows("perf", f"ALL {SMALL} ALL2"),
    # Memory and time alone, at the size that takes most: run first.
    "probe": rows("native", "main ALL table", moving=False),
    "perf": rows("perf", f"main photons sparse search bright ALL {'with-sparse ' * CORNELL}table net fill fillnet quarter main2 ALL2"),
    "qual": rows("qual", f"main sparse ALL {'with-sparse ' * CORNELL}table fill main2 ALL2"),
    "native": rows("native", "main sparse ALL table fill"),
    "ultra": rows("ultra", "main ALL table fill"),
    "bal": rows("bal", "main ALL table fill", still=False),
    "mac": rows("perf", "main ALL table fill main2", still=False) + rows("perf", "main ALL", moving=False),
    # The size of the earlier runs.
    "control": rows("qual", "main sparse ALL table fill main2 ALL2"),
}

program, args, env, frames = SCENES[a.scene]
chosen = GROUPS[a.group]
if a.only:
    chosen = [r for r in chosen if any(o in r[0] for o in a.only.split(","))]
extra = f",{a.extra}" if a.extra else ""
timing = a.group in ("time", "sizes")
variants = "|".join(([] if timing else [f"ref:frames={a.ref_frames or frames}"]) + [f"{n}:{k}{extra}" for n, k in chosen])
out = os.path.abspath(os.path.join(a.out, f"{a.scene}-{a.extent}-{a.group}"))
refs = os.path.abspath(a.refs)
exe = os.path.join(a.bin, program + (".exe" if os.name == "nt" else ""))
# Headless programs end after 120 frames otherwise.
command = [exe, "--headless", *args] + ([] if program == "bench" else ["--frames", "100000000"])
if program in ("bench", "sponza"):
    command += ["--extent", a.extent]
env = {
    **env,
    "ORR_REC": out,
    "ORR_REC_EXTENT": a.extent,
    "ORR_REC_REF": os.path.join(refs, f"{a.scene}-{a.extent}.bin"),
    "ORR_REC_WARM": "96",
    "ORR_REC_FRAMES": "24",
    "ORR_REC_SCORED": str(a.scored),
    "ORR_REC_VARIANTS": variants,
}
if timing:
    del env["ORR_REC_REF"]
if a.dry:
    print(env, command)
    sys.exit()
os.makedirs(out, exist_ok=True)
os.makedirs(refs, exist_ok=True)


CARD = "timestamp,memory.used,utilization.gpu,clocks.gr,clocks.mem,power.draw,temperature.gpu,pstate,clocks_throttle_reasons.active"
latest = {"used": 0.0, "busy": 0.0}


def used():
    """Memory of the whole card, GiB, and how busy it is."""
    try:
        q = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        mib, busy = subprocess.run(q, capture_output=True, text=True, timeout=10).stdout.split(",")
        return float(mib) / 1024, float(busy)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0.0, 0.0


def watch(card, log):
    """Copies the card's state to card.csv, and keeps its memory for the limit."""
    for line in card.stdout:
        log.write(line)
        log.flush()
        try:
            latest["used"] = float(line.split(",")[1]) / 1024
        except (IndexError, ValueError):
            pass


def programs():
    """The programs that hold the card."""
    try:
        q = ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]
        return subprocess.run(q, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


if a.lock:
    while True:
        try:
            os.close(os.open(a.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            time.sleep(5)
begun, most, why, card = time.time(), 0.0, "", None
try:
    before = used()
    others = programs()
    if before[0] and not a.quiet:
        q = ["nvidia-smi", f"--query-gpu={CARD}", "--format=csv,noheader,nounits", "-lms", "500"]
        card = subprocess.Popen(q, stdout=subprocess.PIPE, text=True)
        threading.Thread(target=watch, args=(card, open(os.path.join(out, "card.csv"), "a")), daemon=True).start()
    with open(os.path.join(out, "log.txt"), "w") as log:
        run = subprocess.Popen(command, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
        while run.poll() is None:
            time.sleep(1 if card else 5)
            most = max(most, latest["used"] if card and card.poll() is None else used()[0])
            if most > a.max_gib:
                why = f"stopped: {most:.1f} GiB of the card in use"
            elif time.time() - begun > 60 * a.minutes:
                why = "stopped: out of time"
            if why:
                run.kill()
                run.wait()
finally:
    if card:
        card.kill()
    if a.lock:
        os.remove(a.lock)
print(f"{a.scene} {a.extent} {a.group}: {time.time() - begun:.0f} s, exit {run.returncode}, card at {before[0]:.1f} GiB "
      f"and {before[1]:.0f}% before, {most:.1f} GiB at most. {why}")
print("programs on the card before: " + (others.replace("\n", "; ") or "none listed"))
if run.returncode != 0:
    with open(os.path.join(out, "log.txt"), errors="replace") as log:
        print("".join(log.readlines()[-15:]))
path = os.path.join(out, "results.jsonl")
if timing:
    print(f"budget.py {a.out} prints the times")
elif os.path.exists(path):
    print("variant | frame ms | sum of passes | bias % | tile bias % | tiles>5% % | noise | FLIP frame | FLIP mean | live MiB")
    for line in open(path):
        r = json.loads(line)
        if "bias" in r:
            print(f"{r['variant']} | {r['frame_ms']:.2f} | {r['gpu_ms']:.2f} | {100 * r['bias']:.1f} | {100 * r['tile_bias_mean']:.1f} | "
                  f"{100 * r['tiles_over_5pct']:.0f} | {r['noise']:.4f} | {r['flip_frame']:.4f} | {r['flip_mean']:.4f} | {r['live_mib']:.0f}")
