"""Prints the timing groups of measure.py against the budgets of a frame.

budget.py OUT [--against ALL] [--generated MS] [--passes N]

Every figure is the median of the rounds. The saving is the mean of the differences to the other
setting in the same round, with its standard error.
"""

import argparse, collections, glob, json, os, statistics as st

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--against", default="ALL", help="setting that the small savings are measured from")
p.add_argument("--generated", type=float, default=0, help="milliseconds that one generated frame costs")
p.add_argument("--passes", type=int, default=8)
a = p.parse_args()
DENOISER = ("ray_reconstruction", "metalfx", "regain")

runs = collections.OrderedDict()
for path in sorted(glob.glob(os.path.join(a.out, "*", "results.jsonl"))):
    run = os.path.basename(os.path.dirname(path))
    for r in map(json.loads, open(path)):
        if "@" not in r["variant"]:
            continue
        name, i = r["variant"].split("@")
        mode, rest = name.split("-", 1)
        setting, motion = rest.rsplit("-", 1)
        runs.setdefault((run, mode, motion), collections.OrderedDict()).setdefault(setting, {})[int(i)] = r


def saving(rows, other):
    d = [other[i]["frame_ms"] - r["frame_ms"] for i, r in rows.items() if i in other]
    if len(d) < 2:
        return ""
    return f"{st.mean(d):+.2f} \u00b1 {st.stdev(d) / len(d) ** 0.5:.2f}"


for (run, mode, motion), settings in runs.items():
    print(f"\n### {run} {mode} {motion}\n")
    print(f"| setting | frame ms | over 8.33 (120 real) | over {16.67 - a.generated:.2f} (60 real, one generated) | saves on main | saves on {a.against} | GPU busy | render thread |")
    print("|---|---|---|---|---|---|---|---|")
    for name, rows in settings.items():
        mid = lambda k: st.median(r[k] for r in rows.values())
        frame = mid("frame_ms")
        on = lambda k: saving(rows, settings[k]) if k in settings and k != name else ""
        print(f"| {name} | {frame:.2f} | {frame - 8.33:+.2f} | {frame - 16.67 + a.generated:+.2f} | {on('main')} | {on(a.against)} "
              f"| {mid('busy_ms'):.2f} | {mid('cpu_ms'):.2f} |")
    names = [n for n in ("main", a.against) if n in settings]
    each = {n: collections.defaultdict(float) for n in names}
    for n in names:
        for k in {k for r in settings[n].values() for k in r["passes"]}:
            each[n][k] = st.median(r["passes"].get(k, 0) for r in settings[n].values())
    if names:
        print(f"\n| pass, timed on its own | {' | '.join(names)} |\n|---|{'---|' * len(names)}")
        keys = sorted({k for n in names for k in each[n]}, key=lambda k: -max(each[n][k] for n in names))
        shown = [k for i, k in enumerate(keys) if i < a.passes or k in DENOISER]
        for k in shown:
            print(f"| {k} | {' | '.join(f'{each[n][k]:.2f}' for n in names)} |")
        print(f"| the other {len(keys) - len(shown)} | {' | '.join(f'{sum(v for k, v in each[n].items() if k not in shown):.2f}' for n in names)} |")
