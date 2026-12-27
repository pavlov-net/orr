"""Looks for what the denoiser's time follows, in the runs of measure.py.

denoiser.py OUT [--each SECONDS]

frames.csv has a line a frame, card.csv the card's state twice a second. Slow frames are those over 1.3
times the setting's tenth percentile.
"""

import argparse, collections, csv, datetime, glob, os, statistics as st

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--each", type=float, default=0, help="also a line for so many seconds, in order of time")
a = p.parse_args()
FIELDS = ("MiB", "busy %", "core MHz", "memory MHz", "W", "C")


def number(v):
    try:
        return float(v)
    except ValueError:
        return float("nan")


for path in sorted(glob.glob(os.path.join(a.out, "*", "frames.csv"))):
    here = os.path.dirname(path)
    states = []
    if os.path.exists(os.path.join(here, "card.csv")):
        for v in csv.reader(open(os.path.join(here, "card.csv")), skipinitialspace=True):
            if len(v) == 9:
                at = datetime.datetime.strptime(v[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                states.append((at, [number(x) for x in v[1:7]], v[7], v[8]))
    frames, seen = collections.OrderedDict(), set()
    for name, lit, frame, at, alone, ms, all_ms, beside in csv.reader(open(path)):
        if frame in seen:
            continue
        seen.add(frame)
        frames.setdefault(name, []).append((float(at), alone == "1", float(ms), float(all_ms), beside, int(lit)))
    print(f"\n### {os.path.basename(here)}\n")
    print("| setting | frames | 10% | median | 90% | most | timed alone | slow | slow frames began at (frame of the setting) |")
    print("|---|---|---|---|---|---|---|---|---|")
    slow, fast = [], []
    for name, rows in frames.items():
        ms = sorted(r[2] for r in rows)
        at = lambda q: ms[min(int(q * len(ms)), len(ms) - 1)]
        alone = [r[2] for r in rows if r[1]]
        late = [r for r in rows if r[2] > 1.3 * at(0.1)]
        slow += late
        fast += [r for r in rows if r[2] <= 1.3 * at(0.1)]
        print(f"| {name} | {len(ms)} | {at(0.1):.2f} | {at(0.5):.2f} | {at(0.9):.2f} | {ms[-1]:.2f} "
              f"| {st.median(alone) if alone else 0:.2f} | {len(late)} | {' '.join(str(r[5]) for r in late[:12])} |")

    def state(at):
        return min(states, key=lambda s: abs(s[0] - at)) if states else None

    def about(rows):
        with_state = [s for s in (state(r[0]) for r in rows[:: max(len(rows) // 400, 1)]) if s]
        figures = [f"{f} {st.median(s[1][i] for s in with_state):.0f}" for i, f in enumerate(FIELDS)] if with_state else []
        reasons = collections.Counter(f"{s[2]} {s[3]}" for s in with_state).most_common(2)
        beside = collections.Counter()
        for r in rows:
            for b in filter(None, r[4].split(";")):
                name, ms = b.rsplit(":", 1)
                beside[name] += float(ms) / len(rows)
        return (", ".join(figures) + f"; state and limits {reasons}; ran beside it, ms a frame: "
                + (", ".join(f"{k} {v:.2f}" for k, v in beside.most_common(4)) or "nothing"))

    for what, rows in (("slow", slow), ("others", fast)):
        if rows:
            print(f"\n{what}, {len(rows)} frames, median {st.median(r[2] for r in rows):.2f} ms, other passes {st.median(r[3] - r[2] for r in rows):.2f} ms: {about(rows)}")
    if a.each:
        rows = sorted((r[0], r[2], name) for name, rs in frames.items() for r in rs)
        begun, block = rows[0][0], collections.OrderedDict()
        for at, ms, name in rows:
            block.setdefault(int((at - begun) / a.each), []).append((ms, name, at))
        print("\nseconds | setting | median ms | most | card")
        for i, b in block.items():
            s = state(b[0][2])
            print(f"{i * a.each:.0f} | {b[0][1]} | {st.median(x[0] for x in b):.2f} | {max(x[0] for x in b):.2f} | "
                  + (", ".join(f"{f} {v:.0f}" for f, v in zip(FIELDS, s[1])) if s else ""))
