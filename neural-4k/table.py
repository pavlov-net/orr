"""Prints the results of measure.py, each setting against the runs of main beside it.

table.py OUT [--passes N]
"""

import argparse, collections, glob, json, os

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--passes", type=int, default=0, help="also the N longest passes")
a = p.parse_args()


def needed(r):
    """Device memory less what the prototype holds and the setting never reads, MiB."""
    keys = dict(k.split("=") for k in r["keys"].split(",") if k)
    mode = int(keys.get("nrc", 0))
    unread = ["second shadow jobs"]
    unread += [] if mode & 64 else ["bounce table"]
    unread += [] if mode & (1 | 2 | 4 | 1024) else ["neural cache"]
    return r["live_mib"] - sum(v for k, v in r["memory"].items() if k.startswith(tuple(unread)))


groups = collections.OrderedDict()
for path in sorted(glob.glob(os.path.join(a.out, "*", "results.jsonl"))):
    run = os.path.basename(os.path.dirname(path))
    # A setting measured again replaces its line.
    lines = {r["variant"]: r for r in map(json.loads, open(path)) if "bias" in r}
    for name, r in lines.items():
        mode, rest = name.split("-", 1)
        setting, motion = rest.rsplit("-", 1)
        groups.setdefault((run, mode, motion), {})[setting] = r
for (run, mode, motion), rows in groups.items():
    mains = [r for n, r in rows.items() if n in ("main", "main2")]
    if not mains:
        continue
    base = {k: sum(r[k] for r in mains) / len(mains) for k in ("frame_ms", "gpu_ms", "flip_frame", "flip_mean")}
    print(f"\n### {run} {mode} {motion}\n")
    print("| setting | frame ms | | passes ms | | FLIP | | FLIP of mean | bias | tile bias | tiles > 5% | noise | MiB | detail |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in rows.items():
        by = lambda k: f"{r[k]:.4f}" if "flip" in k else f"{r[k]:.2f}"
        off = lambda k: f"{100 * (r[k] / base[k] - 1):+.0f}%" if base[k] else ""
        print(f"| {n} | {by('frame_ms')} | {off('frame_ms')} | {by('gpu_ms')} | {off('gpu_ms')} | {by('flip_frame')} | {off('flip_frame')} "
              f"| {by('flip_mean')} | {100 * r['bias']:+.1f}% | {100 * r['tile_bias_mean']:.1f}% | {100 * r['tiles_over_5pct']:.0f}% "
              f"| {r['noise']:.4f} | {needed(r):.0f} | {r['detail']} |")
        if a.passes:
            top = sorted(r["passes"].items(), key=lambda kv: -kv[1])[: a.passes]
            print("  " + ", ".join(f"{k} {v:.2f}" for k, v in top))
