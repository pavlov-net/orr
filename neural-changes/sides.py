"""Puts videos that run.py made side by side, and gathers the curves for the page.

sides.py OUT PAGE --ffmpeg EXE [--codec ARGS]
"""

import argparse, glob, json, os, subprocess

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("page")
p.add_argument("--ffmpeg", required=True)
p.add_argument("--codec", default="-c:v h264_nvenc -preset p7 -rc vbr -cq 21 -b:v 0 -bf 2")
a = p.parse_args()

PANES = ["truth", "main", "all", "allramp"]
# Where each scene is cut out of its frame: width, height, x, y as shares.
CUTS = {}
os.makedirs(a.page, exist_ok=True)
jobs = []
for job in sorted(os.listdir(a.out)):
    rows, videos = {}, {}
    for part in sorted(glob.glob(os.path.join(a.out, job, "*"))):
        try:
            lines = open(os.path.join(part, "results.jsonl")).read().splitlines()
        except OSError:
            continue
        for line in lines:
            r = json.loads(line)
            if "error" in r:
                rows[r["variant"]] = {k: r[k] for k in ("bias", "error", "error_p95", "flicker", "jump", "flip")}
        for v in glob.glob(os.path.join(part, "*.mp4")):
            videos[os.path.splitext(os.path.basename(v))[0]] = v
    rows.pop("still", None)
    panes = [n for n in PANES if n in videos]
    if not rows or len(panes) < 2:
        continue
    w, h, x, y = CUTS.get(job, (0.5, 0.75, 0.25, 0.2))
    cut = f"crop=trunc(iw*{w}/4)*4:trunc(ih*{h}/4)*4:iw*{x}:ih*{y}"
    graph = "".join(f"[{i}:v]{cut}[p{i}];" for i in range(len(panes)))
    if len(panes) == 4:
        graph += "[p0][p1]hstack[t];[p2][p3]hstack[b];[t][b]vstack[o]"
    else:
        graph += "".join(f"[p{i}]" for i in range(len(panes))) + f"hstack={len(panes)}[o]"
    inputs = [x for n in panes for x in ("-i", videos[n])]
    colors = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"]
    subprocess.run(
        [a.ffmpeg, "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[o]", *a.codec.split()]
        + [*colors, "-pix_fmt", "yuv420p", "-movflags", "+faststart", os.path.join(a.page, job + ".mp4")],
        check=True,
    )
    jobs.append({"job": job, "panes": panes, "rows": rows})
    print(job, panes, os.path.getsize(os.path.join(a.page, job + ".mp4")) >> 10, "KiB")
with open(os.path.join(a.page, "curves.json"), "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(j, separators=(",", ":")) for j in jobs) + "\n]\n")
