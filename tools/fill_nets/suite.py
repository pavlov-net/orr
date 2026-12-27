"""Teaches a set of networks on one data set, a few at a time, and scores them together.

    suite.py DATA NETS [--steps N] [--jobs N] [--only REGEX]
"""

import argparse
import pathlib
import re
import subprocess
import sys
import time

NETS = {
    "general": [],
    "general-64x2": ["--width", "64"],
    "general-64x3": ["--width", "64", "--layers", "3"],
    "unlimited": ["--no-limit"],
    "even": ["--no-limit", "--even"],
    "signed": ["--signed"],
    "angles": ["--angles"],
    "matte": ["--match", " matte"],
    "mixed": ["--match", " mixed"],
    "glossy": ["--match", " glossy"],
    "garden": ["--match", "^garden"],
    "still": ["--runs", "still"],
    "moving": ["--runs", "moving"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("nets", type=pathlib.Path)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--only", default="")
    a = p.parse_args()
    a.nets.mkdir(parents=True, exist_ok=True)
    train = [sys.executable, str(pathlib.Path(__file__).with_name("train.py"))]
    todo = [n for n in NETS if re.search(a.only, n) and not (a.nets / n / "finished").exists()]
    running = {}
    while todo or running:
        while todo and len(running) < a.jobs:
            n = todo.pop(0)
            command = [*train, "teach", str(a.data), "--out", str(a.nets / n), "--steps", str(a.steps), "--batch", str(a.batch), *NETS[n]]
            with open(a.nets / f"{n}.log", "w") as log:
                running[n] = subprocess.Popen(command, stdout=log, stderr=log)
        time.sleep(1)
        for n in [n for n, r in running.items() if r.poll() is not None]:
            code = running.pop(n).returncode
            if code == 0:
                (a.nets / n / "finished").touch()
            print(n, "done" if code == 0 else f"FAILED ({code}), see {a.nets / n}.log", flush=True)
    done = ",".join(f"{n}={a.nets / n}" for n in NETS if (a.nets / n / "finished").exists())
    subprocess.run([*train, "score", str(a.data), "--nets", done, "--out", str(a.nets / "rows.json")], check=True)


if __name__ == "__main__":
    main()
