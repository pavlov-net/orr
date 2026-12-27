"""Packs recorded views into files of about 15 MB each, to move them to another machine, and unpacks them.

    python3 pack.py pack DATA PACKED [--match REGEX]
    python3 pack.py unpack PACKED DATA

Nothing is lost inside the recorded crop. Needs only Python.
"""

import argparse
import concurrent.futures
import io
import pathlib
import re
import struct
import tarfile

PIXEL = 32  # bytes, as `frames.PIXEL`


def planes(data):
    """The first byte of every pixel, then the second, and so on: like bytes side by side pack smaller."""
    return b"".join(data[i::PIXEL] for i in range(PIXEL))


def pixels(data):
    out, each = bytearray(len(data)), len(data) // PIXEL
    for i in range(PIXEL):
        out[i::PIXEL] = data[i * each : (i + 1) * each]
    return bytes(out)


def cropped(taught, head):
    """The reference with zeros outside the crop that was recorded."""
    w, h, x, y, cw, ch = struct.unpack_from("<6I", head, 16)
    out, texel = bytearray(len(taught)), 16
    assert len(taught) == w * h * texel
    for row in range(y, y + ch):
        at = (row * w + x) * texel
        out[at : at + cw * texel] = taught[at : at + cw * texel]
    return bytes(out)


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def pack(run, out):
    view = run.parent
    target = out / f"{view.name}.{run.stem}.tar.xz"
    if target.exists():
        return f"{target.name} is there"
    data = run.read_bytes()
    part = target.with_suffix(".part")
    with tarfile.open(part, "w:xz", preset=1) as tar:
        add(tar, f"{view.name}/{run.name}.planes", planes(data))
        if run.stem == "0":
            add(tar, f"{view.name}/taught.bin", cropped((view / "taught.bin").read_bytes(), data[:128]))
            add(tar, f"{view.name}/done", (view / "done").read_bytes())
    part.rename(target)
    return f"{target.name} {target.stat().st_size / 1e6:.1f} MB"


def unpack(path, out):
    with tarfile.open(path) as tar:
        for member in tar:
            view, name = re.fullmatch(r"([\w-]+)/(\d+\.frames\.planes|taught\.bin|done)", member.name).groups()
            data = tar.extractfile(member).read()
            (out / view).mkdir(parents=True, exist_ok=True)
            (out / view / name.removesuffix(".planes")).write_bytes(pixels(data) if name.endswith(".planes") else data)
    return path.name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["pack", "unpack"])
    p.add_argument("source", type=pathlib.Path)
    p.add_argument("target", type=pathlib.Path)
    p.add_argument("--match", default="")
    a = p.parse_args()
    a.target.mkdir(parents=True, exist_ok=True)
    if a.what == "pack":
        found = [r for d in sorted(a.source.glob("*/done")) if re.search(a.match, d.parent.name) for r in sorted(d.parent.glob("*.frames"))]
        work = pack
    else:
        found = [f for f in sorted(a.source.glob("*.tar.xz")) if re.search(a.match, f.name)]
        work = unpack
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for line in pool.map(work, found, [a.target] * len(found)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
