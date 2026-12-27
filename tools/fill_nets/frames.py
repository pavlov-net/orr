"""Reads what orr's recorder keeps for networks taught outside a frame: runs of frames
(`ViewLighting::pixel_fill` 8192) and the reference of the same view (512)."""

import dataclasses
import pathlib

import numpy as np

HEAD = np.dtype(
    [
        ("pre_exposure", "<f4"), ("since_last", "<f4"), ("frame", "<u4"), ("seed", "<u4"),
        ("extent", "<u4", 2), ("origin", "<u4", 2), ("crop", "<u4", 2), ("home", "<u4"), ("focal", "<f4"),
        ("corner", "<f4", 3), ("across", "<f4", 3), ("down", "<f4", 3), ("rotation", "<f4", (3, 3)), ("_pad", "<u4", 2),
    ]
)  # fmt: skip
PIXEL = np.dtype(
    [("radiance", "<f2", 4), ("diffuse", "<u4"), ("specular", "<u4"), ("normal", "<i2", 2), ("z", "<f4"), ("motion", "<f2", 2), ("roughness", "<f2"), ("_pad", "<u2")]
)  # fmt: skip
assert HEAD.itemsize == 4 * PIXEL.itemsize == 128


def rgb9e5(v):
    scale = np.ldexp(1.0, (v >> 27).astype(np.int32) - 24).astype(np.float32)
    return np.stack([(v >> s & 511) * scale for s in (0, 9, 18)], -1).astype(np.float32)


def octahedral(n):
    p = np.clip(n.astype(np.float32) / 32767.0, -1, 1)
    z = 1.0 - np.abs(p).sum(-1)
    t = np.maximum(-z, 0)[..., None]
    p = p - np.where(p >= 0, t, -t)
    v = np.concatenate([p, z[..., None]], -1)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def pcg3d(x, y, z):
    x, y, z = ((v.astype(np.uint32) * np.uint32(1664525) + np.uint32(1013904223)) for v in np.broadcast_arrays(x, y, z))
    x = x + y * z
    y = y + z * x
    z = z + x * y
    x, y, z = (v ^ (v >> np.uint32(16)) for v in (x, y, z))
    x = x + y * z
    y = y + z * x
    z = z + x * y
    return x, y, z


def turns(frame, seed, side, origin, size):
    """Which pixels run their path (`block_turn`) in a crop of `size` rows and columns."""
    rows, columns = size
    shift = side.bit_length() - 1
    n = side * side
    by, bx = np.meshgrid(np.arange(rows // side) + origin[1] // side, np.arange(columns // side) + origin[0] // side, indexing="ij")
    with np.errstate(over="ignore"):
        third = np.uint32(((int(seed) ^ 0x3B1F0A77) + (int(frame) >> 2 * shift)) & 0xFFFFFFFF)
        dx, dy, dz = pcg3d(bx, by, third)
        at = ((np.uint32(frame) ^ dx) * (np.uint32(2) * dy + np.uint32(1)) + dz) & np.uint32(n - 1)
    inside = np.arange(side)
    order = (inside[:, None] * side + inside[None]).astype(np.uint32)
    return np.tile(order, (rows // side, columns // side)) == np.kron(at, np.ones((side, side), np.uint32))


@dataclasses.dataclass
class Run:
    """A run of frames of one view and the light its reference shows from the frames' `home`."""

    name: str
    heads: np.ndarray
    pixels: np.memmap  # frames, rows, columns
    reference: np.ndarray  # rows, columns, rgb, as radiance

    @property
    def size(self):
        return self.pixels.shape[1:]


def read_run(path, reference, name=None):
    path = pathlib.Path(path)
    raw = np.memmap(path, PIXEL, "r")
    crop = np.frombuffer(raw[:4].tobytes(), HEAD)[0]["crop"]
    each = 4 + int(crop[0]) * int(crop[1])
    raw = raw[: len(raw) // each * each].reshape(-1, each)
    heads = np.frombuffer(raw[:, :4].tobytes(), HEAD)
    w, h = (int(v) for v in heads[0]["extent"])
    taught = np.memmap(reference, "<f4", "r").reshape(h, w, 4)
    x, y = (int(v) for v in heads[0]["origin"])
    taught = np.array(taught[y : y + crop[1], x : x + crop[0]])
    light = taught[..., :3] / np.maximum(taught[..., 3:], 1)
    return Run(name or path.stem, heads, raw[:, 4:].reshape(-1, crop[1], crop[0]), light)
