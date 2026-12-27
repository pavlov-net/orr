"""Reads what orr's recorder keeps for networks taught outside a frame: runs of frames
(`ViewLighting::pixel_fill` 8192) and the reference of the same view (512)."""

import dataclasses
import pathlib

import numpy as np
import torch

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


WORD = (1 << 32) - 1


def rgb9e5(v):
    scale = torch.ldexp(torch.ones_like(v, dtype=torch.float32), (v >> 27 & 31) - 24)
    return torch.stack([(v >> s & 511) * scale for s in (0, 9, 18)], -1)


def octahedral(n):
    p = (n.float() / 32767.0).clamp(-1, 1)
    z = 1.0 - p.abs().sum(-1)
    t = (-z).clamp_min(0)[..., None]
    p = p - torch.where(p >= 0, t, -t)
    v = torch.cat([p, z[..., None]], -1)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def pcg3d(x, y, z):
    """In 64 bits, of which a product of two words may lose the highest."""
    x, y, z = ((v * 1664525 + 1013904223) & WORD for v in torch.broadcast_tensors(x, y, z))
    x = x + y * z & WORD
    y = y + z * x & WORD
    z = z + x * y & WORD
    x, y, z = (v ^ (v >> 16) for v in (x, y, z))
    x = x + y * z & WORD
    y = y + z * x & WORD
    z = z + x * y & WORD
    return x, y, z


def turns(frame, seed, side, origin, size, other):
    """Which pixels run their path (`block_turn`), of a batch of crops of `size` rows and columns:
    `frame` and `seed` hold a number a crop and `origin` its first column and row. Crops that differ
    in `other` alone, from 0 to side x side - 1, never run the same pixel's path in a frame."""
    rows, columns = size
    shift = side.bit_length() - 1
    device = origin.device
    by = (torch.arange(rows // side, device=device) + origin[:, 1:] // side)[:, :, None]
    bx = (torch.arange(columns // side, device=device) + origin[:, :1] // side)[:, None]
    frame, seed, other = (v[:, None, None] for v in (frame, seed, other))
    dx, dy, dz = pcg3d(bx, by, (seed ^ 0x3B1F0A77) + (frame >> 2 * shift) & WORD)
    at = ((frame ^ dx) * (2 * dy + 1) + dz & side * side - 1) ^ other
    inside = torch.arange(side, device=device)
    order = (inside[:, None] * side + inside).repeat(rows // side, columns // side)
    return order == at.repeat_interleave(side, 1).repeat_interleave(side, 2)


def decode(raw):
    """The fields of `PIXEL` from its bytes, a tensor (..., 32)."""
    half, word, short, single = (raw.contiguous().view(t) for t in (torch.float16, torch.int32, torch.int16, torch.float32))
    return dict(
        radiance=half[..., 0:4].float(),
        diffuse=rgb9e5(word[..., 2]),
        specular=rgb9e5(word[..., 3]),
        normal=octahedral(short[..., 8:10]),
        z=single[..., 5],
        motion=half[..., 12:14].float(),
        roughness=half[..., 14].float(),
    )


def raw_of(pixels, device):
    """The bytes of an array of `PIXEL`, or of a tensor that holds them."""
    if isinstance(pixels, torch.Tensor):
        return pixels.to(device)
    pixels = np.ascontiguousarray(pixels)
    return torch.from_numpy(pixels.view(np.uint8).reshape(*pixels.shape, PIXEL.itemsize)).to(device)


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


def read_run(path, reference=None, name=None):
    path = pathlib.Path(path)
    raw = np.memmap(path, PIXEL, "r")
    crop = np.frombuffer(raw[:4].tobytes(), HEAD)[0]["crop"]
    each = 4 + int(crop[0]) * int(crop[1])
    raw = raw[: len(raw) // each * each].reshape(-1, each)
    heads = np.frombuffer(raw[:, :4].tobytes(), HEAD)
    w, h = (int(v) for v in heads[0]["extent"])
    taught = np.memmap(reference, "<f4", "r").reshape(h, w, 4) if reference else np.zeros((h, w, 4), "<f4")
    x, y = (int(v) for v in heads[0]["origin"])
    taught = np.array(taught[y : y + crop[1], x : x + crop[0]])
    light = taught[..., :3] / np.maximum(taught[..., 3:], 1)
    return Run(name or path.stem, heads, raw[:, 4:].reshape(-1, crop[1], crop[0]), light)
