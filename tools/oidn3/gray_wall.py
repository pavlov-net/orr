"""Shows OIDN 3's temporal filter a gray wall under noise of known mean and prints how much of the light comes out.

  git clone https://github.com/nvpro-samples/vk_oidn
  python3 gray_wall.py path/to/vk_oidn [text]

Needs NumPy alone. It runs the filter's reference in vk_oidn with the weights packed there, on the CPU, so a row takes
a while. With `text`, only rows whose name holds it run.
"""

import importlib.util
import math
import pathlib
import struct
import sys

import numpy as np

SIZE = 128
FRAMES = 32
COUNTED = 16
WEIGHTS = "rtvtdu_col_dsalb_nrm_rgh_z_mvzb"
KINDS = [np.int8, np.float16, np.float32]


def reference(root):
    """vk_oidn's kpunet_reference.py, with its integer convolution done by matrix products."""
    path = root / "tests/scripts/kpunet_reference.py"
    spec = importlib.util.spec_from_file_location("kpunet_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.accumulate = accumulate
    return module


def accumulate(x, weight):
    channels, height, width = x.shape
    outputs, _, kernel, _ = weight.shape
    pad = kernel // 2
    padded = np.zeros((channels, height + 2 * pad, width + 2 * pad), np.float32)
    padded[:, pad : pad + height, pad : pad + width] = x
    weight = weight.astype(np.float32)
    total = np.zeros((outputs, height * width), np.float32)
    for j in range(kernel):
        for i in range(kernel):
            tap = padded[:, j : j + height, i : i + width].reshape(channels, -1)
            total += np.ascontiguousarray(weight[:, :, j, i]) @ tap
    return total.reshape(outputs, height, width)


def load(path):
    """The tensors of a .vkoidnw file in the layout that the reference takes."""
    data = path.read_bytes()
    _, _, header, count, start, _ = struct.unpack_from("<8s3I20xQQ8x", data, 0)
    tensors = {}
    for index in range(count):
        name, kind, a, c, h, w, at, size = struct.unpack_from("<32s7I4x", data, header + 64 * index)
        name = name.split(b"\0")[0].decode()
        kind = KINDS[kind]
        values = np.frombuffer(data, kind, size // np.dtype(kind).itemsize, start + at)
        if name.endswith(".weight"):
            # Blocks of 16 outputs by 16 or 32 inputs.
            block = 16 if name.startswith("embed") else 32
            ins, outs = -(-c // block), -(-a // 16)
            values = values.reshape(ins, h * w, outs, block, 16).transpose(2, 4, 0, 3, 1)
            tensors[name] = values.reshape(outs * 16, ins * block, h, w)[:a, :c]
        elif name.endswith(".scale"):
            pairs = values.reshape(-1, 2, 16, 16)[:, :, 0]
            tensors[name] = pairs[:, 0].reshape(-1)[:a]
            tensors[name[:-5] + "bias"] = pairs[:, 1].reshape(-1)[:a]
        elif name.endswith(".bias"):
            tensors[name] = values.reshape(-1, 16, 16)[:, 0].reshape(-1)[:a]
        else:
            tensors[name] = values
    for part in ("weight", "scale", "bias"):
        # The layer's two groups of outputs are padded to whole blocks each.
        padded = tensors["dec0.fe_conv." + part]
        tensors["dec0.fe_conv." + part] = np.concatenate([padded[:56], padded[64:]])
    return tensors


def halton(index, base):
    fraction, result = 1.0, 0.0
    while index:
        fraction /= base
        result += fraction * (index % base)
        index //= base
    return result


def noise(rng, kind, amount):
    """Light of mean 1: one pixel in 1 / `amount` lit, anything from 0 to 2, or lognormal of variance `amount`."""
    shape = (SIZE, SIZE)
    if kind == "rare":
        return (rng.random(shape) < amount) / amount
    if kind == "even":
        return 2 * rng.random(shape)
    spread = math.log1p(amount)
    return np.exp(math.sqrt(spread) * rng.standard_normal(shape) - spread / 2)


def run(k, tensors, name, kind="rare", amount=1 / 8, level=1.0, exposure=None, scale=1, diffuse=0.5, rough=0.8, pan=0.0):
    rng = np.random.default_rng(1)
    out = SIZE * scale
    denoiser = k.TemporalDenoiser(tensors, (SIZE, SIZE), (out, out))
    flat = lambda channels, value: np.full((channels, SIZE, SIZE), value, np.float32)
    normal, motion = flat(3, 0), flat(3, 0)
    normal[2], motion[0] = 1, pan
    frame = dict(albedo=flat(3, diffuse), specular=flat(3, 0.04), normal=normal)
    frame.update(roughness=flat(1, rough), depth=flat(1, 5), motion=motion)
    before, after = [], []
    for index in range(FRAMES):
        light = (level * noise(rng, kind, amount)).astype(np.float32)
        frame["color"] = np.stack([light] * 3)
        jitter = (halton(index + 1, 2) - 0.5, halton(index + 1, 3) - 0.5)
        image, _ = denoiser.denoise(frame, jitter, exposure)
        inner = image[1, out // 8 : -out // 8, out // 8 : -out // 8].astype(np.float64)
        before.append(light[SIZE // 8 : -SIZE // 8, SIZE // 8 : -SIZE // 8].mean())
        after.append(inner.mean())
    kept = np.mean(after[-COUNTED:]) / np.mean(before)
    print(f"{name:28} {kept:.3f} {inner.std() / inner.mean():.3f}", flush=True)


ROWS = {"base": {}, "no noise": dict(amount=1), "even": dict(kind="even")}
ROWS |= {f"one pixel in {n}": dict(amount=1 / n) for n in (2, 4, 16, 64, 256)}
ROWS |= {f"lognormal {n}": dict(kind="lognormal", amount=n) for n in (7, 63)}
ROWS |= {f"level {n}, exposure 1": dict(level=n, exposure=1.0) for n in (0.03, 0.18, 1, 3, 10, 100)}
ROWS |= {f"level {n}": dict(level=n) for n in (3, 100)}
ROWS |= {"upscaled 2": dict(scale=2), "black": dict(diffuse=0), "white": dict(diffuse=1)}
ROWS |= {"mirror": dict(rough=0), "panning": dict(pan=1.3)}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = pathlib.Path(sys.argv[1])
    k, tensors = reference(root), load(root / f"weights/{WEIGHTS}.vkoidnw")
    print(f"{'row':28} light out over in, noise left")
    for name, settings in ROWS.items():
        if len(sys.argv) < 3 or sys.argv[2] in name:
            run(k, tensors, name, **settings)
