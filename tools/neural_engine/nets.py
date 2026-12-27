"""Writes the test networks as Core ML packages (.mlpackage) and Core AI assets (.aimodel).

Random half-float weights; what is timed is the shape of a network, not what it says. Both files of a network hold the
same weights, so their answers can be compared. Needs coremltools and coreai-core, on any machine; the Mac only reads the files.
"""
import argparse, os, shutil
from pathlib import Path
from typing import Annotated
import numpy as np

# (name, input channels, height, width, layers). A layer is ("c", out, kernel, stride, relu), ("save", key),
# ("up",) for twice the size, or ("cat", key).
def stack(width, layers, out):
    return [("c", width, 3, 1, True)] * layers + [("c", out, 1, 1, False)]

def unet(a, b, c, out):
    return [("c", a, 3, 1, True), ("c", a, 3, 1, True), ("save", "a"),
            ("c", b, 3, 2, True), ("c", b, 3, 1, True), ("save", "b"),
            ("c", c, 3, 2, True), ("c", c, 3, 1, True), ("c", c, 3, 1, True),
            ("up",), ("cat", "b"), ("c", b, 3, 1, True), ("up",), ("cat", "a"), ("c", a, 3, 1, True), ("c", out, 1, 1, False)]

def mlp(width, layers, out):
    return [("c", width, 1, 1, True)] * layers + [("c", out, 1, 1, False)]

NETS = [("floor", 16, 16, 16, mlp(16, 1, 16))]
# A picture in blocks of 4x4 pixels, 32 numbers a block: 1280x720 and 1920x1088.
for tag, h, w in (("720", 180, 320), ("1080", 272, 480)):
    NETS += [(f"copy_{tag}", 32, h, w, mlp(32, 1, 32)),
             (f"stack_{tag}", 32, h, w, stack(32, 4, 32)),
             (f"unet_s_{tag}", 32, h, w, unet(32, 64, 96, 32)),
             (f"unet_m_{tag}", 32, h, w, unet(64, 96, 128, 32))]
NETS += [("unet_l_720", 32, 180, 320, unet(96, 128, 192, 32))]
# The same multiply-adds as stack_1080 in blocks of 2x2 pixels: four times the memory.
NETS += [("half_1080", 16, 544, 960, stack(16, 4, 16))]
# One small network a point, 262,144 points, as a light cache or a bounce net would ask.
NETS += [("points_64x3", 48, 512, 512, mlp(64, 3, 4))]

def weights(net):
    """He-scaled so that values neither die nor overflow half floats."""
    name, ch, h, w, layers = net
    rng = np.random.default_rng(1)
    out, saved, macs = [], {}, 0
    for l in layers:
        if l[0] == "c":
            _, n, k, s, _ = l
            out.append(((rng.standard_normal((n, ch, k, k)) * (2.0 / (ch * k * k)) ** 0.5).astype(np.float16),
                        (rng.standard_normal(n) * 0.05).astype(np.float16)))
            h, w, = -(-h // s), -(-w // s)
            macs += h * w * n * ch * k * k
            ch = n
        elif l[0] == "save": saved[l[1]] = ch
        elif l[0] == "up": h, w = h * 2, w * 2
        elif l[0] == "cat": ch += saved[l[1]]
    return out, macs

def plain(net, path):
    """The layers as text, and the weights as half floats: each layer's kernel (height, width, in, out), then its bias."""
    lines = [" ".join(str(int(v) if isinstance(v, bool) else v) for v in l) for l in net[4]]
    open(path + ".layers", "w").write("\n".join(lines) + "\n")
    with open(path + ".weights", "wb") as f:
        for kernel, bias in weights(net)[0]:
            f.write(kernel.transpose(2, 3, 1, 0).tobytes() + bias.tobytes())

def coreml(net, path):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    name, ch, h, w, layers = net
    ws = iter(weights(net)[0])
    @mb.program(input_specs=[mb.TensorSpec((1, ch, h, w), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        saved = {}
        for l in layers:
            if l[0] == "c":
                (kernel, bias), k, s = next(ws), l[2], l[3]
                p = k // 2
                # "same" by hand: one more row at the far side only, as the other file does.
                x = mb.conv(x=x, weight=kernel, bias=bias, strides=[s, s], pad_type="custom", pad=[p, p, p, p])
                if l[4]: x = mb.relu(x=x)
            elif l[0] == "save": saved[l[1]] = x
            elif l[0] == "up": x = mb.upsample_nearest_neighbor(x=x, scale_factor_height=2, scale_factor_width=2)
            elif l[0] == "cat": x = mb.concat(values=[x, saved[l[1]]], axis=1)
        return mb.identity(x=x, name="y")
    m = ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, skip_model_load=True,
                   outputs=[ct.TensorType(name="y", dtype=np.float16)])
    m.save(path)

def coreai_program(net):
    import coreai.authoring as ca
    name, ch, h, w, layers = net
    ws = iter(weights(net)[0])
    out_ch = layers[-1][1]
    module = ca.Module.create()
    with module:
        @ca.graph
        def main(x: Annotated[ca.Value, ca.TensorType((1, ch, h, w), np.float16, name="x")]) \
                -> Annotated[ca.Value, ca.TensorType((1, out_ch, h, w), np.float16, name="y")]:
            saved, size = {}, (ch, h, w)
            for l in layers:
                c0, h0, w0 = size
                if l[0] == "c":
                    (kernel, bias), k, s = next(ws), l[2], l[3]
                    p = k // 2
                    if p: x = ca.pad(x, np.array([[0, 0], [0, 0], [p, p], [p, p]], np.uint32).reshape(-1), np.float16(0))
                    x = ca.conv2d(x, kernel, np.array([s, s], np.uint32), np.array([1, 1], np.uint32), np.uint32(1))
                    x = ca.broadcasting_add(x, bias.reshape(1, -1, 1, 1))
                    if l[4]: x = ca.relu(x)
                    size = (l[1], -(-h0 // s), -(-w0 // s))
                elif l[0] == "save": saved[l[1]] = (x, c0)
                elif l[0] == "up":
                    size = (c0, h0 * 2, w0 * 2)
                    x = ca.interpolate(x, list((1,) + size), np.array([1, 1, 2, 2], np.float32),
                                       np.zeros(4, np.float32), "nearest_neighbor")
                elif l[0] == "cat":
                    x = ca.concat(np.int32(1), [x, saved[l[1]][0]])
                    size = (c0 + saved[l[1]][1], h0, w0)
            return x
    return ca.AIProgram(module)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--only", default=""); ap.add_argument("--no-coreai", action="store_true")
    ap.add_argument("--only-plain", action="store_true", help="write only the weights that matrix.swift reads")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for net in NETS:
        if a.only not in net[0]: continue
        name = net[0]
        if name.startswith("unet"): plain(net, f"{a.out}/{name}")
        if a.only_plain: continue
        for ext in (".mlpackage", ".aimodel"): shutil.rmtree(f"{a.out}/{name}{ext}", ignore_errors=True)
        coreml(net, f"{a.out}/{name}.mlpackage")
        if not a.no_coreai: coreai_program(net).save_asset(Path(f"{a.out}/{name}.aimodel"))
        rows.append(f"{name},{net[1]},{net[2]},{net[3]},{net[4][-1][1]},{weights(net)[1]}")
        print(rows[-1], flush=True)
    if not a.only_plain: open(f"{a.out}/nets.csv", "w").write("\n".join(rows) + "\n")
