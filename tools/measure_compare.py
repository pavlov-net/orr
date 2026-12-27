"""compare.py REF.bin NAME=FILE.bin ... [--png DIR]: bias, noise and FLIP of measured frames (ORR_MEASURE) against a reference.

mean:   luminance of the whole image against the reference's
tiles:  rms relative color error of 8x8 pixel tiles, with the noise's share taken off
dark/lit: the same for tiles below and above the reference's median luminance
noise:  rms relative deviation of one frame's pixel
FLIP:   of the mean image, and of one frame
"""
import sys, os, numpy as np
import flip_evaluator as fe
M = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32)
Y = np.array([0.2627, 0.6780, 0.0593], np.float32)
def load(p):
    with open(p, 'rb') as f:
        w, h, n = np.fromfile(f, np.uint32, 3)
        d = np.fromfile(f, np.float32, 2 * w * h * 4).reshape(2, h, w, 4)
    mean = d[0, :, :, :3] / n
    var = np.maximum(d[0, :, :, 3] / n - (mean @ Y) ** 2, 0)
    return mean, var, d[1, :, :, :3], int(n)
def tile(a):
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    return a[:h, :w].reshape(h // 8, 8, w // 8, 8, -1).mean((1, 3))
def show(c, e):
    c = np.maximum(c * e, 0) @ M.T
    c = np.clip(c, 0, None); c = np.clip(c / (1 + c) * 1.1, 0, 1)
    return np.where(c < .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055).astype(np.float32)
args = sys.argv[1:]; png = None
if '--png' in args:
    i = args.index('--png'); png = args[i + 1]; del args[i:i + 2]; os.makedirs(png, exist_ok=True)
R, Rv, _, Rn = load(args[0]); L = R @ Y
expo = 0.5 / np.exp(np.log(np.maximum(L, 1e-6)).mean()); floor = 0.02 / expo
RT = tile(R); LT = RT @ Y; med = np.median(LT); S = show(R, expo)
if png:
    from PIL import Image
    Image.fromarray((S * 255).astype(np.uint8)).save(f'{png}/reference.png')
print(f'reference {Rn} frames, its own noise in tiles {100*np.sqrt((tile(Rv[...,None])[...,0]/Rn/64/(LT+floor)**2).mean()):.2f}%')
print(f'{"":28}{"mean":>8}{"tiles":>8}{"dark":>8}{"lit":>8}{"noise":>8}{"FLIP":>8}{"1 frame":>8}')
for a in args[1:]:
    n, p = a.split('=', 1); A, v, one, N = load(p)
    e2 = ((tile(A) - RT) ** 2).mean(-1) / (LT + floor) ** 2
    s2 = (tile(v[..., None])[..., 0] / N + tile(Rv[..., None])[..., 0] / Rn) / 64 / (LT + floor) ** 2
    d = e2 - s2; q = lambda m: 100 * np.sqrt(max(d[m].mean(), 0)); al = np.ones_like(d, bool)
    f = lambda c: fe.evaluate(S, show(c, expo), 'LDR', applyMagma=False)[1]
    noise = np.sqrt((v / (L + floor) ** 2).mean())
    print(f'{n:28}{100*((A@Y).mean()/L.mean()-1):+7.2f}%{q(al):7.2f}%{q(LT<med):7.2f}%{q(LT>=med):7.2f}%{noise:8.3f}{f(A):8.4f}{f(one):8.4f}')
    if png:
        for t, c in (('mean', A), ('frame', one)): Image.fromarray((show(c, expo) * 255).astype(np.uint8)).save(f'{png}/{n}-{t}.png')
        rel = np.clip(0.5 + 2 * ((A - R) @ Y) / (L + floor), 0, 1); Image.fromarray((rel * 255).astype(np.uint8)).save(f'{png}/{n}-error.png')
