"""`pixel_fill.slang`'s fill in PyTorch, for teaching its network through many frames.

Light is in radiance over albedo, times a scale that stays the same for a run, where orr's is in
each frame's exposure; the logarithms the networks are told differ by nothing else.
"""

import dataclasses
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import frames as kept

NEAR = 8
SPREAD = 4.0
LUMINANCE = (0.26270021, 0.67799807, 0.05930172)


def luminance(c):
    return c[..., 0] * LUMINANCE[0] + c[..., 1] * LUMINANCE[1] + c[..., 2] * LUMINANCE[2]


class Net(nn.Module):
    """A network as `orr_lighting::nn` has them. Starts as the fixed weights: its answers are near 0."""

    def __init__(self, inputs, outputs, width=32, layers=2):
        super().__init__()
        sizes = [inputs] + [width] * layers + [outputs]
        self.sizes = sizes
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        for layer in self.layers:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.layers[-1].weight *= 0.01

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)

    def save(self, path, magic):
        rows = [torch.cat([l.weight, l.bias[:, None]], 1).detach().cpu().numpy().astype("<f4").tobytes() for l in self.layers]
        path.write_bytes(magic + struct.pack(f"<{len(self.sizes) + 1}I", len(self.sizes), *self.sizes) + b"".join(rows))


@dataclasses.dataclass
class Frame:
    """What a frame gives the filter, batch x rows x columns (x channels)."""

    light: torch.Tensor  # over albedo
    traced: torch.Tensor  # ran a path: its turn, or layers
    turn: torch.Tensor
    albedo: torch.Tensor
    specular: torch.Tensor  # the share of it
    normal: torch.Tensor  # view space
    world: torch.Tensor
    z: torch.Tensor
    position: torch.Tensor  # view space
    motion: torch.Tensor  # pixels
    roughness: torch.Tensor
    texel: torch.Tensor
    home: torch.Tensor  # batch


def frame_of(runs, at, side, places, size, seeds, device):
    """Frame `at` of `runs`, of a crop of `size` rows and columns at `places`; which pixels run
    their path is drawn by `seeds`, None for each frame's own."""
    rows, columns = size
    parts = []
    for run, (y, x), seed in zip(runs, places, seeds):
        head = run.heads[at]
        p = run.pixels[at, y : y + rows, x : x + columns]
        ox, oy = int(head["origin"][0]) + x, int(head["origin"][1]) + y
        w, h = (float(v) for v in head["extent"])
        radiance = p["radiance"].astype(np.float32)
        diffuse, specular = kept.rgb9e5(p["diffuse"]), kept.rgb9e5(p["specular"])
        albedo = np.maximum(diffuse + specular, 0.01)
        z = p["z"].astype(np.float32)
        u = (np.arange(columns, dtype=np.float32) + ox + 0.5)[None, :, None] / w
        v = (np.arange(rows, dtype=np.float32) + oy + 0.5)[:, None, None] / h
        position = (head["corner"] + u * head["across"] + v * head["down"]) * z[..., None]
        world = kept.octahedral(p["normal"])
        turn = kept.turns(head["frame"], head["seed"] if seed is None else seed, side, (ox, oy), size)
        shown = (radiance[..., 3] > 0) & (z > 0)
        scale = run.heads[-1]["pre_exposure"] / head["pre_exposure"]
        parts.append(
            dict(
                light=radiance[..., :3] * scale / albedo,
                traced=(turn | (radiance[..., 3] == 0.75)) & shown,
                turn=turn & shown,
                albedo=albedo,
                specular=luminance(specular) / luminance(albedo),
                normal=world @ head["rotation"].T,
                world=world,
                z=z,
                position=position,
                motion=p["motion"].astype(np.float32) * np.array([w, h], np.float32),
                roughness=p["roughness"].astype(np.float32),
                texel=2 * z / (h * float(head["focal"])),
                home=np.array(head["home"] != 0),
            )
        )
    stack = {k: torch.from_numpy(np.ascontiguousarray(np.stack([q[k] for q in parts]))).to(device) for k in parts[0]}
    return Frame(**{k: v.float() if v.is_floating_point() else v for k, v in stack.items()})


def target_of(runs, places, size, device):
    """The reference's radiance in the units of `frame_of`'s light times albedo."""
    rows, columns = size
    t = [r.reference[y : y + rows, x : x + columns] * r.heads[-1]["pre_exposure"] for r, (y, x) in zip(runs, places)]
    return torch.from_numpy(np.stack(t)).float().to(device)


def gather(image, y, x):
    """`image` (batch, rows, columns, ...) at pixels `y`, `x` (batch, ...), all inside."""
    b, h, w = image.shape[:3]
    flat = image.reshape(b * h * w, *image.shape[3:])
    offset = (torch.arange(b, device=image.device) * h * w).view(b, *[1] * (y.dim() - 1))
    return flat[(offset + y * w + x).reshape(-1)].reshape(*y.shape, *image.shape[3:])


def agreement(p, n, q, m, footprint):
    return torch.exp(-((n * (q - p)).sum(-1).abs() / footprint)) * (n * m).sum(-1).clamp(0, 1) ** 16


def shares(prior, z):
    w = prior * torch.exp(z.clamp(-4, 4))
    return w / w.sum(-1, keepdim=True).clamp_min(1e-30)


@dataclasses.dataclass
class State:
    """What is kept between frames."""

    light: torch.Tensor
    z: torch.Tensor
    world: torch.Tensor
    frames: torch.Tensor
    spread: torch.Tensor
    noise: torch.Tensor

    def detach(self):
        return State(**{f.name: getattr(self, f.name).detach() for f in dataclasses.fields(self)})


class Filter(nn.Module):
    """The fill, with a network or at fixed weights (None). A pixel that ran a path shows it alone;
    a denoiser comes after."""

    def __init__(self, fill=None, side=2, limit=True, signed=False, angles=False, even=False):
        super().__init__()
        self.fill, self.side, self.limit, self.signed, self.angles, self.even = fill, side, limit, signed, angles, even

    def recall(self, f, state):
        """The last frame's light and what is known of it, where the surface was; 0 frames for none."""
        b, h, w = f.z.shape
        ys, xs = torch.meshgrid(torch.arange(h, device=f.z.device), torch.arange(w, device=f.z.device), indexing="ij")
        was = torch.stack([xs, ys], -1).float() + f.motion
        inside = (was > -1).all(-1) & (was[..., 0] < w) & (was[..., 1] < h)
        corner = torch.floor(was)
        t = was - corner
        cx, cy = corner[..., 0].long(), corner[..., 1].long()
        slack = 0.05 * f.z + 2 * f.texel / f.normal[..., 2].abs().clamp_min(0.1)
        packed = torch.cat([state.light, torch.stack([state.frames, state.spread, state.noise], -1)], -1)

        batch = torch.arange(b, device=f.z.device)[:, None, None].expand(b, h, w)

        def taps(offsets, weights, where):
            """Of the pixels `where`, or all."""
            some = (lambda v: v) if where is None else (lambda v: v[where])
            i, z, world, x0, y0, sound, near = (some(v) for v in (batch, f.z, f.world, cx, cy, inside, slack))
            total, sum_ = 0, 0
            for k, (dx, dy) in enumerate(offsets):
                x, y = x0 + dx, y0 + dy
                ok = (x >= 0) & (y >= 0) & (x < w) & (y < h) & sound
                at = (i * h + y.clamp(0, h - 1)) * w + x.clamp(0, w - 1)
                far = state.z.reshape(-1)[at]
                ok = ok & (far > 0) & ((far - z).abs() < near) & ((state.world.reshape(-1, 3)[at] * world).sum(-1) > 0.8)
                q = weights[k] * ok
                total = total + q[..., None] * packed.reshape(b * h * w, -1)[at]
                sum_ = sum_ + q
            return total, sum_

        tx, ty = t[..., 0], t[..., 1]
        total, sum_ = taps([(0, 0), (1, 0), (0, 1), (1, 1)], [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], None)
        lost = (sum_ <= 0.01) & (f.z > 0) & inside
        if lost.any():
            more, count = taps([(k % 4 - 1, k // 4 - 1) for k in range(16)], [1.0] * 16, lost)
            total, sum_ = total.index_put((lost,), total[lost] + more), sum_.index_put((lost,), sum_[lost] + count)
        known = (sum_ > 0.01) & (f.z > 0)
        v = torch.where(known[..., None], total / sum_.clamp_min(0.01)[..., None], torch.zeros_like(total))
        return known, v[..., :3], v[..., 3], v[..., 4], v[..., 5], was

    def forward(self, f, state):
        b, h, w = f.z.shape
        device, side = f.z.device, self.side
        ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        # Where the path of each block ran.
        bh, bw = h // side, w // side
        blocks = f.turn.view(b, bh, side, bw, side).permute(0, 1, 3, 2, 4).reshape(b, bh, bw, side * side)
        has, inside = blocks.max(-1)
        block_y = torch.arange(bh, device=device)[:, None] * side + inside // side
        block_x = torch.arange(bw, device=device)[None] * side + inside % side
        # The nine blocks around each pixel's own.
        by = (ys // side)[..., None] + torch.arange(9, device=device) // 3 - 1
        bx = (xs // side)[..., None] + torch.arange(9, device=device) % 3 - 1
        ok = ((by >= 0) & (bx >= 0) & (by < bh) & (bx < bw)).expand(b, -1, -1, -1)
        by, bx = by.clamp(0, bh - 1).expand(b, -1, -1, -1), bx.clamp(0, bw - 1).expand(b, -1, -1, -1)
        ok = ok & gather(has, by, bx)
        qy, qx = gather(block_y, by, bx), gather(block_x, by, bx)
        dy, dx = qy - ys[..., None], qx - xs[..., None]
        d2 = (dy * dy + dx * dx).float()
        ok = ok & (d2 > 0)
        d2 = torch.where(ok, d2, torch.full_like(d2, 1e30))
        near2, order = torch.sort(d2, dim=-1, stable=True)
        near2, order = near2[..., :NEAR], order[..., :NEAR]
        ok = torch.gather(ok, -1, order)
        qy, qx = torch.gather(qy, -1, order), torch.gather(qx, -1, order)
        here = f.z > 0
        n, p = f.normal[..., None, :], f.position[..., None, :]
        theirs = gather(f.normal, qy, qx)
        weight = agreement(p, n, gather(f.position, qy, qx), theirs, f.texel[..., None].clamp_min(1e-9) * side)
        weight = torch.where(ok & here[..., None], weight.clamp_min(1e-4), torch.zeros_like(weight))
        light = gather(f.light, qy, qx) * ok[..., None]
        if state is None:
            known = torch.zeros_like(here)
            held, age, spread, noise = torch.zeros_like(f.light), *(torch.zeros_like(f.z) for _ in range(3))
            was = torch.stack([xs, ys], -1).float() + f.motion
        else:
            known, held, age, spread, noise, was = self.recall(f, state)
        spread = torch.where(known, spread, torch.full_like(spread, SPREAD))
        most = torch.full_like(f.z, 1e30)
        if self.limit:
            l = luminance(light)
            total, number = (weight * l).sum(-1), weight.sum(-1)
            top = 1 + 10 * torch.sqrt(spread)
            held_l = luminance(held)
            most = torch.where(known, torch.maximum(held_l, total / number.clamp_min(1e-7)) * top, most)
            others = (total[..., None] - weight * l) / (number[..., None] - weight).clamp_min(1e-7)
            cap = torch.maximum(held_l[..., None], others) * top[..., None]
            cut = torch.where(known[..., None] & (l > cap), cap / l.clamp_min(1e-20), torch.ones_like(l))
            light = light * cut.detach()[..., None]
        weights = torch.cat([weight, known[..., None].float()], -1)
        lights = torch.cat([light, held[..., None, :]], -2)
        young = age.clamp(max=32)
        prior = torch.cat([weight, (known * (1 + young) * (1 + young / 8))[..., None]], -1)
        z = 0
        if self.fill is not None:
            x = self.told(f, state, weights, lights, near2, qy - ys[..., None], qx - xs[..., None], was, known, age)
            if self.angles:
                angle = torch.acos((n * theirs).sum(-1).clamp(-0.9999, 0.9999))
                x = torch.cat([x, torch.where(ok, (angle * 2).clamp(max=1), torch.ones_like(angle))], -1)
            z = self.fill(x)[..., : NEAR + 1]
            share = shares(prior, z)
        else:
            share = prior / prior.sum(-1, keepdim=True).clamp_min(1e-30)
        c = (share[..., None] * lights).sum(-2)
        # The pixel's own path.
        own = f.light
        l = luminance(own)
        own = own * torch.where(l > most, most / l.clamp_min(1e-20), torch.ones_like(l)).detach()[..., None]
        turned = age / (side * side)
        own_share = 1 / (1 + weight.sum(-1) / (1 + turned) + turned.clamp(max=16))
        own_share = torch.where(c.sum(-1) > 0, own_share, torch.ones_like(own_share)) * (f.traced & here)
        c = c + own_share[..., None] * (own - c)
        # What is known of the light now.
        mean = luminance(c)[..., None].detach()
        off = (luminance(light) - mean) / (mean + 1e-6)
        number = prior[..., :NEAR].sum(-1)
        seen = torch.where(number > 0, (prior[..., :NEAR] * off * off).sum(-1) / number.clamp_min(1e-30), spread)
        spread = spread + (seen - spread) / (2 + age.clamp(max=30))
        noise = share[..., NEAR] ** 2 * noise + (share[..., :NEAR] ** 2).sum(-1) * spread
        noise = (1 - own_share) ** 2 * noise + own_share**2 * spread
        c = c * here[..., None]
        shown = torch.where((f.traced & here)[..., None], own, c)
        return shown, State(c, f.z, f.world, (age + 1).clamp(max=255), spread.clamp(1e-6, 2.0**20), noise.clamp(1e-6, 2.0**20))

    def told(self, f, state, weight, light, near2, dy, dx, was, known, age):
        """The inputs of the fill's network, as FILL_GUIDED has them."""
        b, h, w = f.z.shape
        has = (weight > 0).float()
        l = luminance(light)
        count = has.sum(-1).clamp_min(1)
        mean = (has * l).sum(-1) / count + 1e-6
        own = l[..., NEAR]
        here = own + 0.03 * mean
        guided = torch.zeros_like(dy, dtype=torch.float32)
        if state is not None:
            at = torch.floor(was + 0.5).long()
            y, x = at[..., 1:] + dy, at[..., :1] + dx
            ok = (y >= 0) & (x >= 0) & (y < h) & (x < w) & known[..., None] & (weight[..., :NEAR] > 0)
            y, x = y.clamp(0, h - 1), x.clamp(0, w - 1)
            shown = luminance(gather(state.light, y, x))
            g = (0.5 * torch.log2((shown + 0.03 * mean[..., None]) / here[..., None])).clamp(-1, 1)
            if self.even:
                g = g.abs()  # which is brighter stays unsaid, so the network can't pick the darker
            g = torch.where(gather(state.z, y, x) > 0, g, torch.ones_like(g))
            guided = torch.where(ok, g, guided)
        around = ((mean - 1e-6) * count - known * own) / (count - known.float()).clamp_min(1)
        # Which of the two is brighter, told only to networks whose loss keeps them from using it to
        # pick the darker or the brighter light.
        last = torch.where(known & self.signed, (0.25 * torch.log2((around + 0.03 * mean) / here)).clamp(-1, 1), torch.zeros_like(here))
        near = torch.where(near2 < 1e29, 1 / (1 + near2 / self.side), torch.zeros_like(near2))
        rest = [age / (age + 4), f.roughness, f.specular, (f.motion.norm(dim=-1) * 0.125).clamp(0, 1), f.normal[..., 2].abs(), torch.zeros_like(age)]
        return torch.cat([guided, last[..., None], weight, near, torch.stack(rest, -1)], -1)
