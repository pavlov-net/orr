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
        x = F.pad(x, (0, self.sizes[0] - x.shape[-1]))
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)

    def save(self, path, magic):
        rows = [torch.cat([l.weight, l.bias[:, None]], 1).detach().cpu().numpy().astype("<f4").tobytes() for l in self.layers]
        path.write_bytes(magic + struct.pack(f"<{len(self.sizes) + 1}I", len(self.sizes), *self.sizes) + b"".join(rows))


class Told:
    """Where `Filter.told` puts what it says of the `near` neighbors and of the pixel."""

    def __init__(self, x, near):
        self.apart = x[..., :near]
        self.agree = x[..., near + 1 : 2 * near + 1]
        self.close = x[..., 2 * near + 2 : 3 * near + 2]
        self.age, self.roughness, self.specular, self.motion, self.facing = x[..., 3 * near + 2 : 3 * near + 7].unbind(-1)


class Tuned(nn.Module):
    """Fixed weights with their few constants taught, 0 for the ones set by hand."""

    def __init__(self, near):
        super().__init__()
        self.near = near
        self.neighbor = nn.Parameter(torch.zeros(3))
        self.last = nn.Parameter(torch.zeros(6))

    def forward(self, x):
        t = Told(x, self.near)
        a, l = self.neighbor, self.last
        neighbors = a[0] * torch.log2(t.agree.clamp_min(1e-4)) + a[1] * t.close + a[2] * t.apart.abs()
        last = l[0] + l[1] * t.age + l[2] * t.roughness + l[3] * t.specular + l[4] * t.motion + l[5] * t.apart.abs().mean(-1)
        return torch.cat([neighbors, last[..., None]], -1)


def look_up(table, at):
    """Of a table (outputs, a, b, c), between its entries, at `at` (..., 3) from 0 to 1."""
    grid = at.flip(-1).reshape(1, -1, 1, 1, 3) * 2 - 1
    out = F.grid_sample(table[None], grid, align_corners=True, padding_mode="border")
    return out[0, :, :, 0, 0].movedim(0, -1).reshape(*at.shape[:-1], -1)


class Table(nn.Module):
    """Two small tables in place of a network: a neighbor's say, and the last frame's."""

    def __init__(self, near, size=16):
        super().__init__()
        self.near = near
        self.neighbor = nn.Parameter(torch.zeros(1, size, size, size))
        self.last = nn.Parameter(torch.zeros(1, size, size, size))
        self.rough = nn.Parameter(torch.zeros(1, size, size, size))

    def forward(self, x):
        t = Told(x, self.near)
        agree = 1 + torch.log2(t.agree.clamp_min(1e-4)) / 13.3
        neighbors = look_up(self.neighbor, torch.stack([t.apart.abs(), agree, t.close], -1))[..., 0]
        last = look_up(self.last, torch.stack([t.age, t.motion, t.apart.abs().mean(-1)], -1))[..., 0]
        rough = look_up(self.rough, torch.stack([t.roughness, t.specular, t.facing], -1))[..., 0]
        return torch.cat([neighbors, (last + rough)[..., None]], -1)


@dataclasses.dataclass
class Design:
    """What fills, and how: "fixed" weights, "tuned" ones, a "table", a "net" asked for every pixel,
    or one asked for every "block", which answers for all its pixels."""

    kind: str = "net"
    width: int = 32
    layers: int = 2
    reach: int = 1  # blocks around a pixel's own whose traced pixels it may take from
    side: int = 2  # one path in each square of this many pixels a side
    limit: bool = False
    even: bool = True

    @property
    def near(self):
        """The neighbors of a pixel: all in reach for a block's net, else but one."""
        return (2 * self.reach + 1) ** 2 - (self.kind != "block")

    def build(self):
        near, pixels = self.near, self.side**2

        def net(inputs, outputs):
            """Of sizes `orr_lighting::nn` takes."""
            return Net((inputs + 3) // 4 * 4, (outputs + 3) // 4 * 4, self.width, self.layers)

        fill = None
        if self.kind in ("tuned", "table"):
            fill = {"tuned": Tuned, "table": Table}[self.kind](near)
        elif self.kind == "net":
            fill = net(3 * near + 8, near + 1)
        elif self.kind == "block":
            fill = net(4 * near + 6 + 4 * pixels, pixels * (near + 1))
        return Filter(self, fill)

    def cost(self):
        """Multiply-adds a pixel, in the sizes that the Mac's matrix unit rounds up to."""
        if self.kind not in ("net", "block"):
            return 0
        sizes = [(v + 15) // 16 * 16 for v in self.build().fill.sizes]
        return sum(a * b for a, b in zip(sizes, sizes[1:])) // (self.side**2 if self.kind == "block" else 1)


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


def frames_of(runs, first, last, side, places, size, seeds, device, others=None):
    """Frames `first` to `last` of `runs`, of a crop of `size` rows and columns at `places`; which
    pixels run their path is drawn by `seeds`, None for each frame's own, and `others` (`turns`)."""
    rows, columns = size
    number = last + 1 - first
    # All in one, frame by frame: a device waits for many small steps longer than for a large one.
    heads = np.stack([r.heads[first : last + 1] for r in runs], 1).reshape(-1)

    def told(field, kind=np.float32):
        return torch.from_numpy(np.ascontiguousarray(heads[field]).astype(kind)).to(device)

    def each(values, kind=torch.int64):
        """A value for each run, for all its frames."""
        return torch.tensor(values, dtype=kind).repeat(number, *[1] * (np.ndim(values) - 1)).to(device)

    raw = [kept.raw_of(r.pixels[first : last + 1, y : y + rows, x : x + columns], device) for r, (y, x) in zip(runs, places)]
    p = kept.decode(torch.stack(raw, 1).flatten(0, 1))
    del raw
    origin = told("origin", np.int64) + each([(x, y) for y, x in places])
    extent = told("extent")
    seed = told("seed", np.int64) if seeds[0] is None else each(seeds)
    turn = kept.turns(told("frame", np.int64), seed, side, origin, size, each(others or [0] * len(runs)))
    z, radiance = p["z"], p["radiance"]
    albedo = (p["diffuse"] + p["specular"]).clamp_min(0.01)
    u = ((torch.arange(columns, device=device) + 0.5 + origin[:, :1]) / extent[:, :1])[:, None, :, None]
    v = ((torch.arange(rows, device=device) + 0.5 + origin[:, 1:]) / extent[:, 1:])[:, :, None, None]
    corner, across, down = (told(k)[:, None, None] for k in ("corner", "across", "down"))
    shown = (radiance[..., 3] > 0) & (z > 0)
    scale = each([float(r.heads[-1]["pre_exposure"]) for r in runs], torch.float32) / told("pre_exposure")
    whole = Frame(
        light=radiance[..., :3] * scale[:, None, None, None] / albedo,
        traced=(turn | (radiance[..., 3] == 0.75)) & shown,
        turn=turn & shown,
        albedo=albedo,
        specular=luminance(p["specular"]) / luminance(albedo),
        normal=torch.einsum("brcj,bij->brci", p["normal"], told("rotation")),
        world=p["normal"],
        z=z,
        position=(corner + u * across + v * down).float() * z[..., None],
        motion=p["motion"] * extent[:, None, None],
        roughness=p["roughness"],
        texel=2 * z / (extent[:, 1] * told("focal"))[:, None, None],
        home=told("home") != 0,
    )
    parts = {f.name: getattr(whole, f.name).split(len(runs)) for f in dataclasses.fields(Frame)}
    return [Frame(**{k: v[i] for k, v in parts.items()}) for i in range(number)]


def frame_of(runs, at, side, places, size, seeds, device):
    return frames_of(runs, at, at, side, places, size, seeds, device)[0]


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

    def __init__(self, design=None, fill=None):
        super().__init__()
        self.design = design or Design("fixed", limit=True)
        self.fill = fill
        self.side, self.near = self.design.side, self.design.near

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
        # The blocks around each pixel's own.
        NEAR = self.near
        across = 2 * self.design.reach + 1
        around = torch.arange(across * across, device=device)
        by = (ys // side)[..., None] + around // across - across // 2
        bx = (xs // side)[..., None] + around % across - across // 2
        ok = ((by >= 0) & (bx >= 0) & (by < bh) & (bx < bw)).expand(b, -1, -1, -1)
        by, bx = by.clamp(0, bh - 1).expand(b, -1, -1, -1), bx.clamp(0, bw - 1).expand(b, -1, -1, -1)
        ok = ok & gather(has, by, bx)
        qy, qx = gather(block_y, by, bx), gather(block_x, by, bx)
        dy, dx = qy - ys[..., None], qx - xs[..., None]
        d2 = (dy * dy + dx * dx).float()
        ok = ok & (d2 > 0)
        d2 = torch.where(ok, d2, torch.full_like(d2, 1e30))
        if NEAR < across * across:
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
        if self.design.limit:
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
            if self.design.kind == "block":
                x = self.told_of_blocks(f, block_y, block_x, has, held, known, age, spread)
                z = self.fill(x)[..., : side * side * (NEAR + 1)].reshape(b, bh, bw, side, side, NEAR + 1)
                z = z.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, NEAR + 1)
            else:
                z = self.fill(self.told(f, state, weights, lights, near2, qy - ys[..., None], qx - xs[..., None], was, known, age))[..., : NEAR + 1]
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

    def told_of_blocks(self, f, block_y, block_x, has, held, known, age, spread):
        """What a block's network is told: how the block's traced pixel compares with those in reach,
        what is known of it, and how each pixel of the block compares with it."""
        b, bh, bw = has.shape
        side, across, device = self.side, 2 * self.design.reach + 1, f.z.device

        def at(image):
            return gather(image, block_y.expand(b, bh, bw), block_x.expand(b, bh, bw))

        z, normal, position, texel, had = at(f.z), at(f.normal), at(f.position), at(f.texel), at(known.float())
        light, last = luminance(at(f.light)), luminance(held)
        around = torch.arange(across * across, device=device)
        rows = torch.arange(bh, device=device)[:, None, None] + around // across - across // 2
        columns = torch.arange(bw, device=device)[None, :, None] + around % across - across // 2
        ok = ((rows >= 0) & (rows < bh) & (columns >= 0) & (columns < bw)).expand(b, -1, -1, -1)
        rows, columns = rows.clamp(0, bh - 1).expand(b, -1, bw, -1), columns.clamp(0, bw - 1).expand(b, bh, -1, -1)
        ok = (ok & gather(has, rows, columns) & has[..., None]).float()

        both = gather(had, rows, columns) * had[..., None] * ok
        # Told in logarithms about the mean, so that a change of exposure changes nothing.
        total = (gather(light, rows, columns) * ok + gather(at(last), rows, columns) * both).sum(-1)
        level = 0.03 * total / (ok + both).sum(-1).clamp_min(1) + 1e-6

        def apart(v, center, scale):
            """How far lights are from the block's own, not which is brighter."""
            return ((torch.log2(v + level[..., None]) - torch.log2(center + level)[..., None]).abs() * scale).clamp(max=1)

        width = texel[..., None].clamp_min(1e-9) * side * 2
        agree = agreement(position[..., None, :], normal[..., None, :], gather(position, rows, columns), gather(normal, rows, columns), width)
        old, uneven = at(age), at(spread)
        rest = [had, old / (old + 4), at(f.roughness), at(f.specular), normal[..., 2].abs(), (0.1 * torch.log2(uneven + 1e-6) + 0.5).clamp(0, 1)]

        def own(image):
            """Of a block's own pixels, row by row."""
            return image.view(b, bh, side, bw, side, *image.shape[3:]).transpose(2, 3).reshape(b, bh, bw, side * side, *image.shape[3:])

        agrees = agreement(position[..., None, :], normal[..., None, :], own(f.position), own(f.normal), width) * has[..., None]
        mine = own(known.float())
        off = apart(own(last), at(last), 0.5) * mine * (had * has)[..., None]
        ages = own(age)
        return torch.cat([ok, agree * ok, apart(gather(light, rows, columns), light, 0.25) * ok, apart(gather(at(last), rows, columns), at(last), 0.5) * both, torch.stack(rest, -1) * has[..., None], agrees, mine, ages / (ages + 4), off], -1)

    def told(self, f, state, weight, light, near2, dy, dx, was, known, age):
        """The inputs of the fill's network, as FILL_GUIDED has them."""
        b, h, w = f.z.shape
        has = (weight > 0).float()
        l = luminance(light)
        count = has.sum(-1).clamp_min(1)
        mean = (has * l).sum(-1) / count + 1e-6
        NEAR = self.near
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
            if self.design.even:
                g = g.abs()  # which is brighter stays unsaid, so the network can't pick the darker
            g = torch.where(gather(state.z, y, x) > 0, g, torch.ones_like(g))
            guided = torch.where(ok, g, guided)
        last = torch.zeros_like(here)  # was whether the neighbors' samples are brighter, which nets used to pick the darker
        near = torch.where(near2 < 1e29, 1 / (1 + near2 / self.side), torch.zeros_like(near2))
        rest = [age / (age + 4), f.roughness, f.specular, (f.motion.norm(dim=-1) * 0.125).clamp(0, 1), f.normal[..., 2].abs(), torch.zeros_like(age)]
        return torch.cat([guided, last[..., None], weight, near, torch.stack(rest, -1)], -1)
