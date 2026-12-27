"""Writes generated USD scenes to teach networks on: rooms, streets and gardens of random shapes,
OpenPBR materials, lights and cameras, and a manifest that says what each holds.

scenes.py DIR --count N [--seed S] [--kinds room,window,yard,garden] [--plain]
"""

import argparse
import json
import math
import pathlib
import random

KINDS = ["room", "window", "yard", "garden"]
CAMERAS = 3


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(sum(x * x for x in a)) or 1.0
    return [x / n for x in a]


class Shape:
    """Points, normals and triangles that share a material."""

    def __init__(self):
        self.points, self.normals, self.faces = [], [], []

    def add(self, points, normals, faces):
        at = len(self.points)
        self.points += points
        self.normals += normals
        self.faces += [[at + i for i in f] for f in faces]

    def quad(self, a, b, c, d):
        n = unit(cross(sub(b, a), sub(c, a)))
        self.add([a, b, c, d], [n] * 4, [[0, 1, 2], [0, 2, 3]])

    def box(self, center, half, turn=0.0):
        s, c = math.sin(turn), math.cos(turn)

        def put(p):
            x, y, z = (v * h for v, h in zip(p, half))
            return [center[0] + c * x + s * z, center[1] + y, center[2] - s * x + c * z]

        for axis in range(3):
            for sign in (-1, 1):
                u, v = [0, 0, 0], [0, 0, 0]
                u[(axis + 1) % 3], v[(axis + 2) % 3] = 1, sign
                n = [0, 0, 0]
                n[axis] = sign
                corner = [[n[i] + a * u[i] + b * v[i] for i in range(3)] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                self.quad(*[put(p) for p in corner])

    def turned(self, center, profile, segments=48):
        """A surface of revolution about y of (radius, height, normal radius, normal height)."""
        points, normals, faces = [], [], []
        for r, y, nr, ny in profile:
            for i in range(segments):
                a = 2 * math.pi * i / segments
                points.append([center[0] + r * math.cos(a), center[1] + y, center[2] + r * math.sin(a)])
                normals.append(unit([nr * math.cos(a), ny, nr * math.sin(a)]))
        for j in range(len(profile) - 1):
            for i in range(segments):
                k = (i + 1) % segments
                a, b, c, d = j * segments + i, j * segments + k, (j + 1) * segments + k, (j + 1) * segments + i
                faces += [[a, d, c], [a, c, b]]
        self.add(points, normals, faces)

    def sphere(self, center, radius):
        steps = [math.pi * (i / 32 - 0.5) for i in range(33)]
        self.turned(center, [(radius * max(math.cos(t), 1e-4), radius * math.sin(t), math.cos(t), math.sin(t)) for t in steps])

    def cylinder(self, center, radius, height, top=None):
        top = radius if top is None else top
        slope = (radius - top) / height
        self.turned(center, [(radius, 0, 1, slope), (top, height, 1, slope)])
        self.turned(center, [(top, height, 0, 1), (1e-4, height, 0, 1)])
        self.turned(center, [(1e-4, 0, 0, -1), (radius, 0, 0, -1)])

    def relief(self, center, along, up, size, rng):
        """A panel of shallow waves, knobs and grooves, `size` wide and high, that faces
        `along` x `up`."""
        out = unit(cross(along, up))
        n = 96
        waves = [(rng.uniform(2, 30), rng.uniform(2, 30), rng.uniform(0, 6.28), rng.choice([0.0004, 0.001, 0.003])) for _ in range(5)]
        knobs = [(rng.random(), rng.random(), rng.uniform(0.03, 0.12), rng.uniform(-0.015, 0.03)) for _ in range(rng.randint(3, 25))]

        def height(u, v):
            h = sum(a * math.sin(6.283 * (p * u + q * v) + f) for p, q, f, a in waves)
            for x, y, r, a in knobs:
                d = ((u - x) ** 2 + (v - y) ** 2) / (r * r)
                if d < 1:
                    h += a * (1 - d) ** 2
            return h

        points, normals, faces = [], [], []
        e = 0.5 / n
        for j in range(n + 1):
            for i in range(n + 1):
                u, v = i / n, j / n
                h = height(u, v)
                du, dv = ((height(u + e, v) - height(u - e, v)) / (2 * e * size), (height(u, v + e) - height(u, v - e)) / (2 * e * size))
                points.append([c + size * ((u - 0.5) * a + (v - 0.5) * b) + h * o for c, a, b, o in zip(center, along, up, out)])
                normals.append(unit([o - du * a - dv * b for a, b, o in zip(along, up, out)]))
        for j in range(n):
            for i in range(n):
                a = j * (n + 1) + i
                faces += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
        self.add(points, normals, faces)

    def leaf(self, at, along, across, length, width):
        tip = [a + length * d for a, d in zip(at, along)]
        middle = [a + 0.45 * length * d for a, d in zip(at, along)]
        left = [m - width * d for m, d in zip(middle, across)]
        right = [m + width * d for m, d in zip(middle, across)]
        n = unit(cross(across, along))
        self.add([at, right, tip, left], [n] * 4, [[0, 1, 2], [0, 2, 3]])


def rgb(rng, low=0.05, high=0.85, chroma=0.6):
    base = rng.uniform(low, high)
    return [min(max(base * (1 + chroma * rng.uniform(-1, 1)), 0.02), 0.92) for _ in range(3)]


def material(rng, finish, plain):
    """OpenPBR inputs of a random surface and how glossy it is."""
    kinds = {
        "matte": ["diffuse"] * 5 + ["satin"],
        "mixed": ["diffuse"] * 3 + ["satin", "satin", "plastic", "metal", "coat"],
        "glossy": ["diffuse", "satin", "plastic", "plastic", "metal", "metal", "coat"],
    }[finish]
    if not plain:
        kinds = kinds + (["fuzz"] if finish == "matte" else ["glass", "fuzz", "film"])
    kind = rng.choice(kinds)
    m = {"base_color": rgb(rng), "specular_roughness": 1.0}
    if kind == "diffuse":
        m["specular_weight"] = rng.choice([0.0, 0.5, 1.0])
        m["specular_roughness"] = rng.uniform(0.6, 1.0)
        m["base_diffuse_roughness"] = rng.choice([0.0, 0.0, 0.5])
    elif kind == "satin":
        m["specular_roughness"] = rng.uniform(0.3, 0.6)
    elif kind == "plastic":
        m["specular_roughness"] = rng.uniform(0.02, 0.3)
    elif kind == "metal":
        m.update(base_metalness=1.0, base_color=rgb(rng, 0.5, 0.9, 0.3), specular_roughness=rng.choice([0.03, 0.1, 0.2, 0.35, 0.5]))
    elif kind == "coat":
        m.update(coat_weight=1.0, coat_roughness=rng.uniform(0.0, 0.3), specular_roughness=rng.uniform(0.3, 0.8))
    elif kind == "glass":
        m.update(transmission_weight=1.0, specular_roughness=rng.choice([0.0, 0.0, 0.15]))
    elif kind == "fuzz":
        m.update(fuzz_weight=1.0, fuzz_roughness=0.5)
    elif kind == "film":
        m.update(thin_film_weight=1.0, thin_film_thickness=rng.uniform(0.2, 0.7), specular_roughness=0.2, base_metalness=1.0)
    return kind, m


LEAF = {"specular_roughness": 0.45, "subsurface_weight": 0.5, "geometry_thin_walled": True}


class Scene:
    def __init__(self, seed, kind, plain):
        self.rng = rng = random.Random(seed)
        self.kind, self.plain = kind, plain
        self.finish = rng.choice(["matte", "mixed", "glossy"])
        self.shapes, self.lights, self.cameras = [], [], []
        self.solids = []  # centers and radii cameras keep out of
        {"room": self.room, "window": self.room, "yard": self.yard, "garden": self.garden}[kind]()

    def surface(self, kind=None):
        shape = Shape()
        name, m = material(self.rng, self.finish, self.plain)
        while kind == "opaque" and name == "glass":
            name, m = material(self.rng, self.finish, self.plain)
        self.shapes.append((shape, m))
        return shape

    def thing(self, x, z, y=0.0, scale=1.0):
        rng = self.rng
        s = self.surface()
        size = scale * rng.uniform(0.12, 0.5)
        what = rng.choice(["box", "box", "sphere", "cylinder", "cone", "stack", "table", "vase", "carving", "carving"])
        if what == "box":
            half = [size * rng.uniform(0.4, 1.2) for _ in range(3)]
            s.box([x, y + half[1], z], half, rng.uniform(0, math.pi))
        elif what == "sphere":
            s.sphere([x, y + size * 0.7, z], size * 0.7)
        elif what == "cylinder":
            s.cylinder([x, y, z], size * 0.5, size * rng.uniform(0.8, 3))
        elif what == "cone":
            s.cylinder([x, y, z], size * 0.8, size * 2, 0.02)
        elif what == "carving":
            half, turn = size * 1.2, rng.uniform(0, 6.28)
            along = [math.cos(turn), 0, -math.sin(turn)]
            out = cross(along, [0, 1, 0])
            s.box([x, y + half, z], [half, half, 0.1 * half], turn)
            for side in (1, -1):
                s.relief([x + side * out[0] * (0.1 * half + 0.02), y + half, z + side * out[2] * (0.1 * half + 0.02)], [side * a for a in along], [0, 1, 0], 2 * half, rng)
        elif what == "stack":
            for i in range(4):
                s.box([x, y + size * (0.15 + 0.3 * i), z], [size * (1 - 0.15 * i), size * 0.14, size * 0.7], rng.uniform(0, 0.6))
        elif what == "table":
            h = scale * rng.uniform(0.4, 0.8)
            s.box([x, y + h, z], [size * 1.6, 0.025, size])
            for a in (-1, 1):
                for b in (-1, 1):
                    s.box([x + a * size * 1.5, y + h / 2 - 0.02, z + b * size * 0.9], [0.025, h / 2, 0.025])
            if rng.random() < 0.7:
                self.surface().sphere([x, y + h + 0.025 + size * 0.3, z], size * 0.3)
        else:
            turns = [(size * (0.35 + 0.2 * math.sin(4.5 * t / 16)), size * 2 * t / 16, 1, 0.1) for t in range(17)]
            s.turned([x, y, z], turns)
        self.solids.append(([x, z], size * 1.7))

    def rect_light(self, center, down, width, height, nits):
        """`down` is the direction it shines in."""
        z = [-v for v in unit(down)]
        x = unit(cross([0, 1, 0] if abs(z[1]) < 0.9 else [0, 0, 1], z))
        y = cross(z, x)
        self.lights.append(("RectLight", dict(intensity=nits, color=self.warm(), width=width, height=height), [x, y, z, center]))

    def warm(self):
        t = self.rng.uniform(-0.3, 0.5)
        return [1.0, 1.0 - 0.45 * max(t, 0) - 0.1 * max(-t, 0), 1.0 - 0.8 * max(t, 0)]

    def sun(self, low, high):
        rng = self.rng
        elevation, azimuth = math.radians(rng.uniform(low, high)), rng.uniform(0, 2 * math.pi)
        z = [math.cos(elevation) * math.cos(azimuth), math.sin(elevation), math.cos(elevation) * math.sin(azimuth)]
        x = unit(cross([0, 1, 0], z))
        self.lights.append(("DistantLight", dict(intensity=rng.uniform(3e4, 1.2e5) * 10, color=self.warm(), angle=rng.choice([0.53, 0.53, 2.0])), [x, cross(z, x), z, [0, 0, 0]]))

    def sky(self):
        s = self.rng.uniform(1000, 6000)
        self.lights.append(("DomeLight", dict(intensity=s, color=[0.6, 0.78, 1.0]), None))

    def room(self):
        rng = self.rng
        w, h, d = rng.uniform(1.2, 3.5), rng.uniform(2.3, 3.5), rng.uniform(1.5, 6)
        opening = self.kind == "window"
        floor = self.surface("opaque")
        if rng.random() < 0.5:
            other = self.surface("opaque")
            n, m = int(2 * w), int(2 * d)
            for i in range(n):
                for j in range(m):
                    x0, x1, z0, z1 = -w + 2 * w * i / n, -w + 2 * w * (i + 1) / n, -d + 2 * d * j / m, -d + 2 * d * (j + 1) / m
                    (floor if (i + j) % 2 else other).quad([x0, 0, z0], [x0, 0, z1], [x1, 0, z1], [x1, 0, z0])
        else:
            floor.quad([-w, 0, -d], [-w, 0, d], [w, 0, d], [w, 0, -d])
        walls = [self.surface("opaque") for _ in range(rng.choice([1, 2, 4]))]
        t = 0.1
        walls[0].box([0, h + t, 0], [w + 2 * t, t, d + 2 * t])
        walls[-1].box([0, h / 2, -d - t], [w + 2 * t, h / 2, t])
        walls[len(walls) // 2].box([0, h / 2, d + t], [w + 2 * t, h / 2, t])
        walls[-1].box([-w - t, h / 2, 0], [t, h / 2, d])
        side = walls[len(walls) // 2]
        if opening:
            count = rng.randint(1, 3)
            low, high = rng.uniform(0.0, 1.0), h - rng.uniform(0.2, 0.6)
            side.box([w + t, low / 2, 0], [t, low / 2 + 1e-3, d])
            side.box([w + t, (h + high) / 2, 0], [t, (h - high) / 2, d])
            span = 2 * d / count
            gap = span * rng.uniform(0.25, 0.7)
            edge = -d
            for i in range(count):
                middle = -d + span * (i + 0.5)
                side.box([w + t, h / 2, (edge + middle - gap / 2) / 2], [t, h / 2, (middle - gap / 2 - edge) / 2])
                edge = middle + gap / 2
            side.box([w + t, h / 2, (edge + d) / 2], [t, h / 2, (d - edge) / 2])
            self.sky()
            elevation, azimuth = math.radians(rng.uniform(15, 60)), rng.uniform(-0.9, 0.9)
            z = [math.cos(elevation) * math.cos(azimuth), math.sin(elevation), math.cos(elevation) * math.sin(azimuth)]
            x = unit(cross([0, 1, 0], z))
            self.lights.append(("DistantLight", dict(intensity=1e6, color=self.warm(), angle=0.53), [x, cross(z, x), z, [0, 0, 0]]))
        else:
            side.box([w + t, h / 2, 0], [t, h / 2, d])
        if not opening or rng.random() < 0.3:
            for _ in range(rng.choice([1, 1, 2, 4])):
                x, z = rng.uniform(-0.7, 0.7) * w, rng.uniform(-0.7, 0.7) * d
                nits = 10 ** rng.uniform(3, 4.3)
                if rng.random() < 0.6:
                    self.rect_light([x, h - 0.02, z], [0, -1, 0], rng.uniform(0.1, 1.5), rng.uniform(0.1, 1.5), nits)
                else:
                    r = rng.uniform(0.03, 0.15)
                    self.lights.append(("SphereLight", dict(intensity=nits * 5, color=self.warm(), radius=r), [[1, 0, 0], [0, 1, 0], [0, 0, 1], [x, rng.uniform(1, h - 0.3), z]]))
        for _ in range(rng.randint(0, 5)):
            x, z = rng.uniform(-0.8, 0.8) * w, rng.uniform(-0.8, 0.8) * d
            if rng.random() < 0.5:
                r = rng.uniform(0.08, 0.25)
                self.surface("opaque").cylinder([x, 0, z], r, h)
                self.solids.append(([x, z], r + 0.2))
            else:
                self.surface("opaque").box([x, h / 2, z], [rng.uniform(0.3, 1), h / 2, 0.06], rng.uniform(0, 3))
                self.solids.append(([x, z], 1.1))
        for _ in range(rng.randint(4, 16)):
            self.thing(rng.uniform(-0.85, 0.85) * w, rng.uniform(-0.85, 0.85) * d)
        self.look(w * 0.85, d * 0.85, 0.5, min(h - 0.3, 2.0))

    def ground(self, size):
        self.surface("opaque").quad([-size, 0, -size], [-size, 0, size], [size, 0, size], [size, 0, -size])

    def yard(self):
        rng = self.rng
        self.ground(60)
        self.sky()
        self.sun(8, 70)
        for _ in range(rng.randint(3, 10)):
            a, r = rng.uniform(0, 2 * math.pi), rng.uniform(5, 18)
            half = [rng.uniform(0.3, 3), rng.uniform(1, 4), rng.uniform(0.3, 3)]
            x, z = r * math.cos(a), r * math.sin(a)
            self.surface("opaque").box([x, half[1], z], half, rng.uniform(0, 3))
            self.solids.append(([x, z], 1.5 * max(half[0], half[2])))
        for _ in range(rng.randint(8, 30)):
            self.thing(rng.uniform(-6, 6), rng.uniform(-6, 6), scale=rng.choice([1, 1, 2, 3]))
        self.look(6, 6, 0.4, 2.2)

    def garden(self):
        rng = self.rng
        self.ground(40)
        self.sky()
        self.sun(12, 65)
        for _ in range(rng.randint(1, 3)):
            grass = Shape()
            color = [rng.uniform(0.05, 0.2), rng.uniform(0.15, 0.35), rng.uniform(0.02, 0.08)]
            self.shapes.append((grass, dict(LEAF, base_color=color, subsurface_color=color)))
            tall = rng.uniform(0.08, 0.5)
            for _ in range(9000):
                x, z = rng.gauss(0, 2.5), rng.gauss(0, 2.5)
                a = rng.uniform(0, 2 * math.pi)
                along = unit([rng.gauss(0, 0.35), 1, rng.gauss(0, 0.35)])
                across = unit(cross(along, [math.cos(a), 0, math.sin(a)]))
                grass.leaf([x, 0, z], along, across, tall * rng.uniform(0.5, 1.2), 0.006 + 0.01 * tall)
        for _ in range(rng.randint(2, 6)):
            x, z = rng.uniform(-6, 6), rng.uniform(-6, 6)
            height, spread = rng.uniform(1, 5), rng.uniform(0.5, 1.6)
            trunk = self.surface("opaque")
            trunk.cylinder([x, 0, z], 0.05 * height, height, 0.02 * height)
            self.solids.append(([x, z], 0.3))
            leaves = Shape()
            color = [rng.uniform(0.05, 0.3), rng.uniform(0.12, 0.4), rng.uniform(0.02, 0.1)]
            self.shapes.append((leaves, dict(LEAF, base_color=color, subsurface_color=color)))
            size = rng.uniform(0.04, 0.12)
            for _ in range(int(6000 * spread)):
                d = unit([rng.gauss(0, 1) for _ in range(3)])
                r = spread * rng.random() ** 0.4
                at = [x + d[0] * r, height + d[1] * r * 0.8, z + d[2] * r]
                along = unit([rng.gauss(0, 1), rng.gauss(-0.3, 0.6), rng.gauss(0, 1)])
                across = unit(cross(along, unit([rng.gauss(0, 1) for _ in range(3)])))
                leaves.leaf(at, along, across, size * rng.uniform(0.7, 1.4), size * 0.3)
        for _ in range(rng.randint(2, 10)):
            self.thing(rng.uniform(-5, 5), rng.uniform(-5, 5))
        self.look(5, 5, 0.3, 1.9)

    def look(self, w, d, low, high):
        rng = self.rng

        def crowd(eye, z, focal):
            """How much a camera sees: things in its view, less for one that hides the rest."""
            n = 0
            for c, r in self.solids:
                to = [c[0] - eye[0], c[1] - eye[2]]
                far = math.hypot(*to)
                ahead = -(to[0] * z[0] + to[1] * z[2])
                if ahead > 0 and abs(to[0] * z[2] - to[1] * z[0]) < ahead * 0.64 / focal:
                    n += 1 if r < 0.3 * far * 0.64 / focal else -2
            return n + rng.random()

        for _ in range(CAMERAS):
            views = []
            while len(views) < 12:
                eye = [rng.uniform(-w, w), rng.uniform(low, high), rng.uniform(-d, d)]
                if any(math.hypot(eye[0] - c[0], eye[2] - c[1]) < r + 0.25 for c, r in self.solids) and rng.random() < 0.98:
                    continue
                at = [rng.uniform(-0.6, 0.6) * w, rng.uniform(0.2, 0.7) * high, rng.uniform(-0.6, 0.6) * d]
                if math.dist(eye, at) < 0.4 * math.hypot(w, d):
                    continue
                z = unit(sub(eye, at))
                x = unit(cross([0, 1, 0], z))
                focal = rng.uniform(0.5, 1.3)
                views.append((crowd(eye, z, focal), ([x, cross(z, x), z, eye], focal)))
            self.cameras.append(max(views, key=lambda v: v[0])[1])

    def aim(self, m, focal):
        """Where camera `m` sees the most, from 0 to 1 across and down its picture: the middle of the
        fifth of its width with most points of most surfaces that no large thing hides."""
        x, y, z, eye = m
        cells = {}
        for i, (shape, _) in enumerate(self.shapes):
            for p in shape.points[:: max(1, len(shape.points) // 4000)]:
                to = sub(p, eye)
                ahead = -dot(to, z)
                if ahead < 0.05:
                    continue
                u = 0.5 + dot(to, x) / ahead * focal * 0.5 / 0.64
                v = 0.5 - dot(to, y) / ahead * focal * 0.5 / 0.36
                if not (0 < u < 1 and 0 < v < 1) or any(self.hides(eye, p, c, r) for c, r in self.solids if r > 1):
                    continue
                cell = cells.setdefault((int(u * 16), int(v * 9)), {})
                cell[i] = cell.get(i, 0) + 1

        def seen(i, j):
            n = {}
            for (a, b), cell in cells.items():
                if abs(a + 0.5 - i) < 1.6 and abs(b + 0.5 - j) < 1.6:
                    for shape, count in cell.items():
                        n[shape] = n.get(shape, 0) + count
            return sum(math.log2(1 + count) for count in n.values())

        i, j = max(((i / 2, j / 2) for i in range(3, 30) for j in range(3, 16)), key=lambda at: seen(*at))
        return [i / 16, j / 9]

    @staticmethod
    def hides(eye, p, c, r):
        """Whether a thing at `c` of radius `r`, seen from above, stands between `eye` and `p`."""
        dx, dz = p[0] - eye[0], p[2] - eye[2]
        long = dx * dx + dz * dz
        t = ((c[0] - eye[0]) * dx + (c[1] - eye[2]) * dz) / max(long, 1e-9)
        return 0 < t and t * math.sqrt(long) < math.sqrt(long) - r and math.hypot(eye[0] + t * dx - c[0], eye[2] + t * dz - c[1]) < 0.5 * r

    def text(self):
        def vec(v):
            return "(" + ", ".join(f"{x:.6g}" for x in v) + ")"

        def pose(m):
            rows = ", ".join("(" + ", ".join(f"{x:.6g}" for x in r) + f", {int(i == 3)})" for i, r in enumerate(m))
            return f'        matrix4d xformOp:transform = ( {rows} )\n        uniform token[] xformOpOrder = ["xformOp:transform"]\n'

        out = ['#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Y"\n)\n\ndef Xform "World" (\n    prepend apiSchemas = ["ColorSpaceAPI"]\n)\n{\n    uniform token colorSpace:name = "lin_rec709_scene"\n']
        for i, (m, focal) in enumerate(self.cameras):
            out.append(f'    def Camera "C{i}"\n    {{\n        float2 clippingRange = (0.01, 1000000)\n        float focalLength = {focal * 0.5:.4f}\n        float horizontalAperture = 0.64\n        float verticalAperture = 0.36\n{pose(m)}    }}\n')
        for i, (kind, values, m) in enumerate(self.lights):
            out.append(f'    def {kind} "L{i}"\n    {{\n')
            for k, v in values.items():
                out.append(f"        color3f inputs:color = {vec(v)}\n" if k == "color" else f"        float inputs:{k} = {v:.6g}\n")
            out.append((pose(m) if m else "") + "    }\n")
        out.append('    def Scope "Looks"\n    {\n')
        for i, (_, m) in enumerate(self.shapes):
            out.append(f'        def Material "M{i}"\n        {{\n            token outputs:mtlx:surface.connect = </World/Looks/M{i}/Surface.outputs:out>\n            def Shader "Surface"\n            {{\n                uniform token info:id = "ND_open_pbr_surface_surfaceshader"\n')
            for k, v in m.items():
                if isinstance(v, bool):
                    out.append(f"                bool inputs:{k} = {int(v)}\n")
                elif isinstance(v, list):
                    out.append(f"                color3f inputs:{k} = {vec(v)}\n")
                else:
                    out.append(f"                float inputs:{k} = {v:.4g}\n")
            out.append("                token outputs:out\n            }\n        }\n")
        out.append("    }\n")
        for i, (s, _) in enumerate(self.shapes):
            if not s.points:
                continue
            low = [min(p[a] for p in s.points) for a in range(3)]
            high = [max(p[a] for p in s.points) for a in range(3)]
            out.append(
                f'    def Mesh "S{i}" (\n        prepend apiSchemas = ["MaterialBindingAPI"]\n    )\n    {{\n        float3[] extent = [{vec(low)}, {vec(high)}]\n'
                f"        uniform bool doubleSided = 1\n        int[] faceVertexCounts = [{', '.join(['3'] * len(s.faces))}]\n"
                f"        int[] faceVertexIndices = [{', '.join(str(i) for f in s.faces for i in f)}]\n"
                f"        point3f[] points = [{', '.join(vec(p) for p in s.points)}]\n"
                f"        normal3f[] normals = [{', '.join(vec(n) for n in s.normals)}] (\n            interpolation = \"vertex\"\n        )\n"
                f'        rel material:binding = </World/Looks/M{i}>\n        uniform token subdivisionScheme = "none"\n    }}\n'
            )
        out.append("}\n")
        return "".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=pathlib.Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--plain", action="store_true", help="no glass, fuzz or film")
    a = p.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    kinds = a.kinds.split(",")
    manifest = []
    for i in range(a.count):
        s = Scene(a.seed * 100003 + i, kinds[i % len(kinds)], a.plain)
        name = f"{s.kind}-{a.seed}-{i:03}"
        (a.dir / f"{name}.usda").write_text(s.text())
        manifest.append(dict(name=name, kind=s.kind, finish=s.finish, cameras=len(s.cameras), aims=[s.aim(*c) for c in s.cameras]))
    (a.dir / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
