// Renders the docs' illustrations with orr itself: `bun run renders [--frames N] [NAME...]`.
// Each stage is written here as USD and rendered headless by the scene-viewer example under
// orr_atmosphere's sky, all of its images in one run, then saved as WebP in docs/renders/,
// for `bun run pictures:add` to upload.
// Rendering needs a GPU and orr's setup.

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

type Vec3 = [number, number, number];

const repo = fileURLToPath(new URL("../../", import.meta.url));
const out = fileURLToPath(new URL("../renders/", import.meta.url));

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(...a);
  return [a[0] / l, a[1] / l, a[2] / l];
};
const rad = (deg: number) => (deg * Math.PI) / 180;
/** The direction `azimuth` degrees clockwise from -Z, seen from above, and `elevation` above the ground. */
const direction = (azimuth: number, elevation: number): Vec3 => [
  Math.sin(rad(azimuth)) * Math.cos(rad(elevation)),
  Math.sin(rad(elevation)),
  -Math.cos(rad(azimuth)) * Math.cos(rad(elevation)),
];

const tuple = (v: number[]) => `(${v.map((x) => +x.toFixed(6)).join(", ")})`;

/** A row-major USD transform whose -Z axis points along `forward`, at `at`. */
function facing(forward: Vec3, at: Vec3 = [0, 0, 0]) {
  const z = normalize([-forward[0], -forward[1], -forward[2]]);
  const x = normalize(cross([0, 1, 0], z));
  const y = cross(z, x);
  return `matrix4d xformOp:transform = (${[...[x, y, z].map((r) => [...r, 0]), [...at, 1]].map(tuple).join(", ")})
        uniform token[] xformOpOrder = ["xformOp:transform"]`;
}

type Mesh = { points: Vec3[]; faces: number[][]; normals?: Vec3[] };

/** Orders every face counter-clockwise seen from outside, which USD's default orientation wants. */
function outward(mesh: Mesh, center: Vec3): Mesh {
  const faces = mesh.faces.map((f) => {
    const [a, b, c] = f.map((i) => mesh.points[i] as Vec3) as [Vec3, Vec3, Vec3];
    return dot(cross(sub(b, a), sub(c, a)), sub(a, center)) < 0 ? [...f].reverse() : f;
  });
  return { ...mesh, faces };
}

/** A flat ground 80 km across in cells that grow from 2 m at the origin to 20 km at its edge.
 * A ray leaves a triangle offset past the rounding of its coordinates, so one triangle reaching
 * 40 km would start every ray from the ground over half a meter up, inside anything resting on
 * it; near the origin these cells keep that offset to a fraction of a millimeter. */
function ground(): Mesh {
  const steps = [2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 40_000];
  const lines = [...steps.map((x) => -x).reverse(), 0, ...steps];
  const points: Vec3[] = [];
  for (const z of lines) for (const x of lines) points.push([x, 0, z]);
  const n = lines.length;
  const faces: number[][] = [];
  for (let j = 0; j + 1 < n; j++)
    for (let i = 0; i + 1 < n; i++)
      faces.push([j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1]);
  return outward({ points, faces }, [0, -1, 0]);
}

function box(center: Vec3, size: Vec3): Mesh {
  const [cx, cy, cz] = center;
  const [sx, sy, sz] = size.map((s) => s / 2) as Vec3;
  const points: Vec3[] = [];
  for (const y of [-sy, sy])
    for (const [x, z] of [
      [-sx, -sz],
      [sx, -sz],
      [sx, sz],
      [-sx, sz],
    ] as const)
      points.push([cx + x, cy + y, cz + z]);
  const faces = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
  ];
  return outward({ points, faces }, center);
}

function sphere(center: Vec3, radius: number, rings = 48, segments = 96): Mesh {
  const normals: Vec3[] = [[0, 1, 0]];
  for (let i = 1; i < rings; i++) {
    const t = (Math.PI * i) / rings;
    for (let j = 0; j < segments; j++) {
      const p = (2 * Math.PI * j) / segments;
      normals.push([Math.sin(t) * Math.cos(p), Math.cos(t), Math.sin(t) * Math.sin(p)]);
    }
  }
  normals.push([0, -1, 0]);
  const bottom = normals.length - 1;
  const at = (i: number, j: number) => 1 + (i - 1) * segments + (j % segments);
  const faces: number[][] = [];
  for (let j = 0; j < segments; j++) {
    faces.push([0, at(1, j), at(1, j + 1)]);
    for (let i = 1; i < rings - 1; i++)
      faces.push([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
    faces.push([at(rings - 1, j), bottom, at(rings - 1, j + 1)]);
  }
  const points = normals.map((n) => n.map((x, k) => (center[k] as number) + radius * x) as Vec3);
  return outward({ points, faces, normals }, center);
}

function usdMesh(name: string, material: string, mesh: Mesh) {
  const lo = [0, 1, 2].map((k) => Math.min(...mesh.points.map((p) => p[k] as number)));
  const hi = [0, 1, 2].map((k) => Math.max(...mesh.points.map((p) => p[k] as number)));
  const normals = mesh.normals
    ? `\n        normal3f[] normals = [${mesh.normals.map(tuple).join(", ")}] (interpolation = "vertex")`
    : "";
  return `    def Mesh "${name}" (prepend apiSchemas = ["MaterialBindingAPI"])
    {
        float3[] extent = [${tuple(lo)}, ${tuple(hi)}]
        int[] faceVertexCounts = [${mesh.faces.map((f) => f.length).join(", ")}]
        int[] faceVertexIndices = [${mesh.faces.flat().join(", ")}]
        rel material:binding = </World/${name}Look>${normals}
        point3f[] points = [${mesh.points.map(tuple).join(", ")}]
        uniform token subdivisionScheme = "none"
    }
    def Material "${name}Look"
    {
        token outputs:mtlx:surface.connect = </World/${name}Look/Surface.outputs:out>
        def Shader "Surface"
        {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
${material}
            token outputs:out
        }
    }`;
}

const matte = (c: Vec3, roughness = 0.6) =>
  `            color3f inputs:base_color = ${tuple(c)}\n            float inputs:specular_roughness = ${roughness}`;
const chrome = `            color3f inputs:base_color = (0.93, 0.93, 0.94)
            float inputs:base_metalness = 1
            float inputs:specular_roughness = 0.02`;

/** Wide stone blocks from 400 m to 24 km, left and right of the view, each farther one rising
 * higher, to `top` degrees above the horizon, so every layer shows over the ones in front. */
const ridges = [
  { distance: 400, azimuth: -14, top: 2 },
  { distance: 1_200, azimuth: 16, top: 3 },
  { distance: 3_000, azimuth: -6, top: 4.2 },
  { distance: 6_000, azimuth: 24, top: 5.4 },
  { distance: 12_000, azimuth: -22, top: 6.8 },
  { distance: 24_000, azimuth: 6, top: 8.5 },
];

/** A row of stone pillars under a beam, `distance` meters from the camera toward `azimuth`, which a
 * low sun behind it shines through. */
function colonnade(distance: number, azimuth: number) {
  const across = direction(azimuth + 90, 0);
  const toward = direction(azimuth, 0);
  const [half, pitch, height] = [6, 3.2, 9];
  const stone = matte([0.5, 0.47, 0.43], 0.8);
  /** A block `size` meters across, up and along the view, `x` meters along the row and `y` up. */
  const block = (name: string, x: number, y: number, size: Vec3) => {
    const place = (p: Vec3): Vec3 => [
      across[0] * (x + p[0]) + toward[0] * (distance + p[2]),
      y + p[1],
      across[2] * (x + p[0]) + toward[2] * (distance + p[2]),
    ];
    const { points, faces } = box([0, 0, 0], size);
    return usdMesh(name, stone, outward({ points: points.map(place), faces }, place([0, 0, 0])));
  };
  const pillars = Array.from({ length: 2 * half + 1 }, (_, i) =>
    block(`Pillar${i}`, (i - half) * pitch, height / 2, [1.1, height, 1.1]),
  );
  return [...pillars, block("Beam", 0, height + 0.6, [2 * half * pitch + 2, 1.2, 1.5])];
}

/** The open plain: a chrome and a plaster sphere near the camera, the ridges beyond, and `more`. */
function plain(more: string[] = []) {
  const blocks = ridges.map(({ distance: d, azimuth, top }, i) => {
    const h = d * Math.tan(rad(top));
    return usdMesh(
      `Ridge${i}`,
      matte([0.5, 0.47, 0.43], 0.8),
      box([d * Math.sin(rad(azimuth)), h / 2, -d * Math.cos(rad(azimuth))], [0.5 * d, h, 0.25 * d]),
    );
  });
  return `#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "World" (prepend apiSchemas = ["ColorSpaceAPI"])
{
    uniform token colorSpace:name = "lin_rec709_scene"
    def Camera "Camera"
    {
        float2 clippingRange = (0.05, 1000000)
        float focalLength = 0.24
        float horizontalAperture = 0.36
        float verticalAperture = 0.2025
        ${facing(direction(10, 4), [0, 1.6, 0])}
    }
    def DistantLight "Sun"
    {
        float inputs:angle = 0.53
        float inputs:intensity = 120000
        bool inputs:normalize = 1
        ${facing(direction(35, 5).map((x) => -x) as Vec3)}
    }
${usdMesh("Ground", matte([0.16, 0.15, 0.12], 0.9), ground())}
${usdMesh("Chrome", chrome, sphere([-1.4, 0.7, -9], 0.7))}
${usdMesh("Plaster", matte([0.8, 0.8, 0.78], 0.5), sphere([0.6, 0.7, -10], 0.7))}
${[...blocks, ...more].join("\n")}
}
`;
}

/** An image: the sun's elevation and azimuth in degrees (the azimuth from -Z toward +X, as
 * `direction` has it) and height fog's density per meter at the ground and falloff height. */
type Shot = { name: string; sun: [number, number]; fog?: [number, number] };

/** Stages and the images rendered from each, every image of a stage in one scene-viewer run. */
const scenes: { name: string; usd: string; shots: Shot[] }[] = [
  {
    name: "plain",
    usd: plain(),
    // The sun stands to the right of the view, low suns in frame and clear of the ridges.
    shots: [
      { name: "sky-noon", sun: [60, 150] },
      { name: "sky-afternoon", sun: [20, 60] },
      { name: "sky-golden", sun: [5, 42] },
      { name: "sky-sunset", sun: [0.5, 42] },
    ],
  },
  {
    name: "colonnade",
    usd: plain(colonnade(24, 18)),
    shots: [{ name: "sky-fog", sun: [14, 22], fog: [0.01, 40] }],
  },
];

// `--frames N` renders each image in N frames rather than scene-viewer's default, for a quick
// draft; any other arguments name the images to render.
const args = process.argv.slice(2);
const at = args.indexOf("--frames");
const frames = at >= 0 ? args.splice(at, 2)[1] : undefined;
const only = args;
const work = mkdtempSync(join(tmpdir(), "orr-renders-"));
mkdirSync(out, { recursive: true });
try {
  for (const scene of scenes) {
    const shots = scene.shots.filter((s) => !only.length || only.includes(s.name));
    if (!shots.length) continue;
    const stage = join(work, `${scene.name}.usda`);
    writeFileSync(stage, scene.usd);
    const list = join(work, `${scene.name}.shots`);
    writeFileSync(
      list,
      shots
        .map((s) =>
          [
            `${s.name}.png`,
            "--sun",
            s.sun.join(","),
            ...(s.fog ? ["--fog", s.fog.join(",")] : []),
          ].join(" "),
        )
        .join("\n"),
    );
    execFileSync(
      "cargo",
      [
        "run",
        "--release",
        "-p",
        "orr_examples",
        "--example",
        "scene-viewer",
        "--",
        stage,
        "--headless",
        "--width",
        "3200",
        "--shots",
        list,
        ...(frames ? ["--frames", frames] : []),
      ],
      { cwd: repo, stdio: "inherit" },
    );
    for (const s of shots) {
      await sharp(join(work, `${s.name}.png`))
        // Twice the size it is shown at, for smooth edges, less a rim that ray reconstruction blurs.
        .extract({ left: 16, top: 9, width: 3168, height: 1782 })
        .resize(1600, 900)
        .webp({ quality: 86 })
        .toFile(join(out, `${s.name}.webp`));
      console.log(`${s.name}.webp`);
    }
  }
} finally {
  rmSync(work, { recursive: true });
}
