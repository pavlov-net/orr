// Renders the docs' illustrations with orr itself: `bun run renders [NAME...]`. Each shot is a USD
// stage written here and rendered headless by the scene-viewer example under orr_atmosphere's
// sky, then saved as WebP in src/assets/renders/. Rendering needs a GPU and orr's setup.

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";

type Vec3 = [number, number, number];

const repo = fileURLToPath(new URL("../../", import.meta.url));
const out = fileURLToPath(new URL("assets/renders/", import.meta.url));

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

/** The open plain: a pair of spheres near the camera and stone towers out to 20 km. */
function plain(sun: Vec3) {
  const towers = [80, 250, 700, 2_000, 5_000, 11_000, 20_000].map((d, i) => {
    const across = (i % 2 ? 1 : -1) * (0.1 + 0.02 * i) * d;
    const h = Math.max(30, 0.07 * d);
    return usdMesh(
      `Tower${i}`,
      matte([0.55, 0.53, 0.5]),
      box([across + 0.3 * d, h / 2, -d], [0.12 * h, h, 0.12 * h]),
    );
  });
  const ground = 40_000;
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
        ${facing(sun.map((x) => -x) as Vec3)}
    }
${usdMesh("Ground", matte([0.16, 0.15, 0.12], 0.9), {
  points: [
    [-ground, 0, ground],
    [ground, 0, ground],
    [ground, 0, -ground],
    [-ground, 0, -ground],
  ],
  faces: [[0, 1, 2, 3]],
})}
${usdMesh("Chrome", chrome, sphere([-1.4, 0.7, -9], 0.7))}
${usdMesh("Plaster", matte([0.8, 0.8, 0.78], 0.5), sphere([0.6, 0.7, -10], 0.7))}
${towers.join("\n")}
}
`;
}

type Shot = { name: string; usd: string; args?: string[] };

// The sun stands to the right of the view, low suns in frame.
const shots: Shot[] = [
  { name: "sky-noon", usd: plain(direction(150, 60)) },
  { name: "sky-afternoon", usd: plain(direction(60, 20)) },
  { name: "sky-golden", usd: plain(direction(35, 5)) },
  { name: "sky-sunset", usd: plain(direction(30, 0.5)) },
  { name: "sky-fog", usd: plain(direction(35, 5)), args: ["--fog", "0.01,40"] },
];

const only = process.argv.slice(2);
const chosen = only.length ? shots.filter((s) => only.includes(s.name)) : shots;
const work = mkdtempSync(join(tmpdir(), "orr-renders-"));
mkdirSync(out, { recursive: true });
execFileSync("cargo", ["build", "--release", "-p", "orr_examples", "--example", "scene-viewer"], {
  cwd: repo,
  stdio: "inherit",
});
for (const shot of chosen) {
  const stage = join(work, `${shot.name}.usda`);
  const png = join(work, `${shot.name}.png`);
  writeFileSync(stage, shot.usd);
  execFileSync(
    join(repo, "target/release/examples/scene-viewer"),
    [stage, "--headless", "--width", "1600", "--out", png, ...(shot.args ?? [])],
    { cwd: repo, stdio: "inherit" },
  );
  await sharp(png)
    .webp({ quality: 86 })
    .toFile(join(out, `${shot.name}.webp`));
  console.log(`${shot.name}.webp`);
}
