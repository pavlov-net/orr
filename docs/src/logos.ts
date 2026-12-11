// Regenerates src/assets/logos/: the logos of the technologies the home page names, each fetched
// from its owner's repository at a pinned commit, checked against its hash and reduced to one
// colour. Run with `bun run logos`.
//
// Sanitizing keeps only shape elements and the attributes that draw them, so a logo holds no
// script, style, link or event handler and is safe to inline. Every shape fills with
// `currentColor`, so the page sets the logos' colour. Every shape ends as a path with its
// transforms applied, so the view box can be cropped to the paths' bounds and the logo's height
// on the page is the height of what it draws.
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { svgPathBbox } from "svg-path-bbox";
import { optimize } from "svgo";

const simpleIcons = (name: string, sha256: string) => ({
  url: `https://raw.githubusercontent.com/simple-icons/simple-icons/e3b386971d784df2da5144b592cdda58c4fb1c75/icons/${name}.svg`,
  sha256,
  license: "CC0-1.0 (Simple Icons 16.40.0)",
});

const logos: Record<string, { url: string; sha256: string; license: string }> = {
  vulkan: simpleIcons("vulkan", "6d51d8848880f21bfb38b49b195053d2de8f0912a91363c973705cbd4cd564f1"),
  nvidia: simpleIcons("nvidia", "b0e4cfc12712c840d4d630c9a717200fbd09aeeadbd3faeac13bda2e2ed050b0"),
  openpbr: {
    url: "https://raw.githubusercontent.com/AcademySoftwareFoundation/OpenPBR/51b14a8afa42441881254d22a5fe807a95f35591/images/logo/openpbr-logo-text.svg",
    sha256: "4ef9f4f6a5f86bf69a9e7d5f230757a68acab568aaaf1679f9f4a62021b228f3",
    license: "Apache-2.0",
  },
  slang: {
    url: "https://raw.githubusercontent.com/shader-slang/shader-slang.github.io/16ff0fcf1cc68e44a3ec556e0a661f0cd73b580d/images/logo/slang-logo.svg",
    sha256: "2a65780ebdefce55cffba6856da142ff4d8da2d9331b48bffc7a169a8adf62fa",
    license: "CC-BY-4.0",
  },
};

const shapes = new Set(["svg", "g", "path", "circle", "ellipse", "rect", "polygon", "polyline"]);
const geometry = new Set([
  "d",
  "cx",
  "cy",
  "r",
  "rx",
  "ry",
  "x",
  "y",
  "width",
  "height",
  "points",
  "transform",
  "fill-rule",
  "clip-rule",
]);

const outDir = join(import.meta.dir, "assets", "logos");
mkdirSync(outDir, { recursive: true });

for (const [name, { url, sha256, license }] of Object.entries(logos)) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const source = await response.text();
  const hash = createHash("sha256").update(source).digest("hex");
  if (hash !== sha256) throw new Error(`${name}: sha256 is ${hash}, expected ${sha256}`);

  const { data } = optimize(source, {
    multipass: true,
    plugins: [
      // Resolves styles into attributes and transforms into paths first, so the allowlist below
      // drops only paint and metadata.
      "preset-default",
      "convertStyleToAttrs",
      "removeDimensions",
      { name: "convertShapeToPath", params: { convertArcs: true } },
      "moveGroupAttrsToElems",
      "convertPathData",
      {
        name: "keepShapes",
        fn: () => ({
          element: {
            enter(node, parent) {
              if (!shapes.has(node.name)) {
                parent.children = parent.children.filter((c) => c !== node);
                return;
              }
              for (const attr of Object.keys(node.attributes)) {
                if (!geometry.has(attr) && !(node.name === "svg" && attr === "viewBox")) {
                  delete node.attributes[attr];
                }
              }
              if (node.name === "svg") {
                node.attributes.xmlns = "http://www.w3.org/2000/svg";
                node.attributes.fill = "currentColor";
              }
            },
          },
        }),
      },
      "removeEmptyContainers",
      "collapseGroups",
      "mergePaths",
    ],
  });
  if (/<(?!svg|path|\/)/.test(data) || data.includes("transform=")) {
    throw new Error(`${name}: shapes other than untransformed paths remain`);
  }
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [, d] of data.matchAll(/ d="([^"]*)"/g)) {
    const [x0, y0, x1, y1] = svgPathBbox(d ?? "");
    box[0] = Math.min(box[0]!, x0);
    box[1] = Math.min(box[1]!, y0);
    box[2] = Math.max(box[2]!, x1);
    box[3] = Math.max(box[3]!, y1);
  }
  const [x0, y0, x1, y1] = box.map((v) => +v!.toFixed(3)) as [number, number, number, number];
  const svg = data.replace(
    /viewBox="[^"]*"/,
    `viewBox="${x0} ${y0} ${+(x1 - x0).toFixed(3)} ${+(y1 - y0).toFixed(3)}"`,
  );
  writeFileSync(join(outDir, `${name}.svg`), `<!-- ${url} (${license}) -->\n${svg}\n`);
  console.log(`${name}: ${svg.length} bytes, ${(x1 - x0) / (y1 - y0)} wide per unit of height`);
}
