// Regenerates src/assets/logos/: the logos of the technologies the home page names, each fetched
// from its owner's repository at a pinned commit, checked against its hash and reduced to one
// colour. Run with `bun run logos`.
//
// Sanitizing keeps only shape elements and the attributes that draw them, so a logo holds no
// script, style, link or event handler and is safe to inline. Every fill and stroke is
// `currentColor`, so the page sets the logos' colour. Every shape ends as a path with its
// transforms applied, so a logo is cropped to what it draws and its height on the page is the
// height of its drawing. A logo made of several files sets them side by side at one height.
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { svgPathBbox } from "svg-path-bbox";
import { optimize } from "svgo";

// A logo file fetched from its owner, or one drawn here from an image the source names.
type Source = { url: string; sha256: string } | { traced: string; svg: string };

const simpleIcons = (name: string, sha256: string): Source => ({
  url: `https://raw.githubusercontent.com/simple-icons/simple-icons/e3b386971d784df2da5144b592cdda58c4fb1c75/icons/${name}.svg`,
  sha256,
});
const openpbr = (name: string, sha256: string): Source => ({
  url: `https://raw.githubusercontent.com/AcademySoftwareFoundation/OpenPBR/51b14a8afa42441881254d22a5fe807a95f35591/images/logo/${name}.svg`,
  sha256,
});

const logos: Record<string, { parts: Source[]; license: string }> = {
  vulkan: {
    parts: [
      simpleIcons("vulkan", "6d51d8848880f21bfb38b49b195053d2de8f0912a91363c973705cbd4cd564f1"),
    ],
    license: "CC0-1.0 (Simple Icons 16.40.0)",
  },
  nvidia: {
    parts: [
      simpleIcons("nvidia", "b0e4cfc12712c840d4d630c9a717200fbd09aeeadbd3faeac13bda2e2ed050b0"),
    ],
    license: "CC0-1.0 (Simple Icons 16.40.0)",
  },
  // OpenPBR publishes its symbol and its name as separate files.
  openpbr: {
    parts: [
      openpbr(
        "openpbr-logo-glyph",
        "2ece97767ff076b473e733f56466e3d3d4f3494a1f87c1e70b0e447f6f016279",
      ),
      openpbr(
        "openpbr-logo-text",
        "4ef9f4f6a5f86bf69a9e7d5f230757a68acab568aaaf1679f9f4a62021b228f3",
      ),
    ],
    license: "Apache-2.0",
  },
  // Apple publishes Metal's logo only as an image: a rounded square with an M cut through it.
  // This is that square with the M's outline, measured from the 128-pixel image, as a hole.
  metal: {
    parts: [
      {
        traced: "https://commons.wikimedia.org/wiki/File:Apple_Metal_logo,_version_2.png",
        svg: `<svg viewBox="0 0 128 128"><path fill-rule="evenodd" d="M28 0h72a28 28 0 0 1 28 28v72a28 28 0 0 1-28 28H28A28 28 0 0 1 0 100V28A28 28 0 0 1 28 0ZM25 24.5V97h11l.4-41.6L69.7 96l.8-32.9 30.9 33.7h13.8L59.5 35l-1 28.9-32.6-39.4Z"/></svg>`,
      },
    ],
    license: "public domain on Wikimedia Commons; a trademark of Apple",
  },
  gt7: {
    parts: [
      {
        url: "https://upload.wikimedia.org/wikipedia/commons/f/f9/Gran_Turismo_7_logo_%28square%29.svg",
        sha256: "f5d1b680970625bcd0c56181c477f117e136a4426c8556304e842987f6ee500a",
      },
    ],
    license: "public domain on Wikimedia Commons; a trademark of Sony Interactive Entertainment",
  },
  slang: {
    parts: [
      {
        url: "https://raw.githubusercontent.com/shader-slang/shader-slang.github.io/16ff0fcf1cc68e44a3ec556e0a661f0cd73b580d/images/logo/slang-logo.svg",
        sha256: "2a65780ebdefce55cffba6856da142ff4d8da2d9331b48bffc7a169a8adf62fa",
      },
    ],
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
  "stroke-width",
  "stroke-linecap",
  "stroke-linejoin",
  "stroke-miterlimit",
]);

const outDir = fileURLToPath(new URL("assets/logos/", import.meta.url));
mkdirSync(outDir, { recursive: true });

/** One file's drawing as untransformed paths, and the box they cover. */
async function part(from: Source): Promise<{ paths: string; box: number[] }> {
  const url = "url" in from ? from.url : from.traced;
  const source = "url" in from ? await fetchPinned(from) : from.svg;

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
              const { fill, stroke } = node.attributes;
              for (const attr of Object.keys(node.attributes)) {
                if (!geometry.has(attr) && !(node.name === "svg" && attr === "viewBox")) {
                  delete node.attributes[attr];
                }
              }
              if (fill === "none") node.attributes.fill = "none";
              if (stroke && stroke !== "none") node.attributes.stroke = "currentColor";
              else
                for (const attr of Object.keys(node.attributes)) {
                  if (attr.startsWith("stroke")) delete node.attributes[attr];
                }
            },
          },
        }),
      },
      "removeEmptyContainers",
      "collapseGroups",
    ],
  });
  const paths = data.replace(/^<svg[^>]*>/, "").replace(/<\/svg>$/, "");
  if (/<(?!path|\/path)/.test(paths) || paths.includes("transform=")) {
    throw new Error(`${url}: shapes other than untransformed paths remain`);
  }
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [path = ""] of paths.matchAll(/<path[^>]*>/g)) {
    const [x0, y0, x1, y1] = svgPathBbox(/ d="([^"]*)"/.exec(path)?.[1] ?? "");
    // A stroke reaches half its width past the path.
    const half = path.includes("stroke=")
      ? +(/stroke-width="([^"]*)"/.exec(path)?.[1] ?? 1) / 2
      : 0;
    box.splice(
      0,
      4,
      ...[
        Math.min(box[0] ?? 0, x0 - half),
        Math.min(box[1] ?? 0, y0 - half),
        Math.max(box[2] ?? 0, x1 + half),
        Math.max(box[3] ?? 0, y1 + half),
      ],
    );
  }
  return { paths, box };
}

async function fetchPinned({ url, sha256 }: { url: string; sha256: string }): Promise<string> {
  // Wikimedia refuses requests without a user agent of their own.
  const response = await fetch(url, { headers: { "User-Agent": "orr-docs-logos" } });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const source = await response.text();
  const hash = createHash("sha256").update(source).digest("hex");
  if (hash !== sha256) throw new Error(`${url}: sha256 is ${hash}, expected ${sha256}`);
  return source;
}

const round = (v: number) => +v.toFixed(3);

for (const [name, { parts, license }] of Object.entries(logos)) {
  const drawn = await Promise.all(parts.map(part));
  let svg: string;
  if (drawn.length === 1) {
    const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = drawn[0]?.box ?? [];
    svg = `<svg viewBox="${[x0, y0, x1 - x0, y1 - y0].map(round).join(" ")}">${drawn[0]?.paths}</svg>`;
  } else {
    // Each part is scaled to 100 units tall, with a quarter of that between parts.
    let x = 0;
    const groups = drawn.map(({ paths, box: [x0 = 0, y0 = 0, x1 = 0, y1 = 0] }) => {
      const scale = 100 / (y1 - y0);
      const g = `<g transform="translate(${round(x - x0 * scale)} ${round(-y0 * scale)}) scale(${round(scale)})">${paths}</g>`;
      x += (x1 - x0) * scale + 25;
      return g;
    });
    svg = `<svg viewBox="0 0 ${round(x - 25)} 100">${groups.join("")}</svg>`;
  }
  // The page names each logo, so the drawing itself is hidden from assistive technology.
  svg = svg.replace(
    "<svg ",
    '<svg aria-hidden="true" xmlns="http://www.w3.org/2000/svg" fill="currentColor" ',
  );
  const sources = parts.map((p) => ("url" in p ? p.url : `traced from ${p.traced}`)).join(", ");
  writeFileSync(join(outDir, `${name}.svg`), `<!-- ${sources} (${license}) -->\n${svg}\n`);
  console.log(`${name}: ${svg.length} bytes`);
}
