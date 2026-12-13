/**
 * Copies the site's fonts from their packages into public/fonts, with one stylesheet that names
 * them there, so every page loads its fonts from the site's own /fonts path. The stylesheet also
 * carries Temml's rules for the MathML it writes (src/math.ts). Run as `bun run fonts`; dev and
 * build run it first.
 */
import { copyFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "public/fonts");

// The stylesheet names each font beside it, so it works in any version's folder (src/versions.ts).
// Inter along its optical size axis, upright and italic.
const sheets = [
  "@fontsource-variable/inter/opsz.css",
  "@fontsource-variable/inter/opsz-italic.css",
];

await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });
const css: string[] = [];
for (const sheet of sheets) {
  const path = join(root, "node_modules", sheet);
  const text = await readFile(path, "utf8");
  for (const file of text.match(/(?<=url\(\.\/files\/)[^)]+/g) ?? [])
    await copyFile(join(dirname(path), "files", file), join(out, file));
  css.push(text.replaceAll("url(./files/", "url(./"));
}
// Geist Mono along its weight axis, from Vercel's own package: only its builds carry the coding
// ligatures. It has no variable italic, so code in italics is slanted by the browser.
await copyFile(
  join(root, "node_modules/geist/dist/fonts/geist-mono/GeistMono-Variable.woff2"),
  join(out, "geist-mono-wght-normal.woff2"),
);
css.push(`@font-face {
  font-family: "Geist Mono Variable";
  font-style: normal;
  font-display: swap;
  font-weight: 100 900;
  src: url(./geist-mono-wght-normal.woff2) format("woff2-variations");
}
`);
// Noto Sans Math, a sans math font beside Inter, under the family name Temml's stylesheet asks for.
// Fontsource's one subset is the whole font, MATH table included.
await copyFile(
  join(root, "node_modules/@fontsource/noto-sans-math/files/noto-sans-math-latin-400-normal.woff2"),
  join(out, "noto-sans-math-normal.woff2"),
);
css.push(`@font-face {
  font-family: "NotoSans Math";
  font-style: normal;
  font-display: swap;
  font-weight: 400;
  src: url(./noto-sans-math-normal.woff2) format("woff2");
}
`);
// Temml's rules for its MathML in that font, without the font face it names by a file it doesn't
// ship.
const temml = await readFile(join(root, "node_modules/temml/dist/Temml-NotoSans.css"), "utf8");
const face = /@font-face\s*\{[^}]*\}/g;
if (temml.match(face)?.length !== 1) throw new Error("Temml-NotoSans.css: expected one font face");
css.push(temml.replace(face, ""));
await writeFile(join(out, "fonts.css"), css.join("\n"));
