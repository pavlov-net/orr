/**
 * Copies the site's fonts from their packages into public/fonts, with one stylesheet that names
 * them there, so every page loads its fonts from the site's own /fonts path. Run as
 * `bun run fonts`; dev and build run it first.
 */
import { copyFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "public/fonts");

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
  css.push(text.replaceAll("url(./files/", "url(/fonts/"));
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
  src: url(/fonts/geist-mono-wght-normal.woff2) format("woff2-variations");
}
`);
await writeFile(join(out, "fonts.css"), css.join("\n"));
