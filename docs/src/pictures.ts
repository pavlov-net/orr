/**
 * The pictures the pages show with the Renders component. They are files of the orr_media repository,
 * so that they don't add to orr's, and src/assets/renders/NAME.json names each by its address and
 * SHA-256.
 *
 * `bun run pictures` downloads them beside their JSON files, where Astro reads them, so each
 * version's site is built with its own copies. dev and build run it first.
 *
 * `bun run pictures:add [--note TEXT] FILE...` pushes pictures to a branch of orr_media,
 * for a pull request. A picture takes its name from its file, and one that isn't WebP is converted.
 */
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, parse } from "node:path";
import { parseArgs } from "node:util";
import { $, CryptoHasher, file, Glob, write } from "bun";
import sharp from "sharp";

const repo = "pavlov-net/orr_media";
const dir = join(import.meta.dir, "assets/renders");

interface Picture {
  url: string;
  sha256: string;
  /** What the picture's caption doesn't say about how it was made. */
  note?: string;
}

const sha256 = (bytes: Uint8Array) => new CryptoHasher("sha256").update(bytes).digest("hex");

/** Downloads the picture `name` unless it's here already. Returns whether it did. */
async function download(name: string): Promise<boolean> {
  const picture: Picture = await file(join(dir, `${name}.json`)).json();
  const local = file(join(dir, `${name}.webp`));
  if ((await local.exists()) && sha256(await local.bytes()) === picture.sha256) return false;
  const response = await fetch(picture.url);
  if (!response.ok) throw new Error(`${name}: ${picture.url} answered ${response.status}`);
  const bytes = await response.bytes();
  if (sha256(bytes) !== picture.sha256)
    throw new Error(`${name}: ${picture.url} isn't the file ${name}.json names`);
  if ((await sharp(bytes).metadata()).format !== "webp")
    throw new Error(`${name}: ${picture.url} isn't a WebP picture`);
  await write(local, bytes);
  return true;
}

/** Uploads the pictures at `paths` in one commit and names each in its JSON file. */
async function add(paths: string[], note: string | undefined) {
  const pictures = await Promise.all(
    paths.map(async (path) => {
      const { name } = parse(path);
      if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(name))
        throw new Error(`${path}: name the file in lowercase letters, digits and dashes`);
      const source = await file(path).bytes();
      const image = sharp(source, { animated: true });
      const { format, exif, xmp } = await image.metadata();
      // Converting also drops what editors and cameras write about the author, place and files.
      const bytes =
        format === "webp" && !exif && !xmp
          ? source
          : new Uint8Array(await image.autoOrient().webp({ quality: 86 }).toBuffer());
      const hash = sha256(bytes);
      // Named by its content too, so that replacing a page's picture adds a file.
      return { name, bytes, hash, asset: `docs/${name}.${hash.slice(0, 16)}.webp` };
    }),
  );

  const clone = await mkdtemp(join(tmpdir(), "orr-media-"));
  try {
    // Without the pictures that are there already, which a commit doesn't need.
    await $`git clone --quiet --depth 1 --filter=blob:none --no-checkout https://github.com/${repo} ${clone}`;
    const git = async (...args: string[]) => (await $`git -C ${clone} ${args}`.text()).trim();
    for (const key of ["user.name", "user.email"])
      await git("config", key, (await $`git config ${key}`.text()).trim());
    await git("read-tree", "HEAD");
    for (const { asset, bytes } of pictures) await write(join(clone, asset), bytes);
    await git("add", ...pictures.map(({ asset }) => asset));
    if (await git("diff", "--cached", "--name-only")) {
      const names = pictures.map(({ name }) => name).join(", ");
      await git("commit", "--quiet", "--message", `Add ${names}`);
      const branch = `pictures-${(await git("rev-parse", "HEAD")).slice(0, 12)}`;
      await git("push", "--quiet", "origin", `HEAD:refs/heads/${branch}`);
      console.log(`Open a pull request: https://github.com/${repo}/compare/${branch}?expand=1`);
    }
    // GitHub keeps a pull request's commits, so the address works before the merge and after.
    const commit = await git("rev-parse", "HEAD");
    for (const { name, bytes, hash, asset } of pictures) {
      const url = `https://raw.githubusercontent.com/${repo}/${commit}/${asset}`;
      const picture: Picture = { url, sha256: hash, ...(note && { note }) };
      await write(join(dir, `${name}.webp`), bytes);
      await write(join(dir, `${name}.json`), `${JSON.stringify(picture, null, 2)}\n`);
      console.log(`${name}.json`);
    }
  } finally {
    await rm(clone, { recursive: true, force: true });
  }
}

const { values, positionals } = parseArgs({
  options: { add: { type: "boolean" }, note: { type: "string" } },
  allowPositionals: true,
});
if (values.add) {
  if (!positionals.length) throw new Error("usage: bun run pictures:add [--note TEXT] FILE...");
  await add(positionals, values.note);
} else {
  const names = await Array.fromAsync(new Glob("*.json").scan(dir));
  const downloaded = await Promise.all(names.map((json) => download(parse(json).name)));
  console.log(`${downloaded.filter(Boolean).length} of ${names.length} pictures downloaded`);
}
