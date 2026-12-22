/**
 * Publishes the site's build in dist/ to the R2 bucket that orr.graphics serves (worker/index.ts),
 * into the folder of the version it was built as (src/versions.ts): `bun src/publish.ts main`, or
 * `bun src/publish.ts 0.2.1` for a release, which versions.json then lists. It uploads only files
 * whose content changed, pages and the search index's entry last, so neither names a file that
 * isn't there yet, then removes files the build no longer has. CI runs it with the bucket's S3 keys in R2_ACCOUNT_ID,
 * R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.
 */
import { join } from "node:path";
import { CryptoHasher, file, Glob, S3Client } from "bun";
import { folder, type Versions } from "./versions.ts";

const version = process.argv[2];
if (!version) throw new Error("usage: bun src/publish.ts <main | release version>");
const prefix = `${folder(version)}/`;
const dist = join(import.meta.dir, "../dist");

// A missing or partial build, or one for another version, would empty or overwrite the folder.
const home = file(join(dist, "index.html"));
if (!(await home.exists()) || !(await home.text()).includes(`"/${prefix}`))
  throw new Error(`dist/ holds no build for /${prefix}: build with ORR_DOCS_VERSION=${version}`);

const env = (name: string): string => {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set`);
  return value;
};
const bucket = new S3Client({
  accessKeyId: env("R2_ACCESS_KEY_ID"),
  secretAccessKey: env("R2_SECRET_ACCESS_KEY"),
  endpoint: `https://${env("R2_ACCOUNT_ID")}.r2.cloudflarestorage.com`,
  bucket: "orr-docs",
});

/** Runs `work` on each item, `width` at a time. */
async function each<T>(items: T[], work: (item: T) => Promise<unknown>, width = 32) {
  const queue = items.values();
  const worker = async () => {
    for (const item of queue) await work(item);
  };
  await Promise.all(Array.from({ length: width }, worker));
}

// The folder as it is, with each file's MD5, which R2 gives as the ETag of a file sent in one part.
const held = new Map<string, string>();
let continuationToken: string | undefined;
do {
  const page = await bucket.list({ prefix, ...(continuationToken && { continuationToken }) });
  for (const { key, eTag = "" } of page.contents ?? []) held.set(key, eTag.replaceAll('"', ""));
  continuationToken = page.isTruncated ? page.nextContinuationToken : undefined;
} while (continuationToken);

const paths = await Array.fromAsync(new Glob("**/*").scan({ cwd: dist, dot: true }));
const changed: string[] = [];
await each(paths, async (path) => {
  const md5 = new CryptoHasher("md5").update(await file(join(dist, path)).bytes()).digest("hex");
  if (held.get(prefix + path) !== md5) changed.push(path);
});
// Pages, and the search index's entry, which names the index's other files.
const last = (path: string) => path.endsWith(".html") || path === "pagefind/pagefind-entry.json";
const upload = (path: string) => {
  const local = file(join(dist, path));
  // Bun gives no charset for some text, such as the pages' Markdown copies.
  const type =
    local.type.startsWith("text/") && !local.type.includes("charset")
      ? `${local.type};charset=utf-8`
      : local.type;
  return bucket.write(prefix + path, local, { type });
};
await each(
  changed.filter((path) => !last(path)),
  upload,
);
await each(changed.filter(last), upload);
const kept = new Set(paths.map((path) => prefix + path));
const stale = [...held.keys()].filter((key) => !kept.has(key));
await each(stale, (key) => bucket.delete(key));
console.log(`${prefix}: ${changed.length} of ${paths.length} files sent, ${stale.length} removed`);

if (version !== "main") {
  const list = bucket.file("versions.json");
  const versions: Versions = (await list.exists()) ? await list.json() : { releases: [] };
  const name = folder(version);
  // 0.0.2 was first published into v0-0-2, whose paths the worker sends to the dotted folder once
  // the list names that instead.
  const dashed = name.replaceAll(".", "-");
  // Newest first, by the numbers in the folders' names: v1, v0.2, v0.0.3.
  const releases = [...new Set([...versions.releases.filter((r) => r !== dashed), name])].sort(
    (a, b) => b.localeCompare(a, "en", { numeric: true }),
  );
  await list.write(`${JSON.stringify({ releases } satisfies Versions, null, 2)}\n`, {
    type: "application/json",
  });
  console.log(`versions.json: ${releases.join(", ")}`);
}
