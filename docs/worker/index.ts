/**
 * Serves orr.graphics from the R2 bucket that CI publishes the site into (src/publish.ts): each
 * build in a folder of its own (src/versions.ts), and versions.json at the top. A path outside the
 * folders redirects to the same path in the latest release, or in main before the first release.
 */
import type { Versions } from "../src/versions.ts";

interface Env {
  DOCS: R2Bucket;
}

/** A folder's name, as src/versions.ts gives it. */
const FOLDER = /^(main|v\d+(-\d+){0,2})$/;

/** versions.json, read at most once a minute in each copy of the worker. */
let versions: { value: Versions; read: number } | undefined;

async function readVersions(env: Env): Promise<Versions> {
  if (!versions || Date.now() - versions.read > 60_000) {
    const object = await env.DOCS.get("versions.json");
    const value = object ? await object.json<Versions>() : { latest: null, releases: [] };
    versions = { value, read: Date.now() };
  }
  return versions.value;
}

export default {
  async fetch(request, env): Promise<Response> {
    if (request.method !== "GET" && request.method !== "HEAD")
      return new Response(null, { status: 405, headers: { allow: "GET, HEAD" } });
    const url = new URL(request.url);
    let path: string;
    try {
      path = decodeURIComponent(url.pathname);
    } catch {
      return new Response("Bad path", { status: 400 });
    }
    const folder = path.split("/")[1] ?? "";
    const { latest } = await readVersions(env);
    if (path !== "/versions.json" && !FOLDER.test(folder))
      return Response.redirect(
        new URL(`/${latest ?? "main"}${url.pathname}${url.search}`, url).href,
        302,
      );

    const key = path.endsWith("/") ? `${path.slice(1)}index.html` : path.slice(1);
    let status = 200;
    // Only the conditions a reader's cache sends, which an unchanged file answers with 304.
    const onlyIf = new Headers();
    for (const name of ["if-none-match", "if-modified-since"]) {
      const value = request.headers.get(name);
      if (value) onlyIf.set(name, value);
    }
    let object = await env.DOCS.get(key, { onlyIf });
    if (!object) {
      // A page asked for without its trailing slash, as /v0-1 or /main/rust/orr.
      if (!path.endsWith("/") && (await env.DOCS.head(`${key}/index.html`)))
        return Response.redirect(new URL(`${url.pathname}/${url.search}`, url).href, 301);
      status = 404;
      object = await env.DOCS.get(`${folder}/404.html`);
      if (!object) return new Response("Not found", { status });
    }

    const headers = new Headers();
    object.writeHttpMetadata(headers);
    headers.set("etag", object.httpEtag);
    // Astro names the files in _astro/ by their content; anything else may change at any push.
    headers.set(
      "cache-control",
      status === 200 && path.includes("/_astro/")
        ? "public, max-age=31536000, immutable"
        : "no-cache",
    );
    // Search engines list the folder the site's own paths lead to alone.
    if (folder !== (latest ?? "main") && path !== "/versions.json")
      headers.set("x-robots-tag", "noindex");
    if (!("body" in object)) return new Response(null, { status: 304, headers });
    return new Response(request.method === "HEAD" ? null : object.body, { status, headers });
  },
} satisfies ExportedHandler<Env>;
