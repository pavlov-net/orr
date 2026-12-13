/**
 * Serves orr.graphics from the R2 bucket that CI publishes the site into (src/publish.ts): each
 * build in a folder of its own (src/versions.ts), and versions.json at the top. A path outside the
 * folders redirects to the same path in the latest release, or in main before the first release.
 */
import { latest, type Versions } from "../src/versions.ts";

interface Env {
  DOCS: R2Bucket;
}

/**
 * versions.json, read at most once a minute in each copy of the worker. The value is kept, not the
 * read's promise, since a request can't wait on I/O that another request started.
 */
let versions: { value: Versions; read: number } | undefined;

async function readVersions(env: Env): Promise<Versions> {
  if (!versions || Date.now() - versions.read > 60_000) {
    try {
      const object = await env.DOCS.get("versions.json");
      versions = { value: (await object?.json<Versions>()) ?? { releases: [] }, read: Date.now() };
    } catch (error) {
      // A failed read keeps the last list, and is tried again at the next request.
      if (!versions) throw error;
    }
  }
  return versions.value;
}

/** How long a reader may keep a file without asking again, by its path in the folder. */
function maxAge(path: string): string {
  // Astro names the files in _astro/ by their content, and Pagefind its index's files.
  if (/^\/[^/]+\/(_astro\/|pagefind\/(fragment|index)\/|pagefind\/[^/]+\.pf_meta$)/.test(path))
    return "public, max-age=31536000, immutable";
  // The fonts change only with the font package, and then the pages that name them may lag a day.
  if (/^\/[^/]+\/fonts\//.test(path)) return "public, max-age=86400";
  return "no-cache";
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
    const known = await readVersions(env);
    if (path !== "/versions.json" && folder !== "main" && !known.releases.includes(folder))
      return Response.redirect(
        new URL(`/${latest(known)}${url.pathname}${url.search}`, url).href,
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
    headers.set("cache-control", status === 200 ? maxAge(path) : "no-cache");
    // Search engines list the folder the site's own paths lead to alone.
    if (folder !== latest(known) && path !== "/versions.json")
      headers.set("x-robots-tag", "noindex");
    if (!("body" in object)) return new Response(null, { status: 304, headers });
    return new Response(request.method === "HEAD" ? null : object.body, { status, headers });
  },
} satisfies ExportedHandler<Env>;
