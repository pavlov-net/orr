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

/**
 * Who may keep a file, and for how long without asking again, by its path. Cloudflare's cache
 * (wrangler.jsonc) keeps only files named by their content, which never change. The rest are kept
 * by the reader alone, since a publish changes them and a release changes a page's x-robots-tag.
 */
function cacheControl(path: string): string {
  // Astro names the files in _astro/ by their content, and Pagefind its index's files.
  if (/^\/[^/]+\/(_astro\/|pagefind\/(fragment|index)\/|pagefind\/[^/]+\.pf_meta$)/.test(path))
    return "public, max-age=31536000, immutable";
  // The fonts change only with the font package, and then the pages that name them may lag a day.
  if (/^\/[^/]+\/fonts\//.test(path)) return "private, max-age=86400";
  return UNCACHED;
}

/** Kept by the reader alone, who asks again before each use. */
const UNCACHED = "private, no-cache";

/** A redirect that Cloudflare's cache doesn't keep, since its target holds the request's scheme. */
function redirect(location: URL, status: 301 | 302): Response {
  return new Response(null, {
    status,
    headers: { location: location.href, "cache-control": UNCACHED },
  });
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
    // A release's folder under the name with dashes that it was first published in, as /v0-0-2/,
    // leads to its folder.
    const dotted = folder.replaceAll("-", ".");
    if (dotted !== folder && known.releases.includes(dotted))
      return redirect(
        new URL(`/${dotted}${url.pathname.replace(/^\/[^/]*/, "")}${url.search}`, url),
        301,
      );
    if (path !== "/versions.json" && folder !== "main" && !known.releases.includes(folder))
      return redirect(new URL(`/${latest(known)}${url.pathname}${url.search}`, url), 302);

    const key = path.endsWith("/") ? `${path.slice(1)}index.html` : path.slice(1);
    let status = 200;
    const control = cacheControl(path);
    // Only the conditions a reader's cache sends, which an unchanged file answers with 304. Not for
    // the files Cloudflare's cache keeps, which a reader's condition would leave it without a body.
    const onlyIf = new Headers();
    if (control.startsWith("private"))
      for (const name of ["if-none-match", "if-modified-since"]) {
        const value = request.headers.get(name);
        if (value) onlyIf.set(name, value);
      }
    let object = await env.DOCS.get(key, { onlyIf });
    if (!object) {
      // A page asked for without its trailing slash, as /v0.1 or /main/rust/orr.
      if (!path.endsWith("/") && (await env.DOCS.head(`${key}/index.html`)))
        return redirect(new URL(`${url.pathname}/${url.search}`, url), 301);
      status = 404;
      object = await env.DOCS.get(`${folder}/404.html`);
      if (!object)
        return new Response("Not found", { status, headers: { "cache-control": UNCACHED } });
    }

    const headers = new Headers();
    object.writeHttpMetadata(headers);
    headers.set("etag", object.httpEtag);
    const sent = status === 200 ? control : UNCACHED;
    headers.set("cache-control", sent);
    // Search engines list the folder the site's own paths lead to alone. Only on the files the reader
    // alone keeps, since the tag changes with each release and none of the others is a page.
    if (sent.startsWith("private") && folder !== latest(known) && path !== "/versions.json")
      headers.set("x-robots-tag", "noindex");
    if (!("body" in object)) return new Response(null, { status: 304, headers });
    return new Response(request.method === "HEAD" ? null : object.body, { status, headers });
  },
} satisfies ExportedHandler<Env>;
