// What the API reference scripts, rust-api.ts and slang-api.ts, share: how a page's HTML and
// front matter are written, so both references look alike.
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { lucideIcons } from "./icons/lucide.ts";

declare global {
  interface ImportMeta {
    /** Whether this module is the script Bun runs, rather than one it imports. */
    main: boolean;
  }
}

/** Where Bazel puts the crates' APIs, as crates/BUILD.bazel has it write them. */
export const API = fileURLToPath(new URL("../../bazel-bin/crates/api/", import.meta.url));

const REPO_URL = "https://github.com/pavlov-net/orr";
/**
 * Where source links point. A release's pages link to the commit it was built from. Main's link to
 * main, and their line numbers hold too: an item that moves changes its page, which the next
 * publish (src/publish.ts) sends. A commit in every link would change every API page at each push,
 * and send them all, which would take the bucket's writes past R2's free tier.
 */
const COMMIT = (process.env.ORR_DOCS_VERSION !== "main" && process.env.GITHUB_SHA) || "main";

/** A link to line `line` of `file`, a path from the repository's root, on GitHub. */
export const sourceUrl = (file: string, line: number): string =>
  `${REPO_URL}/blob/${COMMIT}/${file.replaceAll("\\", "/")}#L${line}`;

/** Escapes text for HTML content and attribute values. */
export function esc(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/** A keyword in a signature. */
export const kw = (word: string): string => `<span class="kw">${word}</span>`;

/** A signature block. Markdown leaves a `<pre>` block's lines alone, blank ones included. */
export const block = (html: string): string => `<pre class="api-sig"><code>${html}</code></pre>`;

/** Signatures longer than this break their parameters over lines, as rustfmt does. */
export const LINE = 90;

/** The text of printed HTML, without its markup, for measuring and sorting; never output. */
export function plain(html: string): string {
  // Stripped until nothing changes, so no tag is left once entities are decoded.
  let text = html;
  for (let prev = ""; prev !== text; ) {
    prev = text;
    text = text.replace(/<[^>]*>/g, "");
  }
  return text
    .replaceAll("&lt;", "<")
    .replaceAll("&gt;", ">")
    .replaceAll("&quot;", '"')
    .replaceAll("&amp;", "&");
}

/** The first sentence of a doc comment as plain text, for lists and descriptions. */
export function summary(docs: string | null | undefined): string | undefined {
  const para = docs
    ?.split(/\n\s*\n/)[0]
    ?.replace(/\s+/g, " ")
    .trim();
  if (!para) return undefined;
  const text = para.replace(/\[([^\]]*)\](\([^)]*\)|\[[^\]]*\])?/g, "$1").replaceAll("`", "");
  const end = /\.(\s|$)/.exec(text);
  return end ? text.slice(0, end.index + 1) : text;
}

/** YAML front matter. JSON is YAML, so each value is written as JSON. */
export function frontMatter(data: Record<string, unknown>): string {
  const lines = Object.entries(data).flatMap(([k, v]) =>
    v === undefined ? [] : [`${k}: ${JSON.stringify(v)}`],
  );
  return `---\n${lines.join("\n")}\n---\n\n`;
}

/** A list of rows, which may hold HTML. */
export const list = (rows: string[]): string =>
  `<ul class="api-list">\n${rows.map((r) => `<li>${r}</li>`).join("\n")}\n</ul>`;

/** A row naming an item, with a link and the first sentence of its docs. */
export function summaryRow(url: string, name: string, docs: string | null | undefined): string {
  const text = summary(docs);
  return `<a href="${esc(url)}"><code>${esc(name)}</code></a>${text ? ` ${esc(text)}` : ""}`;
}

/** Writes each of `files`, by path under `dir`, into `dir`, after emptying it. */
export function writePages(dir: string, files: Map<string, string>): void {
  rmSync(dir, { recursive: true, force: true });
  for (const [file, text] of files) {
    mkdirSync(dirname(join(dir, file)), { recursive: true });
    writeFileSync(join(dir, file), text);
  }
}

/** The URLs of the pages written so far. */
export class Urls {
  private readonly urls = new Set<string>();

  /** Takes `url` for the page of `what`, failing when another page has it. */
  claim(url: string, what: string): void {
    // Two names that differ only in case would share a URL, and a folder on Windows and macOS.
    if (this.urls.has(url)) throw new Error(`${what}: another page already has the URL ${url}`);
    this.urls.add(url);
  }
}

/** Each of `items` with its anchor, repeats numbered as rustdoc numbers them: `x`, `x-1`. */
export function numbered<T extends { anchor: string }>(items: T[]): T[] {
  const seen = new Map<string, number>();
  return items.map((a) => {
    const n = seen.get(a.anchor) ?? 0;
    seen.set(a.anchor, n + 1);
    return n ? { ...a, anchor: `${a.anchor}-${n}` } : a;
  });
}

/** The start of a member shown in full: its source link and heading. Its declaration follows. */
export const memberStart = (anchor: string, name: string, src: string | undefined): string[] => [
  `<div class="api-member">`,
  ...(src ? [`<div class="api-src" data-pagefind-ignore>${sourceButton(src)}</div>`] : []),
  // The anchor is the heading's id, so the contents and search link to it. It holds a dot, as
  // rustdoc's anchors do, which no slug has.
  `### \`${name}\` {#${anchor}}`,
];

/** The start of a field or case: its declaration, as HTML, on a line of its own with its source
 * link. */
export const fieldStart = (anchor: string, code: string, src: string | undefined): string =>
  `<div class="api-field" id="${esc(anchor)}">\n<p class="api-decl">${src ? `<span class="api-src" data-pagefind-ignore>${sourceButton(src)}</span>` : ""}<code>${code}</code></p>`;

/** How a doc comment's lines change on a page. */
export interface DocRewrite {
  /** A code fence's opening, by its info string: the info string to write and each code line's
   * rewrite, which drops the line by returning undefined. */
  fence(info: string): { info: string; code?: (line: string) => string | undefined };
  /** A line of text, or a heading's text after its `#`s. */
  text(line: string, heading: boolean): string;
}

/** A doc comment for a page: its headings `shift` levels down under the page's own, and its
 * fences and text lines rewritten. */
export function docMarkdown(docs: string, shift: number, rewrite: DocRewrite): string {
  const out: string[] = [];
  let fence:
    | { marker: string; code?: ((line: string) => string | undefined) | undefined }
    | undefined;
  // The content indent of the list item the text is in: a fence there may be indented by it.
  let listIndent = 0;
  for (const line of docs.split("\n")) {
    if (fence) {
      const t = line.trim();
      if (t.startsWith(fence.marker) && /^[`~]+$/.test(t)) fence = undefined;
      else if (fence.code) {
        const code = fence.code(line);
        if (code !== undefined) out.push(code);
        continue;
      }
      out.push(line);
      continue;
    }
    const listItem = /^\s*([-*+]|\d+[.)])\s+/.exec(line);
    if (listItem) listIndent = listItem[0].length;
    else if (/^\S/.test(line)) listIndent = 0;
    const open = /^(\s*)(`{3,}|~{3,})(.*)$/.exec(line);
    // A backtick fence's info string can't hold a backtick: such a line is an inline code span.
    const inline = open?.[2]?.startsWith("`") && open[3]?.includes("`");
    if (open && !inline && (open[1] ?? "").length <= listIndent + 3) {
      const [, indent = "", marker = "", info = ""] = open;
      const { info: written, code } = rewrite.fence(info);
      fence = { marker, code };
      out.push(`${indent}${marker}${written}`);
      continue;
    }
    const heading = /^(#{1,6})(\s.*|)$/.exec(line);
    const text = heading ? (heading[2] ?? "") : line;
    const prefix = heading ? "#".repeat(Math.min(6, (heading[1] ?? "").length + shift)) : "";
    out.push(prefix + rewrite.text(text, heading !== null));
  }
  return out.join("\n");
}

/** A page's kind line: what it is, then a link to its counterpart in the other language's
 * reference and a button to its source. Either is left out without a URL. */
export function kindLine(
  text: string,
  [label, url]: [label: string, url: string | undefined],
  source: string | undefined,
): string {
  const as = url ? [`<a href="${esc(url)}">${label}</a>`] : [];
  if (source) as.push(sourceButton(source));
  return `<p class="api-kind">${text}${as.length ? `<span class="api-src" data-pagefind-ignore>${as.join("")}</span>` : ""}</p>`;
}

/** A link to an item's source, drawn as an icon button whose name shows on hover. */
function sourceButton(url: string): string {
  return `<a class="api-source" href="${esc(url)}" aria-label="Source" data-tooltip="Source"><svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">${lucideIcons["file-code"]}</svg></a>`;
}
