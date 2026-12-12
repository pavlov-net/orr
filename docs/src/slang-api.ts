// Writes the Slang API reference as site pages: one per crate with a Slang API, per module it
// exports and per type, into src/content/docs/slang/. `bun run build` runs it first.
//
// `cargo run -p xtask -- slang-api` reads the API: each crate's `src/lib.slang` and the modules
// it exports, loaded with Slang as the crate's build loads them, and the public declarations in
// each with their doc comments and declarations as the source writes them. It stops when a
// module or declaration has no doc, so this script does too.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import {
  block,
  esc,
  fieldStart,
  frontMatter,
  kindLine,
  kw,
  LINE,
  list,
  memberStart,
  numbered,
  plain,
  docMarkdown as rewriteDoc,
  sourceUrl,
  summary,
  summaryRow,
  Urls,
  writePages,
} from "./api-pages.ts";
import { type RustIndex, rustIndex } from "./rust-api.ts";

/** The site folder the pages go under. */
const BASE = "slang";

const root = fileURLToPath(new URL("../../", import.meta.url));
const outDir = fileURLToPath(new URL(`content/docs/${BASE}/`, import.meta.url));

// ---------------------------------------------------------------------------------------------
// xtask's JSON

interface Decl {
  name: string;
  kind: string;
  line: number;
  /** Attribute lines, then the declaration on one line, up to its body. */
  declaration: string;
  body: boolean;
  doc: string | null;
  members: Decl[];
}

interface Module {
  /** The full name; a crate's `lib.slang` has the crate's. */
  name: string;
  file: string;
  doc: string | null;
  exports: string[];
  decls: Decl[];
}

function readApi(): Module[] {
  const out = join(root, "target", "slang-api.json");
  mkdirSync(dirname(out), { recursive: true });
  execFileSync(
    "cargo",
    ["run", "--locked", "--quiet", "-p", "xtask", "--", "slang-api", "--out", out],
    {
      cwd: root,
      stdio: ["ignore", "inherit", "inherit"],
    },
  );
  const api: { modules: Module[] } = JSON.parse(readFileSync(out, "utf8"));
  return api.modules;
}

// ---------------------------------------------------------------------------------------------
// Where each declaration's docs are

/** Kinds that get a page of their own, by the name a page calls them. */
const TYPE_KINDS: Record<string, string> = {
  struct: "Struct",
  class: "Class",
  interface: "Interface",
  enum: "Enum",
};

/** What a module's page lists in each section, and each kind's anchor prefix there. */
const MODULE_SECTIONS: [string, string, string][] = [
  ["Interfaces", "interface", ""],
  ["Structs", "struct", ""],
  ["Classes", "class", ""],
  ["Enums", "enum", ""],
  ["Type aliases", "typealias", "type"],
  ["Functions", "function", "fn"],
  ["Constants", "constant", "const"],
  ["Variables", "variable", "var"],
];

/** What a type's page lists in each section, and each kind's anchor prefix there. */
const TYPE_SECTIONS: [string, string, string][] = [
  ["Cases", "case", "case"],
  ["Fields", "field", "field"],
  ["Associated types", "associatedtype", "type"],
  ["Constants", "constant", "const"],
  ["Variables", "variable", "var"],
  ["Initializers", "init", "init"],
  ["Properties", "property", "property"],
  ["Subscripts", "subscript", "subscript"],
  ["Methods", "function", "method"],
];

/** Sidebar badges, for the kinds a reader may not expect from a name. */
const BADGES: Record<string, { text: string; variant: string }> = {
  interface: { text: "interface", variant: "tip" },
  enum: { text: "enum", variant: "note" },
};

/** Words a declaration shows as keywords. */
const KEYWORDS = new Set([
  "public",
  "internal",
  "private",
  "static",
  "const",
  "extern",
  "export",
  "struct",
  "class",
  "interface",
  "enum",
  "typealias",
  "typedef",
  "extension",
  "namespace",
  "property",
  "associatedtype",
  "__init",
  "__subscript",
  "in",
  "out",
  "inout",
  "let",
  "var",
  "where",
  "uniform",
  "groupshared",
  "override",
  "get",
  "set",
  "This",
  "register",
  "nointerpolation",
  "noperspective",
  "centroid",
]);

/** A declaration with a URL: a page, or an anchor on its module's or type's page. */
interface Target {
  decl: Decl;
  module: Module;
  url: string;
}

interface TypePage {
  decl: Decl;
  module: Module;
  url: string;
  /** The generic parameters of the type, which its members' declarations name. */
  params: string[];
}

const crateOf = (module: string): string => module.split(".")[0] ?? module;

/** The folder of a module's pages, under BASE. Starlight lowercases the files it serves. */
const moduleDir = (name: string): string => name.replaceAll(".", "/").toLowerCase();

/** A module's page URL, and with a type's name, the type's. */
const pageUrl = (module: string, type?: string): string =>
  `/${BASE}/${moduleDir(module)}/${type ? `${type.toLowerCase()}/` : ""}`;

/** Each Slang module's and type's URL by its full name, for links from the Rust pages. */
export const slangIndex = (): Map<string, string> => new Model(readApi()).index();

class Model {
  readonly modules = new Map<string, Module>();
  /** The Rust pages, for links to them. */
  rust: RustIndex = { paths: new Map(), slang: new Map() };
  /** Rust paths the docs name that no Rust page has. */
  readonly unlinked = new Set<string>();
  readonly types: TypePage[] = [];
  /** Each declaration's anchor on its module's or type's page. */
  readonly anchors = new Map<Decl, string>();
  /** Each top-level declaration by its name, for links by name. */
  private readonly byName = new Map<string, Target[]>();
  /** Each type's members by name, for `Type.member` links. */
  private readonly members = new Map<Decl, Map<string, string>>();
  private readonly urls = new Urls();

  constructor(modules: Module[]) {
    for (const m of modules) this.modules.set(m.name, m);
    for (const m of modules) {
      const url = pageUrl(m.name);
      this.urls.claim(url, m.name);
      const anchors = anchorMap(
        m.decls.flatMap((d) => {
          const prefix = MODULE_SECTIONS.find(([, kind]) => kind === d.kind)?.[2];
          if (prefix === undefined) {
            throw new Error(`${m.name}: ${d.name} is a ${d.kind}, which the pages don't show`);
          }
          return prefix ? [{ decl: d, anchor: `${prefix}.${d.name}` }] : [];
        }),
      );
      for (const d of m.decls) {
        const type = TYPE_KINDS[d.kind] !== undefined;
        // A type named `index` would take its module's page.
        if (type && d.name.toLowerCase() === "index") {
          throw new Error(`${m.name}.${d.name}: the pages can't hold a type named index`);
        }
        const page = type ? pageUrl(m.name, d.name) : undefined;
        if (page) {
          this.urls.claim(page, `${m.name}.${d.name}`);
          const typeAnchors = anchorMap(
            d.members.map((member) => {
              const prefix = TYPE_SECTIONS.find(([, kind]) => kind === member.kind)?.[2];
              if (!prefix) {
                throw new Error(
                  `${m.name}.${d.name}: ${member.name} is a ${member.kind}, which the pages don't show`,
                );
              }
              return { decl: member, anchor: `${prefix}${member.name ? `.${member.name}` : ""}` };
            }),
          );
          const byMember = new Map<string, string>();
          for (const [member, anchor] of typeAnchors) {
            this.anchors.set(member, anchor);
            if (member.name && !byMember.has(member.name))
              byMember.set(member.name, `${page}#${anchor}`);
          }
          this.members.set(d, byMember);
          this.types.push({ decl: d, module: m, url: page, params: genericParams(d) });
        }
        const anchor = anchors.get(d);
        if (anchor) this.anchors.set(d, anchor);
        const target = { decl: d, module: m, url: page ?? `${url}#${anchor}` };
        const list = this.byName.get(d.name);
        // An overload's links go to the first.
        if (!list) this.byName.set(d.name, [target]);
        else if (!list.some((t) => t.module === m)) list.push(target);
      }
    }
  }

  /**
   * The URL of what `name` names in `module`: a declaration of the module, else the one
   * declaration of that name in the module's crate or in the whole API. `Type.member` names a
   * member of a type.
   */
  resolve(name: string, module: Module, types = false): string | undefined {
    const dot = name.indexOf(".");
    if (dot >= 0) {
      const type = this.find(name.slice(0, dot), module);
      return type && this.members.get(type.decl)?.get(name.slice(dot + 1));
    }
    const t = this.find(name, module);
    if (
      !t ||
      (types &&
        TYPE_KINDS[t.decl.kind] === undefined &&
        t.decl.kind !== "typealias" &&
        t.decl.kind !== "constant")
    ) {
      return undefined;
    }
    return t.url;
  }

  private find(name: string, module: Module): Target | undefined {
    const list = this.byName.get(name) ?? [];
    const pick = (ts: Target[]) => (ts.length === 1 ? ts[0] : undefined);
    return (
      list.find((t) => t.module === module) ??
      pick(list.filter((t) => crateOf(t.module.name) === crateOf(module.name))) ??
      pick(list)
    );
  }

  index(): Map<string, string> {
    const out = new Map<string, string>();
    for (const m of this.modules.values()) out.set(m.name, pageUrl(m.name));
    for (const t of this.types) out.set(`${t.module.name}.${t.decl.name}`, t.url);
    return out;
  }

  /**
   * The Rust page of `path`, as a Slang doc names it in `module`: the one item whose path ends
   * with it, as written, in the crate it names, or else in the module's crate and then in any.
   * Only modules may be left out of its front.
   */
  rustUrl(path: string, module: Module): string | undefined {
    const { paths } = this.rust;
    const exact = paths.get(path);
    if (exact) return exact;
    const [first = "", ...rest] = path.split("::");
    const find = (within: string, tail: string) => {
      const urls = new Set<string>();
      for (const [p, url] of paths) if (p.startsWith(within) && p.endsWith(tail)) urls.add(url);
      return urls.size === 1 ? [...urls][0] : undefined;
    };
    if (paths.has(first)) return find(`${first}::`, `::${rest.join("::")}`);
    return find(`${crateOf(module.name)}::`, `::${path}`) ?? find("", `::${path}`);
  }

  /** A member's anchor on its type's page, for links from that page. */
  memberUrl(type: Decl, name: string): string | undefined {
    return this.members.get(type)?.get(name);
  }
}

/** Each declaration's anchor, repeats numbered. */
const anchorMap = (items: { decl: Decl; anchor: string }[]): Map<Decl, string> =>
  new Map(numbered(items).map((a) => [a.decl, a.anchor]));

// ---------------------------------------------------------------------------------------------
// Declarations

/** A declaration's tokens: identifiers, runs of spaces and single other characters. */
const tokens = (text: string): string[] => text.match(/[A-Za-z_][A-Za-z0-9_]*|\s+|./g) ?? [];

/** The index of the token that names `d` in its declaration's last line, its keyword if it has no name. */
function nameAt(d: Decl, toks: string[]): number {
  // An operator's name is `operator` and its symbol, two tokens.
  const want = /^operator\W/.test(d.name)
    ? "operator"
    : d.name || { init: "__init", subscript: "__subscript" }[d.kind];
  const at = toks.indexOf(want ?? "");
  if (at < 0) throw new Error(`no ${want} in the declaration ${d.declaration}`);
  return at;
}

/**
 * The parts of `toks` from `open`, a `(` or `<`, to its match, split at their top-level commas,
 * and the index of each part's end: its comma or the closing bracket.
 */
function bracketed(toks: string[], open: number): { parts: string[][]; ends: number[] } {
  const parts: string[][] = [[]];
  const ends: number[] = [];
  let depth = 0;
  for (let i = open; i < toks.length; i++) {
    const t = toks[i] ?? "";
    if (t === "(" || t === "<" || t === "[") depth++;
    else if (t === ")" || t === ">" || t === "]") depth--;
    if (depth === 0 || (depth === 1 && t === ",")) ends.push(i);
    if (depth === 0) break;
    if (i === open) continue;
    if (depth === 1 && t === ",") parts.push([]);
    else parts.at(-1)?.push(t);
  }
  const kept = parts.flatMap((p, i) => (p.some((t) => t.trim()) ? [i] : []));
  return { parts: kept.map((i) => parts[i] ?? []), ends: kept.map((i) => ends[i] ?? toks.length) };
}

const isIdent = (t: string): boolean => /^[A-Za-z_]/.test(t);

/** The generic parameters a declaration introduces after its name: `T` of `<T : I, let N : int>`. */
function genericParams(d: Decl): string[] {
  const toks = tokens(lastLine(d.declaration));
  const at = nameAt(d, toks);
  const open = toks.findIndex((t, i) => i > at && t.trim() !== "");
  if (toks[open] !== "<") return [];
  return bracketed(toks, open).parts.flatMap((p) =>
    p
      .filter(isIdent)
      .filter((t) => t !== "let")
      .slice(0, 1),
  );
}

/** The names of a function's parameters, which its doc names in code spans. */
function parameters(d: Decl): string[] {
  const toks = tokens(lastLine(d.declaration));
  const open = toks.indexOf("(", nameAt(d, toks));
  if (open < 0) return [];
  return bracketed(toks, open).parts.flatMap((p) => {
    const eq = p.indexOf("=");
    const decl = eq < 0 ? p : p.slice(0, eq);
    const bracket = decl.indexOf("[");
    return (bracket < 0 ? decl : decl.slice(0, bracket)).filter(isIdent).slice(-1);
  });
}

const lastLine = (text: string): string => text.split("\n").at(-1) ?? "";

/** The kinds of declaration whose name is a type's. */
const TYPE_DECLS = new Set(["struct", "interface", "typealias"]);

/**
 * The indices of the tokens in a declaration's head that name a type, where Slang's tree-sitter
 * grammar puts a type (Zed's `@type` and `@type.builtin`): a name before another name, `*` or
 * `<` (`float4 x`, `Ptr<T>`), every name in type arguments but the value a `let` parameter
 * names, and the names after `:`, `->` and `where`, or a type alias's `=`. `::` scopes a name and
 * marks nothing. A default value after any other `=` is an expression, with no types, up to its
 * `,` or `)`. A type's own name is one too; `at` is the token that names the declaration.
 */
function typeTokens(toks: string[], at: number, kind: string): Set<number> {
  const types = new Set<number>();
  const sig = toks.flatMap((t, i) => (t.trim() ? [i] : []));
  const tok = (k: number): string => toks[sig[k] ?? -1] ?? "";
  // The values `let` parameters name, which type arguments pass as values.
  const values = new Set(sig.flatMap((i, k) => (tok(k - 1) === "let" ? [toks[i]] : [])));
  let angle = 0;
  let paren = 0;
  // Whether names are types until the list they're in ends: after `:`, `->`, `where` or a type
  // alias's `=`.
  let typed = false;
  // The parenthesis depth of the default value being read, or -1 outside one.
  let value = -1;
  for (let k = 0; k < sig.length; k++) {
    const i = sig[k] ?? 0;
    const t = tok(k);
    if (value >= 0) {
      if (t === "(") paren++;
      else if (t === ")" && paren-- === value) value = -1;
      else if (t === "," && paren === value) value = -1;
      if (value < 0) typed = false;
      continue;
    }
    if (t === "-" && tok(k + 1) === ">") {
      typed = true;
      k++;
    } else if (t === ":" && tok(k + 1) === ":") k++;
    else if (t === "<") angle++;
    else if (t === ">") angle = Math.max(0, angle - 1);
    else if (t === "(") {
      paren++;
      typed = false;
    } else if (t === ")") paren--;
    else if (t === ":" || t === "where") typed = true;
    else if (t === "{" || t === ";") typed = false;
    else if (t === "," && paren > 0 && angle === 0) typed = false;
    else if (t === "=") {
      if (kind === "typealias" && angle === 0 && paren === 0) typed = true;
      else if (angle === 0) value = paren;
    } else if (isIdent(t) && !KEYWORDS.has(t) && !values.has(t)) {
      const next = tok(k + 1);
      if (i === at) {
        if (TYPE_DECLS.has(kind)) types.add(i);
      } else if (
        typed ||
        angle > 0 ||
        (isIdent(next) && !KEYWORDS.has(next)) ||
        next === "*" ||
        next === "<"
      ) {
        types.add(i);
      }
    }
  }
  return types;
}

/**
 * A declaration as HTML: attribute lines dimmed, keywords marked, its name bold when it's a
 * function, the types and constants it names linked, and the types it can't link marked. A function longer than LINE puts each
 * parameter on its own line.
 */
function declarationHtml(d: Decl, model: Model, module: Module, params: string[]): string {
  const lines = d.declaration.split("\n");
  const head = lines.pop() ?? "";
  const own = new Set([...params, ...genericParams(d)]);
  const toks = tokens(head);
  const at = nameAt(d, toks);
  const types = typeTokens(toks, at, d.kind);
  const html = toks.map((t, i) => {
    if (i === at && (d.kind === "function" || d.kind === "init" || d.kind === "subscript")) {
      return `<span class="fn">${esc(t)}</span>`;
    }
    if (KEYWORDS.has(t)) return kw(t);
    if (i !== at && isIdent(t) && !own.has(t)) {
      const url = model.resolve(t, module, true);
      if (url) return `<a href="${esc(url)}">${esc(t)}</a>`;
    }
    return types.has(i) ? `<span class="ty">${esc(t)}</span>` : esc(t);
  });
  let text = html.join("");
  const open = toks.indexOf("(", at);
  if (open >= 0 && plain(text).length > LINE && d.kind !== "constant" && d.kind !== "field") {
    const { ends } = bracketed(toks, open);
    const close = ends.at(-1) ?? toks.length;
    const piece = (from: number, to: number) => html.slice(from, to).join("");
    if (ends.length > 1) {
      const spans = ends.map((end, i) => `    ${piece((ends[i - 1] ?? open) + 1, end).trim()}`);
      text = `${piece(0, open + 1)}\n${spans.join(",\n")}\n${piece(close, toks.length)}`;
    }
  }
  return lines.map((l) => `<span class="attr">${esc(l)}</span>\n`).join("") + text;
}

// ---------------------------------------------------------------------------------------------
// Doc comments

/**
 * A doc comment for the site: code spans that name a declaration link to it, a member of
 * `type` or a declaration `module` sees, unless it names one of `own`, the function's
 * parameters; headings move `shift` levels down under the page's own.
 */
function docMarkdown(
  doc: string,
  model: Model,
  module: Module,
  type: Decl | undefined,
  own: Set<string>,
  shift: number,
): string {
  const link = (name: string): string | undefined => {
    if (own.has(name)) return undefined;
    return (type && model.memberUrl(type, name)) ?? model.resolve(name, module);
  };
  return rewriteDoc(doc, shift, {
    // A bare fence in a Slang doc holds Slang.
    fence: (info) => ({ info: info || "slang" }),
    text: (line) =>
      line
        .replace(
          /(?<![[`])`([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)`(?![\]`])/g,
          (span, name: string) => {
            const url = link(name);
            return url ? `[${span}](${url})` : span;
          },
        )
        // A Rust path, as `orr_pack::PatchParam::basis`, links to its Rust page.
        .replace(
          /(?<![[`])`([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)`(?![\]`])/g,
          (span, path: string) => {
            const url = model.rustUrl(path, module);
            if (!url) model.unlinked.add(`${module.name}: ${span}`);
            return url ? `[${span}](${url})` : span;
          },
        ),
  });
}

// ---------------------------------------------------------------------------------------------
// Pages

/** A link to a line of a file on GitHub. */
const source = (file: string, line: number): string => sourceUrl(relative(root, file), line);

/** The modules a crate's `lib.slang` exports, through the modules it exports in turn. */
function closure(model: Model, crate: Module): Module[] {
  const out: Module[] = [];
  const seen = new Set([crate.name]);
  const queue = [...crate.exports];
  for (let name = queue.shift(); name; name = queue.shift()) {
    if (seen.has(name)) continue;
    seen.add(name);
    const m = model.modules.get(name);
    if (!m) throw new Error(`${crate.name} exports ${name}, which the API doesn't hold`);
    out.push(m);
    queue.push(...m.exports);
  }
  return out.sort((a, b) => a.name.localeCompare(b.name));
}

/** Writes the Markdown of one page: HTML blocks for declarations, the doc comments as written. */
class PageWriter {
  readonly out: string[] = [];

  constructor(
    private readonly model: Model,
    private readonly module: Module,
    private readonly type?: TypePage,
  ) {}

  private docs(d: { doc: string | null }, shift: number, own: string[] = []): void {
    if (d.doc) {
      this.out.push(
        docMarkdown(d.doc, this.model, this.module, this.type?.decl, new Set(own), shift),
      );
    }
  }

  /** A function, constant or other member shown in full: a heading, its declaration and docs. */
  private member(d: Decl, anchor: string, params: string[]): void {
    this.out.push(
      ...memberStart(
        anchor,
        d.name || (lastLine(d.declaration).split("(")[0]?.trim() ?? ""),
        source(this.module.file, d.line),
      ),
      block(declarationHtml(d, this.model, this.module, params)),
    );
    this.docs(d, 3, parameters(d));
    this.out.push("</div>");
  }

  /** A module's page; a crate's `lib.slang` lists the modules it exports in turn too. */
  modulePage(): string {
    const m = this.module;
    const crate = this.model.modules.get(crateOf(m.name));
    const link = (x: Module) => `<a href="${esc(pageUrl(x.name))}"><code>${esc(x.name)}</code></a>`;
    const where =
      crate === m
        ? "Crate"
        : crate
          ? `Module in ${link(crate)}`
          : `Module, exported by ${[...this.model.modules.values()]
              .filter((x) => x.exports.includes(m.name))
              .map(link)
              .join(", ")}`;
    this.out.push(
      kindLine(
        where,
        ["Rust", this.model.rust.paths.get(m.name.replaceAll(".", "::"))],
        source(m.file, 1),
      ),
    );
    this.docs(m, 1);
    const modules = crate === m ? closure(this.model, m) : [];
    if (modules.length) {
      this.out.push(
        "## Modules",
        list(modules.map((x) => summaryRow(pageUrl(x.name), x.name, x.doc))),
      );
    } else if (m.exports.length) {
      this.out.push(
        "## Exports",
        list(
          m.exports.map(
            (e) =>
              `<code>${kw("__exported")} ${kw("import")} <a href="${esc(pageUrl(e))}">${esc(e)}</a>;</code>`,
          ),
        ),
      );
    }
    for (const [title, kind] of MODULE_SECTIONS) {
      const decls = m.decls.filter((d) => d.kind === kind);
      if (!decls.length) continue;
      this.out.push(`## ${title}`);
      if (TYPE_KINDS[kind] !== undefined) {
        this.out.push(
          list(decls.map((d) => summaryRow(this.model.resolve(d.name, m) ?? "", d.name, d.doc))),
        );
      } else {
        for (const d of decls) this.member(d, this.model.anchors.get(d) ?? "", []);
      }
    }
    const front = {
      title: m.name,
      description: summary(m.doc),
      sidebar: { label: "Overview", order: 0 },
    };
    return frontMatter(front) + this.out.join("\n\n");
  }

  typePage(): string {
    const t = this.type;
    if (!t) throw new Error("a type page without a type");
    const { decl, module } = t;
    this.out.push(
      kindLine(
        `${TYPE_KINDS[decl.kind]} in <a href="${esc(pageUrl(module.name))}"><code>${esc(module.name)}</code></a>`,
        // The Rust type the build generates from this struct.
        ["Rust", this.model.rust.slang.get(`${module.name}.${decl.name}`)],
        source(module.file, decl.line),
      ),
    );
    // The declaration with its fields, or an interface's with its requirements.
    const shown = decl.members.filter((x) =>
      decl.kind === "interface" ? true : x.kind === "field" || x.kind === "case",
    );
    const inner = shown.map((x) => {
      const html = declarationHtml(x, this.model, module, t.params).replaceAll("\n", "\n    ");
      return `    ${html}${x.kind === "case" ? "," : ";"}`;
    });
    this.out.push(
      block(
        `${declarationHtml(decl, this.model, module, [])}${inner.length ? `\n{\n${inner.join("\n")}\n}` : ""}`,
      ),
    );
    this.docs(decl, 1);
    const sections =
      decl.kind === "interface"
        ? [
            ["Required methods", (x: Decl) => x.kind === "function" && !x.body],
            ["Methods with a default", (x: Decl) => x.kind === "function" && x.body],
            ...TYPE_SECTIONS.filter(([, kind]) => kind !== "function").map(
              ([title, kind]) => [title, (x: Decl) => x.kind === kind] as const,
            ),
          ]
        : TYPE_SECTIONS.map(([title, kind]) => [title, (x: Decl) => x.kind === kind] as const);
    for (const [title, test] of sections) {
      const members = decl.members.filter(test as (x: Decl) => boolean);
      if (!members.length) continue;
      this.out.push(`## ${title}`);
      for (const x of members) {
        const anchor = this.model.anchors.get(x) ?? "";
        if (x.kind === "field" || x.kind === "case") this.field(x, anchor);
        else this.member(x, anchor, t.params);
      }
    }
    if (decl.kind === "interface") {
      const implementors = this.model.types.filter(
        (x) =>
          inherits(x.decl).includes(decl.name) && this.model.resolve(decl.name, x.module) === t.url,
      );
      if (implementors.length) {
        this.out.push(
          "## Implementors",
          list(
            implementors.map((x) =>
              summaryRow(x.url, `${x.module.name}.${x.decl.name}`, x.decl.doc),
            ),
          ),
        );
      }
    }
    const front = {
      title: decl.name,
      description: summary(decl.doc),
      sidebar: { order: 100, badge: BADGES[decl.kind], attrs: { class: "api-name" } },
    };
    return frontMatter(front) + this.out.join("\n\n");
  }

  /** A field or case: its declaration and docs. */
  private field(x: Decl, anchor: string): void {
    const t = this.type;
    this.out.push(
      fieldStart(
        anchor,
        declarationHtml(x, this.model, this.module, t?.params ?? []),
        source(this.module.file, x.line),
      ),
    );
    this.docs(x, 4);
    this.out.push("</div>");
  }
}

/** The names a type's declaration lists after its `:`, outside its generic parameters. */
function inherits(d: Decl): string[] {
  const toks = tokens(lastLine(d.declaration));
  let depth = 0;
  for (let i = nameAt(d, toks) + 1; i < toks.length; i++) {
    const t = toks[i];
    if (t === "<") depth++;
    else if (t === ">") depth--;
    else if (t === ":" && depth === 0) {
      const rest = toks.slice(i + 1);
      const where = rest.indexOf("where");
      return (where < 0 ? rest : rest.slice(0, where)).filter(isIdent);
    }
  }
  return [];
}

/** The page listing every crate with a Slang API. */
function cratesPage(model: Model): string {
  const crates = [...model.modules.values()].filter((m) => !m.name.includes("."));
  const front = {
    title: "Slang API",
    description: "The Slang API of each crate that has one.",
    sidebar: { label: "All crates", order: -1 },
  };
  return `${frontMatter(front)}The Slang API of each crate that has one: the modules an app's kernels see when they import the crate, as \`import orr_scene;\`, built from the same commit as this site.

## Crates

${list(crates.map((m) => summaryRow(pageUrl(m.name), m.name, m.doc)))}
`;
}

// ---------------------------------------------------------------------------------------------

// Run, not imported by rust-api.ts for its index.
if (import.meta.main) {
  const model = new Model(readApi());
  model.rust = rustIndex();
  const files = new Map<string, string>([["index.md", cratesPage(model)]]);
  for (const m of model.modules.values()) {
    files.set(`${moduleDir(m.name)}/index.md`, new PageWriter(model, m).modulePage());
  }
  for (const t of model.types) {
    const file = `${moduleDir(t.module.name)}/${t.decl.name.toLowerCase()}.md`;
    files.set(file, new PageWriter(model, t.module, t).typePage());
  }
  if (model.unlinked.size) {
    console.log(
      `Rust paths in Slang docs that no Rust page has:\n${[...model.unlinked].join("\n")}`,
    );
  }
  writePages(outDir, files);
  console.log(`Wrote ${files.size} Slang API pages to src/content/docs/${BASE}/`);
}
