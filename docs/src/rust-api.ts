// Writes the Rust API reference as site pages: one per crate, module and type of each crate that
// orr publishes, from rustdoc's JSON, into src/content/docs/rust/. `bun run build` runs it first.
//
// rustdoc JSON comes only from nightly, and its format changes between nightlies. NIGHTLY and
// FORMAT_VERSION move together: the types below are the parts of that format the pages read, and
// the script stops on any other version. Fields that later formats add are ignored, so only a
// renamed or reshaped field needs a change here.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const NIGHTLY = "nightly-2026-12-10";
const FORMAT_VERSION = 61;

const REPO_URL = "https://github.com/pavlov-net/orr";
/** Source links point at the commit CI builds the site from, so their line numbers hold. */
const COMMIT = process.env.GITHUB_SHA ?? "main";
/** The site folder the pages go under. */
const BASE = "rust";

const root = fileURLToPath(new URL("../../", import.meta.url));
const targetDir = join(root, "target", "rustdoc-json");
const outDir = fileURLToPath(new URL(`content/docs/${BASE}/`, import.meta.url));

// ---------------------------------------------------------------------------------------------
// rustdoc's JSON

type Id = number;

interface Crate {
  root: Id;
  index: Record<string, Item>;
  /** Definition paths of local and external items, which can differ from where they're public. */
  paths: Record<string, { crate_id: number; path: string[]; kind: string }>;
  external_crates: Record<string, { name: string }>;
  format_version: number;
}

/** The attributes the pages show; rustdoc writes others, which are skipped. */
type Attribute =
  | string
  | { must_use: { reason: string | null } }
  | {
      repr: {
        kind: "rust" | "c" | "transparent" | "simd";
        align: number | null;
        packed: number | null;
        int: string | null;
      };
    };

interface Item {
  id: Id;
  crate_id: number;
  name: string | null;
  span: { filename: string; begin: [number, number] } | null;
  visibility: "public" | "default" | "crate" | { restricted: unknown };
  docs: string | null;
  links: Record<string, Id>;
  attrs: Attribute[];
  deprecation: { since: string | null; note: string | null } | null;
  inner: ItemEnum;
}

/** Each item kind's body, by the key rustdoc gives it in `inner`. */
interface Inners {
  module: { items: Id[] };
  use: { source: string; name: string; id: Id | null; is_glob: boolean };
  struct: { kind: StructKind; generics: Generics; impls: Id[] };
  union: { generics: Generics; has_stripped_fields: boolean; fields: Id[]; impls: Id[] };
  struct_field: Type;
  enum: { generics: Generics; has_stripped_variants: boolean; variants: Id[]; impls: Id[] };
  variant: { kind: VariantKind; discriminant: { expr: string } | null };
  function: Function;
  trait: {
    is_auto: boolean;
    is_unsafe: boolean;
    is_dyn_compatible: boolean;
    items: Id[];
    generics: Generics;
    bounds: GenericBound[];
  };
  trait_alias: { generics: Generics; params: GenericBound[] };
  impl: Impl;
  type_alias: { type: Type; generics: Generics };
  constant: { type: Type; const: { expr: string } };
  static: { type: Type; is_mutable: boolean };
  assoc_const: { type: Type; value: string | null };
  assoc_type: { generics: Generics; bounds: GenericBound[]; type: Type | null };
  macro: string;
  proc_macro: { kind: "bang" | "attr" | "derive" };
}

/** `inner` is an object with one key naming the kind, or a bare string for kinds with no body. */
type ItemEnum = { [K in keyof Inners]: Pick<Inners, K> }[keyof Inners] | string;

type StructKind =
  | "unit"
  | { tuple: (Id | null)[] }
  | { plain: { fields: Id[]; has_stripped_fields: boolean } };
type VariantKind =
  | "plain"
  | { tuple: (Id | null)[] }
  | { struct: { fields: Id[]; has_stripped_fields: boolean } };

interface FunctionHeader {
  is_const: boolean;
  is_unsafe: boolean;
  is_async: boolean;
  /** `"Rust"`, or `{ "C": { "unwind": false } }` and the like, or `{ "Other": "..." }`. */
  abi: "Rust" | Record<string, unknown>;
}

interface FunctionSignature {
  inputs: [string, Type][];
  output: Type | null;
  is_c_variadic: boolean;
}

interface Function {
  sig: FunctionSignature;
  generics: Generics;
  header: FunctionHeader;
  has_body: boolean;
}

interface Impl {
  is_unsafe: boolean;
  generics: Generics;
  trait: Path | null;
  for: Type;
  items: Id[];
  is_negative: boolean;
  is_synthetic: boolean;
  blanket_impl: Type | null;
}

interface Generics {
  params: GenericParamDef[];
  where_predicates: WherePredicate[];
}

interface GenericParamDef {
  name: string;
  kind:
    | { lifetime: { outlives: string[] } }
    | { type: { bounds: GenericBound[]; default: Type | null; is_synthetic: boolean } }
    | { const: { type: Type; default: string | null } };
}

type WherePredicate =
  | { bound_predicate: { type: Type; bounds: GenericBound[]; generic_params: GenericParamDef[] } }
  | { lifetime_predicate: { lifetime: string; outlives: string[] } }
  | { eq_predicate: { lhs: Type; rhs: Term } };

type GenericBound =
  | {
      trait_bound: {
        trait: Path;
        generic_params: GenericParamDef[];
        modifier: "none" | "maybe" | "maybe_const";
      };
    }
  | { outlives: string }
  | { use: ({ lifetime: string } | { param: string })[] };

type Term = { type: Type } | { constant: { expr: string } };

interface Path {
  path: string;
  id: Id;
  args: GenericArgs | null;
}

type GenericArgs =
  | { angle_bracketed: { args: GenericArg[]; constraints: AssocItemConstraint[] } }
  | { parenthesized: { inputs: Type[]; output: Type | null } }
  | "return_type_notation";

type GenericArg = { lifetime: string } | { type: Type } | { const: { expr: string } } | "infer";

interface AssocItemConstraint {
  name: string;
  args: GenericArgs | null;
  binding: { equality: Term } | { constraint: GenericBound[] };
}

type Type =
  | { resolved_path: Path }
  | {
      dyn_trait: {
        traits: { trait: Path; generic_params: GenericParamDef[] }[];
        lifetime: string | null;
      };
    }
  | { generic: string }
  | { primitive: string }
  | {
      function_pointer: {
        sig: FunctionSignature;
        generic_params: GenericParamDef[];
        header: FunctionHeader;
      };
    }
  | { tuple: Type[] }
  | { slice: Type }
  | { array: { type: Type; len: string } }
  | { pat: { type: Type } }
  | { impl_trait: GenericBound[] }
  | "infer"
  | { raw_pointer: { is_mutable: boolean; type: Type } }
  | { borrowed_ref: { lifetime: string | null; is_mutable: boolean; type: Type } }
  | {
      qualified_path: {
        name: string;
        args: GenericArgs | null;
        self_type: Type;
        trait: Path | null;
      };
    };

function kindOf(item: Item): string {
  return typeof item.inner === "string" ? item.inner : (Object.keys(item.inner)[0] ?? "");
}

/** The item's body when it is of kind `kind`. */
function body<K extends keyof Inners>(item: Item, kind: K): Inners[K] | undefined {
  if (typeof item.inner === "string") return undefined;
  const inner: Partial<Inners> = item.inner;
  return inner[kind];
}

// ---------------------------------------------------------------------------------------------
// The crates, and rustdoc's run over them

interface Package {
  id: string;
  name: string;
  version: string;
  source: string | null;
  publish: string[] | null;
  targets: { name: string; kind: string[] }[];
  dependencies: { name: string; kind: string | null; features: string[] }[];
}

interface Metadata {
  packages: Package[];
  workspace_members: string[];
  resolve: {
    nodes: { id: string; deps: { pkg: string; dep_kinds: { kind: string | null }[] }[] }[];
  };
}

/** Where a dependency's docs live: docs.rs has every crates.io release and nothing else. */
interface Dependency {
  package: string;
  version: string;
  registry: boolean;
}

const CRATES_IO = new Set([
  "registry+https://github.com/rust-lang/crates.io-index",
  "sparse+https://index.crates.io/",
]);

const libName = (p: Package) =>
  p.targets.find((t) => t.kind.some((k) => k === "lib" || k === "proc-macro"))?.name;

/** A package's normal dependencies by library name, nearest first, for links to their docs. */
function dependencies(
  packages: Map<string, Package>,
  nodes: Map<string, Metadata["resolve"]["nodes"][number]>,
  start: Package,
): Map<string, Dependency> {
  const deps = new Map<string, Dependency>();
  const seen = new Set([start.id]);
  const queue = [start.id];
  for (let id = queue.shift(); id; id = queue.shift()) {
    for (const d of nodes.get(id)?.deps ?? []) {
      if (seen.has(d.pkg) || !d.dep_kinds.some((k) => k.kind === null)) continue;
      seen.add(d.pkg);
      queue.push(d.pkg);
      const p = packages.get(d.pkg);
      const name = p && libName(p);
      if (p && name && !deps.has(name)) {
        deps.set(name, {
          package: p.name,
          version: p.version,
          registry: CRATES_IO.has(p.source ?? ""),
        });
      }
    }
  }
  return deps;
}

/** Runs rustdoc over the published crates and reads its JSON. */
function rustdoc(): CrateDocs[] {
  const meta: Metadata = JSON.parse(
    execFileSync("cargo", ["metadata", "--locked", "--format-version", "1"], {
      cwd: root,
      encoding: "utf8",
      maxBuffer: 1 << 28,
    }),
  );
  const packages = new Map(meta.packages.map((p) => [p.id, p]));
  const nodes = new Map(meta.resolve.nodes.map((n) => [n.id, n]));
  const members = meta.workspace_members.flatMap((id) => packages.get(id) ?? []);
  // `publish = false` reads as an empty list: tests, tools and examples, which the site leaves out.
  const isPublished = (p: Package) => !(p.publish && p.publish.length === 0);
  const published = members.filter((p) => isPublished(p) && libName(p));
  const publishedNames = new Set(published.map((p) => p.name));
  // The published crates get the features the unpublished ones turn on in them, so the API shows
  // what those features add.
  const features = new Set(
    members
      .filter((p) => !isPublished(p))
      .flatMap((p) => p.dependencies)
      .filter((d) => d.kind === null && publishedNames.has(d.name))
      .flatMap((d) => d.features.map((f) => `${d.name}/${f}`)),
  );

  const run = (cmd: string, args: string[]) =>
    execFileSync(cmd, args, { cwd: root, stdio: ["ignore", "inherit", "inherit"] });
  try {
    execFileSync("rustup", ["run", NIGHTLY, "rustc", "--version"], { stdio: "ignore" });
  } catch {
    run("rustup", ["toolchain", "install", NIGHTLY, "--profile", "minimal", "--no-self-update"]);
  }
  const excluded = members
    .filter((p) => !publishedNames.has(p.name))
    .flatMap((p) => ["--exclude", p.name]);
  const featureArgs = features.size ? ["--features", [...features].sort().join(",")] : [];
  // Cargo's own flag, unlike RUSTDOCFLAGS, tells it to expect JSON, so an unchanged crate isn't
  // documented again.
  run("cargo", [
    `+${NIGHTLY}`,
    "doc",
    "-Z",
    "unstable-options",
    "--output-format",
    "json",
    "--locked",
    "--no-deps",
    "--lib",
    "--workspace",
    ...excluded,
    "--profile",
    "docs",
    ...featureArgs,
    "--target-dir",
    targetDir,
  ]);

  return published
    .map((p) => {
      const name = libName(p) ?? p.name;
      const json: Crate = JSON.parse(readFileSync(join(targetDir, "doc", `${name}.json`), "utf8"));
      if (json.format_version !== FORMAT_VERSION) {
        throw new Error(
          `${name}.json is rustdoc JSON format ${json.format_version}; this script reads format ${FORMAT_VERSION}`,
        );
      }
      return new CrateDocs(name, json, dependencies(packages, nodes, p));
    })
    .sort((a, b) => a.name.localeCompare(b.name));
}

// ---------------------------------------------------------------------------------------------
// Where each item's docs are

/** Kinds that get a page of their own, by the name a page calls them. */
const KIND_NAMES: Record<string, string> = {
  module: "Module",
  struct: "Struct",
  enum: "Enum",
  union: "Union",
  trait: "Trait",
  trait_alias: "Trait alias",
  type_alias: "Type alias",
};
const PAGE_KINDS = new Set(Object.keys(KIND_NAMES));

/** The anchor prefix of each kind a module's page shows in full rather than linking to a page. */
const INLINE_ANCHOR: Record<string, string> = {
  function: "fn",
  constant: "const",
  static: "static",
  macro: "macro",
  proc_macro: "macro",
};

/** rustdoc's file name prefix per kind, for links into rustdoc's HTML for other crates. */
const RUSTDOC_FILE: Record<string, string> = {
  struct: "struct",
  enum: "enum",
  union: "union",
  trait: "trait",
  trait_alias: "traitalias",
  function: "fn",
  constant: "constant",
  static: "static",
  type_alias: "type",
  macro: "macro",
  primitive: "primitive",
};

/** rustdoc's anchor prefix for an associated item or field, on its parent's page. */
const RUSTDOC_ANCHOR: Record<string, string> = {
  function: "method",
  assoc_const: "associatedconstant",
  assoc_type: "associatedtype",
  struct_field: "structfield",
  variant: "variant",
};

/** The auto traits stable Rust can name; the nightly's JSON lists unstable ones too. */
const STABLE_AUTO_TRAITS = new Set(["Send", "Sync", "Unpin", "UnwindSafe", "RefUnwindSafe"]);

const STD_CRATES = new Set(["std", "core", "alloc", "proc_macro", "test"]);

class CrateDocs {
  /** URL of each item that has a page or an anchor on one. */
  readonly urls = new Map<Id, string>();
  private kinds: Map<string, string> | undefined;

  constructor(
    readonly name: string,
    readonly json: Crate,
    readonly deps: Map<string, Dependency>,
  ) {}

  item(id: Id | null): Item | undefined {
    return id === null ? undefined : this.json.index[String(id)];
  }

  items(ids: readonly (Id | null)[]): Item[] {
    return ids.flatMap((id) => this.item(id) ?? []);
  }

  /** The item's definition path, which other crates' JSON names it by. */
  definitionPath(id: Id): string | undefined {
    return this.json.paths[String(id)]?.path.join("::");
  }

  /** The kind of the item at definition path `path`, if this crate's JSON names one. */
  kindAt(path: string): string | undefined {
    this.kinds ??= new Map(Object.values(this.json.paths).map((s) => [s.path.join("::"), s.kind]));
    return this.kinds.get(path);
  }
}

interface Page {
  crate: CrateDocs;
  item: Item;
  kind: string;
  /** The item's public path, such as `["orr_gpu", "CommandList"]`. */
  path: string[];
  url: string;
  /** The page's file under the output folder: lowercase, as Starlight serves it. */
  file: string;
  /** The anchor of each field, variant and associated item the page shows. */
  anchors: Map<Id, string>;
  /** A module's items, each under the name it's public by, and its re-exports. */
  members: ({ item: Item; name: string } | { reexport: Item })[];
}

/** A page's URL. Starlight lowercases the file names it serves pages from, so the URLs match. */
const pageUrl = (path: string[]): string => `/${[BASE, ...path].join("/").toLowerCase()}/`;

/** The anchor of an item listed inline on a module's page. */
const anchor = (kind: string, name: string): string => `${INLINE_ANCHOR[kind] ?? kind}.${name}`;

/** The anchor of an associated item or field on its parent's page: rustdoc's, so `#method.x` links in docs work. */
const memberAnchor = (kind: string, name: string): string =>
  `${RUSTDOC_ANCHOR[kind] ?? kind}.${name}`;

/** The named fields of a struct or union. */
function namedFieldIds(item: Item): Id[] {
  const kind = body(item, "struct")?.kind;
  if (kind && typeof kind === "object" && "plain" in kind) return kind.plain.fields;
  return body(item, "union")?.fields ?? [];
}

/** The fields of a struct variant. */
function variantFieldIds(variant: Item): Id[] {
  const kind = body(variant, "variant")?.kind;
  return kind && typeof kind === "object" && "struct" in kind ? kind.struct.fields : [];
}

/** The fields of a tuple struct, or of an enum's tuple variants. */
function tupleFieldIds(c: CrateDocs, item: Item): (Id | null)[] {
  const kinds: (StructKind | VariantKind | undefined)[] = [
    body(item, "struct")?.kind,
    ...c.items(body(item, "enum")?.variants ?? []).map((v) => body(v, "variant")?.kind),
  ];
  return kinds.flatMap((k) => (k && typeof k === "object" && "tuple" in k ? k.tuple : []));
}

/** The impl blocks of a struct, union or enum, auto trait and blanket ones included. */
function implIds(item: Item): Id[] {
  return (
    body(item, "struct")?.impls ?? body(item, "union")?.impls ?? body(item, "enum")?.impls ?? []
  );
}

/** Whether an impl block's parameters have bounds, which its items then need. */
const bounded = (impl: Impl): boolean =>
  impl.generics.where_predicates.length > 0 ||
  impl.generics.params.some(
    ({ kind }) =>
      ("type" in kind && kind.type.bounds.length > 0) ||
      ("lifetime" in kind && kind.lifetime.outlives.length > 0),
  );

/** Whether an impl block is written for its type, rather than an auto trait's or a blanket one. */
const isOwnImpl = (impl: Impl): boolean => !impl.is_synthetic && !impl.blanket_impl;

/** The public items of a type's inherent impl blocks, each with its block. */
function inherentMembers(c: CrateDocs, item: Item): { impl: Impl; m: Item }[] {
  return c.items(implIds(item)).flatMap((i) => {
    const impl = body(i, "impl");
    if (!impl || impl.trait || !isOwnImpl(impl)) return [];
    return c
      .items(impl.items)
      .filter((m) => m.visibility === "public")
      .map((m) => ({ impl, m }));
  });
}

/** A type's fields, variants, trait items and public inherent items, with their anchors. */
function associatedItems(c: CrateDocs, item: Item): { item: Item; anchor: string }[] {
  const items = (ids: readonly Id[]) =>
    c
      .items(ids)
      .flatMap((it) => (it.name ? [{ item: it, anchor: memberAnchor(kindOf(it), it.name) }] : []));
  // Tuple fields show only in the declaration, so they get no anchor.
  const out = [...items(namedFieldIds(item)), ...items(body(item, "trait")?.items ?? [])];
  for (const v of items(body(item, "enum")?.variants ?? [])) {
    out.push(v);
    // A struct variant's fields are anchored under their variant, as names repeat across variants.
    for (const f of items(variantFieldIds(v.item)))
      out.push({ item: f.item, anchor: `${v.anchor}.field.${f.item.name}` });
  }
  out.push(...items(inherentMembers(c, item).map(({ m }) => m.id)));
  // Inherent impls for different arguments can repeat a name; rustdoc numbers the repeats.
  const seen = new Map<string, number>();
  return out.map((a) => {
    const n = seen.get(a.anchor) ?? 0;
    seen.set(a.anchor, n + 1);
    return n ? { ...a, anchor: `${a.anchor}-${n}` } : a;
  });
}

class Model {
  readonly pages: Page[] = [];
  /** URL of each documented item by its definition path, for links between the crates. */
  private readonly byPath = new Map<string, string>();
  private readonly urls = new Set<string>();

  constructor(readonly crates: CrateDocs[]) {
    for (const c of crates) this.place(c);
    for (const page of this.pages) {
      const url = page.url;
      for (const a of associatedItems(page.crate, page.item)) {
        page.anchors.set(a.item.id, a.anchor);
        page.crate.urls.set(a.item.id, `${url}#${a.anchor}`);
      }
      // Tuple fields show only in the declaration, so links to them go to the page.
      for (const id of tupleFieldIds(page.crate, page.item))
        if (id !== null) page.crate.urls.set(id, url);
      // A trait implementation's items aren't listed one by one, so links to them go to the list.
      for (const i of page.crate.items(implIds(page.item))) {
        const impl = body(i, "impl");
        if (impl?.trait && isOwnImpl(impl))
          for (const id of impl.items) page.crate.urls.set(id, `${url}#trait-implementations`);
      }
    }
  }

  /** Walks a crate's public modules breadth first, so each item's page is at its shortest path. */
  private place(c: CrateDocs): void {
    const root = c.item(c.json.root);
    if (!root) throw new Error(`${c.name}: the root module is missing from the JSON`);
    const queue = [this.addPage(c, root, [c.name])];
    for (let page = queue.shift(); page; page = queue.shift()) {
      // Modules can glob each other, so each is expanded into a page once.
      const globbed = new Set<Id>();
      const listed = new Set<string>();
      const visit = (id: Id, alias?: string): void => {
        const item = c.item(id);
        if (!item) return;
        const kind = kindOf(item);
        if (kind === "use") {
          const use = body(item, "use");
          const target = c.item(use?.id ?? null);
          // Another crate's item, or one that already has its place, is listed as a re-export.
          if (!use || !target || c.urls.has(target.id)) page.members.push({ reexport: item });
          else if (kindOf(target) === "module" && use.is_glob) {
            if (globbed.has(target.id)) return;
            globbed.add(target.id);
            for (const g of body(target, "module")?.items ?? []) visit(g);
          } else if (LISTED_KINDS.has(kindOf(target)) && !use.is_glob) visit(target.id, use.name);
          // Such as an enum's variants, or a glob of them.
          else page.members.push({ reexport: item });
          return;
        }
        const name = alias ?? item.name;
        // Names are unique per namespace: types and modules, values, and macros.
        const ns = kind in INLINE_ANCHOR ? (kind.includes("macro") ? "macro" : "value") : "type";
        if (!name || !LISTED_KINDS.has(kind) || listed.has(`${ns}:${name}`)) return;
        listed.add(`${ns}:${name}`);
        // An item placed already, at a shorter path, is still listed here, linking to its page.
        if (c.urls.has(item.id)) {
          page.members.push({ item, name });
          return;
        }
        const path = [...page.path, name];
        if (PAGE_KINDS.has(kind)) {
          const child = this.addPage(c, item, path);
          if (kind === "module") queue.push(child);
        } else {
          this.setUrl(c, item.id, `${page.url}#${anchor(kind, name)}`);
        }
        page.members.push({ item, name });
      };
      // Explicit items shadow what globs bring in, so they're visited first.
      const items = c.items(body(page.item, "module")?.items ?? []);
      const isGlob = (it: Item) => body(it, "use")?.is_glob === true;
      for (const it of [...items.filter((it) => !isGlob(it)), ...items.filter(isGlob)])
        visit(it.id);
    }
  }

  private addPage(c: CrateDocs, item: Item, path: string[]): Page {
    const url = pageUrl(path);
    // Two names that differ only in case would share a URL, and a folder on Windows and macOS.
    if (this.urls.has(url))
      throw new Error(`${path.join("::")}: another item already has the page ${url}`);
    this.urls.add(url);
    const kind = kindOf(item);
    // A module's page is its folder's index.
    const file = `${path.join("/").toLowerCase()}${kind === "module" ? "/index" : ""}.md`;
    const page: Page = { crate: c, item, kind, path, url, file, anchors: new Map(), members: [] };
    this.pages.push(page);
    this.setUrl(c, item.id, url);
    return page;
  }

  private setUrl(c: CrateDocs, id: Id, url: string): void {
    c.urls.set(id, url);
    const path = c.definitionPath(id);
    if (path) this.byPath.set(path, url);
  }

  /**
   * The URL of an item of our crates by its definition path: its page, or the anchor rustdoc
   * would give it on its parent's page.
   */
  private ours(path: string[], kind: string): string | undefined {
    const url = this.byPath.get(path.join("::"));
    const name = path.at(-1);
    if (url || !name || !RUSTDOC_ANCHOR[kind]) return url;
    const parent = this.byPath.get(path.slice(0, -1).join("::"));
    // Tuple fields show only in the declaration.
    if (parent && kind === "struct_field" && /^\d+$/.test(name)) return parent;
    if (parent) return `${parent}#${memberAnchor(kind, name)}`;
    // A struct variant's field is anchored under its variant, on its enum's page.
    const page = this.byPath.get(path.slice(0, -2).join("::"));
    const variant = path.at(-2);
    if (!page || !variant || kind !== "struct_field") return undefined;
    // A tuple variant's fields show only in its declaration.
    return /^\d+$/.test(name) ? page : `${page}#${memberAnchor("variant", variant)}.field.${name}`;
  }

  /** The URL of item `id` as crate `c` names it, or undefined when it has no docs anywhere. */
  resolve(c: CrateDocs, id: Id): string | undefined {
    const local = c.urls.get(id);
    if (local) return local;
    const summary = c.json.paths[String(id)];
    if (!summary) return undefined;
    const ours = this.ours(summary.path, summary.kind);
    if (ours) return ours;
    // This crate's item with no page here has no docs anywhere.
    if (summary.crate_id === 0) return undefined;
    const crate = c.json.external_crates[String(summary.crate_id)]?.name;
    if (!crate) return undefined;
    let docs: string;
    if (STD_CRATES.has(crate)) {
      // The nightly's std, whose paths the JSON names.
      docs = "https://doc.rust-lang.org/nightly/";
    } else {
      const dep = c.deps.get(crate);
      if (!dep?.registry) return undefined;
      docs = `https://docs.rs/${dep.package}/${dep.version}/`;
    }
    // rustdoc serves a redirect at an item's definition path when it's public elsewhere, so the
    // definition path makes a working link.
    return docs + rustdocPath(c, summary.path, summary.kind);
  }
}

/** The path of an item's docs in rustdoc's HTML layout. */
function rustdocPath(c: CrateDocs, path: string[], kind: string): string {
  if (kind === "module") return `${path.join("/")}/index.html`;
  const parent = path.slice(0, -1);
  const file = RUSTDOC_FILE[kind];
  if (file) return [...parent, `${file}.${path.at(-1)}.html`].join("/");
  // An associated item or field is an anchor on its parent's page.
  const parentKind = c.kindAt(parent.join("::"));
  const prefix = RUSTDOC_ANCHOR[kind];
  if (!parentKind || !prefix) return `${parent.join("/")}/index.html`;
  // A trait's methods are `tymethod.` when required and `method.` when provided, which the
  // JSON doesn't say for another crate's trait, so those link to the trait.
  if (parentKind === "trait" && kind === "function") return rustdocPath(c, parent, parentKind);
  return `${rustdocPath(c, parent, parentKind)}#${prefix}.${path.at(-1)}`;
}

// ---------------------------------------------------------------------------------------------
// Signatures

/** Escapes text for HTML content and attribute values. */
function esc(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

const kw = (word: string): string => `<span class="kw">${word}</span>`;

/** `&'a mut T`, of printed HTML. */
const ref = (lifetime: string | null, mutable: boolean, html: string): string =>
  `&amp;${lifetime ? `${esc(lifetime)} ` : ""}${mutable ? `${kw("mut")} ` : ""}${html}`;

/** A signature block. Markdown leaves a `<pre>` block's lines alone, blank ones included. */
const block = (html: string): string => `<pre class="rust-sig"><code>${html}</code></pre>`;

/** Signatures longer than this break their parameters over lines, as rustfmt does. */
const LINE = 90;

/** The text of printed HTML, without its markup, for measuring and sorting; never output. */
function plain(html: string): string {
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

/** Prints type trees as HTML, with each named item linked to its docs. */
class Printer {
  constructor(private readonly resolve: (id: Id) => string | undefined) {}

  path(p: Path): string {
    // `path` is as written where it's used; like rustdoc, show only its last segment.
    const name = esc(p.path.split("::").at(-1) ?? p.path);
    const url = this.resolve(p.id);
    return (url ? `<a href="${esc(url)}">${name}</a>` : name) + (p.args ? this.args(p.args) : "");
  }

  args(a: GenericArgs): string {
    if (a === "return_type_notation") return "(..)";
    if ("parenthesized" in a) {
      const { inputs, output } = a.parenthesized;
      return `(${inputs.map((t) => this.type(t)).join(", ")})${output ? ` -&gt; ${this.type(output)}` : ""}`;
    }
    const { args, constraints } = a.angle_bracketed;
    const parts = args.map((g) => {
      if (g === "infer") return "_";
      if ("lifetime" in g) return esc(g.lifetime);
      return "type" in g ? this.type(g.type) : esc(g.const.expr);
    });
    for (const c of constraints) {
      const head = esc(c.name) + (c.args ? this.args(c.args) : "");
      const b = c.binding;
      parts.push(
        "equality" in b
          ? `${head} = ${this.term(b.equality)}`
          : `${head}: ${this.bounds(b.constraint)}`,
      );
    }
    return parts.length ? `&lt;${parts.join(", ")}&gt;` : "";
  }

  private term(t: Term): string {
    return "type" in t ? this.type(t.type) : esc(t.constant.expr);
  }

  bounds(bs: GenericBound[]): string {
    return bs
      .map((b) => {
        if ("outlives" in b) return esc(b.outlives);
        if ("use" in b)
          return `${kw("use")}&lt;${b.use.map((u) => esc("lifetime" in u ? u.lifetime : u.param)).join(", ")}&gt;`;
        const { trait, generic_params, modifier } = b.trait_bound;
        return (
          this.binder(generic_params) +
          { none: "", maybe: "?", maybe_const: "~const " }[modifier] +
          this.path(trait)
        );
      })
      .join(" + ");
  }

  /** A `for<'a>` binder, or nothing. */
  private binder(ps: GenericParamDef[]): string {
    return ps.length ? `${kw("for")}&lt;${this.params(ps)}&gt; ` : "";
  }

  type(t: Type): string {
    if (t === "infer") return "_";
    if ("resolved_path" in t) return this.path(t.resolved_path);
    if ("generic" in t) return esc(t.generic);
    if ("primitive" in t) {
      const name = t.primitive === "never" ? "!" : esc(t.primitive);
      return `<a href="https://doc.rust-lang.org/nightly/std/primitive.${esc(t.primitive)}.html">${name}</a>`;
    }
    if ("tuple" in t) {
      const inner = t.tuple.map((x) => this.type(x));
      return inner.length === 1 ? `(${inner[0]},)` : `(${inner.join(", ")})`;
    }
    if ("slice" in t) return `[${this.type(t.slice)}]`;
    if ("array" in t) return `[${this.type(t.array.type)}; ${esc(t.array.len)}]`;
    if ("pat" in t) return this.type(t.pat.type);
    if ("impl_trait" in t) return `${kw("impl")} ${this.bounds(t.impl_trait)}`;
    if ("raw_pointer" in t)
      return `*${kw(t.raw_pointer.is_mutable ? "mut" : "const")} ${this.type(t.raw_pointer.type)}`;
    if ("borrowed_ref" in t) {
      const { lifetime, is_mutable, type } = t.borrowed_ref;
      return ref(lifetime, is_mutable, this.type(type));
    }
    if ("dyn_trait" in t) {
      const parts = t.dyn_trait.traits.map(
        (p) => this.binder(p.generic_params) + this.path(p.trait),
      );
      if (t.dyn_trait.lifetime) parts.push(esc(t.dyn_trait.lifetime));
      return `${kw("dyn")} ${parts.join(" + ")}`;
    }
    if ("function_pointer" in t) {
      const { sig, generic_params, header } = t.function_pointer;
      const inputs = sig.inputs.map(([, ty]) => this.type(ty));
      if (sig.is_c_variadic) inputs.push("...");
      const ret = sig.output ? ` -&gt; ${this.type(sig.output)}` : "";
      return `${this.binder(generic_params)}${this.qualifiers(header)}${kw("fn")}(${inputs.join(", ")})${ret}`;
    }
    const { name, self_type, trait, args } = t.qualified_path;
    // `<Self as Trait>::Name` reads as rustdoc shows it: `Self::Name`.
    const base =
      trait && !isSelf(self_type)
        ? `&lt;${this.type(self_type)} ${kw("as")} ${this.path(trait)}&gt;`
        : this.type(self_type);
    return `${base}::${esc(name)}${args ? this.args(args) : ""}`;
  }

  params(ps: GenericParamDef[]): string {
    return ps
      .flatMap((p) => {
        if ("lifetime" in p.kind) {
          const o = p.kind.lifetime.outlives;
          return [esc(p.name) + (o.length ? `: ${o.map(esc).join(" + ")}` : "")];
        }
        if ("type" in p.kind) {
          // `impl Trait` in argument position is a hidden parameter; the argument shows it.
          const { bounds, default: def, is_synthetic } = p.kind.type;
          if (is_synthetic) return [];
          return [
            esc(p.name) +
              (bounds.length ? `: ${this.bounds(bounds)}` : "") +
              (def ? ` = ${this.type(def)}` : ""),
          ];
        }
        const def = p.kind.const.default ? ` = ${esc(p.kind.const.default)}` : "";
        return [`${kw("const")} ${esc(p.name)}: ${this.type(p.kind.const.type)}${def}`];
      })
      .join(", ");
  }

  generics(g: Generics): string {
    const ps = this.params(g.params);
    return ps ? `&lt;${ps}&gt;` : "";
  }

  /** The `where` clause, on lines of its own after the signature. */
  where(g: Generics): string {
    if (!g.where_predicates.length) return "";
    const preds = g.where_predicates.map((w) => {
      if ("bound_predicate" in w) {
        const { type, bounds, generic_params } = w.bound_predicate;
        return `${this.binder(generic_params)}${this.type(type)}: ${this.bounds(bounds)}`;
      }
      if ("lifetime_predicate" in w) {
        return `${esc(w.lifetime_predicate.lifetime)}: ${w.lifetime_predicate.outlives.map(esc).join(" + ")}`;
      }
      return `${this.type(w.eq_predicate.lhs)} = ${this.term(w.eq_predicate.rhs)}`;
    });
    return `\n${kw("where")}\n${preds.map((p) => `    ${p},`).join("\n")}`;
  }

  private qualifiers(h: FunctionHeader): string {
    const words = [h.is_const && "const", h.is_async && "async", h.is_unsafe && "unsafe"].filter(
      (w) => w !== false,
    );
    if (h.abi !== "Rust") {
      const [name, value] = Object.entries(h.abi)[0] ?? ["", null];
      const unwind =
        typeof value === "object" && value !== null && "unwind" in value && value.unwind === true;
      const abi =
        name === "Other" && typeof value === "string"
          ? value
          : name === "C"
            ? "C"
            : name.toLowerCase();
      words.push(`extern "${esc(abi)}${unwind ? "-unwind" : ""}"`);
    }
    return words.map((w) => `${kw(w)} `).join("");
  }

  /** A function's signature; `vis` is empty inside traits and trait impls. */
  fn(name: string, f: Function, vis: string): string {
    const head = `${vis ? `${kw(vis)} ` : ""}${this.qualifiers(f.header)}${kw("fn")} <span class="fn">${esc(name)}</span>${this.generics(f.generics)}`;
    const inputs = f.sig.inputs.map(([n, t]) =>
      n === "self" ? this.self(t) : `${esc(n)}: ${this.type(t)}`,
    );
    if (f.sig.is_c_variadic) inputs.push("...");
    const ret = f.sig.output ? ` -&gt; ${this.type(f.sig.output)}` : "";
    const flat = `(${inputs.join(", ")})`;
    const params =
      plain(head + flat + ret).length > LINE
        ? `(\n${inputs.map((i) => `    ${i},`).join("\n")}\n)`
        : flat;
    return head + params + ret + this.where(f.generics);
  }

  /** The `self` parameter, in its short form where it has one. */
  private self(t: Type): string {
    if (isSelf(t)) return kw("self");
    if (typeof t === "object" && "borrowed_ref" in t && isSelf(t.borrowed_ref.type)) {
      const { lifetime, is_mutable } = t.borrowed_ref;
      return ref(lifetime, is_mutable, kw("self"));
    }
    return `${kw("self")}: ${this.type(t)}`;
  }

  /** `impl<T> Trait for Type where ...`. */
  implHead(impl: Impl): string {
    const unsafe = impl.is_unsafe ? `${kw("unsafe")} ` : "";
    const trait = impl.trait
      ? `${impl.is_negative ? "!" : ""}${this.path(impl.trait)} ${kw("for")} `
      : "";
    return `${unsafe}${kw("impl")}${this.generics(impl.generics)} ${trait}${this.type(impl.for)}${this.where(impl.generics)}`;
  }
}

const isSelf = (t: Type): boolean =>
  typeof t === "object" && "generic" in t && t.generic === "Self";

/** The attributes rustdoc shows above an item: those that change how it can be used. */
function attributes(attrs: Attribute[]): string {
  const out: string[] = [];
  for (const a of attrs) {
    if (a === "non_exhaustive") out.push("#[non_exhaustive]");
    else if (typeof a !== "object") continue;
    else if ("must_use" in a) out.push("#[must_use]");
    else if ("repr" in a) {
      const r = a.repr;
      const parts = r.kind === "rust" ? [] : [r.kind === "c" ? "C" : r.kind];
      if (r.int) parts.push(r.int);
      if (r.align !== null) parts.push(`align(${r.align})`);
      if (r.packed !== null) parts.push(r.packed === 1 ? "packed" : `packed(${r.packed})`);
      if (parts.length) out.push(`#[repr(${parts.join(", ")})]`);
    }
  }
  return out.map((a) => `<span class="attr">${esc(a)}</span>\n`).join("");
}

// ---------------------------------------------------------------------------------------------
// Doc comments

/** Code block attributes that keep a block Rust, from the rustdoc book's documentation tests. */
const RUST_ATTRS =
  /^(rust|ignore|ignore-.+|should_panic|no_run|compile_fail|test_harness|standalone_crate|edition\d+|E\d{4})$/;

/**
 * Rewrites a doc comment for the site: intra-doc links point at the URLs `resolve` gives,
 * headings move `shift` levels down under the page's own, and code blocks that rustdoc tests as
 * Rust are marked as Rust, without the lines rustdoc hides.
 *
 * Throws when a link rustdoc resolved has no URL or isn't found in the text, so none is lost.
 */
function docMarkdown(
  docs: string,
  links: Record<string, Id>,
  resolve: (id: Id) => string | undefined,
  shift: number,
  where: string,
): string {
  const urls = new Map<string, string>();
  for (const [key, id] of Object.entries(links)) {
    const url = resolve(id);
    if (!url) throw new Error(`${where}: the doc link \`${key}\` has no page`);
    urls.set(key, url);
  }
  // Longer keys first, so `Frame::scene` isn't taken for `Frame`.
  const keys = [...urls.keys()].sort((a, b) => b.length - a.length);
  const used = new Set<string>();
  const out: string[] = [];
  let fence: { marker: string; rust: boolean } | undefined;
  // The content indent of the list item the text is in: a fence there may be indented by it.
  let listIndent = 0;
  for (const line of docs.split("\n")) {
    if (fence) {
      const t = line.trim();
      if (t.startsWith(fence.marker) && /^[`~]+$/.test(t)) fence = undefined;
      else if (fence.rust) {
        // rustdoc hides `# ` lines in Rust and shows `##` as `#`.
        const rest = line.trimStart();
        if (rest === "#" || rest.startsWith("# ")) continue;
        if (rest.startsWith("##")) {
          out.push(line.slice(0, line.length - rest.length) + rest.slice(1));
          continue;
        }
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
      const attrs = info.split(/[\s,]+/).filter(Boolean);
      const rust = attrs.every((a) => RUST_ATTRS.test(a));
      fence = { marker, rust };
      out.push(`${indent}${marker}${rust ? "rust" : (attrs[0] ?? "")}`);
      continue;
    }
    // A reference definition whose destination is an intra-doc link: `[label]: Path "title"`.
    const def = /^(\s{0,3}\[[^\]]+\]:\s*)(\S+)(\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?(\s*)$/.exec(line);
    const defUrl = def?.[2] === undefined ? undefined : urls.get(def[2]);
    if (def?.[2] && defUrl) {
      used.add(def[2]);
      out.push(`${def[1]}${defUrl}${def[3] ?? ""}${def[4] ?? ""}`);
      continue;
    }
    const heading = /^(#{1,6})(\s.*|)$/.exec(line);
    const text = heading ? (heading[2] ?? "") : line;
    const prefix = heading ? "#".repeat(Math.min(6, (heading[1] ?? "").length + shift)) : "";
    out.push(prefix + linkLine(text, keys, urls, used));
  }
  const missed = keys.filter((k) => !used.has(k));
  if (missed.length)
    throw new Error(`${where}: doc links not found in the text: ${missed.join(", ")}`);
  return out.join("\n");
}

/** Rewrites the intra-doc links in a line of text, leaving code spans alone. */
function linkLine(
  line: string,
  keys: string[],
  urls: Map<string, string>,
  used: Set<string>,
): string {
  const keyAt = (at: number, open: string, close: string) =>
    keys.find((k) => line.startsWith(`${open}${k}${close}`, at));
  let out = "";
  let i = 0;
  while (i < line.length) {
    const ch = line[i];
    const ref = ch === "[" ? keyAt(i, "[", "]") : undefined;
    const dest = ch === "]" ? (keyAt(i, "](", ")") ?? keyAt(i, "][", "]")) : undefined;
    if (ch === "\\") {
      out += line.slice(i, i + 2);
      i += 2;
    } else if (ref !== undefined && shortcut(line, i, i + ref.length + 2)) {
      // A shortcut `[key]` or collapsed `[key][]` reference.
      used.add(ref);
      out += `[${ref}](${urls.get(ref)})`;
      i += ref.length + 2 + (line.startsWith("[]", i + ref.length + 2) ? 2 : 0);
    } else if (dest !== undefined) {
      // An inline link's destination, `[text](key)`, or a full reference's label, `[text][key]`.
      used.add(dest);
      out += `](${urls.get(dest)})`;
      i += dest.length + 3;
    } else if (ch === "`") {
      // A code span is copied whole; backticks with no closing run of the same length are text.
      const run = /^`+/.exec(line.slice(i))?.[0] ?? "`";
      let end = i + run.length;
      for (const m of line.slice(end).matchAll(/`+/g)) {
        if (m[0].length === run.length) {
          end += m.index + run.length;
          break;
        }
      }
      out += line.slice(i, end);
      i = end;
    } else {
      out += ch;
      i += 1;
    }
  }
  return out;
}

/**
 * Whether `[key]`, from `at` to just before `after`, stands alone, rather than starting another
 * link or, at the start of a line, a reference definition.
 */
function shortcut(line: string, at: number, after: number): boolean {
  const next = line[after];
  // A definition's colon is followed by a destination and an optional title, or by nothing.
  const definition =
    /^\s{0,3}$/.test(line.slice(0, at)) &&
    /^:(\s*|\s*\S+(\s+("[^"]*"|'[^']*'|\([^)]*\)))?\s*)$/.test(line.slice(after));
  return next !== "(" && !definition && (next !== "[" || line[after + 1] === "]");
}

/** The first sentence of a doc comment as plain text, for lists and descriptions. */
function summary(docs: string | null): string | undefined {
  const para = docs
    ?.split(/\n\s*\n/)[0]
    ?.replace(/\s+/g, " ")
    .trim();
  if (!para) return undefined;
  const text = para.replace(/\[([^\]]*)\](\([^)]*\)|\[[^\]]*\])?/g, "$1").replaceAll("`", "");
  const end = /\.(\s|$)/.exec(text);
  return end ? text.slice(0, end.index + 1) : text;
}

// ---------------------------------------------------------------------------------------------
// Pages

/** What a module's page lists in each section, in order. */
const MODULE_SECTIONS: [string, string[]][] = [
  ["Modules", ["module"]],
  ["Structs", ["struct"]],
  ["Enums", ["enum"]],
  ["Unions", ["union"]],
  ["Traits", ["trait"]],
  ["Trait aliases", ["trait_alias"]],
  ["Type aliases", ["type_alias"]],
  ["Macros", ["macro", "proc_macro"]],
  ["Functions", ["function"]],
  ["Constants", ["constant"]],
  ["Statics", ["static"]],
];

/** Kinds a module's page lists; others, such as `extern crate`, are left out. */
const LISTED_KINDS = new Set(MODULE_SECTIONS.flatMap(([, kinds]) => kinds));

/** Sidebar badges, for the kinds a reader may not expect from a name. */
const BADGES: Record<string, { text: string; variant: string }> = {
  enum: { text: "enum", variant: "note" },
  trait: { text: "trait", variant: "tip" },
  trait_alias: { text: "trait", variant: "tip" },
  union: { text: "union", variant: "caution" },
  type_alias: { text: "type", variant: "default" },
};

/** A trait implementation, with the crate whose JSON holds it. */
interface ImplOf {
  crate: CrateDocs;
  impl: Impl;
}

/** Trait implementations in every crate, by the page URL of their trait and of their type. */
function traitImpls(model: Model): {
  byTrait: Map<string, ImplOf[]>;
  byType: Map<string, ImplOf[]>;
} {
  const byTrait = new Map<string, ImplOf[]>();
  const byType = new Map<string, ImplOf[]>();
  const add = (map: Map<string, ImplOf[]>, key: string | undefined, value: ImplOf) => {
    if (!key) return;
    const list = map.get(key);
    if (list) list.push(value);
    else map.set(key, [value]);
  };
  for (const c of model.crates) {
    for (const item of Object.values(c.json.index)) {
      const impl = item.crate_id === 0 ? body(item, "impl") : undefined;
      if (!impl?.trait || !isOwnImpl(impl)) continue;
      add(byTrait, model.resolve(c, impl.trait.id), { crate: c, impl });
      if (typeof impl.for === "object" && "resolved_path" in impl.for) {
        add(byType, model.resolve(c, impl.for.resolved_path.id), { crate: c, impl });
      }
    }
  }
  return { byTrait, byType };
}

/** A link to an item's source on GitHub, unless a build script generated it. */
function sourceLink(item: Item): string | undefined {
  const file = item.span?.filename.replaceAll("\\", "/");
  if (!file || file.startsWith("/") || /^[A-Za-z]:/.test(file) || file.startsWith("target/"))
    return undefined;
  return `${REPO_URL}/blob/${COMMIT}/${file}#L${item.span?.begin[0]}`;
}

/** Writes one page's Markdown: blocks of HTML for signatures, and the doc comments as written. */
class PageWriter {
  private readonly out: string[] = [];
  private readonly p: Printer;

  constructor(
    private readonly model: Model,
    private readonly impls: ReturnType<typeof traitImpls>,
    private readonly page: Page,
  ) {
    this.p = new Printer((id) => this.resolve(id));
  }

  private get c(): CrateDocs {
    return this.page.crate;
  }

  private resolve(id: Id): string | undefined {
    return this.model.resolve(this.c, id);
  }

  write(): string {
    const { item, kind, path } = this.page;
    const isModule = kind === "module";
    const badge = BADGES[kind];
    const front = {
      title: isModule ? path.join("::") : (path.at(-1) ?? ""),
      description: summary(item.docs),
      // A module's overview comes first in its group, then its modules, then its items.
      sidebar: isModule ? { label: "Overview", order: path.length - 1 } : { order: 100, badge },
    };
    const parent = path.slice(0, -1);
    const src = sourceLink(item);
    this.out.push(
      `<p class="rust-kind">${
        parent.length
          ? `${KIND_NAMES[kind] ?? kind} in <a href="${esc(pageUrl(parent))}">${esc(parent.join("::"))}</a>`
          : "Crate"
      }${src ? `<a class="rust-src" href="${esc(src)}">Source</a>` : ""}</p>`,
    );
    if (isModule) {
      this.docs(item, 1);
      this.module();
    } else {
      this.out.push(block(this.declaration()));
      this.docs(item, 1);
      if (kind === "trait") this.trait();
      else this.type();
    }
    return frontMatter(front) + this.out.join("\n\n");
  }

  /** Adds an item's doc comment, its headings moved under `depth`. */
  private docs(item: Item, depth: number): void {
    const where =
      this.page.path.join("::") + (item.id === this.page.item.id ? "" : ` (${item.name})`);
    const resolve = (id: Id) => this.resolve(id);
    if (item.deprecation) {
      // rustdoc resolves no intra-doc links in a deprecation note.
      const { since, note } = item.deprecation;
      this.out.push(
        `:::caution[${since ? `Deprecated since ${since}` : "Deprecated"}]\n${docMarkdown(note ?? "", {}, resolve, 0, where)}\n:::`,
      );
    }
    if (item.docs) this.out.push(docMarkdown(item.docs, item.links, resolve, depth, where));
  }

  /** The anchor the page gives a field, variant or associated item. */
  private idOf(item: Item): string {
    const id = this.page.anchors.get(item.id);
    if (id === undefined)
      throw new Error(`${this.page.path.join("::")}: no anchor for ${item.name}`);
    return id;
  }

  /** `name: Type`, as a field reads in a declaration and its own entry. */
  private fieldText(f: Item): string {
    const ty = body(f, "struct_field");
    return `${esc(f.name ?? "")}: ${ty ? this.p.type(ty) : ""}`;
  }

  private section(title: string): void {
    this.out.push(`## ${title}`);
  }

  private list(rows: string[]): void {
    this.out.push(list(rows));
  }

  private module(): void {
    const reexports = this.page.members.flatMap((m) => ("reexport" in m ? [m.reexport] : []));
    if (reexports.length) {
      this.section("Re-exports");
      this.list(reexports.map((r) => `<code>${this.reexport(r)}</code>`));
    }
    const named = this.page.members.flatMap((m) => ("item" in m ? [m] : []));
    for (const [title, kinds] of MODULE_SECTIONS) {
      const members = named.filter((m) => kinds.includes(kindOf(m.item)));
      if (!members.length) continue;
      this.section(title);
      // Items shown in full here, and rows linking to the rest: pages, and items shown in full
      // on another module's page.
      const here = (m: { item: Item }) => this.resolve(m.item.id)?.startsWith(`${this.page.url}#`);
      for (const m of members.filter(here))
        this.member(m.item, m.name, anchor(kindOf(m.item), m.name), "pub");
      const rows = members.filter((m) => !here(m));
      if (rows.length)
        this.list(rows.map((m) => summaryRow(this.resolve(m.item.id) ?? "", m.name, m.item)));
    }
  }

  private reexport(item: Item): string {
    const use = body(item, "use");
    if (!use) return "";
    const url = use.id === null ? undefined : this.resolve(use.id);
    const source = url ? `<a href="${esc(url)}">${esc(use.source)}</a>` : esc(use.source);
    const rename =
      !use.is_glob && use.source.split("::").at(-1) !== use.name
        ? ` ${kw("as")} ${esc(use.name)}`
        : "";
    return `${kw("pub use")} ${source}${use.is_glob ? "::*" : ""}${rename};`;
  }

  /** A function, constant, static, macro or associated item: a heading, its signature and docs. */
  private member(item: Item, name: string, id: string, vis: string): void {
    const src = sourceLink(item);
    this.out.push(
      `<div class="rust-member">`,
      ...(src ? [`<div class="rust-src"><a href="${esc(src)}">Source</a></div>`] : []),
      // The heading takes a slug of its own for the table of contents; links use the span's id.
      `### <span id="${esc(id)}"></span>\`${name}\``,
      block(attributes(item.attrs) + this.signature(item, name, vis)),
    );
    this.docs(item, 3);
    this.out.push("</div>");
  }

  private signature(item: Item, name: string, vis: string): string {
    const v = vis ? `${kw(vis)} ` : "";
    const fn = body(item, "function");
    if (fn) return this.p.fn(name, fn, vis);
    const c = body(item, "constant");
    if (c)
      return `${v}${kw("const")} ${esc(name)}: ${this.p.type(c.type)}${c.const.expr === "_" ? "" : ` = ${esc(c.const.expr)}`};`;
    const s = body(item, "static");
    if (s)
      return `${v}${kw("static")} ${s.is_mutable ? `${kw("mut")} ` : ""}${esc(name)}: ${this.p.type(s.type)};`;
    const ac = body(item, "assoc_const");
    if (ac)
      return `${v}${kw("const")} ${esc(name)}: ${this.p.type(ac.type)}${ac.value && ac.value !== "_" ? ` = ${esc(ac.value)}` : ""};`;
    const at = body(item, "assoc_type");
    if (at) {
      const bounds = at.bounds.length ? `: ${this.p.bounds(at.bounds)}` : "";
      const value = at.type ? ` = ${this.p.type(at.type)}` : "";
      return `${kw("type")} ${esc(name)}${this.p.generics(at.generics)}${bounds}${value}${this.p.where(at.generics)};`;
    }
    const macro = body(item, "macro");
    if (macro !== undefined) return esc(macro);
    const pm = body(item, "proc_macro");
    if (pm)
      return {
        derive: `#[derive(${esc(name)})]`,
        attr: `#[${esc(name)}]`,
        bang: `${esc(name)}!()`,
      }[pm.kind];
    throw new Error(`${this.page.path.join("::")}: no signature for ${name}, a ${kindOf(item)}`);
  }

  /** The item's declaration, at the top of its page. */
  private declaration(): string {
    const { item } = this.page;
    const name = esc(this.page.path.at(-1) ?? "");
    const head = attributes(item.attrs);
    const s = body(item, "struct");
    if (s) {
      const decl = `${head}${kw("pub struct")} ${name}${this.p.generics(s.generics)}`;
      if (s.kind === "unit") return `${decl}${this.p.where(s.generics)};`;
      if ("tuple" in s.kind)
        return `${decl}(${this.tupleFields(s.kind.tuple, true)})${this.p.where(s.generics)};`;
      return `${decl}${this.p.where(s.generics)} ${this.fieldBlock(s.kind.plain.fields, s.kind.plain.has_stripped_fields, "", true)}`;
    }
    const u = body(item, "union");
    if (u) {
      return `${head}${kw("pub union")} ${name}${this.p.generics(u.generics)}${this.p.where(u.generics)} ${this.fieldBlock(u.fields, u.has_stripped_fields, "", true)}`;
    }
    const e = body(item, "enum");
    if (e) {
      const lines = this.c.items(e.variants).map((v) => `    ${this.variant(v, "    ")},`);
      if (e.has_stripped_variants)
        lines.push(`    <span class="comment">/* private variants */</span>`);
      return `${head}${kw("pub enum")} ${name}${this.p.generics(e.generics)}${this.p.where(e.generics)} {${lines.length ? `\n${lines.join("\n")}\n` : ""}}`;
    }
    const t = body(item, "trait");
    if (t) {
      const quals = (t.is_unsafe ? `${kw("unsafe")} ` : "") + (t.is_auto ? `${kw("auto")} ` : "");
      const bounds = t.bounds.length ? `: ${this.p.bounds(t.bounds)}` : "";
      const lines = this.c.items(t.items).map((m) => {
        const f = body(m, "function");
        const end = f ? (f.has_body ? " { ... }" : ";") : "";
        // A where clause's last predicate ends in a comma, which the terminator replaces.
        const sig = this.signature(m, m.name ?? "", "").replace(/,$/, "");
        return `    ${sig.replaceAll("\n", "\n    ")}${end}`;
      });
      return `${head}${kw("pub")} ${quals}${kw("trait")} ${name}${this.p.generics(t.generics)}${bounds}${this.p.where(t.generics)} {${lines.length ? `\n${lines.join("\n")}\n` : ""}}`;
    }
    const ta = body(item, "trait_alias");
    if (ta)
      return `${head}${kw("pub trait")} ${name}${this.p.generics(ta.generics)} = ${this.p.bounds(ta.params)};`;
    const alias = body(item, "type_alias");
    if (alias)
      return `${head}${kw("pub type")} ${name}${this.p.generics(alias.generics)}${this.p.where(alias.generics)} = ${this.p.type(alias.type)};`;
    throw new Error(`${this.page.path.join("::")}: no declaration for a ${this.page.kind}`);
  }

  private tupleFields(ids: (Id | null)[], pub: boolean): string {
    return ids
      .map((id) => {
        const ty = this.c.item(id);
        const field = ty && body(ty, "struct_field");
        if (!field) return `<span class="comment">/* private field */</span>`;
        return (pub ? `${kw("pub")} ` : "") + this.p.type(field);
      })
      .join(", ");
  }

  /** `{ pub a: T, ... }`, a field to a line, indented by `indent`. */
  private fieldBlock(ids: Id[], stripped: boolean, indent: string, pub: boolean): string {
    const lines = this.c
      .items(ids)
      .map((f) => `${indent}    ${pub ? `${kw("pub")} ` : ""}${this.fieldText(f)},`);
    if (stripped) lines.push(`${indent}    <span class="comment">/* private fields */</span>`);
    return lines.length ? `{\n${lines.join("\n")}\n${indent}}` : "{}";
  }

  private variant(v: Item, indent: string): string {
    const name = esc(v.name ?? "");
    const variant = body(v, "variant");
    if (!variant || variant.kind === "plain")
      return name + (variant?.discriminant ? ` = ${esc(variant.discriminant.expr)}` : "");
    if ("tuple" in variant.kind) return `${name}(${this.tupleFields(variant.kind.tuple, false)})`;
    return `${name} ${this.fieldBlock(variant.kind.struct.fields, variant.kind.struct.has_stripped_fields, indent, false)}`;
  }

  /** A field or variant: its declaration and docs, with any fields of its own nested. */
  private field(item: Item, code: string, nested: Item[] = []): void {
    const src = sourceLink(item);
    this.out.push(
      `<div class="rust-field" id="${esc(this.idOf(item))}">\n<code>${code}</code>${src ? ` <a class="rust-src" href="${esc(src)}">Source</a>` : ""}`,
    );
    this.docs(item, 4);
    for (const f of nested) this.field(f, this.fieldText(f));
    this.out.push("</div>");
  }

  private type(): void {
    const { item } = this.page;
    const fields = this.c.items(namedFieldIds(item));
    if (fields.length) {
      this.section("Fields");
      for (const f of fields) this.field(f, this.fieldText(f));
    }
    const variants = this.c.items(body(item, "enum")?.variants ?? []);
    if (variants.length) {
      this.section("Variants");
      for (const v of variants)
        this.field(v, this.variant(v, ""), this.c.items(variantFieldIds(v)));
    }

    // Members grouped by their impl block's header, merging blocks that read the same.
    const groups = new Map<string, { head: string; bounded: boolean; members: Item[] }>();
    for (const { impl, m } of inherentMembers(this.c, item)) {
      const head = this.p.implHead(impl);
      const group = groups.get(plain(head)) ?? { head, bounded: false, members: [] };
      group.bounded ||= bounded(impl);
      group.members.push(m);
      groups.set(plain(head), group);
    }
    // A lone block shows its header only when it's bounded, as `impl Foo<T>` adds nothing.
    const headed = groups.size > 1 || [...groups.values()].some((g) => g.bounded);
    for (const [title, kind] of [
      ["Associated constants", "assoc_const"],
      ["Associated types", "assoc_type"],
      ["Methods", "function"],
    ] as const) {
      const list = [...groups.values()].map((g) => ({
        ...g,
        members: g.members.filter((m) => kindOf(m) === kind),
      }));
      if (!list.some((g) => g.members.length)) continue;
      this.section(title);
      for (const g of list) {
        if (!g.members.length) continue;
        if (headed) this.out.push(block(g.head));
        for (const m of g.members) this.member(m, m.name ?? "", this.idOf(m), "pub");
      }
    }

    const implemented = this.impls.byType.get(this.page.url) ?? [];
    if (implemented.length) {
      this.section("Trait implementations");
      this.implList(implemented);
    }
    const auto = this.c.items(implIds(item)).flatMap((i) => {
      const impl = body(i, "impl");
      return impl?.is_synthetic && impl.trait && STABLE_AUTO_TRAITS.has(impl.trait.path)
        ? [`<code>${impl.is_negative ? "!" : ""}${this.p.path(impl.trait)}</code>`]
        : [];
    });
    if (auto.length) {
      this.section("Auto traits");
      this.out.push(`<p>${auto.join(", ")}</p>`);
    }
  }

  private trait(): void {
    const t = body(this.page.item, "trait");
    if (!t) return;
    if (!t.is_dyn_compatible) {
      this.out.push(
        `<p>This trait isn't dyn compatible: it can't be used as <code>dyn ${esc(this.page.path.at(-1) ?? "")}</code>.</p>`,
      );
    }
    const items = this.c.items(t.items);
    const provided = (m: Item) =>
      body(m, "function")?.has_body ??
      (body(m, "assoc_const")?.value != null || body(m, "assoc_type")?.type != null);
    for (const [title, list] of [
      ["Required items", items.filter((m) => !provided(m))],
      ["Provided items", items.filter(provided)],
    ] as const) {
      if (!list.length) continue;
      this.section(title);
      for (const m of list) this.member(m, m.name ?? "", this.idOf(m), "");
    }
    const implementors = this.impls.byTrait.get(this.page.url) ?? [];
    if (implementors.length) {
      this.section("Implementors");
      this.implList(implementors);
    }
  }

  /** Trait implementations, each with the associated types it sets, sorted by their text. */
  private implList(list: ImplOf[]): void {
    const rows = list.map(({ crate, impl }) => {
      // An implementation's ids are those of the crate whose JSON holds it.
      const p = crate === this.c ? this.p : new Printer((id) => this.model.resolve(crate, id));
      const types = crate.items(impl.items).flatMap((m) => {
        const at = body(m, "assoc_type");
        return at?.type ? [`${kw("type")} ${esc(m.name ?? "")} = ${p.type(at.type)};`] : [];
      });
      return `<code>${p.implHead(impl)}${types.length ? ` { ${types.join(" ")} }` : ""}</code>`;
    });
    const keyed = rows.map((row) => ({ row, key: plain(row) }));
    keyed.sort((a, b) => a.key.localeCompare(b.key));
    this.list(keyed.map((k) => k.row));
  }
}

/** YAML front matter. JSON is YAML, so each value is written as JSON. */
function frontMatter(data: Record<string, unknown>): string {
  const lines = Object.entries(data).flatMap(([k, v]) =>
    v === undefined ? [] : [`${k}: ${JSON.stringify(v)}`],
  );
  return `---\n${lines.join("\n")}\n---\n\n`;
}

/** A list of rows, which may hold HTML. */
const list = (rows: string[]): string =>
  `<ul class="rust-list">\n${rows.map((r) => `<li>${r}</li>`).join("\n")}\n</ul>`;

/** A row naming an item, with a link and the first sentence of its docs. */
function summaryRow(url: string, name: string, item: Item): string {
  const text = summary(item.docs);
  return `<a href="${esc(url)}"><code>${esc(name)}</code></a>${text ? ` ${esc(text)}` : ""}`;
}

/** The page listing every crate. */
function cratesPage(model: Model): string {
  const rows = model.pages
    .filter((p) => p.path.length === 1)
    .map((p) => summaryRow(p.url, p.path[0] ?? "", p.item));
  const front = {
    title: "Rust API",
    description: "The API of each crate that orr publishes.",
    sidebar: { label: "All crates", order: -1 },
  };
  return `${frontMatter(front)}The API of each crate that orr publishes, built from the same commit as this site.

## Crates

${list(rows)}
`;
}

// ---------------------------------------------------------------------------------------------

const model = new Model(rustdoc());
const impls = traitImpls(model);
const files = new Map<string, string>([["index.md", cratesPage(model)]]);
for (const page of model.pages) {
  files.set(page.file, new PageWriter(model, impls, page).write());
}
rmSync(outDir, { recursive: true, force: true });
for (const [file, text] of files) {
  mkdirSync(dirname(join(outDir, file)), { recursive: true });
  writeFileSync(join(outDir, file), text);
}
console.log(`Wrote ${files.size} Rust API pages to src/content/docs/${BASE}/`);
