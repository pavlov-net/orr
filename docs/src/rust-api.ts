// Writes the Rust API reference as site pages: one per crate, module and type of each crate that
// orr publishes, from rustdoc's JSON, into src/content/docs/rust/. `bun run build` runs it first.
//
// rustdoc JSON comes only from nightly, and its format changes between nightlies. NIGHTLY and
// FORMAT_VERSION move together: the types below are the parts of that format the pages read, and
// the script stops on any other version. Fields that later formats add are ignored, so only a
// renamed or reshaped field needs a change here.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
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
import { slangIndex } from "./slang-api.ts";

const NIGHTLY = "nightly-2026-12-10";
const FORMAT_VERSION = 61;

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

/**
 * The platforms whose APIs the pages show, each by the target rustdoc documents it as. Where
 * their versions of a page differ, the first's heads and source links show.
 */
const PLATFORMS = [
  { name: "Windows", target: "x86_64-pc-windows-msvc" },
  { name: "macOS", target: "aarch64-apple-darwin" },
] as const;

type Platform = (typeof PLATFORMS)[number];

/** One platform's crates, as rustdoc documents them for its target. */
interface Build {
  platform: Platform;
  crates: CrateDocs[];
}

/**
 * Stands in for another target's C compiler and archiver, which build scripts of the crates'
 * dependencies run: rustdoc only needs their outputs to exist, as nothing is linked. It answers
 * cc's compiler probe as clang.
 */
const STAND_IN = `#!/bin/sh
out=
for a; do
  case $a in
    -E) echo '"clang"'; exit 0 ;;
    '-?') exit 1 ;;
  esac
  case $prev in -o | cq | cr | crs) out=$a ;; esac
  case $a in -Fo* | /Fo*) out=\${a#???} ;; -out:* | /OUT:*) out=\${a#*:} ;; esac
  prev=$a
done
[ -z "$out" ] || : >"$out"
`;

/**
 * Runs rustdoc over the published crates for each platform's target, in one cargo run, and
 * reads its JSON. Other targets' C and Metal compilers are stood in for by a shell script, so a
 * Windows host documents only Windows. Nothing can stand in for the compilers CMake looks for, so
 * a crate that needs CMake is documented for the host, and counts as the same on every platform.
 */
function rustdoc(): Build[] {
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
  const deps = new Map(published.map((p) => [p.name, dependencies(packages, nodes, p)]));
  const cmake = new Set(
    meta.resolve.nodes
      .filter((n) => n.deps.some((d) => packages.get(d.pkg)?.name === "cmake"))
      .map((n) => packages.get(n.id)?.name),
  );
  const onHost = new Set(
    [...deps].filter(([, d]) => d.values().some((d) => cmake.has(d.package))).map(([name]) => name),
  );

  const run = (cmd: string, args: string[], env = process.env) =>
    execFileSync(cmd, args, { cwd: root, env, stdio: ["ignore", "inherit", "inherit"] });
  const platforms =
    process.platform === "win32" ? PLATFORMS.filter((p) => p.name === "Windows") : PLATFORMS;
  const targets = platforms.map((p) => p.target);
  let installed: string[] = [];
  try {
    installed = execFileSync("rustup", ["target", "list", "--installed", "--toolchain", NIGHTLY], {
      encoding: "utf8",
      // Fails, rather than installing the nightly's default profile, when it isn't installed.
      env: { ...process.env, RUSTUP_AUTO_INSTALL: "0" },
      stdio: ["ignore", "pipe", "ignore"],
    }).split(/\s+/);
  } catch {
    // The nightly isn't installed.
  }
  if (!targets.every((t) => installed.includes(t))) {
    run("rustup", [
      "toolchain",
      "install",
      NIGHTLY,
      "--profile",
      "minimal",
      "--no-self-update",
      ...targets.flatMap((t) => ["--target", t]),
    ]);
  }
  const host = /^host: (\S+)$/m.exec(
    execFileSync("rustup", ["run", NIGHTLY, "rustc", "-vV"], { encoding: "utf8" }),
  )?.[1];
  if (!host) throw new Error("rustc doesn't name its host");
  // Documenting needs no Metal libraries, so no Metal compiler either.
  const env: Record<string, string | undefined> = { ...process.env, ORR_METAL_CHECK: "0" };
  // A host's own tools build for its OS on any architecture; other OSes get the stand-in.
  const os = (target: string) => target.split("-")[2];
  const others = targets.filter((t) => os(t) !== os(host));
  if (others.length) {
    const standIn = join(targetDir, "stand-in");
    mkdirSync(targetDir, { recursive: true });
    writeFileSync(standIn, STAND_IN, { mode: 0o755 });
    for (const t of others) {
      const key = t.replaceAll("-", "_");
      for (const v of ["CC", "CXX", "AR"]) env[`${v}_${key}`] = standIn;
    }
    // cc asks `xcrun` for an Apple target's SDK unless SDKROOT names a folder. Only a host
    // without Apple's tools gets here with one, so the host's own builds don't read it.
    if (others.some((t) => os(t) === "darwin")) env.SDKROOT = targetDir;
  }
  const document = (crates: Set<string>, on: string[]) => {
    const others = members.filter((p) => !crates.has(p.name));
    const wanted = [...features].filter((f) => crates.has(f.split("/")[0] ?? "")).sort();
    // Cargo's own flag, unlike RUSTDOCFLAGS, tells it to expect JSON, so an unchanged crate isn't
    // documented again.
    run(
      "cargo",
      [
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
        ...others.flatMap((p) => ["--exclude", p.name]),
        "--profile",
        "docs",
        ...(wanted.length ? ["--features", wanted.join(",")] : []),
        ...on.flatMap((t) => ["--target", t]),
        "--target-dir",
        targetDir,
      ],
      env,
    );
  };
  document(publishedNames.difference(onHost), targets);
  if (onHost.size) document(onHost, [host]);

  const builds = platforms.map((platform) => ({
    platform,
    crates: published
      .map((p) => {
        const name = libName(p) ?? p.name;
        const target = onHost.has(p.name) ? host : platform.target;
        const file = join(targetDir, target, "doc", `${name}.json`);
        const json: Crate = JSON.parse(readFileSync(file, "utf8"));
        if (json.format_version !== FORMAT_VERSION) {
          throw new Error(
            `${file} is rustdoc JSON format ${json.format_version}; this script reads format ${FORMAT_VERSION}`,
          );
        }
        return new CrateDocs(name, json, deps.get(p.name) ?? new Map(), onHost.has(p.name));
      })
      .sort((a, b) => a.name.localeCompare(b.name)),
  }));
  // A crate that compiles to nothing on a platform, as `#![cfg(target_vendor = "apple")]` makes
  // it, isn't on that platform, when it has items on another.
  const empty = (c: CrateDocs) => {
    const root = c.item(c.json.root);
    return !(root && body(root, "module")?.items.length);
  };
  const somewhere = new Set(
    builds.flatMap((b) => b.crates.flatMap((c) => (empty(c) ? [] : [c.name]))),
  );
  for (const b of builds) b.crates = b.crates.filter((c) => !empty(c) || !somewhere.has(c.name));
  return builds;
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
    /** The crate is documented for the host rather than for its platform. */
    readonly onHost: boolean,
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
  return numbered(out);
}

/** The sentence that ends the docs of a type generated from a Slang struct. */
const DECLARED_IN_SLANG = /Declared in Slang module `([^`]+)`\./;

/** What the Rust pages hold, for links from the Slang pages. */
export interface RustIndex {
  /** Each item's URL by its public path and its definition path, as `orr_pack::subd::PatchParam::levels`. */
  paths: Map<string, string>;
  /** Each type generated from a Slang struct, by the struct's full name, as `orr_scene.hit.Hit`. */
  slang: Map<string, string>;
}

/** The Rust pages' index, for the Slang pages. */
export function rustIndex(): RustIndex {
  const index: RustIndex = { paths: new Map(), slang: new Map() };
  for (const { crates } of rustdoc()) {
    const { paths, slang } = new Model(crates).index();
    for (const [k, v] of paths) if (!index.paths.has(k)) index.paths.set(k, v);
    for (const [k, v] of slang) if (!index.slang.has(k)) index.slang.set(k, v);
  }
  return index;
}

class Model {
  readonly pages: Page[] = [];
  /** URL of each documented item by its definition path, for links between the crates. */
  private readonly byPath = new Map<string, string>();
  private readonly urls = new Urls();

  /**
   * `everywhere` collects what `byPath` has on every platform. A crate documented for the host
   * names items by the host's paths, which can be another platform's.
   */
  constructor(
    readonly crates: CrateDocs[],
    private readonly everywhere = new Map<string, string>(),
  ) {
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

  index(): RustIndex {
    const paths = new Map(this.byPath);
    const slang = new Map<string, string>();
    const add = (path: string, url: string | undefined) => {
      if (url && !paths.has(path)) paths.set(path, url);
    };
    for (const page of this.pages) {
      const path = page.path.join("::");
      add(path, page.url);
      for (const [id, anchor] of page.anchors) {
        const name = page.crate.item(id)?.name;
        if (name) add(`${path}::${name}`, `${page.url}#${anchor}`);
      }
      for (const m of page.members)
        if ("item" in m) add(`${path}::${m.name}`, page.crate.urls.get(m.item.id));
      const module = DECLARED_IN_SLANG.exec(page.item.docs ?? "")?.[1];
      if (module && page.kind !== "module") slang.set(`${module}.${page.path.at(-1)}`, page.url);
    }
    return { paths, slang };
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
    this.urls.claim(url, path.join("::"));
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
    if (!path) return;
    this.byPath.set(path, url);
    this.everywhere.set(path, url);
  }

  /**
   * The URL of an item of our crates by its definition path: its page, or the anchor rustdoc
   * would give it on its parent's page.
   */
  private ours(path: string[], kind: string, byPath = this.byPath): string | undefined {
    const url = byPath.get(path.join("::"));
    const name = path.at(-1);
    if (url || !name || !RUSTDOC_ANCHOR[kind]) return url;
    const parent = byPath.get(path.slice(0, -1).join("::"));
    // Tuple fields show only in the declaration.
    if (parent && kind === "struct_field" && /^\d+$/.test(name)) return parent;
    if (parent) return `${parent}#${memberAnchor(kind, name)}`;
    // A struct variant's field is anchored under its variant, on its enum's page.
    const page = byPath.get(path.slice(0, -2).join("::"));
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
    const { path, kind } = summary;
    const ours =
      this.ours(path, kind) ?? (c.onHost ? this.ours(path, kind, this.everywhere) : undefined);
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
    return docs + rustdocPath(c, path, kind);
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

/** `&'a mut T`, of printed HTML. */
const ref = (lifetime: string | null, mutable: boolean, html: string): string =>
  `&amp;${lifetime ? `${esc(lifetime)} ` : ""}${mutable ? `${kw("mut")} ` : ""}${html}`;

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

  /**
   * An impl's head, then `extra`, as plain text with lifetimes elided, to key it by: one impl
   * can name them differently on each platform, as `impl<'q> X<'q>` and `impl X<'_>`.
   */
  implKey(impl: Impl, extra = ""): string {
    const params = impl.generics.params.filter((p) => !("lifetime" in p.kind));
    const head = this.implHead({ ...impl, generics: { ...impl.generics, params } });
    return keyOf(head + extra)
      .replaceAll(/'(?!static\b)\w+/g, "'_")
      .replaceAll("&'_ ", "&");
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
  const out = rewriteDoc(docs, shift, {
    fence(info) {
      const attrs = info.split(/[\s,]+/).filter(Boolean);
      if (!attrs.every((a) => RUST_ATTRS.test(a))) return { info: attrs[0] ?? "" };
      return {
        info: "rust",
        code(line) {
          // rustdoc hides `# ` lines in Rust and shows `##` as `#`.
          const rest = line.trimStart();
          if (rest === "#" || rest.startsWith("# ")) return undefined;
          if (rest.startsWith("##"))
            return line.slice(0, line.length - rest.length) + rest.slice(1);
          return line;
        },
      };
    },
    text(line, heading) {
      // A reference definition whose destination is an intra-doc link: `[label]: Path "title"`.
      const def = heading
        ? null
        : /^(\s{0,3}\[[^\]]+\]:\s*)(\S+)(\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?(\s*)$/.exec(line);
      const defUrl = def?.[2] === undefined ? undefined : urls.get(def[2]);
      if (def?.[2] && defUrl) {
        used.add(def[2]);
        return `${def[1]}${defUrl}${def[3] ?? ""}${def[4] ?? ""}`;
      }
      return linkLine(line, keys, urls, used);
    },
  });
  const missed = keys.filter((k) => !used.has(k));
  if (missed.length)
    throw new Error(`${where}: doc links not found in the text: ${missed.join(", ")}`);
  return out;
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
  return sourceUrl(file, item.span?.begin[0] ?? 1);
}

/** Markdown blocks, keyed by their text as written. */
interface Text {
  key: string;
  blocks: string[];
  /** How many doc links resolve, which can differ by platform for one text. */
  links: number;
}

/**
 * Printed HTML's text with its links to these pages, to match platforms' versions of a piece
 * by: `From<Error>` is a different impl for each orr `Error` it links to. Other crates' links
 * are left out, as they can go to a different module per target, as glam's SIMD types do.
 */
const keyOf = (html: string): string =>
  plain(html.replaceAll(/<a href="(\/rust\/[^"]*)">/g, "<a>$1 "));

/** A list row: a link or code, and a summary that can differ by platform. */
interface Row {
  key: string;
  head: string;
  summary: string;
}

/** A row of `head` and a doc comment's first sentence. */
const row = (head: string, docs?: string | null): Row => ({
  key: keyOf(head),
  head,
  summary: esc(summary(docs) ?? ""),
});

/**
 * A piece of a page: a head, such as a heading, then a body, such as a signature and doc
 * comment. Each platform's version of a page is merged piece by piece: pieces with the same key
 * are one piece with one head, and a body that differs by platform shows once for each.
 */
type Part =
  | { key: string; head: string[]; body: Text; tail: string[] }
  /** A list's rows, merged one by one. */
  | { key: string; rows: Row[] };

const NO_BODY: Text = { key: "", blocks: [], links: 0 };

const part = (key: string, head: string[], body = NO_BODY, tail: string[] = []): Part => ({
  key,
  head,
  body,
  tail,
});

/** A page as one platform has it: its front matter and its pieces. */
interface PageText {
  front: Record<string, unknown>;
  parts: Part[];
}

/** Writes one page's Markdown: blocks of HTML for signatures, and the doc comments as written. */
class PageWriter {
  private readonly parts: Part[] = [];
  /** The section being written, which keys its lists. */
  private current = "";
  private readonly p: Printer;

  constructor(
    private readonly model: Model,
    private readonly impls: ReturnType<typeof traitImpls>,
    private readonly page: Page,
    private readonly slang: Map<string, string>,
  ) {
    this.p = new Printer((id) => this.resolve(id));
  }

  private get c(): CrateDocs {
    return this.page.crate;
  }

  private resolve(id: Id): string | undefined {
    return this.model.resolve(this.c, id);
  }

  write(): PageText {
    const { item, kind, path } = this.page;
    const isModule = kind === "module";
    const badge = BADGES[kind];
    const front = {
      title: isModule ? path.join("::") : (path.at(-1) ?? ""),
      description: summary(item.docs),
      // A module's overview comes first in its group, then its modules, then its items.
      sidebar: isModule
        ? { label: "Overview", order: path.length - 1 }
        : { order: 100, badge, attrs: { class: "api-name" } },
    };
    const parent = path.slice(0, -1);
    // The Slang module of the same path, or the Slang struct a type is generated from.
    const slangModule = DECLARED_IN_SLANG.exec(item.docs ?? "")?.[1];
    const slang = isModule
      ? this.slang.get(path.join("."))
      : slangModule && this.slang.get(`${slangModule}.${path.at(-1)}`);
    const line = kindLine(
      parent.length
        ? `${KIND_NAMES[kind] ?? kind} in <a href="${esc(pageUrl(parent))}"><code>${esc(parent.join("::"))}</code></a>`
        : "Crate",
      ["Slang", slang],
      sourceLink(item),
    );
    // One piece on every platform: an item cfg'd per platform has its source at other lines.
    this.add("kind line", [line]);
    if (isModule) {
      this.add("docs", [], this.docs(item, 1));
      this.module();
    } else {
      const decl = this.declaration();
      this.add("declaration", [], { key: keyOf(decl), blocks: [block(decl)], links: 0 });
      this.add("docs", [], this.docs(item, 1));
      if (kind === "trait") this.trait();
      else this.type();
    }
    return { front, parts: this.parts };
  }

  private add(key: string, head: string[], body = NO_BODY, tail: string[] = []): void {
    this.parts.push(part(key, head, body, tail));
  }

  /** An item's doc comment, its headings moved under `depth`. */
  private docs(item: Item, depth: number): Text {
    const where =
      this.page.path.join("::") + (item.id === this.page.item.id ? "" : ` (${item.name})`);
    const resolve = (id: Id) => this.resolve(id);
    const out: string[] = [];
    if (item.deprecation) {
      // rustdoc resolves no intra-doc links in a deprecation note.
      const { since, note } = item.deprecation;
      out.push(
        `:::caution[${since ? `Deprecated since ${since}` : "Deprecated"}]\n${docMarkdown(note ?? "", {}, resolve, 0, where)}\n:::`,
      );
    }
    if (item.docs) out.push(docMarkdown(item.docs, item.links, resolve, depth, where));
    // Keyed as written, as links can differ by platform.
    const key = `${item.docs ?? ""}${item.deprecation ? `\n${JSON.stringify(item.deprecation)}` : ""}`;
    return { key, blocks: out, links: Object.keys(item.links).length };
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
    this.current = title;
    this.add(`## ${title}`, [`## ${title}`]);
  }

  private list(rows: Row[]): void {
    this.parts.push({ key: `list\n${this.current}`, rows });
  }

  private module(): void {
    const reexports = this.page.members.flatMap((m) => ("reexport" in m ? [m.reexport] : []));
    if (reexports.length) {
      this.section("Re-exports");
      this.list(reexports.map((r) => row(`<code>${this.reexport(r)}</code>`)));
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
        this.list(
          rows.map((m) => row(summaryRow(this.resolve(m.item.id) ?? "", m.name, ""), m.item.docs)),
        );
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
    const start = memberStart(id, name, sourceLink(item));
    const sig = attributes(item.attrs) + this.signature(item, name, vis);
    const docs = this.docs(item, 3);
    const body = {
      key: `${keyOf(sig)}\n${docs.key}`,
      blocks: [block(sig), ...docs.blocks],
      links: docs.links,
    };
    this.add(`${this.current}\n${id}`, start, body, ["</div>"]);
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
    // The body holds the field's whole element, as its declaration can differ by platform.
    this.add(this.idOf(item), [], this.fieldBody(item, code, nested));
  }

  private fieldBody(item: Item, code: string, nested: Item[]): Text {
    const id = this.idOf(item);
    const docs = this.docs(item, 4);
    const inner = nested.map((f) => this.fieldBody(f, this.fieldText(f), []));
    return {
      key: [`${id}\n${keyOf(code)}\n${docs.key}`, ...inner.map((f) => f.key)].join("\n"),
      links: inner.reduce((n, f) => n + f.links, docs.links),
      blocks: [
        fieldStart(id, code, sourceLink(item)),
        ...docs.blocks,
        ...inner.flatMap((f) => f.blocks),
        "</div>",
      ],
    };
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
    type Group = { head: string; key: string; bounded: boolean; members: Item[] };
    const groups = new Map<string, Group>();
    for (const { impl, m } of inherentMembers(this.c, item)) {
      const head = this.p.implHead(impl);
      const key = this.p.implKey(impl);
      const group = groups.get(keyOf(head)) ?? { head, key, bounded: false, members: [] };
      group.bounded ||= bounded(impl);
      group.members.push(m);
      groups.set(keyOf(head), group);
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
        // Emitted unshown too, as another platform's version can show it.
        this.add(`${this.current}\n${g.key}`, headed ? [block(g.head)] : []);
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
      const text = `<p>${auto.join(", ")}</p>`;
      // As a type's fields can differ by platform, so can its auto traits.
      this.add("auto traits", [], { key: keyOf(text), blocks: [text], links: 0 });
    }
  }

  private trait(): void {
    const t = body(this.page.item, "trait");
    if (!t) return;
    if (!t.is_dyn_compatible) {
      const text = `<p>This trait isn't dyn compatible: it can't be used as <code>dyn ${esc(this.page.path.at(-1) ?? "")}</code>.</p>`;
      this.add(plain(text), [text]);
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
    const rows = list.map(({ crate, impl }): Row => {
      // An implementation's ids are those of the crate whose JSON holds it.
      const p = crate === this.c ? this.p : new Printer((id) => this.model.resolve(crate, id));
      const types = crate.items(impl.items).flatMap((m) => {
        const at = body(m, "assoc_type");
        return at?.type ? [`${kw("type")} ${esc(m.name ?? "")} = ${p.type(at.type)};`] : [];
      });
      const set = types.length ? ` { ${types.join(" ")} }` : "";
      return {
        ...row(`<code>${p.implHead(impl)}${set}</code>`),
        key: p.implKey(impl, set),
      };
    });
    this.list(rows.toSorted((a, b) => plain(a.head).localeCompare(plain(b.head))));
  }
}

/** The page listing every crate, as one platform has them. */
function cratesPage(model: Model, all: Platform[]): PageText {
  const rows = model.pages
    .filter((p) => p.path.length === 1)
    .map((p) => row(summaryRow(p.url, p.path[0] ?? "", ""), p.item.docs));
  const front = {
    title: "Rust API",
    description: "The API of each crate that orr publishes.",
    sidebar: { label: "All crates", order: -1 },
  };
  const intro = `The API of each crate that orr publishes on ${platformNames(all)}, built from the same commit as this site. An item that only some of them have says which.`;
  return {
    front,
    parts: [
      part("intro", [intro]),
      part("## Crates", ["## Crates"]),
      { key: "list\nCrates", rows },
    ],
  };
}

// ---------------------------------------------------------------------------------------------
// One page from each platform's version of it

/** A piece of a page, or a row of a list, with the platforms that have it. */
interface On<T> {
  value: T;
  on: Platform[];
}

/** A piece of a page, with the platforms that have each of its bodies or list rows. */
type Merged =
  | { key: string; head: string[]; bodies: On<Text>[]; tail: string[] }
  | { key: string; rows: On<MergedRow>[] };

interface MergedRow {
  key: string;
  head: string;
  summaries: On<string>[];
}

/**
 * Merges two sequences: items with the same key become one, in the first sequence's order, as
 * platforms can declare the same items in different orders. An item only the second has follows
 * the one before it there.
 */
function merge<T>(a: On<T>[], b: On<T>[], key: (t: T) => string, join: (x: T, y: T) => T): On<T>[] {
  const slots = a.map((item) => ({ item, after: [] as On<T>[] }));
  const free = new Map<string, number[]>();
  slots.forEach((s, i) => {
    const k = key(s.item.value);
    const list = free.get(k);
    if (list) list.push(i);
    else free.set(k, [i]);
  });
  const first: On<T>[] = [];
  let after = first;
  for (const y of b) {
    const slot = slots[free.get(key(y.value))?.shift() ?? -1];
    if (!slot) {
      after.push(y);
      continue;
    }
    slot.item = { value: join(slot.item.value, y.value), on: [...slot.item.on, ...y.on] };
    after = slot.after;
  }
  return [...first, ...slots.flatMap((s) => [s.item, ...s.after])];
}

/** One of a text's versions: the one more of whose doc links resolve, or the first. */
const moreLinked = (x: Text, y: Text): Text => (y.links > x.links ? y : x);

/**
 * Two platforms' versions of a piece: one head, the first's unless it shows none, and their
 * bodies or list rows merged.
 */
function joinParts(x: Merged, y: Merged): Merged {
  if ("rows" in x && "rows" in y) {
    const rows = merge(
      x.rows,
      y.rows,
      (r) => r.key,
      (a, b) => ({
        ...a,
        summaries: merge(
          a.summaries,
          b.summaries,
          (t) => t,
          (t) => t,
        ),
      }),
    );
    return { key: x.key, rows };
  }
  if ("bodies" in x && "bodies" in y) {
    const head = x.head.length ? x.head : y.head;
    return { ...x, head, bodies: merge(x.bodies, y.bodies, (b) => b.key, moreLinked) };
  }
  return x;
}

/** The platforms in a phrase, as "macOS" or "Linux and Windows". */
function platformNames(on: readonly Platform[]): string {
  const names = PLATFORMS.filter((p) => on.includes(p)).map((p) => p.name);
  const last = names.pop() ?? "";
  return names.length ? `${names.join(", ")} and ${last}` : last;
}

/** A note that only `on` have the item that follows, or this version of it. */
const platformNote = (on: Platform[], version = false): string =>
  `<p class="api-platforms">${version ? `On ${platformNames(on)}:` : `Available on ${platformNames(on)} only.`}</p>`;

/** The id of a field's element, as `fieldStart` writes it. */
const FIELD_ID = /^(<div class="api-field") id="([^"]*)"/gm;

/** Orders versions by their first platform. */
const byPlatform = (x: On<unknown>, y: On<unknown>): number =>
  PLATFORMS.findIndex((p) => x.on.includes(p)) - PLATFORMS.findIndex((p) => y.on.includes(p));

/**
 * A page from each platform's version of it. A page, piece or list row that only some
 * platforms have says which; pieces that differ by platform each show, with their platforms.
 */
function mergePage(versions: { platform: Platform; text: PageText }[], all: Platform[]): string {
  let parts: On<Merged>[] = [];
  for (const { platform, text } of versions) {
    const next = text.parts.map((part): On<Merged> => {
      if ("rows" in part) {
        const rows = part.rows.map(({ key, head, summary }) => ({
          value: { key, head, summaries: [{ value: summary, on: [platform] }] },
          on: [platform],
        }));
        return { value: { key: part.key, rows }, on: [platform] };
      }
      const { body, ...rest } = part;
      return { value: { ...rest, bodies: [{ value: body, on: [platform] }] }, on: [platform] };
    });
    parts = merge(parts, next, (m) => m.key, joinParts);
  }
  const on = versions.map((v) => v.platform);
  const out: string[] = [];
  // The platforms of the section heading last written.
  let heading = on;
  // Field element ids written, which links go to: a later version of a field drops its id.
  const ids = new Set<string>();
  for (const { value, on: has } of parts) {
    if ("rows" in value) {
      const badge = (text: string) => `<span class="api-platforms">${text}</span>`;
      const rows = value.rows.map(({ value: r, on: rowOn }) => {
        const summaries = r.summaries.filter((t) => t.value).toSorted(byPlatform);
        const text =
          r.summaries.length > 1
            ? summaries.map((t) => ` ${badge(`${platformNames(t.on)}:`)} ${t.value}`).join("")
            : summaries.map((t) => ` ${t.value}`).join("");
        const only = rowOn.length < has.length ? ` ${badge(`${platformNames(rowOn)} only`)}` : "";
        return r.head + text + only;
      });
      // A list's note is its section heading's, unless the list is on fewer platforms.
      const noted = has.length < on.length && platformNames(has) !== platformNames(heading);
      out.push(...(noted ? [platformNote(has)] : []), list(rows));
    } else {
      // Such as an impl block's heading that no platform shows.
      if (!value.head.length && value.bodies.every((b) => !b.value.blocks.length)) continue;
      out.push(...value.head);
      const section = value.key.startsWith("## ");
      // A piece's note is its section heading's, unless the piece is on fewer platforms.
      if (has.length < on.length && (section || platformNames(has) !== platformNames(heading)))
        out.push(platformNote(has));
      if (section) heading = has;
      // A doc comment that differs by platform shows once for each.
      const many = value.bodies.length > 1;
      value.bodies.toSorted(byPlatform).forEach((b) => {
        if (!b.value.blocks.length) return;
        const blocks = b.value.blocks.map((x) =>
          x.replace(FIELD_ID, (tag, start: string, id: string) => {
            if (ids.has(id)) return start;
            ids.add(id);
            return tag;
          }),
        );
        out.push(...(many ? [platformNote(b.on, true)] : []), ...blocks);
      });
      out.push(...value.tail);
    }
  }
  // A page that only some platforms have says so under its kind line.
  if (on.length < all.length) out.splice(1, 0, platformNote(on));
  return frontMatter(versions[0]?.text.front ?? {}) + out.join("\n\n");
}

// ---------------------------------------------------------------------------------------------

// Run, not imported by slang-api.ts for its index.
if (import.meta.main) {
  const builds = rustdoc();
  const slang = slangIndex();
  const versions = new Map<string, { platform: Platform; text: PageText }[]>();
  const add = (file: string, platform: Platform, text: PageText) => {
    const list = versions.get(file);
    if (list) list.push({ platform, text });
    else versions.set(file, [{ platform, text }]);
  };
  const all = builds.map((b) => b.platform);
  const everywhere = new Map<string, string>();
  const models = builds.map(({ platform, crates }) => ({
    platform,
    model: new Model(crates, everywhere),
  }));
  for (const { platform, model } of models) {
    const impls = traitImpls(model);
    add("index.md", platform, cratesPage(model, all));
    for (const page of model.pages)
      add(page.file, platform, new PageWriter(model, impls, page, slang).write());
  }
  const files = new Map([...versions].map(([file, v]) => [file, mergePage(v, all)]));
  writePages(outDir, files);
  console.log(
    `Wrote ${files.size} Rust API pages for ${platformNames(all)} to src/content/docs/${BASE}/`,
  );
}
