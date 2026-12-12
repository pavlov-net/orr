# orr's docs site

This folder holds the site at https://orr.graphics/, so a guide changes in the same pull
request as the code it describes. It's an [Astro Starlight](https://starlight.astro.build/)
site that runs on [Bun](https://bun.sh/).

## Set up

Run `cargo run -p setup` from the repository root first, which fetches the Slang grammar the site
highlights code with. Then install Bun, and install the site's dependencies once, and again after
`bun.lock` changes:

```sh
cd docs
bun install
```

`bun run dev` serves the site at `http://localhost:4321/` and reloads it as you edit.
`bun run build` writes it to `docs/dist/`, with its search index. Both first write the Rust and
Slang API pages (see below).

## Add a page

Pages are Markdown or MDX files under `src/content/docs/`, and each needs a `title` in its front
matter. The sidebar lists each folder's pages on its own, so a new page in `guides/` needs no
other change. A new folder needs a section in `src/sidebar.ts`.

Link between pages from the site's root, such as `/start/setup/`. The build fails on a link in a
page's text to a page or heading that doesn't exist. It doesn't check links in front matter or in
`astro.config.ts`.

## The Rust API

`src/rust-api.ts` writes the Rust API reference into `src/content/docs/rust/`, which git
ignores: a page per crate, module and type of each crate that publishes (crates marked
`publish = false`, such as tests, tools and examples, are left out). It reads rustdoc's JSON,
which only nightly Rust writes, so it installs the nightly it names with rustup and documents the
crates under that, which needs the same setup as building orr. `bun run dev` and `bun run build`
run it first; `bun run api` runs it alone.

The pages show the API on Windows and macOS, orr's primary platforms: the script documents the
crates for each platform's target in one cargo run, and merges each platform's version of a page
into one. A page, item or list row that only some platforms have says which, and a doc comment that
differs by platform, as the Vulkan and Metal backends' can, shows once for each. Build scripts for a
target other than the host's run a shell script in place of its C compiler and archiver, so nothing
for it needs installing; that can't run on Windows, where the pages show only Windows.

Link to a crate as `/rust/orr_gpu/` and to a type as `/rust/orr_gpu/commandlist/`: the paths are
lowercase. The build checks these links like any other. The script stops on a doc link it can't
place, and when a new nightly changes the JSON format, so moving to a newer nightly means
changing `NIGHTLY` and `FORMAT_VERSION` together.

## The Slang API

`src/slang-api.ts` writes the Slang API reference into `src/content/docs/slang/`, which git
ignores: a page per crate, module and type that a crate's `lib.slang` exports, read from the
same commit. It runs `cargo run -p xtask -- slang-api`, which loads each crate's Slang API the
way its build does, through Slang's reflection, and reads each declaration and its `///` doc from
the source. That command fails, and the site build with it, on an exported module or
declaration without a doc, and lists each one. `bun run api` runs both scripts.

Link to a module as `/slang/orr_scene/hit/` and to a type as `/slang/orr_shaders/trace/hit/`:
the paths are lowercase, with the module path's dots as slashes. Both references share their
page helpers (`src/api-pages.ts`) and styles (`src/styles/api.css`).

The two references link to each other, so each script also reads what the other one reads.
A Slang module links to the Rust module with the same path, a Slang struct to the Rust type the
build generates from it (whose docs end "Declared in Slang module ..."), and the Rust pages link
back. A Rust path in a Slang doc's code span, as `` `orr_pack::subd` ``, links to its Rust page;
the front of the path may leave out modules, as `` `PatchParam::levels` ``. The Slang script
lists those it can't place. None of this changes the docs rustdoc and docs.rs show.

## Markdown for agents

The site also serves each page's Markdown, with its title and description on top, at its path
with `.md` in place of the trailing slash (`/guides/scenes.md`, and `/index.md` for the home
page), and an [`llms.txt`](https://llmstxt.org/) that lists the pages in sidebar order.
`src/llms.ts` and the routes in `src/pages/` write them, so a new page needs nothing more.

## Checks

`bun run check` runs `bun install --frozen-lockfile`, so it checks against the locked
dependencies, then Biome, which lints and formats the TypeScript, JSON and Astro files, and
`astro check`, which type-checks them under strict TypeScript and checks every page's front
matter. The commit hook runs it when a file under `docs/` changes, and CI's site job runs it
before the build.
`bunx biome check --write` fixes formatting and import order.
