# orr's docs site

This folder holds the site at https://orr.graphics/, so a guide changes in the same pull
request as the code it describes. It's an [Astro Starlight](https://starlight.astro.build/)
site that runs on [Bun](https://bun.sh/).

## Set up

Install Bun and [Bazelisk](https://github.com/bazelbuild/bazelisk). Install the site's dependencies
once, and again after `bun.lock` changes:

```sh
cd docs
bun install
```

`bun run dev` serves the site at `http://localhost:4321/` and reloads it as you edit.
`bun run build` writes it to `docs/dist/`, with its search index. Both first have Bazel write the
crates' Rust and Slang APIs as JSON (`bun run api`), and turn that into pages (`bun run pages`), as
described below.

## Add a page

Pages are Markdown or MDX files under `src/content/docs/`, and each needs a `title` in its front
matter. The sidebar lists each folder's pages on its own, so a new page in `guides/` needs no
other change. A new folder needs a section in `src/sidebar.ts`.

Link between pages from the site's root, such as `/start/setup/`. The build fails on a link in a
page's text to a page or heading that doesn't exist. It doesn't check links in front matter or in
`astro.config.ts`.

## Pictures

Pages show pictures with the `Renders` component (`src/components/Renders.astro`), by name, so a page
that has some is `.mdx`. The pictures are in a repository of their own,
[orr_media](https://github.com/pavlov-net/orr_media), so that every clone of orr doesn't carry each
one there ever was. Here, `src/assets/renders/` has a small JSON file for each, with its address and
SHA-256.

To add or replace one, with git set up to push to orr_media:

```sh
bun run pictures:add --note "scene-viewer examples/usd/glass_bar.usda --camera Bar --ev100 9, orr 25026e0d, RTX 5090, DLSS ray reconstruction" path/to/glass-bar.png
```

The note goes into the JSON file, for whoever has to make the picture again: the command, orr's commit,
the GPU and the denoiser, and anything that isn't in orr, such as a camera of your own. It holds for
every file given. Add the picture at the size it was rendered: the build makes the smaller ones that
pages show.

This converts the picture to WebP unless it already is, pushes it to a new branch of orr_media under
the file's name and a hash of its content, and writes the JSON file for you to commit here. Open the
pull request in orr_media that it links to, which shows the picture. The JSON file names the
picture's commit in that pull request, which GitHub keeps, so the two pull requests can merge in
either order. The picture is **public from the push on**, before any review, and for good: GitHub
keeps a pull request's commits even after a force push, and only its support can remove them. Show
only assets whose license allows it, and credit them in the caption.

`bun run dev` and `bun run build` download the pictures they don't have yet, and fail on one that is
missing, isn't WebP or doesn't match its hash. Each version's site is built with its own copies, so
the published docs don't read orr_media.

`bun run renders` renders the `sky-` pictures into `renders/`, for you to look at and add.

## The Rust API

`src/rust-api.ts` writes the Rust API reference into `src/content/docs/rust/`, which git
ignores: a page per crate, module and type of each crate that publishes (crates marked
`publish = false`, such as tests, tools and examples, are left out). It reads the JSON that
`bazelisk build //crates:api` has rustdoc write for each of them.

The pages show the API on Windows and macOS, orr's primary platforms: Bazel documents the crates
for both, whichever machine it runs on, and the script merges the two versions of a page into one.
A page, item or list row that only some platforms have says which, and a doc comment that
differs by platform, as the Vulkan and Metal backends' can, shows once for each. Documenting a crate
links nothing, so its dependencies' C and C++ code goes to a stand-in for the compiler
(`bazel/docs/stand_in.rs`), and neither platform's SDK needs installing.

Link to a crate as `/rust/orr_gpu/` and to a type as `/rust/orr_gpu/commandlist/`: the paths are
lowercase. The build checks these links like any other. The script stops on a doc link it can't
place, and when a new release of Rust changes the JSON's format: update `FORMAT_VERSION` and the
types below it to match.

## The Slang API

`src/slang-api.ts` writes the Slang API reference into `src/content/docs/slang/`, which git
ignores: a page per crate, module and type that a crate's `lib.slang` exports. It reads what
`bazelisk build //crates:slang_api` writes, which loads each crate's Slang API the way its build
does, through Slang's reflection, and reads each declaration and its `///` doc from the source.
That build fails, and the site's with it, on an exported module or declaration without a doc, and
lists each one.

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

## Versions

orr.graphics serves a build of the site for each version, each from a folder of its own: main's
from `/main/`, and each release's from the folder `src/versions.ts` names, such as `/v0.1/` for
0.1.x, which a later patch replaces. A path outside the folders, such as `/guides/scenes/`,
redirects to the same path in the newest release, or in main before the first release. The menu
beside the theme menu goes to the same page in another version.

`ORR_DOCS_VERSION=main bun run build` builds the site into main's folder, as CI does, and
`ORR_DOCS_VERSION=0.1.2` into a release's. Pages still link from the site's root, as
`/guides/scenes/`: the build puts the folder in front (`src/base.ts`). `bun run dev` serves the site
at the root, with no version menu.

The folders sit in a Cloudflare R2 bucket, `orr-docs`, beside `versions.json`, which lists the
releases. A Cloudflare worker, `worker/index.ts`, serves them at orr.graphics. `src/publish.ts`
uploads a build into its folder, sending only the files that changed, so publishing one version
never rebuilds or touches another. CI's publish job publishes main after each push. Publishing a
GitHub release runs release.yml, which builds the site at the release's tag and publishes it.
Starting release.yml by hand with a published release's version publishes its site again, built
from the branch or tag the run is started on, whose crates must still be at that version.
Cloudflare's Workers Builds deploys the worker from main when it changes, with the wrangler that
`worker/package.json` pins. That file and its npm lockfile serve only that build, so they need no
Bun version set in Cloudflare, and Dependabot bumps them.

Cloudflare and GitHub need this set up once. Before this lands on main:

- An R2 bucket named `orr-docs`, and an R2 API token with Object Read & Write on that bucket alone.
- A GitHub environment named `docs` that only `main` and `v*` tags may use, with the account's id in
  the variable `CLOUDFLARE_ACCOUNT_ID` and the R2 token's keys in the secrets `R2_ACCESS_KEY_ID` and
  `R2_SECRET_ACCESS_KEY`. Without it the publish jobs fail, and GitHub makes the environment for
  them with no branch rules.

After it lands, which leaves GitHub Pages serving its last build:

- Remove the GitHub Pages DNS records for orr.graphics, since the worker's custom domain adds its
  own, and switch Pages off.
- Connect orr to a Worker named `orr-docs` (the name in `worker/wrangler.jsonc`) through
  Cloudflare's GitHub app, which deploys it: production branch `main`, root directory
  `docs/worker`, build watch paths `docs/worker/*` and `docs/src/versions.ts`, and builds for
  non-production branches off.

## Checks

`bun run check` runs `bun install --frozen-lockfile`, so it checks against the locked
dependencies, then Biome, which lints and formats the TypeScript, JSON and Astro files, and
`astro check`, which type-checks them under strict TypeScript and checks every page's front
matter, and `tsc` for the worker, which has types of its own. The commit hook runs it when a file
under `docs/` changes, and CI's site job runs it before the build.
`bunx biome check --write` fixes formatting and import order.
