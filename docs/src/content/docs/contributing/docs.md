---
title: Writing the docs
description: How this site is built, where its pages go, and how to check them before a commit.
---

This site lives in the `docs/` folder of the orr repository, so a guide changes in the same pull
request as the code it describes. It's an [Astro Starlight](https://starlight.astro.build/) site
that runs on [Bun](https://bun.sh/).

## Set up

Install Bun, then install the site's dependencies once, and again after `bun.lock` changes:

```sh
cd docs
bun install
```

`bun run dev` serves the site at `http://localhost:4321/orr/` and reloads it as you edit.
`bun run build` writes it to `docs/dist/`, with its search index.

## Add a page

Pages are Markdown or MDX files under `src/content/docs/`, and each needs a `title` in its front
matter. The sidebar lists each folder's pages on its own, so a new page in `guides/` needs no
other change. A new folder needs a group in `astro.config.ts`.

The site is served under `/orr/`, so links between pages start with it, such as
`/orr/start/build/`. The build fails on a link in a page's text to a page or heading that
doesn't exist. It doesn't check links in front matter or in `astro.config.ts`.

## The Rust API

The Rust API reference is the rustdoc of each crate that publishes: crates marked
`publish = false`, such as tests, tools and examples, are left out. The CI docs job builds it from
the same commit, and it's published under `/orr/rust/`, next to this site. Link a crate's docs
from a guide as `/orr/rust/orr_gpu/`, for example. The build doesn't check those links, and
`bun run dev` doesn't serve them.

## Checks

`bun run check` runs `bun install --frozen-lockfile`, so it checks against the locked
dependencies, then Biome, which lints and formats the TypeScript, JSON and Astro files, and
`astro check`, which type-checks them under strict TypeScript and checks every page's front
matter. The commit hook runs it when a file under `docs/` changes, and CI runs it with the build.
`bunx biome check --write` fixes formatting and import order.
