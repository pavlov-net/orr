---
title: Use orr in your crate
description: Depending on orr from git, the toolchain it needs, and where its build finds Slang.
sidebar:
  order: 3
---

Depend on orr from git at a fixed commit. Add `orr_cook` if you cook
assets at run time, and `orr_math` for the vector and transform types orr's API takes:

```toml
[dependencies]
orr = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_cook = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_math = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
```

Cargo checks your toolchain against orr's `rust-version` and says if it's too old. On x86-64,
build your crate with the same `target-cpu` as orr's `.cargo/config.toml`, in your own
`.cargo/config.toml`'s `rustflags`.

orr's build compiles Slang, so it needs the tools `setup` fetches. Run
`cargo run -p setup -- --no-tools` in a checkout of orr at that commit, and again in a new checkout
when you move `rev`. Then set `ORR_TOOLS` to that checkout's `.tools` folder and `ORR_SLANGC` to
the `slangc` in it, at `.tools/slang-<version>/bin/slangc` (`slangc.exe` on Windows). Both must be
absolute paths.

Next, the [guides](/guides/overview/) walk through what an orr program does.
