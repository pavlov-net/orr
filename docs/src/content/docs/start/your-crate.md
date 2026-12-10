---
title: Use orr in your crate
description: Depending on orr from git, the toolchain it needs, and where its build finds Slang.
sidebar:
  order: 3
---

orr isn't on crates.io yet. Depend on it from git at a fixed commit. Add `orr_cook` if you cook
assets at run time, and `orr_math` for the vector and transform types orr's API takes:

```toml
[dependencies]
orr = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_cook = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_math = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
```

Your crate needs Rust 1.100 or later. On x86-64, build it with `-C target-cpu=x86-64-v3` in
`.cargo/config.toml`'s `rustflags`, as orr does.

orr's build compiles Slang, so it needs the tools `setup` fetches. Run
`cargo run -p setup -- --no-tools` in a checkout of orr at that commit, and again in a new checkout
when you move `rev`. Then set `ORR_TOOLS` to that checkout's `.tools` folder and `ORR_SLANGC` to
the `slangc` in it, at `.tools/slang-<version>/bin/slangc` (`slangc.exe` on Windows). Both must be
absolute paths.

Next, the [guides](/orr/guides/overview/) walk through what an orr program does.
