---
title: Link a sky and a medium
description: Linking orr_atmosphere's sky and air, or your own Slang, into orr's kernels.
sidebar:
  order: 6
---

Surfaces, displacement, skies and media are Slang functions linked into orr's kernels when your
crate builds. `RendererDesc::default()` links nothing. To add `orr_atmosphere`'s sky and air, as
`viewer` does, add `orr_atmosphere` and `orr_shaders` as dependencies, and `orr_shaders` with its
`build` feature as a build dependency. Then compile the kernels in your `build.rs`:

```rust
use orr_shaders::build::{Build, LinkPoint};

// `dep` reads the Slang roots orr_atmosphere publishes, so `link` finds its module by name.
Build::new()
    .expect("build")
    .dep("orr_atmosphere")
    .link(LinkPoint::Environment, "sky", "orr_atmosphere.atmosphere", "AtmosphereSky")
    .link(LinkPoint::Medium, "air", "orr_atmosphere.atmosphere", "AtmosphereMedium")
    .compile()
    .expect("kernels");
```

To link a type of your own, add the directory of its module with `include_as("my_crate", dir)`
and name the module under that prefix: `my_crate.ground` for `dir/ground.slang`.

Then include the generated `orr_kernels.rs` and pass its `KERNELS` as `RendererDesc::kernels`.
Create an `orr_atmosphere::AtmosphereState`, and pass it the sun's `LightId` with `set_lights` so
the sky is lit by it. Record its passes with `AtmosphereState::record` in `update_scenes`, and
give the scene its environment and medium with `set_environment` and `set_medium`.
`examples/build.rs` and `examples/src/scene.rs` show the whole setup.
