---
title: Custom Slang shaders
description: Link custom Slang surfaces, displacement, geometry, skies, or media into orr's kernels, and compile your own compute passes.
sidebar:
  order: 8
---

orr has no runtime node-based material graph or shader plugin registry. Instead, custom rendering
logic is written in **[Slang](https://shader-slang.org/)** and **linked directly into orr's
kernels** when your crate builds, using [`orr_shaders::build::Build`](/rust/orr_shaders/build/build/) in your `build.rs`.

This gives your custom shaders full access to orr's data structures and zero runtime dispatch
overhead, while [`orr_shaders`](/rust/orr_shaders/) validates struct layouts and generates matching Rust bindings
automatically.

## Two ways to write Slang for orr

1. **Link into orr's built-in kernels (`Build::link`):** plug your own Slang types into orr's
   extension points (surfaces, displacement, procedural geometry, environment, medium, and the
   ground of terrain and grass).
2. **Compile standalone kernels (`Build::kernels`):** build your own compute or mesh shaders
   (for example to animate transforms, generate procedural fields, or run a post-processing hook)
   and invoke them through [`orr::gpu`](/rust/orr_gpu/).

## 1. Linking into orr's kernels

[`orr_shaders::build::LinkPoint`](/rust/orr_shaders/linkpoint/) exposes these extension points:

| `LinkPoint` | Slang interface | What it lets you customize |
| --- | --- | --- |
| `LinkPoint::Surface` | [`ISurface`](/slang/orr_scene/surface/isurface/) | Custom shading models / procedural surface evaluation (multiple types per build) |
| `LinkPoint::Displacement` | [`IDisplacement`](/slang/orr_scene/displacement/idisplacement/) | Custom procedural displacement on tessellated/subdivided geometry (multiple types) |
| `LinkPoint::Drawn` | [`IDrawn`](/slang/orr_scene/drawn/idrawn/) | Procedural geometry drawn into the visibility buffer and resolved in shading (multiple types) |
| `LinkPoint::Environment` | [`IEnvironment`](/slang/orr_lighting/environment/ienvironment/) | Sky / background environment evaluation (at most one per build, e.g. [`AtmosphereSky`](/slang/orr_atmosphere/atmosphere/atmospheresky/)) |
| `LinkPoint::Medium` | [`IMedium`](/slang/orr_lighting/media/imedium/) | Participating medium / atmospheric scattering (at most one per build, e.g. [`AtmosphereMedium`](/slang/orr_atmosphere/atmosphere/atmospheremedium/)) |
| `LinkPoint::Site` | [`ISite`](/slang/orr_terrain/grass/inputs/isite/) | The ground that [`orr_terrain`](/rust/orr_terrain/)'s grass grows on, and how densely (at most one per build) |
| `LinkPoint::Land` | [`ILand`](/slang/orr_terrain/ground/land_inputs/iland/) | The heights and layers of the land that `orr_terrain`'s ground shows and its ocean calms over (at most one per build) |

### Registering your shader directory and linking types

Place your `.slang` files in a folder in your crate (for example `shaders/`), mount that folder
under a module prefix with `include_as`, and link each type in `build.rs`:

```rust
// build.rs
use orr_shaders::build::{Build, LinkPoint};

fn main() {
    Build::new()
        .dep("orr_atmosphere")
        .include_as("my_app", "shaders")
        // Link orr_atmosphere's sky and air:
        .link(LinkPoint::Environment, "sky", "orr_atmosphere.atmosphere", "AtmosphereSky")
        .link(LinkPoint::Medium, "air", "orr_atmosphere.atmosphere", "AtmosphereMedium")
        // Link your own surface type from shaders/terrain_surface.slang:
        .link(LinkPoint::Surface, "terrain", "my_app.terrain_surface", "TerrainSurface")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
```

With `include_as("my_app", "shaders")`, a file at `shaders/terrain_surface.slang` is
imported and linked as `"my_app.terrain_surface"`.

Then include the generated `orr_kernels.rs` and pass `&KERNELS` in [`RendererDesc::kernels`](/rust/orr_scene/rendererdesc/):

```rust
mod linked {
    include!(concat!(env!("OUT_DIR"), "/orr_kernels.rs"));
}

let desc = RendererDesc {
    kernels: &linked::KERNELS,
    ..RendererDesc::default()
};
```

A linked sky, medium, site or land that reads data takes a pointer to a record of yours. Say in Rust
which Slang type reads the record ([`EnvironmentData`](/rust/orr_scene/environmentdata/),
[`MediumData`](/rust/orr_scene/mediumdata/), [`SiteData`](/rust/orr_terrain/grass/sitedata/) or
[`LandData`](/rust/orr_terrain/ground/landdata/)), and orr panics if the kernels link another type
there, or none.

`IEnvironment.radiance` receives a uniform `jitter` in `[0, 1)` to offset a ray march.
`IMedium.step` supplies sample distances and lengths. For even steps, delegate to `NoMedium.step`.
`IMedium.layer` supplies radiance, transmittance, distance and displacement for detail finer
than the froxel grid. Set `MediumData::LAYERED` for records that use it, and override
`light_through` and the `flight` functions, by which directional lights and the accumulation
reference cross the layer. A medium without a layer returns `no_layer()`, keeps those functions'
defaults and leaves the flag clear.

For a complete working example of linking shading ([`ISurface`](/slang/orr_scene/surface/isurface/)) alongside
[`orr_atmosphere`](/rust/orr_atmosphere/), look at how `examples/build.rs` links the grass of
[`orr_terrain`](/rust/orr_terrain/) in the repository. [Terrain and grass](/guides/terrain/) walks
through a land and a site of your own.

### Inspect lighting on clay

Add `.wrap_surfaces("orr_scene.clay", "ClaySurface")` before `.compile()` to shade opaque
surfaces as matte gray under the same lights. This wraps the standard surface and all linked
types together, so their ids stay the same. The wrapper preserves coverage, normal maps, depth
offsets and emission, and leaves glass and hair alone. To build both versions, give each its own
`.out_dir(...)` as in `examples/build.rs` and choose the kernel set in `RendererDesc`.

A wrapper implements `ISurfaces` and takes the original `S : ISurfaces` as its type parameter.
Only one wrapper can be linked in a build.

### What a surface or displacement may leave to orr

`IDisplacement` needs only `displace`, and `ISurface` only what your surface changes. The rest have
defaults that are right for any type, and are worth writing where your type knows better:

- **`IDisplacement.longest_segment`** says how long the segments along an edge may be for the drawn surface to lie
  within an error of the displaced one. By default they are as short as the error itself. A type that
  knows where its surface is smooth gets the same picture from far fewer triangles, and one that pulls
  points far apart can ask for shorter ones there. The patches on both sides of an edge ask separately
  and must get the same bits, so mark the arithmetic `precise`.
- **`IDisplacement.displaced_point`** gives a vertex its place together with the displaced surface's
  normal, which orr otherwise finds by displacing four more points around it. It may also leave four
  words there. With `ProducerDesc::displaced_words` the entry keeps them, and a linked surface reads
  those of its hit's corners by `displaced_words`, so what is costly to work out is worked out once
  for each vertex and not again at every hit.
- **`IDisplacement.displaced_sphere`** bounds where the points of a sphere are moved to. orr dices what is out of
  sight coarser, and by default only knows that the surface lies within the entry's
  `displacement_reach`. A close bound keeps triangles from going to what isn't seen.
- **`ISurface.pick`** chooses another material of the scene for a hit, textures and all, such as the
  layer of ground that lies there: `i.show(id)`. It comes before the methods that shade the hit. Give
  the materials it may pick to `MaterialWriter::set_picks`, and orr keeps the code they need and finds
  the light they give, also when they change later. The hit's own material still says what its walls,
  interior and coverage are, so only a dielectric may show another, and solid glass keeps bending light
  by its own index and specular weight. Where several materials share a point, pick one by chance with
  `i.context.chance`, a random number from 0 to 1 of the hit's own, and the likeliest where it is
  negative. Light sampling asks for the material with no footprint and no view, so where one of them
  emits, the choice must not depend on who looks at the point or from which side. It expects each
  point to be as bright as the brightest of them, so a surface that glows only here and there is
  noisier than one split into sections by what glows. Of a cooked mesh it takes the sections that were
  cooked as emissive, as with any material, and leaves the others to the rays that meet them.

## 2. Compiling standalone compute or mesh kernels

If you want to run your own GPU compute passes in [`Frame::update_scenes`](/rust/orr/frame/), [`ViewHooks::scene_referred`](/rust/orr/viewhooks/),
or `ViewHooks::display_linear`, use [`Build::kernels`](/rust/orr_shaders/build/build/) in `build.rs`:

```rust
// build.rs
use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("shaders")
        .dep("orr") // lets your Slang shaders `import orr_scene;` / `orr_lighting;` / `orr_color;`
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
```

The [Slang API](/slang/) lists what each crate's module exports to your shaders (including [`orr_scene`](/slang/orr_scene/), [`orr_lighting`](/slang/orr_lighting/), [`orr_color`](/slang/orr_color/), and [`orr_atmosphere`](/slang/orr_atmosphere/)).

Include the generated `orr_shaders.rs` in your crate:

```rust
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
```

`orr_shaders` reflects every kernel's root struct and generates matching `#[repr(C)]` Rust types
(checked against SPIR-V layout at compile time), plus module descriptors you can turn into
pipelines via `renderer.compute_pipeline(...)` or `renderer.mesh_pipeline(...)`.

A kernel of yours can use a link point too, as one does that places flowers where `orr_terrain`'s
grass grows. Compile it in the build that links the types, with `.kernels("shaders")` beside the
`.link` calls: `KERNELS` then holds it with your types in it, and `renderer.compute_pipeline(...)`
takes it from there. If the set lacks the kernel, that call fails and names the link point.

:::tip[Multiple `Build` calls in one `build.rs`]
If your `build.rs` compiles more than once, such as for more than one linked kernel set, give each
build its own directory under `OUT_DIR` with `.out_dir("linked")` so they don't overwrite each other.
See `examples/build.rs`.
:::

## Shader hot-reload during development

Enable the `hot-reload` feature on `orr` in dev builds to watch your Slang sources on disk,
recompile modified kernels automatically, and swap their GPU pipelines at the start of the next
frame ([`Frame::reloads()`](/rust/orr/frame/) reports what reloaded).
