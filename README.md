<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pavlov-net/orr/main/docs/src/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/pavlov-net/orr/main/docs/src/assets/logo-light.svg" alt="orr" height="72">
  </picture>
</h1>

[![crates.io](https://img.shields.io/crates/v/orr.svg)](https://crates.io/crates/orr)

orr (OpenPBR Raytracing Renderer) is an experimental path-tracing renderer for Rust, Vulkan, and
Apple silicon (Metal 4), built around OpenPBR materials and aimed at today's top-end GPUs and
tomorrow's hardware.

It starts from one question: *what would you build if you were starting now and looking ahead?*
All lighting is path traced, geometry is meshlets from the start, the GPU decides what to draw and
stream, and assets cook ahead of time into GPU-ready formats. There is no shadow-map fallback and
no legacy raster path carried along.

[Docs & Guides](https://orr.graphics/) ·
[Features](https://orr.graphics/start/features/) ·
[Setup](https://orr.graphics/start/setup/) ·
[Rust API](https://orr.graphics/rust/) ·
[Discord](https://discord.orr.graphics)

> [!NOTE]
> orr is in early development. Expect breaking changes to its APIs, asset formats and crate
> layout at any time.

## Highlights

- **Geometry:** Cluster LOD DAGs, two-pass HZB occlusion culling, hybrid mesh-shader and compute
  visibility rasterization, cluster acceleration structures and partitioned TLAS, opacity
  micromaps, GPU skinning, skeletal animation (`orr_animation`), Catmull-Clark subdivision, linear
  swept sphere strands, projected decals, and large-world origin rebasing.
- **Physics:** Rigid bodies, joints, and collision shapes cooked from USD and simulated with
  [Jolt](https://github.com/jrouwe/JoltPhysics), cloth made in code, and cooked hair simulated on
  the GPU, with blended poses and motion vectors (`orr_jolt`).
- **Streaming:** On-demand meshlet and sparse texture streaming, cooperative-vector neural texture
  compression (NTC), streaming instance pages and animation windows, GDeflate GPU decompression,
  and Win32 IoRing / Linux `io_uring` file I/O under adaptive VRAM budgets.
- **Lighting:** Verified real-time OpenPBR BSDF with shader execution reordering and an unbiased
  accumulation reference mode, feedback-guided many-light sampling and world radiance cache,
  dispersive glass with manifold next-event estimation and caustics, random-walk subsurface
  scattering, volumetric media, a spectral planetary sky (`orr_atmosphere`), a planet's
  clouds (`orr_clouds`), and an FFT ocean (`orr_ocean`).
- **Output:** Linear Rec.2020 rendering with Gran Turismo 7's tone mapping, live OS HDR/EDR
  adaptation, NVIDIA DLSS (ray reconstruction, super resolution, DLAA, frame generation, and
  Reflex) and Apple MetalFX (ray reconstruction, temporal upscaling, and frame interpolation),
  auto exposure, depth of field, motion blur, glare, and `orr_egui` / `orr_gpui` UI overlays.
- **Architecture:** Following Sebastian Aaltonen's
  [No Graphics API](https://www.sebastianaaltonen.com/blog/no-graphics-api): plain GPU-addressed
  structs, direct mapped uploads in a fixed frame order, compile-time linked Slang shaders, and
  offline or in-process asset cooking from glTF, USD, MaterialX, and OpenVDB (`orr_cook`).

See the [full feature list](https://orr.graphics/start/features/) on the docs site for details.

## Getting started

```sh
cargo run -p orr_examples --example viewer
```

[Setup](https://orr.graphics/start/setup/) covers prerequisites (including DLSS on Windows and
Linux and MetalFX on macOS), [Create your app](https://orr.graphics/start/your-app/) walks through depending
on orr from your own project, and [Try the examples](https://orr.graphics/start/examples/) lists
the other demos.

For working on orr itself, see the [Contributing guide](https://orr.graphics/contributing/).
