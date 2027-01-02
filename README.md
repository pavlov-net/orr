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

- **Geometry:** Cluster LOD DAGs, traced camera rays into a visibility buffer, cluster acceleration
  structures and partitioned TLAS, opacity micromaps, GPU skinning, skeletal animation
  (`orr_animation`), Catmull-Clark subdivision, hair and fur strands, forests that sway in the wind,
  terrain, fields of grass and an FFT ocean (`orr_terrain`), Gaussian splats, projected decals, and
  large-world origin rebasing.
- **Physics:** Rigid bodies, joints, and collision shapes cooked from USD and simulated with
  [Jolt](https://github.com/jrouwe/JoltPhysics), cloth made in code, and cooked hair simulated on
  the GPU, with blended poses and motion vectors (`orr_jolt`).
- **Liquids:** Water simulated on the GPU as it pours, splashes, sloshes and fizzes in a glass
  (`orr_liquid`).
- **Sound:** Walls that muffle, corners that sound bends around and rooms that echo, traced on the
  GPU through the same geometry as light and played by [FMOD](https://www.fmod.com/) (`orr_fmod`) or
  your own audio engine.
- **Streaming:** On-demand meshlet and sparse texture streaming, cooperative-vector neural texture
  compression (NTC), streaming instance pages and animation windows, GDeflate GPU decompression,
  and Win32 IoRing / Linux `io_uring` file I/O under adaptive VRAM budgets.
- **Lighting:** Verified real-time OpenPBR BSDF with shader execution reordering and an unbiased
  accumulation reference mode, feedback-guided many-light sampling and world radiance cache,
  dispersive glass with manifold next-event estimation and caustics, random-walk subsurface
  scattering, volumetric media, and a spectral planetary sky with wind and clouds
  (`orr_atmosphere`).
- **Output:** Linear Rec.2020 rendering with Gran Turismo 7's tone mapping, live OS HDR/EDR
  adaptation, NVIDIA DLSS (ray reconstruction, super resolution, DLAA, frame generation, and
  Reflex), Apple MetalFX (ray reconstruction, temporal upscaling, and frame interpolation), Open
  Image Denoise 3 (denoising and temporal upscaling on other Vulkan GPUs), auto exposure, depth of
  field, motion blur, glare, film and image export, and `orr_egui` / `orr_gpui` UI overlays.
- **Architecture:** Following Sebastian Aaltonen's
  [No Graphics API](https://www.sebastianaaltonen.com/blog/no-graphics-api): plain GPU-addressed
  structs, direct mapped uploads in a fixed frame order, compile-time linked Slang shaders, and
  offline or in-process asset cooking from glTF, USD, MaterialX, and OpenVDB (`orr_cook`).

See the [full feature list](https://orr.graphics/start/features/) on the docs site for details.

## Getting started

orr runs on NVIDIA RTX GPUs on Windows and Linux, and on Macs with an M3 or later. It should also run
on recent AMD GPUs, and on Intel Arc on Linux, but is untested there. See
[which GPUs it supports](https://orr.graphics/start/introduction/#hardware-and-platform-support).

With [Bazelisk](https://github.com/bazelbuild/bazelisk) installed:

```sh
bazelisk run //examples:viewer
```

[The `orr` command](https://orr.graphics/start/cli/) plays your own USD or glTF scene in a window, or
renders it to a film or an image:

```sh
bazelisk run --config=release //cli:orr -- render boat.usd --out boat.mp4
```

[Setup](https://orr.graphics/start/setup/) covers prerequisites (including DLSS on Windows and
Linux and MetalFX on macOS), [Create your app](https://orr.graphics/start/your-app/) walks through depending
on orr from your own project, and [Try the examples](https://orr.graphics/start/examples/) lists
the other demos.

For working on orr itself, see the [Contributing guide](https://orr.graphics/contributing/).
