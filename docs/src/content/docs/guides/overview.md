---
title: How orr works
description: The mental model, core types, and conventions behind an orr application.
sidebar:
  order: 1
---

Before writing renderer code, it helps to know how orr is put together. Unlike traditional
engines that hide the GPU behind a scene graph and a render graph, orr is deliberately direct: you
write plain data into GPU memory in a fixed frame order, and the GPU takes it from there.

## The core pieces

Every orr application is built from six concepts:

```text
Device (GPU, queues, pipelines)
 ├── Display (optional: presents frames to your window)
 └── Renderer (shared asset state, streaming, loading workers)
      ├── MountId ──▶ cooked .orr packs (models, textures, layouts, clips)
      ├── SceneId ──▶ instances, transform groups, lights, environment, medium
      └── ViewHistoryId ──▶ persistent per-camera temporal state
```

- **Device** ([`orr::gpu::Device`](/rust/orr_gpu/device/)): The GPU, its command queues, and its
  pipelines. Created once per process.
- **Display** ([`orr::output::Display`](/rust/orr_output/display/)): Owns the swapchain and
  presentation thread for one window (borrowed via `raw-window-handle`). Optional: headless or
  texture-only apps don't need one.
- **Renderer** ([`orr::Renderer`](/rust/orr/renderer/)): Holds mounted asset packs, streaming
  pools, and any number of scenes. Drives the frame loop.
- **Pack** ([`MountId`](/rust/orr_scene/mountid/)): An archive file (or in-memory buffer) produced
  ahead of time by [`orr_cook`](/rust/orr_cook/). You mount packs on the renderer and look up their
  models, layouts, and textures.
- **Scene** ([`SceneId`](/rust/orr_scene/sceneid/)): A world containing placed model instances,
  transform groups, lights, decals, domes, and an optional sky/environment and medium.
- **View history** ([`ViewHistoryId`](/rust/orr_scene/viewhistoryid/)): Carries temporal state from
  one frame to the next for a camera: auto-exposure adaptation, light sampling feedback, and the
  temporal history that DLSS or MetalFX blends.

orr's own types live at its root ([`orr::Renderer`](/rust/orr/renderer/),
[`orr::Frame`](/rust/orr/frame/), [`orr::LitView`](/rust/orr/litview/)), while its sub-crates are
exposed as short modules ([`orr::gpu`](/rust/orr_gpu/), [`orr::scene`](/rust/orr_scene/),
[`orr::lighting`](/rust/orr_lighting/), [`orr::output`](/rust/orr_output/),
[`orr::pack`](/rust/orr_pack/), and [`orr::math`](/rust/orr_math/)).

## Things to know upfront

A few design choices affect how you write code from day one:

### 1. Everything is in physical units

orr doesn't use arbitrary intensity sliders:

- **Distances** are in meters (`DVec3` in world space so large worlds stay jitter-free).
- **Directional lights** (like the sun) use lux (`illuminance`).
- **Point and sphere lights** use candela (`intensity`).
- **Area lights and emissive materials** use nits (`cd/m²`, `luminance` /
  `emission_luminance`).
- **Auto exposure** adapts to real-world luminance automatically (starting from a configurable
  EV100), just like a camera.

### 2. Colors are linear Rec.2020

All lighting, materials, and light colors in orr are in linear Rec.2020, not sRGB / Rec.709.
[`orr_cook`](/rust/orr_cook/) converts imported textures and materials from glTF/USD automatically.
When you specify RGB colors in Rust code by hand, convert familiar linear Rec.709 values with
[`orr_color`](/rust/orr_color/):

```rust
let gold = orr_color::rec709_to_rec2020(orr::math::Vec3::new(1.0, 0.77, 0.34)).as_vec3();
```

### 3. Right-handed, Y-up coordinates

World space is right-handed with `+Y` up (matching glTF and `orr::math::camera::rh`). A camera's
`rotation` in [`LitView`](/rust/orr/litview/) is the world-from-view quaternion (so
`look_at_quat(eye, target, Vec3::Y).inverse()`).

### 4. Fixed frame order, no render graph

Your render thread drives every frame in the same sequence:

1. `begin_frame`: wait for the oldest in-flight frame and open a new one.
2. Write scene/material updates into mapped memory (optionally across worker threads) and call
   `prepare_view` for each view you will render.
3. `update_scenes`: apply your writes on the GPU, traverse LODs, and run any scene compute
   (such as atmosphere LUT updates).
4. `render_view`: trace camera rays, path trace lighting, denoise/upscale, tonemap, and draw UI.
5. `end`: run frame generation (if enabled), submit, and hand off to the present thread.

### 5. Async loading and background pipeline compilation

orr never stalls your window while reading archives, streaming meshlets/textures, or compiling
heavy GPU path-tracing pipelines. Instead, you lend worker threads to `renderer.loading()`. On a
first run, views render black (reporting [`RenderedView::compiling`](/rust/orr/renderedview/)
`== true`) while the window and UI stay completely responsive, then light up the moment compilation
finishes.

## Roadmap

The next guides walk through building a complete base application, step by step:

1. [Device, display, and renderer](/guides/renderer/): create the GPU device with pipeline
   caching, attach your window, and start loading workers.
2. [Cooking and loading assets](/guides/assets/): cook glTF/USD files (at startup or offline),
   mount packs, and look up models.
3. [Scenes, transforms, and lights](/guides/scenes/): create a scene, place and animate
   instances, and add physical lights.
4. [The frame loop and camera](/guides/frames/): drive the frame loop, control the camera, handle
   resizes/minimizing, and export screenshots and films.
5. [Sky, atmosphere, and environments](/guides/sky-and-environment/): add a physical sky with
   [`orr_atmosphere`](/rust/orr_atmosphere/) or an HDR environment dome.
6. [DLSS, MetalFX, display output, and UI](/guides/output-and-ui/): wire up ray reconstruction,
   frame generation, HDR/exposure settings, and an [`orr_egui`](/rust/orr_egui/) or
   [`orr_gpui`](/rust/orr_gpui/) overlay.
7. [Custom Slang shaders](/guides/custom-shaders/): link custom surfaces, displacement, geometry,
   and compute passes into orr.

After those, pick the guides that fit what you are building:

- [Trees, foliage, and wind](/guides/foliage/): forests that stay cheap far off and sway in the wind.
- [Terrain and grass](/guides/terrain/): your own land under your own materials, with grass on it.
- [Oceans and lakes](/guides/ocean/): water with waves, shores, and things that float.
- [Animated characters](/guides/characters/): play, blend, and adjust the animations of skinned
  models.
- [Physics, cloth, and hair](/guides/physics/): rigid bodies, ragdolls, cloth, and hair with Jolt.
- [Sound](/guides/sound/): what a listener hears through walls, around corners and by echoes, and
  playing it with FMOD.

If you want to read a complete working app alongside these guides, look at `examples/viewer.rs`
and `examples/src/scene.rs` in the repository.
