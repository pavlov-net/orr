---
title: Features
description: Everything orr brings to geometry, streaming, path-traced lighting, HDR output, asset cooking, and GPU-driven architecture.
sidebar:
  order: 2
---

orr is built from the ground up for modern Vulkan and Metal 4 GPUs without keeping older raster
fallbacks alongside. Here is what the renderer does, along with the guides and crates
behind each area.

## Geometry

- Meshlets in a cluster LOD DAG, coarser out of sight than in view
- Camera rays traced into a visibility buffer, through cluster acceleration structures and a
  partitioned TLAS, so the camera and the light see the same geometry
- A raster to turn to instead ([`ViewLighting::traced_primary`](/rust/orr_lighting/viewlighting/)):
  two-pass HZB occlusion culling, mesh shaders for large triangles and compute for small ones
- Opacity micromaps for alpha-tested geometry
- GPU skinning through cluster templates,
  [Catmull-Clark subdivision](https://graphics.pixar.com/opensubdiv/) and displacement as
  tessellated clusters, and strands as linear swept spheres
- Skeletal animation playback in [`orr_animation`](/rust/orr_animation/): clips with nested
  crossfades, two-bone IK, and pools of skinned instances posed on the GPU or CPU
- Terrain by [`orr_terrain`](/rust/orr_terrain/): your land's heights and materials as one surface,
  diced as finely as the screen asks, with cliffs that break into ledges, stones of real relief and
  textures that never show a repeat
- Fields of grass on that terrain or your own: real blades that sway in the wind, cast shadows and
  bounce light, and a look for the ground to take on where they are too far to tell apart
- An FFT ocean beside it: a wind sea with swell, in cascades, as displacement, filtered normals, sun
  glitter and whitecaps on a path-traced dielectric, calmed by the depth of your land
- Projected decals that every ray sees alike, runtime GPU mesh
  edits, and procedural geometry from your own GPU code
- Large-world precision with automatic render-origin rebasing

See [Scenes, transforms, and lights](/guides/scenes/) and [`orr_scene`](/rust/orr_scene/).

## Physics

- Rigid bodies, collision shapes, joints, motors, and physics materials authored with
  [UsdPhysics](https://openusd.org/release/api/usd_physics_page_front.html), cooked by
  [`orr_cook`](/rust/orr_cook/) and simulated with
  [Jolt](https://github.com/jrouwe/JoltPhysics) by [`orr_jolt`](/rust/orr_jolt/)
- Fixed steps, with poses blended for each frame and motion vectors for what moved
- Kinematic bodies that follow skeletal animation, and joints that break past their limits
- Cloth and other soft bodies made in code, which can hang from moving bodies, with normals that
  follow how they bend
- Clothes that follow a character's skeleton and move with it when it falls as a ragdoll
- Hair simulated on the GPU by Jolt's compute shaders, which lies on the head and flies when it
  moves
- Collision shapes, joints, and contacts drawn over the render for debugging

## Streaming

- Meshlet streaming: mesh pages and their cluster acceleration structures stream in as views need
  them
- Texture streaming through sparse images, driven directly by what shaders sample
- [Neural texture compression (NTC)](https://github.com/NVIDIA-RTX/RTXNTC) decoded on the GPU with
  cooperative vectors, with latents streamed as tiles
- Instance pages and animation windows that stream and evict, plus custom blobs streamed into your
  own buffers and images
- Fast async file I/O via Win32 IoRing on Windows and `io_uring` on Linux
  ([`orr_io`](/rust/orr_io/)),
  [GDeflate](https://github.com/NVIDIA/libdeflate/tree/gdeflate) GPU decompression for Vulkan packs
  (decoded on the CPU where the GPU can't), Zstandard where the CPU reads, and VRAM budgets that
  adapt when memory runs short

## Lighting and materials

- Hardware path tracing with shader execution reordering (SER), plus an unbiased accumulation
  reference mode with thin-lens camera rays
- Real-time [OpenPBR Surface](https://academysoftwarefoundation.github.io/OpenPBR/) BSDF, verified
  against the reference implementation
- Light selection across many lights (directional, point, sphere, area, emissive meshes, and
  environment domes), guided by per-pixel feedback, combined with BSDF sampling via MIS, plus a
  world radiance cache
- Optional ReSTIR DI light reuse at the first path vertex: light samples resampled across
  neighboring pixels and frames, for less noise in scenes with many lights
- Refractive glass and water with nested interiors, absorption, and hero-wavelength dispersion
  evaluated on every path ray
- Manifold next-event estimation (MNEE) for direct lighting from the sun and local lights through
  curved, normal-mapped, or rough refractive surfaces
- Caustics through glass and mirrors from photons traced into a world-space grid that keeps their
  light across frames, and a progressive photon map in the accumulation reference for specular
  paths that next-event estimation doesn't find
- Random-walk subsurface scattering
- Froxel fog, smoke, volumes from cooked or runtime data, and lit, fogged transparent particles
- Physically based spectral sky, sun, and moon in [`orr_atmosphere`](/rust/orr_atmosphere/), from
  the ground to space
- Clouds over a whole planet in [`orr_clouds`](/rust/orr_clouds/), from the ground to orbit, with
  multiple scattering, shadows on the air and the ground, and airflow simulated over mountains

See [Sky, atmosphere, and environments](/guides/sky-and-environment/) and
[`orr_lighting`](/rust/orr_lighting/).

## Output and UI

- HDR-first pipeline: rendering happens in linear Rec.2020 ([`orr_color`](/rust/orr_color/)), with
  HDR10 (PQ), scRGB, and SDR output adapting live to the display's OS settings
  ([`orr_window`](/rust/orr_window/))
- [Gran Turismo 7's tone mapping](https://blog.selfshadow.com/publications/s2025-shading-course/pdi/s2025_pbs_pdi_slides.pdf),
  gamut compression for SDR, and lights in physical units (meters, lux, candela, nits)
- [NVIDIA DLSS](https://github.com/NVIDIA/DLSS) ray reconstruction, super resolution, DLAA, and
  frame generation, with Reflex for low latency ([`orr_dlss`](/rust/orr_dlss/), enabled by default
  on Vulkan)
- [Apple MetalFX](https://developer.apple.com/documentation/metalfx) ray reconstruction, temporal
  upscaling and anti-aliasing, and frame interpolation ([`orr_metalfx`](/rust/orr_metalfx/),
  enabled by default on Apple silicon)
- [Open Image Denoise 3](https://github.com/RenderKit/oidn)'s temporal denoiser and upscaler in
  orr's own kernels, for Vulkan GPUs without DLSS ([`orr_oidn`](/rust/orr_oidn/))
- Auto exposure, auto white balance, local exposure, depth of field, motion blur, and glare, plus
  custom hooks before exposure and after tone mapping
- Transparent UI layer composited over presented (including generated) frames, with
  [`orr_egui`](/rust/orr_egui/) and [`orr_gpui`](/rust/orr_gpui/) integrations

See [DLSS, MetalFX, display output, and UI](/guides/output-and-ui/) and
[`orr_output`](/rust/orr_output/).

## Assets and cooking

- [`orr_cook`](/rust/orr_cook/) converts glTF 2.0, OpenUSD, MaterialX, OpenVDB, and image sources
  into GPU-ready `.orr` archives ([`orr_pack`](/rust/orr_pack/)): mesh pages, LOD DAGs, opacity
  micromaps, subdivision surfaces, BCn and NTC textures, sparse volume bricks, lights, domes, and
  animations
- Offline CLI or embedded library: run `orr_cook` as a build step or cook in process at run time
- Incremental and cached: content-hashed cook keys skip unchanged assets and reuse cached outputs

See [Cooking and loading assets](/guides/assets/).

## Architecture: No Graphics API

orr applies Sebastian Aaltonen's
[No Graphics API](https://www.sebastianaaltonen.com/blog/no-graphics-api) model across the entire
renderer, not just the device abstraction ([`orr_gpu`](/rust/orr_gpu/)):

- **Data, not objects.** The scene is plain structs in GPU memory addressed by 64-bit pointers and
  32-bit heap indices. There are no descriptor sets, vertex input layouts, resource states, or
  CPU-side scene mirrors to keep in sync.
- **Direct uploads, fixed frame order.** Updating a scene means writing into mapped upload memory
  and calling a small sequence of steps on one render thread, with no render graph or task
  scheduler. orr spawns only a loading thread and a present thread; everything else runs on your
  threads.
- **GPU-driven work.** LOD selection, culling, draw generation, streaming requests, and neural
  texture decoding all execute on the GPU.
- **Compile-time shader linking.** Custom skies, media, surfaces, and displacement are
  [Slang](https://shader-slang.org/) modules compiled directly into orr's kernels via
  [`orr_shaders`](/rust/orr_shaders/) (see the [Slang API](/slang/)), with no node graphs or runtime plugin registries.

For the hands-on developer mental model, continue to [How orr works](/guides/overview/).
