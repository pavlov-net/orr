---
title: Try the examples
description: Run orr's built-in example programs and preview your own glTF or USD scenes.
sidebar:
  order: 5
---

If you want to see orr running right away, or check a working reference for a specific feature,
the repository includes a set of runnable programs in `examples/`.

Install [Bazelisk](https://github.com/bazelbuild/bazelisk) (`winget install Bazel.Bazelisk` on
Windows, or `brew install bazelisk`) and your system's
[OS dependencies](/start/setup/#2-install-os-dependencies-and-platform-sdks). Then run any example
from anywhere in your `orr` checkout:

```sh
bazelisk run //examples:<name>
```

[Bazel](https://bazel.build/) downloads the Rust and Slang versions orr needs. On Windows and
Linux, add `--dlss` before the example's name to download NVIDIA's DLSS SDK and build with it.

An example's own flags go after `--`. Bazel starts it in a directory of its own, so give every file
an absolute path, such as `$PWD/scene.glb` in a shell or PowerShell.

:::note[With Cargo]
After all of [Setup](/start/setup/), Cargo runs the examples too, from the repository root, and takes
relative paths: `cargo run -p orr_examples --example <name> -- <flags>`. `physics` also needs
`--features jolt`, and `gpui-overlay` needs `--features gpui`.
:::

## Start with `viewer`

```sh
bazelisk run //examples:viewer
```

`viewer` path traces a small cooked showcase scene (gold knot, glossy and mirror spheres, glowing
panel) under `orr_atmosphere`'s physical sky, with auto exposure, an `egui` telemetry readout, and
ray reconstruction with DLSS, MetalFX or Open Image Denoise.

:::note[First-run pipeline compilation]
The very first time you run an example, orr compiles its GPU path-tracing pipelines in the
background. That takes a few minutes: the window stays black while they compile (its title bar
shows progress), and remains responsive. Every launch after that takes the compiled pipelines
from a cache on disk.
:::

## Preview your own glTF or USD file

`scene-viewer` cooks any `.gltf`, `.glb`, `.usd`, `.usda`, `.usdc`, or `.usdz` file at startup and
displays it through its cameras (or frames the scene automatically if it has none), along with an
interactive control panel for the sky, sun, fog, exposure, and real-time vs reference mode:

```sh
bazelisk run //examples:scene-viewer -- $PWD/path/to/scene.glb
```

It also opens a `.orr` pack, without cooking anything. Cook a large scene once with the
[`orr_cook` command](/guides/assets/#option-b-cook-offline-with-the-orr_cook-cli), which runs with
Cargo and so needs all of [Setup](/start/setup/), then view the pack:

```sh
cargo run --release -p orr_cook -- build assets/manifest.toml
bazelisk run --config=release //examples:scene-viewer -- $PWD/assets/out/world.orr
```

For a large glTF scene, set two options on the source in the manifest:

```toml
gltf = { path = "world.gltf", settings = { layout = "meshes", mesh = { lod = "dag" } } }
```

`layout` cooks each mesh once and places its copies as instances, and `lod` cooks cluster levels of
detail that stream from disk. Without `lod`, the pack's whole geometry loads when it mounts.

In the window, WASD moves, Q and E sink and rise, Shift moves faster, and dragging with the right
mouse button looks around. `--speed` and the panel set the speed.

Useful flags for `scene-viewer`:

- `--asset NAME`: pick the scene to view from a pack that holds several.
- `--camera NAME`: select a camera by name or USD prim suffix.
- `--reference`: render the unbiased accumulation reference instead of real-time mode.
- `--no-reconstruction`: inspect raw real-time path tracing without denoising.
- `--ev100 EV`: lock exposure to a manual EV100 instead of auto exposure.
- `--speed M/S`: how fast the keys move, 2 m/s by default; raise it for a large world.
- `--headless --out preview.png`: render offscreen without opening a window and save a PNG.

## Common flags

Most examples accept:

- `--headless`: render a fixed number of frames offscreen with no window.
- `--frames N`: stop after `N` frames.
- `--out file.png`: save the final frame as a PNG (works both headless and windowed).
- `--still`: keep the camera stationary (many examples average still frames for comparison).
- `--reference`: switch to the unbiased accumulation reference path tracer.

## Example catalog

### Basics & viewing

| Example | What it demonstrates |
| --- | --- |
| `viewer` | Complete starter app: cooked scene, physical sky, auto exposure, ray reconstruction, and `egui` overlay. Great reference for structuring your own app (`examples/viewer.rs` + `examples/src/scene.rs`). |
| `scene-viewer` | Cooking and placing arbitrary glTF and USD layouts (`add_partition`), USD lights/cameras, subdivision cages, and an interactive `egui` panel. `examples/usd/glass_bar.usda` is a bar full of glasses and bottles to try it on. |
| `cornell-box` | Classic Cornell box path tracing benchmark. |
| `sponza` | Downloading, cooking, and flying through Sponza. |

### Lighting, materials & sky

| Example | What it demonstrates |
| --- | --- |
| `sky` | `orr_atmosphere`'s spectral sky and aerial haze, with towers fading into the air (`--fog` adds height fog). |
| `dielectrics` | Displaced water, nested glass, absorption, caustics, and random-walk subsurface scattering (`--dive`, `--turbid`). |
| `many-lights` | Night square lit by many local lights and emissive signs guided by per-pixel light feedback. |
| `night-scenes` | Four places at night in which people walk and lights move (`--place`): a market street with some 260 lamps, a living room with a door onto a bright hall, a workshop full of metal, and a dark hall lit by a carried torch. Downloads CC0 models and textures from Poly Haven; `--bare` leaves them out. |

### Animation, geometry & streaming

| Example | What it demonstrates |
| --- | --- |
| `skinned` | A field of skinned, animated tentacles driven by `orr_animation` with GPU skinning and cluster RT templates. |
| `ocean` | `orr_terrain`'s sea around an islet of its ground: waves out to the horizon that calm up the beach, whitecaps, and a buoy riding them on a surface query (`--wind`, `--height`, `--at`, `--look`), with a view from under water (`--dive`). |
| `terrain` | `orr_terrain`'s ground on 16 km of mountains from a formula: soil, meadow, gravel, and rock from downloaded CC0 photographs, whose repeats never show. |
| `dense-vegetation` | Forest, a meadow of `orr_terrain`'s grass, pond, and particles over a large heightfield (pass `--synthetic` to generate stand-in trees without external content). |
| `bench` | GPU timings along fixed camera routes. Try `--script lakeside` with optional GLB or USD trees, static or rigged, via `--grove FILE`, and `--grove-node NAME` to pick trees out of a file that holds several. |
| `rigid-parts` | Articulated rigid-part animation. |
| `physics` | A USD stage simulated with Jolt through `orr_jolt`: crates, a lantern on a chain, a motor, a bridge that breaks, a cloth, and a person with hair and loose clothes who falls over when something hits them. Space throws balls, the left mouse button drags things around, and `C` (or `--shapes`) draws the collision shapes. `--setting` picks the air and the light: `yard`, `fog`, `dusk`, or `smoke`. |
| `nvidia-forest` | The content pack of NVIDIA's forest ray tracing sample, from a copy you download (`--scene DIR`): SpeedTree plants on instance pages across 5 km of `orr_terrain`'s ground and grass, swaying near the camera, with ferns and stones scattered around it. `--stand X,Z,YAW,PITCH,FOV` puts the camera at eye height. |
| `streaming-stress` | Heavy meshlet and texture streaming under VRAM budgets. |

### Display output, reconstruction & UI

| Example | What it demonstrates |
| --- | --- |
| `reconstruction` | DLSS (Windows and Linux) or MetalFX (macOS) ray reconstruction and frame generation with live hotkeys (`F` frame gen, `R` ray reconstruction, `H` HDR/SDR, `G` glare, `B` motion blur). |
| `hdr-calibration` | HDR/SDR display encodings and calibration patterns. |
| `gpui-overlay` | Compositing a GPUI interface through orr's UI hook. |

Check the doc comment at the top of any file in `examples/` for its full list of flags and
controls.
