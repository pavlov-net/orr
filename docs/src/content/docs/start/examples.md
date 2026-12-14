---
title: Try the examples
description: Run orr's built-in example programs and preview your own glTF or USD scenes.
sidebar:
  order: 5
---

If you want to see orr running right away, or check a working reference for a specific feature,
the repository includes a set of runnable programs in `examples/`.

Make sure you've completed [Setup](/start/setup/) in your `orr` checkout first, then run any
example from the repository root:

```sh
cargo run -p orr_examples --example <name>
```

## Start with `viewer`

```sh
cargo run -p orr_examples --example viewer
```

`viewer` path traces a small cooked showcase scene (gold knot, glossy and mirror spheres, glowing
panel) under `orr_atmosphere`'s physical sky, with auto exposure, an `egui` telemetry readout, and
DLSS or MetalFX ray reconstruction when available.

:::note[First-run pipeline compilation]
The very first time you run an example, orr compiles its GPU path-tracing pipelines in the
background. That takes a few minutes: the window stays black while they compile (its title bar
shows progress), and remains responsive. Every launch after that loads the compiled pipelines from
the disk pipeline cache/store in under a second.
:::

## Preview your own glTF or USD file

`scene-viewer` cooks any `.gltf`, `.glb`, `.usd`, `.usda`, `.usdc`, or `.usdz` file at startup and
displays it through its cameras (or frames the scene automatically if it has none), along with an
interactive control panel for the sky, sun, fog, exposure, and real-time vs reference mode:

```sh
cargo run -p orr_examples --example scene-viewer -- path/to/scene.glb
```

Useful flags for `scene-viewer`:

- `--camera NAME`: select a camera by name or USD prim suffix.
- `--reference`: render the unbiased accumulation reference instead of real-time mode.
- `--no-reconstruction`: inspect raw real-time path tracing without DLSS/MetalFX denoising.
- `--ev100 EV`: lock exposure to a manual EV100 instead of auto exposure.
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
| `scene-viewer` | Cooking and placing arbitrary glTF and USD layouts (`add_partition`), USD lights/cameras, subdivision cages, and an interactive `egui` panel. |
| `cornell-box` | Classic Cornell box path tracing benchmark. |
| `sponza` | Downloading, cooking, and flying through Sponza. |

### Lighting, materials & sky

| Example | What it demonstrates |
| --- | --- |
| `sky` | `orr_atmosphere`'s spectral sky and aerial haze, with towers fading into the air (`--fog` adds height fog). |
| `dielectrics` | Displaced water, nested glass, absorption, caustics, and random-walk subsurface scattering (`--dive`, `--turbid`). |
| `many-lights` | Night square lit by many local lights and emissive signs guided by per-pixel light feedback. |

### Animation, geometry & streaming

| Example | What it demonstrates |
| --- | --- |
| `skinned` | A field of skinned, animated tentacles driven by `orr_animation` with GPU skinning and cluster RT templates. |
| `dense-vegetation` | Forest, procedural grass blades, pond, and particles over a large heightfield (pass `--synthetic` to generate stand-in trees without external content). |
| `bench` | Fixed camera scripts through the vegetation scene with GPU timings, texture residency and a JSON report. |
| `rigid-parts` | Articulated rigid-part animation. |
| `streaming-stress` | Heavy meshlet and texture streaming under VRAM budgets. |

### Display output, reconstruction & UI

| Example | What it demonstrates |
| --- | --- |
| `reconstruction` | DLSS (Windows) or MetalFX (macOS) ray reconstruction and frame generation with live hotkeys (`F` frame gen, `R` ray reconstruction, `H` HDR/SDR, `G` glare, `B` motion blur). |
| `hdr-calibration` | HDR/SDR display encodings and calibration patterns. |
| `gpui-overlay` | Compositing a GPUI interface through orr's UI hook (run with `--features gpui`). |

Check the doc comment at the top of any file in `examples/` for its full list of flags and
controls.

## Measure paths along the lake

The `lakeside` script moves along a rocky bank. Trees cast shadows across the pond,
and reflected and refracted rays see textured stones, foliage and the sky. This run
lights the shallows with eight lamps and leaves the grass off.

```sh
cargo run --release -p orr_examples --example bench -- --headless --synthetic --script lakeside --extent 1920x1080 --grass none --pond-lamps 8 --script-frames 300 --exact-frame 90 --exact-frames 150 --stage-passes --out bank.png
```

Use a different output name for each run. Compare `exact.path_ms_by_frame` in
`bank.json` by matching `exact.frames` across builds. Each value sums the view, update
and companion wavelength launches for one frame. Check `exact.pass_times_exact` and
compare the median and p90 alongside `scripts[0].gpu_span_ms` for the ordinary frames.
The pass breakdown also shows time spent on caustic photons and atmospheric lighting.
Use `bank.png` to check the final view. Keep validation off for timings.

Change one setting at a time. Try `--grass producer` for nearby blades,
`--pond-dispersion` for wavelength splitting or `--extent 2560x1440` for a larger render.
To use your own trees along the bank, add `--grove tree.glb` for each file. Supply a
static tree rooted at the origin in meters, or use `--grove-node PATTERN` to select
variant roots by name. Each selected subtree includes its instanced branches. The
surrounding forest still uses the same seed and tree models.
