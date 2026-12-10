---
title: Examples
description: The example programs in examples/, what each one shows, and the options they take.
sidebar:
  order: 2
---

Each program in `examples/` shows one part of orr. Run one with:

```sh
cargo run -p orr_examples --example <name>
```

Most take `--headless`, which renders a fixed number of frames with no window, and
`--out file.png`, which writes the last frame.

| Example | What it shows |
| --- | --- |
| `viewer` | A small cooked scene under a physical sky, with auto exposure and ray reconstruction |
| `scene-viewer` | Any USD stage or glTF file, cooked at startup and seen through its cameras |
| `sky` | `orr_atmosphere`'s sky and haze under two suns and a moon, with towers fading into the air |
| `dielectrics` | Water, glass and a scattering jade block under a low sun |
| `many-lights` | A square at night lit by hundreds of local lights |
| `skinned` | A field of skinned, animated tentacles |
| `dense-vegetation` | A forest, grass and a pond over a 1 km heightfield (run with `--synthetic`, which grows stand-in trees) |
| `reconstruction` | Frame generation with DLSS, or MetalFX on Apple |
| `gpui-overlay` | A GPUI interface drawn through orr's UI hook (`--features gpui`) |

`examples/` has more. Each file's header says what it shows and the options it takes.

## View your own content

`scene-viewer` cooks a USD stage or glTF file at startup and shows it through its cameras:

```sh
cargo run -p orr_examples --example scene-viewer -- path/to/scene.usda
```
