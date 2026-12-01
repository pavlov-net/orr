---
name: gltf
description: "Explains how orr imports glTF 2.0 and how to settle what a glTF value should cook to: the spec and extension texts to cite, the gltf crate's gaps that data.rs fills, and the camera, transform, channel and transmission rules that are easy to get wrong. Use when editing crates/orr_cook/src/gltf or its tests (spec_gltf.rs, gltf_import.rs), or the glTF rows of the material mapping."
---

# glTF in orr

orr_cook reads glTF 2.0 (`.gltf` and `.glb`) with the `gltf` crate and cooks the default scene.
The module docs in `crates/orr_cook/src/gltf/` are the map: `mod.rs` for meshes, models and what
moves, `data.rs` for buffers, accessors and extensions, `material.rs` for the mapping table to
OpenPBR, and `camera.rs` for cameras. Read the one you touch and keep it true.

## Where the answer comes from

1. **The spec**: `specification/2.0/Specification.adoc` on KhronosGroup/glTF's `main` branch, and
   each extension's README. The JSON schema gives the valid ranges.
2. **The extensions `data.rs` lists**: Khronos KHR extensions, a few EXT ones
   (`EXT_meshopt_compression`, `EXT_mesh_gpu_instancing`, `EXT_texture_webp`) and glTF 2.1's
   `visible`. The one draft read is `KHR_materials_displacement` (glTF issue 948), and the module
   doc says so. Fields with no ratified source, such as subsurface radius and transmission
   scatter, come from `MaterialPatch`, never from a guess.
3. **Where the spec is silent**, glTF has no reference renderer to follow, so ask the owner
   before building a choice.

Each rule has a row or test in `crates/orr_cook/tests/spec_gltf.rs` citing its clause. A new
rule gets one.

## The gltf crate's gaps

`data.rs` parses the JSON first and fills what the crate refuses or doesn't model. Keep the
handling there, not spread through the importer:

- The cook removes the extensions it implements from `extensionsRequired` before the crate
  validates the rest.
- An accessor with no buffer view reads as zeros, as glTF allows.
- Morph targets are read from the raw JSON, since they can name any attribute and the crate models
  only three.
- Meshopt-compressed views are decoded on read, so every view reads as plain bytes.
  `KHR_mesh_quantization` integer forms and sparse accessors are read here too.

## Rules that are easy to get wrong

- **Camera transforms.** The view uses only the rotation and translation of the node's global
  transform (the View Matrix section). Scale, uniform or not, changes none of a camera's lengths.
- **Skinned vertices** stay as stored. glTF ignores a skinned mesh's node transform.
- **Transforms** compose in f64 and are rounded to f32 last. Texture-transform rotations take
  their sine and cosine in f64 too.
- **Color.** Factors are linear Rec.709 and images sRGB or linear Rec.709. Convert them where the
  color skill says. An image in other primaries is refused, not read as Rec.709.
- **Channels.** Each texture reads the channel its extension's README names, and `material.rs`'s
  table lists them. Check the README for a new texture, never a neighboring texture's channel.
- **Transmission.** Without `KHR_materials_volume`, or with `thicknessFactor` 0, the surface is
  thin-walled. `thicknessTexture` stays unread: the README tells ray tracers to use the traced
  distance instead.
- **Points, lines and primitives without positions** are skipped with a warning, not cooked as
  something else.

## Checking a change

Add or change the `crates/orr_cook/tests/spec_gltf.rs` row that cites the clause. A material
change is also an OpenPBR question: use the openpbr skill.
