---
name: gltf
description: "Explains how orr imports glTF and how to settle what a glTF value should cook to: the spec and extension texts to cite, the gltf crate's gaps that data.rs fills, and the camera, transform, channel and transmission rules that are easy to get wrong. Use when editing crates/orr_cook/src/gltf or its tests (spec_gltf.rs, gltf_import.rs), or the glTF rows of the material mapping."
---

# glTF in orr

orr_cook reads glTF (`.gltf` and `.glb`) with the `gltf` crate and cooks the default scene.
The module docs in `crates/orr_cook/src/gltf/` are the map: `mod.rs` for meshes, models and what
moves, `splats.rs` for Gaussian splats, `data.rs` for buffers, accessors and extensions,
`material.rs` for the mapping table to OpenPBR, and `camera.rs` for cameras. Read the one you touch
and keep it true.

## Where the answer comes from

1. **The spec** under `specification/` on KhronosGroup/glTF's `main` branch, and
   each extension's README. The JSON schema gives the valid ranges.
2. **The extensions `data.rs` lists**, each read from its README, and the core `visible` property. A
   draft with no README is read only where the module doc names it and says why. A field with no
   ratified source comes from `MaterialPatch`, never from a guess.
3. **Where the spec is silent**, glTF has no reference renderer to follow, so ask the owner
   before building a choice.

Each rule has a row or test in `crates/orr_cook/tests/cook/spec_gltf.rs` citing its clause. A new
rule gets one.

## The gltf crate's gaps

`data.rs` parses the JSON first and fills what the crate refuses or doesn't model, as its module
doc lists. Keep that handling there, not spread through the importer, and keep the list true.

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
  something else. Points with `KHR_gaussian_splatting` are the exception, and cook as splats.

## Checking a change

Add or change the `crates/orr_cook/tests/cook/spec_gltf.rs` row that cites the clause. A material
change is also an OpenPBR question: use the openpbr skill.
