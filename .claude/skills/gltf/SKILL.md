---
name: gltf
description: How orr imports glTF 2.0 and how to settle what a glTF value means: the spec and extension texts to cite, the gltf crate's gaps the importer fills, and the transform, camera, color and material rules past imports got wrong. Use when editing crates/orr_cook/src/gltf, tests/spec_gltf.rs or gltf_import.rs, the glTF rows of the material mapping, or when deciding what any glTF value should cook to.
---

# glTF in orr

orr_cook reads glTF 2.0 (`.gltf` and `.glb`) with the `gltf` crate and cooks the default scene.
The module docs in `crates/orr_cook/src/gltf/` are the map: `mod.rs` for meshes, models and what
moves, `data.rs` for buffers, accessors and extensions, `material.rs` for the mapping table to
OpenPBR, and `camera.rs` for cameras. Read the one you touch and keep it true.

## Where the answer comes from

1. **The spec**: `specification/2.0/Specification.adoc` on KhronosGroup/glTF's `main` branch,
   which `tests/spec_gltf.rs` cites by line (`L…`), and each extension's README. The JSON schema
   gives the valid ranges.
2. **Ratified extensions only**, plus the documented exceptions: `KHR_materials_displacement` is
   read in its draft form (glTF issue 948), and the module doc says so. Fields with no ratified
   source, such as subsurface radius and transmission scatter, come from `MaterialPatch`, never
   from a guess.
3. **Where the spec is silent**, ask the owner. Don't copy another viewer's choice without
   saying whose it is.

Each rule has a row or test in `tests/spec_gltf.rs` citing its clause. A new rule gets one.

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

## Rules that have gone wrong before

- **Camera transforms.** The view uses only the rotation and translation of the node's global
  transform (the View Matrix section). Scale changes none of a camera's lengths. An import once
  scaled `znear` by the node's scale and refused non-uniform scale, which the spec doesn't allow.
- **Skinned vertices** stay as stored. glTF ignores a skinned mesh's node transform.
- **Transforms** compose in f64 and are rounded to f32 last. Texture-transform rotations take
  their sine and cosine in f64 too.
- **Color.** Factors are linear Rec.709, and sRGB-encoded images decode through the exact table.
  Both convert to linear Rec.2020. An image whose primaries aren't Rec.709, or whose color texels
  fall below 0, is refused, not read as Rec.709.
- **Channels.** `metallicRoughnessTexture` is metal in B and roughness in G, `clearcoatTexture` is
  R, and `sheenRoughnessTexture` and `specularTexture` are A. Check the extension README for each
  new texture, never the neighboring one.
- **Transmission.** Without `KHR_materials_volume`, or with `thicknessFactor` 0, the surface is
  thin-walled. `thicknessTexture` stays unread: the README tells ray tracers to use the traced
  distance instead.
- **Points, lines and primitives without positions** are skipped with a warning, not cooked as
  something else.
- **Version.** An asset whose `minVersion` isn't 2.0 or 2.1, or whose `version` major isn't 2, is
  refused unless `GltfSettings::ignore_version` is set.

## Checking a change

Add or change the `spec_gltf.rs` row that cites the clause. A material change is also an OpenPBR
question: use the openpbr skill.
