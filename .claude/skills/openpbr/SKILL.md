---
name: openpbr
description: "Explains orr's material model end to end: how open_pbr_surface, UsdPreviewSurface and glTF materials map onto OpenPBR in the cook, how the real-time BSDF follows adobe/openpbr-bsdf, and how a BSDF change is checked (the OpenPBR harness and render test scenes). Use when editing shading.rs, materialx.rs or a material mapping table in orr_cook, bsdf.slang or the openpbr modules in orr_lighting, tests/openpbr_ref or tests/lighting_math, or when a material renders differently from its reference."
---

# OpenPBR in orr

Every material in orr is an OpenPBR material. The cook maps each source's model onto OpenPBR's
parameters, and the GPU shades only OpenPBR.

## Sources

- **The current OpenPBR spec** (academysoftwarefoundation.github.io/OpenPBR), for parameter
  meanings, units and the layer model.
- **adobe/openpbr-bsdf**, from the `openpbr-bsdf-src` crate (`SOURCE_DIR`), is the reference
  BSDF. It is under Apache-2.0, and the tables derived from it carry its license.
  `tests/openpbr_ref` builds it. To try an edited copy, point a `[patch.crates-io]` entry at a
  local checkout of pavlov-net/orr_deps.
- **MaterialX** spec and its standard library, for nodes, `colorspace`, `unit` and `unittype`.

## The cook's mapping (`crates/orr_cook/src/shading.rs`, `materialx.rs`)

- `open_pbr_surface` inputs map by name, with the renames listed in the module doc.
  `thin_film_thickness` is micrometers in, nanometers stored.
- **Units.** A length with no `unit` is in centimeters, OpenPBR's unit, not scene units. This
  covers `transmission_depth` and `subsurface_radius`. Displacement is a length of the mesh's
  own space, in stage units from USD, so it scales with the object. A connected input's `unit`
  states nothing. MaterialX values convert to meters and degrees.
- **Color.** Values read in their `colorspace`, inherited by scope, "data" where none is named.
  Convert them where the color skill says.
- **UsdPreviewSurface and glTF** are converted to OpenPBR once their textures' facts are known.
  `specularColor` is F0. The module doc's table lists what each conversion gives up. Keep that table
  true.
- **Unsupported nodes fail the import, naming the node.** Don't approximate a node you don't
  implement.
- `occlusion` is never read, because the path tracer computes it.

## The real-time BSDF (`crates/orr_lighting/src/bsdf.slang`)

It follows adobe/openpbr-bsdf: EON diffuse, anisotropic GGX with F82 metal, rough and thin-walled
transmission, thin film, a coat with darkening, Zeltner LTC fuzz, albedo scaling between layers
and adobe's energy-compensation tables. The file's header lists every deliberate difference from
the reference. A new difference goes in that list with its reason, and any other difference is a
bug.

The coat and fuzz fold shares and the metal's multiple-scattering Fresnel factor are fitted with
forward-mode autodiff (`BsdfFit`) to the reference changed to follow the spec
(`openpbr_ref::spec`), whose metal takes that factor from Heitz et al.'s random walk.
A change to the layer code changes what they fit, so refit them with it.

## Checking a BSDF change

- `tests/openpbr_ref`'s harness runs the reference three ways: adobe's C++, and its Slang wrapper
  (`orr_lighting.openpbr`) on the CPU and, with `gpu`, on the GPU. It checks energy, sampling
  against the density and reciprocity over a material grid, and compares two BSDFs.
  `tests/lighting_math` runs the real-time `bsdf` through the same harness, against adobe's BSDF
  with the spec's departures from it (`openpbr_ref::spec`).
- The slowest of those checks are `#[ignore]`, so a plain test run skips them: the harness gates,
  the albedo grid, the white furnaces, the fit and the subsurface walks. After a BSDF change, run
  them too with `cargo run -p xtask -- test lighting_math openpbr_ref -- --include-ignored`. CI
  runs them only in its weekly scheduled run.
- Render test scenes compare with a closed form their metadata names or with a third-party
  renderer's renders, which orr_assets makes and its playlists list. A third-party renderer has
  errors of its own (Karma, for one, loses energy on rough metal and rough glass in the white
  furnace). Settle a disagreement with the harness and the spec, not by matching the renderer.
