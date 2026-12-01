---
name: openpbr
description: orr's material model end to end: how MaterialX open_pbr_surface, UsdPreviewSurface and glTF map onto OpenPBR in the cook, how the real-time BSDF follows adobe/openpbr-bsdf and where it deliberately differs, and how a BSDF change is checked (harness, furnace, Karma). Use when editing crates/orr_cook/src/shading.rs, materialx.rs or a material mapping table, crates/orr_lighting bsdf.slang, openpbr*.slang or bsdf/openpbr .rs files, tests/openpbr_ref or tests/lighting_math, or when judging a material's render against Karma.
---

# OpenPBR in orr

Every material in orr is an OpenPBR material. The cook maps each source's model onto OpenPBR's
parameters, and the GPU shades only OpenPBR.

## Sources

- **OpenPBR spec**, 1.1.x (academysoftwarefoundation.github.io/OpenPBR), for parameter meanings,
  units and the layer model.
- **adobe/openpbr-bsdf**, fetched into `.tools/openpbr-bsdf`, is the reference BSDF. It is under
  Apache-2.0, and the tables derived from it carry its license. Read it here; don't run code
  downloaded into a cloud container.
- **MaterialX** spec and its standard library, for nodes, `colorspace`, `unit` and `unittype`.

## The cook's mapping (`crates/orr_cook/src/shading.rs`, `materialx.rs`)

- `open_pbr_surface` inputs map by name, with the renames listed in the module doc.
  `thin_film_thickness` is micrometers in, nanometers stored.
- **Units.** A length with no `unit` is in centimeters, OpenPBR's unit, not scene units. This
  covers `transmission_depth` and `subsurface_radius`. Displacement from USD is in the stage's
  `metersPerUnit`, and from glTF in the mesh's space. A connected input's `unit`
  states nothing. MaterialX values convert to meters and degrees.
- **Color.** Values read in their `colorspace` (inherited by scope, "data" where none is named)
  and end up in linear Rec.2020.
- **UsdPreviewSurface and glTF** are converted to OpenPBR once their textures' facts are known.
  `specularColor` is F0. A metal takes OpenPBR's metal, whose edge whitens, and the flat preview
  metal is given up. The module doc's table lists what each conversion gives up. Keep that table
  true.
- **Unsupported nodes fail the import, naming the node.** Don't approximate a node you don't
  implement.
- `occlusion` is never read, because the path tracer computes it.

## The real-time BSDF (`crates/orr_lighting/src/bsdf.slang`)

It follows adobe/openpbr-bsdf: EON diffuse, anisotropic GGX with F82 metal, rough and thin-walled
transmission, thin film, a coat with darkening, Zeltner LTC fuzz, albedo scaling between layers
and adobe's energy-compensation tables. Its header lists every deliberate difference:

- bounded visible-normal sampling for reflection-only GGX
- roughness below 0.01 is an ideal mirror and refraction
- subsurface entry as its own lobe
- lobes chosen by estimated albedo
- no dispersion in the BSDF (dispersion splits paths by wavelength)
- refraction scales radiance by 1/eta² except on adjoint paths

A new difference goes in that list, with its reason. Anything else that differs from the
reference is a bug.

The coat and fuzz fold shares are fitted to the reference with forward-mode autodiff (`BsdfFit`).
A change to the layer code changes what they fit, so refit them with it.

## Checking a BSDF change

- `tests/openpbr_ref`'s harness runs the reference on the CPU, orr's module through Slang's C++
  target and, with `gpu`, the same module on the GPU. It checks energy, sampling against the
  density and reciprocity over a material grid, and compares two BSDFs. `tests/lighting_math`
  runs the real-time BSDF through the same harness.
- The render suite's furnace and material-grid scenes compare with Karma. Karma is a weak oracle
  for very rough surfaces: it loses about 2.5% on roughness-1 metal and 0.8% on rough glass, where
  orr stays within 0.1%. Settle a disagreement there with the harness, not by matching Karma.
- Known open differences belong in Linear, not in the code: thin film losing about 2% in the white
  furnace, and rough thin walls, where the model itself is exact only at roughness 0.
