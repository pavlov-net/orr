---
name: color
description: "Explains where color is converted in orr and what orr_color provides, so that conversion to linear Rec.2020 happens once and nothing reimplements color math. Use when reading or writing a color anywhere (importers, texture cooking, lights, shaders, orr_output's exposure, white balance, tonemap, compose or screenshots), when touching orr_color, or when comparing colors in tests."
---

# Color in orr

orr renders in linear Rec.2020. Every color in the API and the pack format is linear Rec.2020,
or carries a primaries tag saying what it is.

## Where conversion happens

Each conversion has one home, listed here. A new conversion anywhere else is a bug: route the
color through the existing one.

- **Into Rec.2020: orr_cook, at import.** Each importer converts values from the space its source
  declares (`UsdColorSpaceAPI`, MaterialX `colorspace`, glTF's linear Rec.709 and sRGB), in
  `texture/color.rs` and the importers' material and light readers. Downstream crates receive
  Rec.2020 and never convert again.
- **Stored data with a primaries tag converts on read, in its one reader.** Texels whose
  primaries have a cooked id stay as stored, so 8-bit textures keep their precision. Material
  texels convert in `material_tint` (`orr_scene/src/material.slang`), environment maps in
  `orr_lighting/src/environment.slang`, and the vertex color stream in
  `orr_scene/src/surface.slang`. A new tagged reader goes through one of these.
- **Spectra into Rec.2020** go through the CIE matching functions and orr_color's primaries:
  `d65_rec2020_density` for a single wavelength of a color, which orr_lighting uploads as its
  spectral table for `orr_lighting/src/spectrum.slang`'s wavelength sampling, and
  orr_atmosphere's spectral bins.
- **Display: orr_output.** Compose and display convert to the output's primaries (Rec.2020 for
  PQ, Rec.709 for SDR and scRGB), and bring hook and UI images in Rec.709 or Display P3 into
  them (`display_from` in `display.slang`). Hooks are told their image's primaries.
- **Factors that multiply a tagged color** are applied in that color's primaries, so the cook
  goes out of Rec.2020 and back with `matrix_to` (`tinted` in `texture/material.rs`).
- **Spec arithmetic in Rec.709.** Where a format's spec computes on linear Rec.709 colors (glTF
  and UsdPreviewSurface maxima and products in `shading_model.rs`, shading-network colors through
  `Space::to_rec709` in `texture/color.rs`), the cook does that arithmetic in Rec.709 and converts
  the result with orr_color.
- **Callers of the API** hand it Rec.2020 and convert their own colors with orr_color, as the
  examples do.

A color with no stated space is "data" and isn't converted. Never read a color as if it were in
another space.

## Use orr_color, don't reimplement it

orr_color is the only copy of color math. In Rust:

- `RgbPrimaries` / `Primaries` and `matrix_to` for primaries matrices, derived in f64
- `srgb8_encode` / `srgb8_decode` (and the `_fixed` forms): exact 8-bit sRGB tables, never `pow`
- the transfer functions (sRGB, PQ, HLG), `luminance`, chromaticity, `cie_xyz`, CAT16, the
  CIE 1931 color matching functions and CIE illuminant D65

In Slang, import `orr_color.primaries`, `.luminance`, `.transfer`, `.chromaticity`, `.gamut`,
`.ictcp`, `.oklab` and `.alpha`. Tests check them against the Rust. A primaries matrix, transfer
curve or spectral table written out anywhere else is a copy to delete: a kernel that needs a
table of orr_color's data reads one a build script made from the Rust, as orr_lighting's spectral
table is.

## Units

Luminance is in cd/m² (nits). A source's emission or light intensity converts to nits as its spec
defines. Exposure is EV100 with K = 12.5, and an exposed value of 1.0 is paper white.

## Comparing colors in tests

- Reference images must be in linear Rec.2020. Otherwise saturated colors disagree by
  the space difference alone.
- HDR-FLIP assumes sRGB primaries, so the harness gives it Rec.709 clipped to gamut.
- Compute color targets outside orr, from the spec's decode of the codes, not with orr_color.
