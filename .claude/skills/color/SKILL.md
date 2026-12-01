---
name: color
description: Color in orr from source to display: the linear Rec.2020 working space, converting each source's declared color space at import, orr_color's f64-derived matrices and exact sRGB tables, luminance units, display primaries and transfer functions (sRGB, PQ, scRGB output; HLG decode), and comparing colors in tests (Karma's space, CIE76 regions, FLIP's sRGB assumption). Use when touching orr_color, color reads in orr_cook importers or texture cooking, orr_output's exposure, white balance, tonemap, compose or screenshots, or color checks in tests.
---

# Color in orr

## One working space

orr renders in **linear Rec.2020**. Every color in the API and in the pack format, whether a
light, a material, the atmosphere or a texture's meaning, is linear Rec.2020. Conversion happens
once, at the edge:

- **Import** converts from the space the source declares: glTF factors are linear Rec.709 and
  its images sRGB or linear Rec.709; USD uses the space `UsdColorSpaceAPI` resolves for each value;
  MaterialX uses the value's `colorspace`, inherited by scope, "data" where none is named. Colors
  that clip after conversion (past Rec.2020 or below 0) warn.
- **Textures** whose primaries have a cooked id keep their texels as stored, tagged in the
  texture header, and the shader converts on read. Other primaries, and images that read below 0
  in narrower primaries, convert to Rec.2020 in the cook. Scalar factors live in the material's fields, not
  baked into 8-bit texels, so a small factor keeps every level of an 8-bit texture.
- **Display** converts from Rec.2020 to the output's primaries: Rec.2020 for PQ (HDR10), and
  Rec.709 for SDR and scRGB.

Never read a color as if it were in another space. An unknown space name warns and reads as
"data".

## orr_color

- Primary matrices are derived in f64 from chromaticities and act as `m * rgb`. AP0 is pinned to
  its published matrix. Slang has f32 copies (`orr_color.primaries` and the other modules), which
  tests check against the Rust. Don't add a third copy anywhere else.
- 8-bit sRGB encodes and decodes through exact tables (derived and checked in big integers), never
  through `pow`. The same holds for screenshots.
- Transfer functions are sRGB, PQ (BT.2100) and HLG. Output encodes SDR, PQ or scRGB; HLG is a
  decode only. Luminance and chromaticity are here too.

## Units

Scene luminance is in cd/m² (nits). An emission or light "intensity" from a source is converted to
nits as its spec defines (UsdLux's formula, glTF's `emissiveStrength`). Exposure is EV100 with
K = 12.5, and an exposed value of 1.0 is paper white.

## Comparing colors

- Karma references are rendered in linear Rec.2020, the same space as orr. A reference in another
  space makes saturated colors disagree by the space difference alone.
- HDR-FLIP assumes sRGB primaries, so the harness hands it Rec.709 clipped to gamut. FLIP scores
  on saturated colors measure that clip too.
- Color regions are judged by CIE76 ΔE against targets computed outside orr from the spec decode
  of the codes. Don't compute targets with orr's own code.
