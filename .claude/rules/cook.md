---
paths:
  - "crates/orr_cook/**"
---

# Cooking from the spec

- Every value an importer writes comes from the spec it reads: UsdGeom, UsdLux, UsdShade, glTF 2.0,
  MaterialX or OpenPBR. Read the section before writing the value and cite it in the module doc.
  Don't make a value up.
- Where the spec is silent, match the reference renderer: Hydra Storm for USD (OpenUSD's source on
  GitHub), hdEmbree for UsdLux, and hdPrman for what Storm doesn't cover. Where they disagree or
  don't settle it, ask the owner before building the choice.
- When what a class's entries hold changes, raise that class in `VERSIONS` in `src/key.rs`. A
  record layout change raises the class's `SCHEMA` in orr_pack instead.
