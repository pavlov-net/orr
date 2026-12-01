# orr_cook review

- **Values come from the spec.** Every value an importer writes comes from the spec it reads
  (UsdGeom, UsdLux, UsdShade, glTF 2.0, MaterialX, OpenPBR), and the module doc cites the section.
  A value that contradicts its section, or has no source, is Important. Example: glTF camera import
  scaled znear by the node's scale, but glTF's view matrix uses only rotation and translation.
- **Where the spec is silent**, the value matches the reference renderer (Hydra Storm for USD,
  hdEmbree for UsdLux) or the doc says why it doesn't. Flag a choice with neither.
- **Cook versions.** A change to the bytes a class's entries hold raises that class in `VERSIONS`
  (`src/key.rs`), or caches keep serving old entries. A record layout change raises the class's
  `SCHEMA` in orr_pack instead. A library that shapes output is part of its class's key.
- **Color.** Colors convert from the space the source declares into Rec.2020 through orr_color, and
  8-bit sRGB decodes through the exact table.
