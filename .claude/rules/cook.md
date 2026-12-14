---
paths:
  - "crates/orr_cook/**"
---

# orr_cook

- Use the usd skill for `src/usd/` and USD tests, the gltf skill for `src/gltf/` and glTF tests,
  the openpbr skill for `shading.rs`, `materialx.rs` and material mapping, the color skill
  wherever a color is read, and the numerics skill for transforms and data-parallel loops.
- Loops over texels, vertices or blocks run through `crate::simd` (fearless_simd) and
  `crate::par`, and every SIMD level cooks the same bytes as the scalar code.
- Every value an importer writes comes from the spec it reads, cited in the module doc. Where the
  spec is silent, follow the reference renderer the format's skill names; where none settles it,
  ask the owner before building a choice.
- When what a class's entries hold changes, raise that class in `VERSIONS` in `src/key.rs`, also
  when a dependency upgrade causes it. A record layout change raises the class's `SCHEMA` in
  orr_pack instead.
