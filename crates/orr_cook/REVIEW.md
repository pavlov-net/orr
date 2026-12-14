# orr_cook review

Judge importer changes against `.claude/skills/usd/SKILL.md` and `.claude/skills/gltf/SKILL.md`,
material mapping against `.claude/skills/openpbr/SKILL.md`, and color reads against
`.claude/skills/color/SKILL.md`.

- **A value with no source is Important.** Every value an importer writes comes from the spec it
  reads, and the module doc cites the section. Flag a value that contradicts its section, and a
  spec-silent choice that doesn't follow the reference renderer the format's skill names (USD has
  Storm, hdEmbree and hdPrman; glTF has none, so its spec-silent choices need the owner's
  decision, recorded in the module doc).
- **Cook versions.** A change to the bytes a class's entries hold raises that class in `VERSIONS`
  (`src/key.rs`), whether it comes from the cook's code or from a dependency upgrade (a new
  encoder, optimizer or decoder that writes different values). Without it, caches keep serving
  old entries until the next release. A record layout change raises the
  class's `SCHEMA` in orr_pack instead.
- **Same bytes at every SIMD level.** A vectorized loop keeps the scalar code's IEEE operations in
  order: no fused multiply-add, reordered sums or estimates. A difference between levels is
  Important.
- **Spec tests.** A new or changed rule has its row in `tests/spec_usd.rs`, `spec_gltf.rs`,
  `spec_materialx.rs` or `spec_images.rs`, citing the clause.
