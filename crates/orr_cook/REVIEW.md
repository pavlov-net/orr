# orr_cook review

Judge importer changes against `.claude/skills/usd/SKILL.md`, `.claude/skills/gltf/SKILL.md` and
`.claude/skills/color/SKILL.md`, and material mapping against the openpbr guide.

- **A value with no source is Important.** Every value an importer writes comes from the spec it
  reads, and the module doc cites the section. Flag a value that contradicts its section, and a
  spec-silent choice that neither follows the reference renderer the skill names nor states why.
- **Cook versions.** A change to the bytes a class's entries hold raises that class in `VERSIONS`
  (`src/key.rs`). Without it, caches keep serving old entries. A record layout change raises the
  class's `SCHEMA` in orr_pack instead.
- **Spec tests.** A new or changed rule has its row in `tests/spec_usd.rs`, `spec_gltf.rs`,
  `spec_materialx.rs` or `spec_images.rs`, citing the clause.
