---
paths:
  - "crates/orr_pack/**"
---

# orr_pack

- A class's record layout is read in Rust and, where kernels read it, in a Slang module
  (`src/lib.rs` lists the Slang modules). Change both together and raise the class's `SCHEMA`.
- Byte loops (codecs, filters, splits) use fearless_simd, as `src/codec.rs` does, and every level
  gives the same bytes as the scalar code. See the numerics skill.
- Readers treat archives as untrusted input: a bad blob is an error, never a panic or a read past
  its end.
