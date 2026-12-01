---
paths:
  - "crates/orr_pack/**"
---

# orr_pack

- A class's record layout is read in Rust and, where kernels read it, in a Slang module (`src/lib.rs`
  lists the pairs). Change both together and raise the class's `SCHEMA`.
- Readers treat archives as untrusted input: a bad blob is an error, never a panic or a read past
  its end.
