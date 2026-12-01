---
paths:
  - "crates/orr_pack/**"
---

# Pack layouts

- A class's record layout is read in Rust and, where kernels read it, in the Slang module of the
  same name. Change both in one commit, and raise the class's `SCHEMA` so old entries recook.
- Readers treat archives as untrusted input: a bad blob is an error, never a panic or a read past
  its end.
