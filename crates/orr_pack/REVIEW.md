# orr_pack review

- **Rust and Slang read one layout.** A class's records are read in Rust and, where kernels read
  them, by a Slang module (`src/lib.rs` lists them; `page_codec.slang` pairs with
  `mesh/codec.rs`, `normal_map.slang` with `texture.rs`). A layout change updates both and raises
  the class's `SCHEMA`.
- **Archives are input.** A reader given a short, misaligned, overlapping or other-version blob
  returns an error. It never panics, reads past the blob or trusts a count it did not check.
- **Same bytes at every SIMD level** for fearless_simd loops, as in orr_cook.
- **Offsets are 64-bit.** File offsets are u64 and per-range lengths u32 by design. Flag u32 math
  on offsets or on sums of lengths, and rounding that can pass 4 GiB.
