# orr_pack review

- **Rust and Slang read one layout.** A class's records are read by its Rust module and, where
  kernels read them, by the Slang module of the same name (`mesh.slang`, `page_codec.slang` and
  the rest). A layout change updates both and raises the class's `SCHEMA`.
- **Archives are input.** A reader given a short, misaligned, overlapping or other-version blob
  returns an error. It never panics, reads past the blob or trusts a count it did not check.
- **Sizes are 64-bit.** Flag offset or length math in u32, and rounding that truncates near 4 GiB.
