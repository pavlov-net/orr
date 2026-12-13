# orr_pack

orr's cooked `.orr` archive format: the container, asset ids, scene layouts, the records of
each asset class, and the Slang modules kernels read them with.

`orr_cook` writes the archives. Applications using `orr` reach this crate as `orr::pack`; use
it directly for your own asset tools or asset classes.

orr_pack is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. Its [API docs](https://orr.graphics/rust/orr_pack/) are on orr.graphics.
