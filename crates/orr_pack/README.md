# orr_pack

The `.orr` archive format that holds orr's assets: how archives are laid out and compressed, how
assets are named, and the data stored for each kind of asset.

`orr_cook` writes the archives. Applications using `orr` get this crate as `orr::pack`. Use it
directly for your own asset tools.

orr_pack is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_pack/).
