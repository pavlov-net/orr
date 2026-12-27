# orr_terrain

Grows grass on the ground of an orr app: blades that sway in the wind, thin out with distance, and
follow your terrain's height and cover. It stores nothing per blade, so a field can reach as far as
you can see.

To use it, tell it about your ground in a small Slang file, and add it to orr's shaders from your
`build.rs` with `orr_shaders`.

orr_terrain is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_terrain/).
