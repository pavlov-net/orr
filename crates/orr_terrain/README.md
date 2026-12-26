# orr_terrain

Grows grass on the ground of an orr app.

Its blades are real: they sway in the wind, follow the ground's height and cover, and cast shadows
and bounce light however far off they are. A few patches of blades are cooked once and stand all
over the field, so it takes little memory.

To use it, tell it about your ground in a small Slang file, add it to orr's shaders from your
`build.rs` with `orr_shaders`, and cook its patches with `orr_cook`.

orr_terrain is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_terrain/).
