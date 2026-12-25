# orr_terrain

Shows the land of an orr app and grows grass on it.

- **Ground:** your heights under your own materials, from the stones at your feet to the mountains.
  The GPU dices it as finely as the screen needs, cliffs break into ledges and blocks, and textures
  never show where they repeat. Nothing is cooked, so land that changes shows at once.
- **Grass:** real blades that sway in the wind, follow the land's height and cover, and cast shadows
  and bounce light however far off they are. A few patches of blades are cooked once and stand all
  over the field, so it takes little memory.

To use either, tell it about your land in a small Slang file and add it to orr's shaders from your
`build.rs` with `orr_shaders`. Grass also needs its patches cooked with `orr_cook`.

orr_terrain is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_terrain/).
