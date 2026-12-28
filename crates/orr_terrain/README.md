# orr_terrain

Shows the land of an orr app, grows grass on it and lays the sea around it.

- **Ground:** your heights under your own materials, from the stones at your feet to the mountains.
  The GPU dices it as finely as the screen needs, cliffs break into ledges and blocks, and textures
  never show where they repeat. Nothing is cooked, so land that changes shows at once.
- **Grass:** blades that sway in the wind, thin out with distance, and follow your terrain's height
  and cover. It stores nothing per blade, so a field can reach as far as you can see.
- **Ocean:** a wind-driven sea out to the horizon, with whitecaps and sun glitter, whose waves calm
  where your land comes up under them. It reads the water's height back so that objects can float.

To use them, tell it about your land in a small Slang file and add it to orr's shaders from your
`build.rs` with `orr_shaders`.

orr_terrain is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_terrain/).
