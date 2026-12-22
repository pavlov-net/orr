# orr_terrain

Turns elevation rasters into terrain for orr. It picks tiles whose texels are no wider than the
pixels they cover, fits a crack-free mesh with few triangles over them, and carries the relief the
mesh leaves out in normal and roughness maps. Your application supplies the elevation and says how
its map coordinates lie on the planet.

orr_terrain is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_terrain/).
