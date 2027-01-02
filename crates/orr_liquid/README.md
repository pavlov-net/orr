# orr_liquid

Simulates a liquid on the GPU and draws it in an orr scene.

- **Pour:** a stream falls into a glass, splashes, and fills it by its volume.
- **Slosh:** move the glass and the liquid swirls, climbs the wall and settles at its own pace.
- **Fizz:** bubbles grow on the glass and in the stream, rise, and gather at the surface.

The liquid is a mesh each frame, so that any of orr's materials shades it: clear water, juice or
wine. It flows as thin liquids do. Syrup and honey, which flow slowly, aren't simulated yet.

orr_liquid is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_liquid/).
