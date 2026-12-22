# orr_ocean

Renders a wind-driven sea for orr. It turns a wave spectrum into moving waves on the GPU, shapes the
water's surface and whitecaps from them, and reads the water's height back so that objects can
float. Your application chooses the wind and the water's material.

orr_ocean is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_ocean/).
