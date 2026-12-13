# orr_atmosphere

Planetary sky and atmosphere for orr: spectral Rayleigh, aerosol and ozone scattering over a
planet, with an optional height fog layer. It builds on Eric Bruneton's precomputed atmospheric
scattering and Sébastien Hillaire's sky-view LUT.

Add it next to `orr` and link its Slang types into orr's environment and medium link points
from your build script.

orr_atmosphere is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. Its [API docs](https://orr.graphics/rust/orr_atmosphere/) are on orr.graphics.
