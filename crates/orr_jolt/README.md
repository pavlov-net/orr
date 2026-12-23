# orr_jolt

Rigid-body physics for orr with [Jolt](https://github.com/jrouwe/JoltPhysics). It loads the bodies,
collision shapes, joints and materials that `orr_cook` finds in USD files, steps them at a fixed
rate, and moves orr's models with them. Everything else that Jolt can do is there through
[joltphysics-rs](https://crates.io/crates/joltphysics-rs), which builds Jolt from source. That takes
[CMake](https://cmake.org) and libclang. If the build can't find libclang, set `LIBCLANG_PATH` to
its folder.

orr_jolt is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_jolt/).
