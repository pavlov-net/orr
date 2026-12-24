# orr_jolt

Physics for orr with [Jolt](https://github.com/jrouwe/JoltPhysics). It loads the bodies, collision
shapes, joints and materials that `orr_cook` finds in USD files, steps them at a fixed rate, and
moves orr's models with them. It also draws cloth, and simulates cooked hair on the GPU. Everything
else that Jolt can do is there through [joltphysics-rs](https://crates.io/crates/joltphysics-rs),
which builds Jolt from source with a C++17 compiler. The `double-precision` feature also takes
libclang. If the build can't find it, set `LIBCLANG_PATH` to its folder.

orr_jolt is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_jolt/).
