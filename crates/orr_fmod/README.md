# orr_fmod

Sound for orr with [FMOD](https://www.fmod.com/). orr traces how a scene carries sound, and this
crate plays it so: walls muffle by what they are made of, sound bends around corners, and every room
has its own echoes. The rest of FMOD stays in reach through [fmod-oxide](https://crates.io/crates/fmod-oxide).

The crate is empty until you turn on its feature `fmod`. Building it then needs the FMOD Engine 2.03
from [fmod.com](https://www.fmod.com/download), whose license applies to programs that ship it.

orr_fmod is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan
and Metal. See its [API docs](https://orr.graphics/rust/orr_fmod/).
