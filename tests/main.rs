//! The tests that need a GPU, but for those with a target of their own: the render scenes, tests
//! that need a process or a main thread to themselves, and those that lose the device. One
//! target, because most of these tests render with the same pipelines, and NVIDIA's driver keeps what
//! it compiles for each program.

mod animation;
mod atmosphere;
mod clouds;
mod gpu;
mod jolt;
mod lighting;
mod liquid;
mod ocean;
#[path = "output/gpu/mod.rs"]
mod output;
mod pack;
mod scene;
#[path = "shaders/gpu/mod.rs"]
mod shaders;
mod terrain;
