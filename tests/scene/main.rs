//! orr_scene and the frame through `orr::Renderer` on the GPU, with validation on: tables and
//! uploads, the emissive list, the G-buffer and ray tracing beside it, producers, and whole
//! frames. Tests that need a process of their own are targets of their own beside this one.

mod emissive;
mod gbuffer;
mod paged;
mod producers;
mod renderer;
mod tables;
