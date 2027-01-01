//! orr_scene and the frame through `orr::Renderer` on the GPU, with validation on: tables and
//! uploads, the emissive list, the G-buffer and ray tracing beside it, producers, sound, and whole
//! frames. Tests that need a process of their own are targets beside this.

mod emissive;
mod gbuffer;
mod motion_blur;
mod paged;
mod producers;
mod renderer;
mod sound;
mod tables;
