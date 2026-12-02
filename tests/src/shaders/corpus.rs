//! The Slang probe corpus, compiled by `orr_shaders::build`. The generated Rust compiling
//! at all is most of the test; the shaders area's CPU tests pin the facts the corpus exists for.

pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/shaders/corpus/orr_shaders.rs"));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Material {
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub base_color_tex: u32,
    pub sampler_index: u32,
    pub uv_scale: [u16; 2],
}
