//! orr_gpu on the GPU, on the shared device: devices, memory, pipelines, acceleration
//! structures, loading and the pipeline cache. Tests that need a process of their own are
//! targets of their own beside this one.

mod clusters;
mod g1;
mod interop;
mod loading;
mod mesh;
mod pipeline_cache;
mod ray_pipeline;
mod rtas;
mod vertex;
