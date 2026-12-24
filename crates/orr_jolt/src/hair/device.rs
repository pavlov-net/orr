//! Runs Jolt's hair shaders in a scene's compute.

use std::convert::Infallible;

use jolt::{BufferInfo, BufferUsage, ComputeDevice, Dispatch};
use orr::Renderer;
use orr::gpu::{self, Allocation, Device, GpuPtr, Hazards, MemoryKind, SpecData, Stages};
use orr::scene::{PipelineId, SceneCompute};

use crate::surface::table;

mod kernels {
    include!(concat!(env!("OUT_DIR"), "/hair/out/orr_shaders.rs"));
}

/// Each shader, with the names of its buffers in the order that its root has them.
const SHADERS: &[(&str, &[&str])] = include!(concat!(env!("OUT_DIR"), "/hair/shaders.rs"));

/// The most buffers that a shader has.
const MOST: usize = 16;

const _: () = {
    assert!(kernels::MODULES.len() == SHADERS.len());
    let mut i = 0;
    while i < SHADERS.len() {
        assert!(SHADERS[i].1.len() <= MOST);
        i += 1;
    }
};

/// A compiled shader.
#[derive(Debug)]
pub(super) struct Shader {
    pipeline: PipelineId,
    buffers: &'static [&'static str],
}

/// What shaders read or write.
pub(super) enum Buffer {
    Kept(Allocation<u8>),
    /// What Jolt replaces from step to step. It goes with each dispatch that reads it.
    Sent(Box<[u8]>),
}

impl Buffer {
    /// Where the GPU has it. Panics for one that goes with each dispatch.
    pub(super) fn gpu(&self) -> GpuPtr<u8> {
        match self {
            Self::Kept(buffer) => buffer.gpu(),
            Self::Sent(_) => panic!("Jolt replaces this buffer"),
        }
    }
}

/// Compiles shaders.
pub(super) struct Compiler<'a>(pub &'a mut Renderer);

impl ComputeDevice for Compiler<'_> {
    type Shader = Shader;
    type Buffer = Infallible;
    type Error = orr::Error;

    fn create_shader(&mut self, name: &str, _: [u32; 3]) -> orr::Result<Shader> {
        let module = kernels::MODULES.iter().find(|module| module.name == name);
        let shader = SHADERS.iter().find(|(of, _)| *of == name);
        let (module, (_, buffers)) = module.zip(shader).expect("build.rs has every shader");
        Ok(Shader {
            pipeline: self
                .0
                .compute_pipeline(module, "main", SpecData::default())?,
            buffers,
        })
    }

    fn create_buffer(&mut self, _: BufferInfo<'_>) -> orr::Result<Infallible> {
        unreachable!("shaders come without buffers")
    }
}

/// Allocates buffers. Dropping one keeps it until the GPU is done with it.
pub(super) struct Allocator<'a>(pub &'a Device);

impl ComputeDevice for Allocator<'_> {
    type Shader = Shader;
    type Buffer = Buffer;
    type Error = gpu::Error;

    fn create_shader(&mut self, name: &str, _: [u32; 3]) -> Result<Shader, gpu::Error> {
        unreachable!("{name} is already compiled")
    }

    fn create_buffer(&mut self, info: BufferInfo<'_>) -> Result<Buffer, gpu::Error> {
        let size = info.size as u64;
        Ok(match (info.usage, info.data) {
            (BufferUsage::Constants | BufferUsage::Transient, Some(data)) => {
                Buffer::Sent(data.into())
            }
            (_, Some(data)) => Buffer::Kept(table(self.0, "hair", data)?),
            (_, None) => Buffer::Kept(self.0.gpu_malloc(MemoryKind::DeviceLocal, size, "hair")?),
        })
    }
}

/// Records the dispatches of each head of hair in order, side by side with those of the others. What
/// comes after sees what they wrote.
pub(super) fn record(
    c: &mut SceneCompute<'_, '_>,
    hairs: &[Vec<Dispatch<Shader, Buffer>>],
) -> orr::Result<()> {
    let most = hairs.iter().map(Vec::len).max().unwrap_or(0);
    for i in 0..most {
        for dispatch in hairs.iter().filter_map(|dispatches| dispatches.get(i)) {
            let Shader { pipeline, buffers } = *dispatch.shader;
            // Jolt leaves out those that the shader won't read.
            let mut root = [GpuPtr::<u8>::NULL; MOST];
            for binding in &dispatch.bindings {
                let slot = buffers.iter().position(|name| *name == binding.name);
                root[slot.expect("a buffer of the shader")] = match &*binding.buffer {
                    Buffer::Sent(data) => c.put_slice(data)?,
                    kept => kept.gpu(),
                };
            }
            let root = c.put_root(&root)?;
            c.cmd.dispatch(c.pipeline(pipeline), root, dispatch.groups);
        }
        c.cmd
            .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    }
    Ok(())
}
