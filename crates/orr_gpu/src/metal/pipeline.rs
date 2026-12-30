use std::collections::HashMap;
use std::ffi::CStr;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSDictionary, NSString};
use objc2_metal::{
    MTL4Compiler, MTL4ComputePipelineDescriptor, MTL4FunctionDescriptor,
    MTL4LibraryFunctionDescriptor, MTL4SpecializedFunctionDescriptor, MTLComputePipelineState,
    MTLDataType, MTLDevice, MTLFunction, MTLFunctionConstant, MTLFunctionConstantValues,
    MTLLibrary,
};

use super::cache::Compiler;
use super::device::{Device, Shared, metal_error};
use super::{Obj, lock};
use crate::later::Later;
use crate::{Code, EntryPoint, Error, ShaderModule, SpecData};

/// One shader stage of a pipeline: the module's code, the entry point and specialization data.
/// The SPIR-V fields mirror the Vulkan backend's and go unused.
#[derive(Clone, Copy, Debug)]
pub struct ShaderStage<'a> {
    /// The module's code of the device's variant, or a hot reload's: its Metal libraries.
    pub code: &'a Code,
    /// Unused on Metal.
    pub spirv: &'a [u32],
    /// The size of the root the kernel holds inline; 0 for a root in GPU memory.
    pub inline_root_bytes: u32,
    /// The entry point's reflection: its stage, workgroup size and root.
    pub entry: &'a EntryPoint,
    /// The specialization constants' values.
    pub spec: SpecData<'a>,
    /// The name a ray tracing pipeline's tools show the stage by; unused here.
    pub label: &'a CStr,
    /// `spirv` is already the stage's code as [`Self::fold`] makes it.
    pub folded: bool,
    pub(super) module: &'a ShaderModule,
}

impl<'a> ShaderStage<'a> {
    /// The entry point `entry` of `module`, in the code of the device's variant
    /// ([`crate::Caps::kernels`]). Blocking while the code compiles, if no kernel store has
    /// it; from [`Device::cached_pipelines_only`], that fails with [`Error::CompileRequired`].
    pub fn new(
        device: &Device,
        module: &'static ShaderModule,
        entry: &str,
        spec: SpecData<'a>,
    ) -> Result<Self, Error> {
        let variant = device.caps().kernels;
        let code = if device.cached_only {
            module.stored_code(variant)?.ok_or(Error::CompileRequired)?
        } else {
            module.code(variant)?
        };
        Self::with_code(module, code, entry, spec)
    }

    /// The entry point `entry` of `module`, in `code`: of another variant, or a hot reload's.
    pub fn with_code(
        module: &'a ShaderModule,
        code: &'a Code,
        entry: &str,
        spec: SpecData<'a>,
    ) -> Result<Self, Error> {
        let entry = module
            .entry_point(entry)
            .ok_or_else(|| Error::Shader(format!("{} has no entry point {entry}", module.name)))?;
        Ok(Self {
            code,
            spirv: &code.spirv,
            inline_root_bytes: module.inline_root_bytes,
            entry,
            spec,
            label: c"",
            folded: false,
            module,
        })
    }

    /// The stage named `label`, as the Vulkan backend's.
    pub fn labeled(self, label: &'a CStr) -> Self {
        Self { label, ..self }
    }

    /// The stage with `code`, what [`Self::fold`] made of it, in place of its module's SPIR-V.
    pub fn folded(self, code: &'a [u32]) -> Self {
        Self {
            spirv: code,
            folded: true,
            ..self
        }
    }

    /// The SPIR-V the Vulkan backend hands its driver for the stage, as its `fold` makes it;
    /// `None` where that is `spirv` as it is. This backend compiles the Metal library and hands
    /// none.
    pub fn fold(&self) -> Option<Vec<u32>> {
        if self.folded {
            return None;
        }
        crate::specialize::specialize(
            self.spirv,
            self.entry.spirv_name.to_bytes(),
            self.spec.entries,
            self.spec.bytes,
        )
    }

    /// Which of its module's libraries holds the entry's function.
    fn library_kind(&self) -> LibraryKind {
        match self.entry.stage {
            crate::Stage::Pixel => LibraryKind::Fragment,
            crate::Stage::ClosestHit
            | crate::Stage::AnyHit
            | crate::Stage::Intersection
            | crate::Stage::Miss
            | crate::Stage::Callable => LibraryKind::Stages,
            _ => LibraryKind::Main,
        }
    }

    /// The stage's library of `kind`.
    fn library(&self, kind: LibraryKind) -> &'a [u8] {
        match kind {
            LibraryKind::Main => &self.code.metallib,
            LibraryKind::Fragment => &self.code.metallib_fragment,
            LibraryKind::Stages => &self.code.metallib_stages,
        }
    }

    /// The Metal function descriptor of the entry: its name in the module's library, the
    /// fragment library for pixel entries and the stages library for ray tracing stages but
    /// raygens, specialized when the function declares constants.
    pub(super) fn function(
        &self,
        shared: &Shared,
    ) -> Result<Retained<MTL4FunctionDescriptor>, Error> {
        let name = self.metal_name()?;
        self.function_named(shared, name)
    }

    /// The entry's Metal function name, which compiling the code records.
    pub(super) fn metal_name(&self) -> Result<&'a str, Error> {
        match self.code.metal_name(self.entry.name) {
            Some(name) => Ok(name),
            None => Err(Error::Shader(format!(
                "{} entry {:?} has no Metal function",
                self.module.name, self.entry.name
            ))),
        }
    }

    /// As [`Self::function`], for the function `name` of the entry's library, which takes the
    /// entry's constants.
    pub(super) fn function_named(
        &self,
        shared: &Shared,
        name: &str,
    ) -> Result<Retained<MTL4FunctionDescriptor>, Error> {
        let kind = self.library_kind();
        let library = shared.library(self.module.name, kind, self.code.id, self.library(kind))?;
        let f = MTL4LibraryFunctionDescriptor::new();
        f.setName(Some(&NSString::from_str(name)));
        f.setLibrary(Some(&library));
        let turn = shared.pipeline_cache.turn();
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| {
                Error::Shader(format!("{}: no Metal function {name}", self.module.name))
            })?;
        drop(turn);
        let constants = function.functionConstantsDictionary();
        // Metal refuses a function with constants that isn't specialized, even when every
        // constant keeps its default.
        if constants.count() == 0 {
            return Ok(Retained::into_super(f));
        }
        let values = self.constant_values(&constants)?;
        let specialized = MTL4SpecializedFunctionDescriptor::new();
        specialized.setFunctionDescriptor(Some(&f));
        specialized.setConstantValues(Some(&values));
        Ok(Retained::into_super(specialized))
    }

    /// Adds what tells this stage apart from others to a pipeline's key: the module's
    /// code, the entry and the specialization data.
    pub(super) fn key(&self, hasher: &mut blake3::Hasher) {
        let kind = self.library_kind();
        hasher.update(&[kind as u8]);
        hasher.update(&self.code.id.to_le_bytes());
        hasher.update(self.entry.name.to_bytes_with_nul());
        hasher.update(&(self.spec.bytes.len() as u64).to_le_bytes());
        hasher.update(self.spec.bytes);
        for e in self.spec.entries {
            for v in [e.constant_id, e.offset, e.size] {
                hasher.update(&v.to_le_bytes());
            }
        }
    }

    /// The stage's specialization constants as Metal function constants: Slang gives each
    /// the index of its `constant_id`. Values are laid out as for Vulkan, so a bool is four
    /// bytes here and one byte in Metal; constants the function lacks are skipped.
    fn constant_values(
        &self,
        constants: &NSDictionary<NSString, MTLFunctionConstant>,
    ) -> Result<Retained<MTLFunctionConstantValues>, Error> {
        let types: HashMap<usize, MTLDataType> = constants
            .allValues()
            .iter()
            .map(|c| (c.index(), c.r#type()))
            .collect();
        let values = MTLFunctionConstantValues::new();
        for e in self.spec.entries {
            let Some(&ty) = types.get(&(e.constant_id as usize)) else {
                continue;
            };
            let bytes = &self.spec.bytes[e.offset as usize..(e.offset + e.size) as usize];
            let word = match bytes {
                &[a, b, c, d] => u32::from_le_bytes([a, b, c, d]),
                _ => {
                    return Err(Error::Shader(format!(
                        "{}: constant {} is {} bytes, not 4",
                        self.module.name, e.constant_id, e.size
                    )));
                }
            };
            let flag = u8::from(word != 0);
            let value = match ty {
                MTLDataType::Bool => NonNull::from(&flag).cast(),
                MTLDataType::UInt | MTLDataType::Int | MTLDataType::Float => {
                    NonNull::from(&word).cast()
                }
                _ => {
                    return Err(Error::Shader(format!(
                        "{}: constant {} has Metal type {ty:?}",
                        self.module.name, e.constant_id
                    )));
                }
            };
            // SAFETY: `value` points at a value of `ty`, which Metal copies.
            unsafe { values.setConstantValue_type_atIndex(value, ty, e.constant_id as usize) };
        }
        Ok(values)
    }
}

impl Shared {
    /// The compute pipeline state of `function`, one of the backend's own kernels, whose
    /// threadgroups are `workgroup`.
    pub(super) fn compute_state(
        &self,
        function: &MTL4FunctionDescriptor,
        workgroup: [u32; 3],
        name: &str,
    ) -> Result<Obj<ProtocolObject<dyn MTLComputePipelineState>>, Error> {
        let desc = compute_descriptor(self, function, workgroup, name);
        let _turn = self.pipeline_cache.turn();
        Ok(Obj(compile_compute(&self.compiler, &desc, name)?))
    }

    /// The Metal library `bytes` of kind `kind` of the code `code` (its [`Code::id`]) of the
    /// module `module`. Loaded once per code and kind.
    fn library(
        &self,
        module: &str,
        kind: LibraryKind,
        code: u64,
        bytes: &[u8],
    ) -> Result<Obj<ProtocolObject<dyn MTLLibrary>>, Error> {
        let key = (code, kind);
        let mut libraries = lock(&self.libraries);
        if let Some(l) = libraries.get(&key) {
            return Ok(l.clone());
        }
        if bytes.is_empty() {
            return Err(Error::Shader(format!(
                "{module} has no Metal library: build it for an Apple target with the MSL check on"
            )));
        }
        let data = dispatch2::DispatchData::from_bytes(bytes);
        let library = self
            .device
            .newLibraryWithData_error(&data)
            .map_err(|e| metal_error("newLibraryWithData", &e))?;
        library.setLabel(Some(&NSString::from_str(module)));
        let library = Obj(library);
        libraries.insert(key, library.clone());
        Ok(library)
    }
}

/// Compiles the compute pipeline `desc`, named `name` in errors, with `compiler`.
pub(super) fn compile_compute(
    compiler: &Compiler,
    desc: &MTL4ComputePipelineDescriptor,
    name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, Error> {
    compiler
        .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(desc, None)
        .map_err(|e| super::cache::named(metal_error("newComputePipelineState", &e), name))
}

/// Which of a module's Metal libraries: Metal needs pixel entries apart from the others, and
/// the ray tracing stages but the raygens apart from the launch kernels
/// ([`Code::metallib_stages`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum LibraryKind {
    Main,
    Fragment,
    Stages,
}

/// The descriptor of a compute pipeline over `function` with threadgroups of `workgroup`.
pub(super) fn compute_descriptor(
    shared: &Shared,
    function: &MTL4FunctionDescriptor,
    workgroup: [u32; 3],
    name: &str,
) -> Retained<MTL4ComputePipelineDescriptor> {
    let desc = MTL4ComputePipelineDescriptor::new();
    desc.setLabel(Some(&NSString::from_str(name)));
    shared.validate_shaders(&desc);
    desc.setComputeFunctionDescriptor(Some(function));
    desc.setRequiredThreadsPerThreadgroup(super::command::size(workgroup));
    // Every dispatch takes the required size, so where that fills whole SIMD-groups the
    // compiler may assume no thread of one is missing.
    desc.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(
        workgroup.iter().product::<u32>() % SIMD_WIDTH == 0,
    );
    desc
}

/// Threads per SIMD-group, the thread execution width, on every Apple GPU that runs Metal 4.
const SIMD_WIDTH: u32 = 32;

/// A compute pipeline. Command lists keep the pipelines they bind until their submit
/// completes, so dropping it is safe at any time.
pub struct ComputePipeline {
    pub(crate) made: Later<ComputeState>,
    /// The size of the root the kernel holds inline; 0 for a root in GPU memory.
    pub(super) inline_root_bytes: u32,
    workgroup: [u32; 3],
}

pub(crate) type ComputeState = Obj<ProtocolObject<dyn MTLComputePipelineState>>;

impl ComputePipeline {
    pub(crate) fn later(
        made: Later<ComputeState>,
        inline_root_bytes: u32,
        workgroup: [u32; 3],
    ) -> Self {
        Self {
            made,
            inline_root_bytes,
            workgroup,
        }
    }

    pub(super) fn raw(&self) -> Result<&ComputeState, Error> {
        self.made.get()
    }

    /// Whether the pipeline is ready to run: false for one a [`crate::PipelineJobs`] job has
    /// still to make, or could not.
    pub fn is_made(&self) -> bool {
        self.made.is_made()
    }

    /// The kernel's workgroup size.
    pub fn workgroup(&self) -> [u32; 3] {
        self.workgroup
    }

    /// `None`: Metal reports nothing of a pipeline's code.
    pub fn statistics(&self) -> Option<crate::CodeStatistics> {
        None
    }

    /// `None`: Metal compiles in a service of its own, whose CPU time no thread here takes.
    pub fn compile_cost(&self) -> Option<&crate::CompileCost> {
        None
    }
}

impl Device {
    /// The compute pipeline of `s`, labeled `name`.
    pub fn create_compute_pipeline(
        &self,
        s: &ShaderStage<'_>,
        name: &str,
    ) -> Result<ComputePipeline, Error> {
        self.shared.compute_pipeline(s, self.cached_only, name)
    }
}

impl Shared {
    /// The pipeline of an internal kernel.
    pub(crate) fn kernel_pipeline(
        &self,
        s: &ShaderStage<'_>,
        name: &str,
    ) -> Result<ComputePipeline, Error> {
        self.compute_pipeline(s, false, name)
    }

    /// [`Device::create_compute_pipeline`], with `cached_only` from the cache or not at all.
    fn compute_pipeline(
        &self,
        s: &ShaderStage<'_>,
        cached_only: bool,
        name: &str,
    ) -> Result<ComputePipeline, Error> {
        let _zone = crate::zone!("create pipeline", name);
        if s.entry.stage != crate::Stage::Compute {
            return Err(Error::Shader(format!(
                "{name}: {:?} is a {:?} entry",
                s.entry.name, s.entry.stage
            )));
        }
        let function = s.function(self)?;
        let desc = compute_descriptor(self, &function, s.entry.workgroup, name);
        let mut key = blake3::Hasher::new();
        key.update(b"compute");
        s.key(&mut key);
        for v in s.entry.workgroup {
            key.update(&v.to_le_bytes());
        }
        let raw = self.cached_compute(key.finalize(), cached_only, &desc, name)?;
        Ok(ComputePipeline {
            made: Later::Made(raw),
            inline_root_bytes: s.inline_root_bytes,
            workgroup: s.entry.workgroup,
        })
    }
}
