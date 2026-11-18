use std::collections::HashMap;
use std::ffi::CStr;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSDictionary, NSString};
use objc2_metal::{
    MTL4Archive, MTL4Compiler, MTL4CompilerTaskOptions, MTL4ComputePipelineDescriptor,
    MTL4FunctionDescriptor, MTL4LibraryFunctionDescriptor, MTL4SpecializedFunctionDescriptor,
    MTLComputePipelineState, MTLDataType, MTLDevice, MTLFunction, MTLFunctionConstant,
    MTLFunctionConstantValues, MTLLibrary,
};

use super::device::{Device, Shared, metal_error};
use super::{Obj, lock};
use crate::{EntryPoint, Error, ShaderModule, SpecData};

/// One shader stage of a pipeline: the module's Metal library, the entry point and
/// specialization data. The SPIR-V fields mirror the Vulkan backend's and go unused.
#[derive(Clone, Copy, Debug)]
pub struct ShaderStage<'a> {
    pub spirv: &'a [u32],
    /// The Metal library of the compute, task and mesh entries: the module's, or a hot
    /// reload's.
    pub metallib: &'a [u8],
    /// The Metal library of the pixel entries.
    pub metallib_fragment: &'a [u8],
    /// The Metal library of the ray tracing stages but the raygens.
    pub metallib_stages: &'a [u8],
    pub omm: bool,
    /// The size of the root the kernel holds inline; 0 for a root in GPU memory.
    pub inline_root_bytes: u32,
    pub debug_info: &'a str,
    pub entry: &'a EntryPoint,
    pub spec: SpecData<'a>,
    /// The name a ray tracing pipeline's tools show the stage by; unused here.
    pub label: &'a CStr,
    /// `spirv` is already the stage's code as [`Self::fold`] makes it.
    pub folded: bool,
    pub(super) module: &'a ShaderModule,
}

impl<'a> ShaderStage<'a> {
    /// The entry point `entry` of `module`.
    pub fn new(module: &'a ShaderModule, entry: &str, spec: SpecData<'a>) -> Result<Self, Error> {
        let entry = module
            .entry_point(entry)
            .ok_or_else(|| Error::Shader(format!("{} has no entry point {entry}", module.name)))?;
        Ok(Self {
            spirv: module.spirv,
            metallib: module.metallib,
            metallib_fragment: module.metallib_fragment,
            metallib_stages: module.metallib_stages,
            omm: module.omm,
            inline_root_bytes: module.inline_root_bytes,
            debug_info: module.debug_info,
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

    /// The stage's library of `kind`: the module's own, named by the module's hash, or a
    /// reload's, named by its contents.
    fn library(&self, kind: LibraryKind) -> Library<'a> {
        let (bytes, own) = match kind {
            LibraryKind::Main => (self.metallib, self.module.metallib),
            LibraryKind::Fragment => (self.metallib_fragment, self.module.metallib_fragment),
            LibraryKind::Stages => (self.metallib_stages, self.module.metallib_stages),
        };
        if std::ptr::eq(bytes, own) {
            return Library::Module(self.module.hash, own);
        }
        let digest = blake3::hash(bytes);
        Library::Reload(
            u64::from_le_bytes(*digest.as_bytes().first_chunk().unwrap()),
            bytes,
        )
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

    /// The entry's Metal function name, which the build records.
    pub(super) fn metal_name(&self) -> Result<&'a str, Error> {
        match self.entry.metal_name.to_str() {
            Ok(name) if !name.is_empty() => Ok(name),
            _ => Err(Error::Shader(format!(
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
        let library = shared.library(self.module.name, kind, self.library(kind))?;
        let f = MTL4LibraryFunctionDescriptor::new();
        f.setName(Some(&NSString::from_str(name)));
        f.setLibrary(Some(&library));
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| {
                Error::Shader(format!("{}: no Metal function {name}", self.module.name))
            })?;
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

    /// Adds what tells this stage apart from others to a pipeline cache key: the module's
    /// code, the entry and the specialization data.
    pub(super) fn key(&self, hasher: &mut blake3::Hasher) {
        let kind = self.library_kind();
        hasher.update(&[kind as u8]);
        hasher.update(&self.library(kind).hash().to_le_bytes());
        hasher.update(self.entry.metal_name.to_bytes_with_nul());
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
    /// The compute pipeline state of `function`, whose threadgroups are `workgroup`.
    pub(super) fn compute_state(
        &self,
        function: &MTL4FunctionDescriptor,
        workgroup: [u32; 3],
        name: &str,
    ) -> Result<Obj<ProtocolObject<dyn MTLComputePipelineState>>, Error> {
        let desc = compute_descriptor(self, function, workgroup, name);
        Ok(Obj(self.compile_compute(&desc, None, name)?))
    }

    /// Compiles the compute pipeline `desc`, named `name` in errors.
    fn compile_compute(
        &self,
        desc: &MTL4ComputePipelineDescriptor,
        options: Option<&MTL4CompilerTaskOptions>,
        name: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, Error> {
        self.compiler
            .newComputePipelineStateWithDescriptor_compilerTaskOptions_error(desc, options)
            .map_err(|e| {
                let mut e = metal_error("newComputePipelineState", &e);
                if let Error::Metal { message, .. } = &mut e {
                    *message = format!("{name}: {message}");
                }
                e
            })
    }

    /// The Metal library `library` of kind `kind` of the module `module`. Loaded once per
    /// hash and kind.
    fn library(
        &self,
        module: &str,
        kind: LibraryKind,
        library: Library<'_>,
    ) -> Result<Obj<ProtocolObject<dyn MTLLibrary>>, Error> {
        let key = (library.hash(), kind);
        let mut libraries = lock(&self.libraries);
        if let Some(l) = libraries.get(&key) {
            return Ok(l.clone());
        }
        let (Library::Module(_, bytes) | Library::Reload(_, bytes)) = library;
        if bytes.is_empty() {
            return Err(Error::Shader(format!(
                "{module} has no Metal library: build it for an Apple target with the MSL check on"
            )));
        }
        let data = match library {
            Library::Module(_, bytes) => dispatch2::DispatchData::from_static_bytes(bytes),
            Library::Reload(_, bytes) => dispatch2::DispatchData::from_bytes(bytes),
        };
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

/// Which of a module's Metal libraries: Metal needs pixel entries apart from the others, and
/// the ray tracing stages but the raygens apart from the launch kernels (`orr_shaders`'
/// `ShaderModule::metallib_stages`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum LibraryKind {
    Main,
    Fragment,
    Stages,
}

/// A stage's Metal library and the hash that names it.
#[derive(Clone, Copy)]
enum Library<'a> {
    /// The module's own, embedded in the binary.
    Module(u64, &'static [u8]),
    /// A hot reload's.
    Reload(u64, &'a [u8]),
}

impl Library<'_> {
    fn hash(self) -> u64 {
        match self {
            Library::Module(hash, _) | Library::Reload(hash, _) => hash,
        }
    }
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
    desc
}

/// A compute pipeline. Command lists keep the pipelines they bind until their submit
/// completes, so dropping it is safe at any time.
pub struct ComputePipeline {
    pub(super) raw: Obj<ProtocolObject<dyn MTLComputePipelineState>>,
    /// The size of the root the kernel holds inline; 0 for a root in GPU memory.
    pub(super) inline_root_bytes: u32,
    workgroup: [u32; 3],
}

impl ComputePipeline {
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
        let _zone = crate::zone!("create pipeline", name);
        if s.entry.stage != crate::Stage::Compute {
            return Err(Error::Shader(format!(
                "{name}: {:?} is a {:?} entry",
                s.entry.name, s.entry.stage
            )));
        }
        let function = s.function(&self.shared)?;
        let desc = compute_descriptor(&self.shared, &function, s.entry.workgroup, name);
        let mut key = blake3::Hasher::new();
        key.update(b"compute");
        s.key(&mut key);
        for v in s.entry.workgroup {
            key.update(&v.to_le_bytes());
        }
        let raw = self.shared.cached_compute(
            key.finalize(),
            self.cached_only,
            |archive| {
                archive
                    .newComputePipelineStateWithDescriptor_error(&desc)
                    .ok()
            },
            |options| self.shared.compile_compute(&desc, options, name),
            &desc,
        )?;
        Ok(ComputePipeline {
            raw,
            inline_root_bytes: s.inline_root_bytes,
            workgroup: s.entry.workgroup,
        })
    }
}
