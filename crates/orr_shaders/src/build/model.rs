//! What the build knows about one module: entry points, specialization constants and every type
//! reachable from the root, with offsets and strides.
//!
//! [`interface`] reads it from reflection alone, before any code is generated, and lays the
//! types out by the C layout rules kernels build with (`-fvk-use-c-layout`): Slang's reflected
//! offsets leave out the tail padding of a struct reached through a pointer. [`check`] reads it
//! again from the SPIR-V, with reflection supplying source-level types (struct names, generic
//! arguments, `bool`, matrix shapes, array lengths), and fails when the two disagree; it also
//! gives the facts only the code has ([`Emitted`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, btree_map};
use std::ffi::{CStr, c_char};
use std::iter;

use serde::{Deserialize, Serialize};

use super::doc;
use super::roots::Source;
use super::slang::{Module, Session, blob_text};
use super::spirv::{self, Type, decoration};
use super::sys;
use crate::Stage;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Scalar {
    Bool,
    I8,
    U8,
    I16,
    U16,
    F16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl Scalar {
    /// Bytes in memory; `bool` is stored as a 32-bit value.
    pub(super) fn size(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 | Self::F16 => 2,
            Self::Bool | Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub(super) fn rust(self) -> &'static str {
        match self {
            Self::Bool | Self::U32 => "u32",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 | Self::F16 => "u16",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F64 => "f64",
        }
    }

    fn from_spirv(t: &Type) -> Option<Self> {
        Some(match *t {
            Type::Bool => Self::Bool,
            Type::Int { width, signed } => match (width, signed) {
                (8, true) => Self::I8,
                (8, false) => Self::U8,
                (16, true) => Self::I16,
                (16, false) => Self::U16,
                (32, true) => Self::I32,
                (32, false) => Self::U32,
                (64, true) => Self::I64,
                (64, false) => Self::U64,
                _ => return None,
            },
            Type::Float { width: 16 } => Self::F16,
            Type::Float { width: 32 } => Self::F32,
            Type::Float { width: 64 } => Self::F64,
            _ => return None,
        })
    }

    fn from_slang(s: sys::SlangScalarType) -> Option<Self> {
        use sys::SlangScalarType as S;
        Some(match s {
            S::SLANG_SCALAR_TYPE_BOOL => Self::Bool,
            S::SLANG_SCALAR_TYPE_INT8 => Self::I8,
            S::SLANG_SCALAR_TYPE_UINT8 => Self::U8,
            S::SLANG_SCALAR_TYPE_INT16 => Self::I16,
            S::SLANG_SCALAR_TYPE_UINT16 => Self::U16,
            S::SLANG_SCALAR_TYPE_FLOAT16 => Self::F16,
            S::SLANG_SCALAR_TYPE_INT32 => Self::I32,
            S::SLANG_SCALAR_TYPE_UINT32 => Self::U32,
            S::SLANG_SCALAR_TYPE_FLOAT32 => Self::F32,
            S::SLANG_SCALAR_TYPE_INT64 => Self::I64,
            S::SLANG_SCALAR_TYPE_UINT64 => Self::U64,
            S::SLANG_SCALAR_TYPE_FLOAT64 => Self::F64,
            _ => return None,
        })
    }
}

/// The heap-slot and TLAS types of `orr_shaders.abi`, recognized by struct name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Handle {
    Texture,
    StorageImage,
    Sampler,
    Tlas,
}

impl Handle {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "TextureIndex" => Self::Texture,
            "WImage2D" | "WImage2DArray" | "WImage3D" | "RWImage2D" => Self::StorageImage,
            "SamplerIndex" => Self::Sampler,
            "Tlas" => Self::Tlas,
            _ => return None,
        })
    }

    pub(super) fn rust(self) -> &'static str {
        match self {
            Self::Texture => "::orr_shaders::abi::TextureIndex",
            Self::StorageImage => "::orr_shaders::abi::StorageImageIndex",
            Self::Sampler => "::orr_shaders::abi::SamplerIndex",
            Self::Tlas => "::orr_shaders::abi::Tlas",
        }
    }

    pub(super) fn scalar(self) -> Scalar {
        if self == Self::Tlas {
            Scalar::U64
        } else {
            Scalar::U32
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(super) enum Ty {
    Scalar(Scalar),
    Vector(Scalar, u32),
    /// `rows` vectors of `cols` scalars in memory order when not `column_major`.
    Matrix {
        scalar: Scalar,
        rows: u32,
        cols: u32,
        stride: u32,
        column_major: bool,
    },
    Array {
        element: Box<Ty>,
        len: u32,
        stride: u32,
    },
    Struct(String),
    Pointer(Box<Ty>),
    Handle(Handle),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Field {
    pub(crate) name: String,
    pub(super) ty: Ty,
    pub(super) offset: u32,
    /// Its `///` doc in the Slang source.
    pub(super) doc: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct StructDef {
    /// The Slang name, with generic arguments (`Gen<float>`).
    pub(crate) name: String,
    pub(crate) fields: Vec<Field>,
    /// The size in bytes when the SPIR-V states it (an array or pointer stride).
    pub(super) size: Option<u32>,
    /// The file that declares it, when reflection finds the declaration.
    pub(crate) file: Option<Source>,
    /// Its `///` doc in the Slang source.
    pub(super) doc: Option<String>,
    /// Declared `public`, so other modules, a dependent crate's among them, can name it.
    pub(super) public: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SpecConstant {
    pub(crate) name: String,
    pub(crate) id: u32,
    pub(super) scalar: Scalar,
    /// The default value's bits; a bool is 0 or 1.
    pub(crate) default: u64,
}

/// A module-scope integer or `float` `static const` marked `[Host]`, which the crate's Rust takes as
/// a `const` of its name and value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HostConst {
    pub(crate) name: String,
    pub(super) scalar: Scalar,
    /// The value's bits, an integer's sign-extended from the scalar's width.
    pub(crate) value: i64,
    /// The file that declares it.
    pub(crate) file: Source,
    /// Its `///` doc in the Slang source.
    pub(super) doc: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Entry {
    pub(crate) name: String,
    pub(super) stage: Stage,
    pub(super) workgroup: [u32; 3],
    /// The bytes of shader record data a ray tracing entry reads: the extent of its `uniform`
    /// parameters, which Slang places in the shader record after the group handle.
    pub(super) record_bytes: u32,
    /// A ray tracing entry's parameters in order, which the Metal build's generated code passes.
    pub(super) params: Vec<EntryParam>,
}

/// A parameter of a ray tracing entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct EntryParam {
    pub(super) role: ParamRole,
    /// Slang's full name of its type.
    pub(super) ty: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum ParamRole {
    /// The payload or callable data.
    Data,
    /// A hit's attributes.
    Attributes,
    /// Record data, at this offset after the group handle.
    Record(u32),
}

/// A global parameter other than the root and specialization constants, or an entry-point
/// uniform parameter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct StrayParam {
    pub(crate) name: String,
    pub(super) entry: Option<String>,
    /// The file declaring a global parameter, when reflection finds it.
    pub(crate) file: Option<Source>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Model {
    pub(crate) entries: Vec<Entry>,
    pub(super) root: Option<String>,
    pub(super) structs: BTreeMap<String, StructDef>,
    pub(super) spec: Vec<SpecConstant>,
    /// The `[Host]` constants of every module the program loads.
    pub(crate) consts: Vec<HostConst>,
    pub(crate) stray_params: Vec<StrayParam>,
    /// The root is held in the push data (`ORR_ROOT_INLINE`).
    pub(super) inline_root: bool,
}

/// What only a module's generated code says.
#[derive(Clone, Debug)]
pub(crate) struct Emitted {
    /// 64-bit atomics other than a max whose result is unused, by opcode.
    pub(super) bad_atomics: Vec<u16>,
    /// Pointers stepped by a negative constant.
    pub(super) negative_steps: u32,
    /// Words whose halves two instructions convert.
    pub(super) split_halves: usize,
    /// The lines of the instructions that take a value nothing set.
    pub(super) undefined: BTreeSet<String>,
    /// The module declares a micromap capability.
    pub(super) omm: bool,
}

/// # Safety
/// `p` is null or a nul-terminated string that outlives the call.
pub(crate) unsafe fn text(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        // SAFETY: Slang returns nul-terminated strings that live as long as the program.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

struct Extract<'a> {
    api: &'a sys::SlangLib,
    layout: *mut sys::SlangReflection,
    /// The code to lay types out by; none for the interface, which C layout lays out.
    spv: Option<&'a spirv::Module>,
    decls: &'a Decls,
    structs: BTreeMap<String, StructDef>,
}

/// The struct declarations of a program's files, by [`decl_key`], the declaring files of its
/// module-scope variables, by name, and the `[Host]` constants among those variables.
#[derive(Default)]
pub(super) struct Decls {
    structs: HashMap<String, StructDecl>,
    globals: HashMap<String, Source>,
    consts: Vec<HostConst>,
    /// Why a `[Host]` variable is no constant the host can take.
    errors: Vec<String>,
}

/// What one module declares: its structs, by [`decl_key`], the module-scope variables' names and
/// files, and the `[Host]` constants among them.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct ModuleDecls {
    structs: BTreeMap<String, StructDecl>,
    globals: BTreeMap<String, Global>,
    consts: Vec<HostConst>,
    /// Why a `[Host]` variable is no constant the host can take, by the file it is in.
    #[serde(skip)]
    pub(super) errors: Vec<(Source, String)>,
}

#[derive(Serialize, Deserialize)]
struct Global {
    file: Source,
}

/// What the source says of a struct declaration.
#[derive(Clone, Serialize, Deserialize)]
struct StructDecl {
    file: Source,
    doc: Option<String>,
    public: bool,
    /// The docs of its documented fields, by name.
    fields: BTreeMap<String, String>,
}

/// Reads the interface of a linked program from reflection, with its [`declarations`]. `layout`
/// must stay alive for the call.
pub(super) fn interface(
    session: &Session,
    layout: *mut sys::SlangReflection,
    decls: &Decls,
) -> Result<Model, String> {
    let mut x = Extract {
        api: &session.lib.api,
        layout,
        spv: None,
        decls,
        structs: BTreeMap::new(),
    };
    // SAFETY: `layout` is the live program layout of the session's linked program.
    unsafe { x.run() }
}

/// Reads the model of a linked program from its SPIR-V `words`, with the declarations
/// [`interface`] read, fails when it differs from `interface`, and returns what only the code
/// says. `layout` must stay alive for the call.
pub(super) fn check(
    session: &Session,
    layout: *mut sys::SlangReflection,
    words: &[u32],
    interface: &Model,
    decls: &Decls,
) -> Result<Emitted, String> {
    let spv = spirv::Module::parse(words)?;
    let mut x = Extract {
        api: &session.lib.api,
        layout,
        spv: Some(&spv),
        decls,
        structs: BTreeMap::new(),
    };
    // SAFETY: `layout` is the live program layout of the session's linked program.
    let code = unsafe { x.run() }?;
    let mismatch = |what: String| {
        Err(format!(
            "the code and the interface the build generated Rust from disagree: {what}"
        ))
    };
    if code.entries != interface.entries
        || code.root != interface.root
        || code.inline_root != interface.inline_root
    {
        return mismatch("entry points or root".to_owned());
    }
    for (name, def) in &code.structs {
        let Some(own) = interface.structs.get(name) else {
            return mismatch(format!("struct {name} is not in the interface"));
        };
        if def.fields != own.fields {
            return mismatch(format!(
                "struct {name}: fields {:?} in the code, {:?} in the interface",
                def.fields, own.fields
            ));
        }
        if def.size.is_some_and(|size| Some(size) != own.size) {
            return mismatch(format!(
                "struct {name} is {:?} bytes in the code, {:?} in the interface",
                def.size, own.size
            ));
        }
    }
    let defaults = spv.spec_defaults();
    if code.spec.len() != interface.spec.len() {
        return mismatch("specialization constants".to_owned());
    }
    for (c, i) in code.spec.iter().zip(&interface.spec) {
        // The code keeps a default only for a constant it reads.
        let read = defaults.contains_key(&c.id);
        if (c.name.as_str(), c.id, c.scalar) != (i.name.as_str(), i.id, i.scalar)
            || read && c.default != i.default
        {
            return mismatch(format!(
                "specialization constant {}: {c:?} in the code, {i:?} in the interface",
                c.name
            ));
        }
    }
    Ok(Emitted {
        bad_atomics: spv
            .atomics64
            .iter()
            .filter(|a| {
                !matches!(a.op, spirv::op::ATOMIC_UMAX | spirv::op::ATOMIC_SMAX) || a.result_used
            })
            .map(|a| a.op)
            .collect(),
        negative_steps: spv.negative_steps,
        split_halves: spv.split_halves,
        undefined: spv.undefined,
        omm: spv.micromaps,
    })
}

/// The direct members of `decl` with their kinds. A generic's member is its inner declaration,
/// which is at the generic's name.
///
/// # Safety
///
/// `decl` comes from a module of the live `session`.
pub(super) unsafe fn children(
    session: &Session,
    decl: *mut sys::SlangReflectionDecl,
) -> impl Iterator<Item = (*mut sys::SlangReflectionDecl, sys::SlangDeclKind)> + '_ {
    use sys::SlangDeclKind as K;
    let api = &session.lib.api;
    // SAFETY: the caller's.
    let count = unsafe { api.spReflectionDecl_getChildrenCount(decl) };
    (0..count).filter_map(move |i| {
        // SAFETY: the caller's.
        unsafe {
            let child = api.spReflectionDecl_getChild(decl, i);
            if child.is_null() {
                return None;
            }
            let kind = api.spReflectionDecl_getKind(child);
            if kind == K::SLANG_DECL_KIND_GENERIC {
                let inner =
                    api.spReflectionGeneric_GetInnerDecl(api.spReflectionDecl_castToGeneric(child));
                if !inner.is_null() {
                    return Some((inner, api.spReflectionDecl_getKind(inner)));
                }
            }
            Some((child, kind))
        }
    })
}

/// Every struct and module-scope variable declared in `inputs`, the sorted files of the program.
/// The session also holds the modules of programs it loaded before, which the program's model
/// must not depend on: a record is reused while its inputs are unchanged. A struct of the kernel's
/// own `module` or of the `extra` ones goes before one of the same name in a module they import.
pub(super) fn declarations(
    session: &Session,
    module: &Module,
    extra: &[Module],
    inputs: &[Source],
) -> Decls {
    let of_program = |file: &Source| inputs.binary_search(file).is_ok();
    let mut out = Decls::default();
    let mut modules = session.loaded_modules();
    let own: Vec<String> = iter::once(module).chain(extra).map(Module::name).collect();
    modules.sort_by_cached_key(|m| {
        let name = m.name();
        let place = own.iter().position(|own| *own == name);
        (place.unwrap_or(own.len()), name)
    });
    for module in &modules {
        let decls = session.decls(module);
        for (key, decl) in &decls.structs {
            if of_program(&decl.file) {
                out.structs
                    .entry(key.clone())
                    .or_insert_with(|| decl.clone());
            }
        }
        for (name, global) in &decls.globals {
            if of_program(&global.file) {
                out.globals
                    .entry(name.clone())
                    .or_insert_with(|| global.file.clone());
            }
        }
        let consts = decls.consts.iter().filter(|c| of_program(&c.file));
        out.consts.extend(consts.cloned());
        let errors = decls.errors.iter().filter(|(file, _)| of_program(file));
        out.errors.extend(errors.map(|(_, e)| e.clone()));
    }
    out
}

/// Every struct and module-scope variable that `module`, which `session` parsed, declares.
pub(super) fn module_decls(session: &Session, module: &Module) -> ModuleDecls {
    use sys::SlangDeclKind as K;
    let api = &session.lib.api;
    let mut out = ModuleDecls::default();
    let mut files: HashMap<Source, Vec<String>> = HashMap::new();
    let mut stack: Vec<(*mut sys::SlangReflectionDecl, bool)> = Vec::new();
    let top = module.reflection();
    if !top.is_null() {
        stack.push((top, true));
    }
    // SAFETY: decls come from modules owned by the live session.
    unsafe {
        while let Some((decl, module_scope)) = stack.pop() {
            for (child, kind) in children(session, decl) {
                if kind != K::SLANG_DECL_KIND_FUNC {
                    stack.push((child, false));
                }
                let declared = kind == K::SLANG_DECL_KIND_STRUCT
                    || (kind == K::SLANG_DECL_KIND_VARIABLE && module_scope);
                if !declared {
                    continue;
                }
                let Some((file, line, _)) = session.decl_location(child) else {
                    continue;
                };
                let lines = files.entry(file.clone()).or_insert_with(|| {
                    let read = session.reads().text(&file);
                    match read {
                        Ok(text) => text.lines().map(str::to_owned).collect(),
                        Err(e) => {
                            out.errors.push((file.clone(), e));
                            Vec::new()
                        }
                    }
                });
                let name = text(api.spReflectionDecl_getName(child));
                if kind == K::SLANG_DECL_KIND_VARIABLE {
                    match host_const(api, child) {
                        Some(Ok((scalar, value))) => out.consts.push(HostConst {
                            name: name.clone(),
                            scalar,
                            value,
                            file: file.clone(),
                            doc: doc::doc_at(lines, line),
                        }),
                        Some(Err(())) => out.errors.push((
                            file.clone(),
                            format!(
                                "{name} in {} is marked [Host] but is no integer or float static \
                                 const whose value folds",
                                session.file(&file).display()
                            ),
                        )),
                        None => {}
                    }
                    out.globals.entry(name).or_insert(Global { file });
                } else if let ty = api.spReflection_getTypeFromDecl(child)
                    && !ty.is_null()
                    && let btree_map::Entry::Vacant(slot) =
                        out.structs.entry(decl_key(&full_name(api, ty)))
                {
                    let mut fields = BTreeMap::new();
                    for j in 0..api.spReflectionDecl_getChildrenCount(child) {
                        let member = api.spReflectionDecl_getChild(child, j);
                        if !member.is_null()
                            && api.spReflectionDecl_getKind(member) == K::SLANG_DECL_KIND_VARIABLE
                            && let Some((_, line, _)) = session.decl_location(member)
                            && let Some(doc) = doc::doc_at(lines, line)
                        {
                            fields.insert(text(api.spReflectionDecl_getName(member)), doc);
                        }
                    }
                    let public = doc::public_at(lines, line, &name);
                    slot.insert(StructDecl {
                        public,
                        doc: doc::doc_at(lines, line),
                        file,
                        fields,
                    });
                }
            }
        }
    }
    out
}

/// Slang's full name of type `rt` (`Pair<float>`, `Outer.Inner`).
///
/// # Safety
/// `rt` is a type of a module or program the session owns.
unsafe fn full_name(api: &sys::SlangLib, rt: *mut sys::SlangReflectionType) -> String {
    let mut blob: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: as the caller guarantees; the blob comes back owned.
    unsafe { api.spReflectionType_GetFullName(rt, (&raw mut blob).cast()) };
    blob_text(blob)
}

/// The key of a struct's declaration in [`Decls`]: its full name without generic arguments
/// (`Outer.Inner` for `Outer<float>.Inner`), so that every specialization of a generic struct
/// finds the one declaration.
fn decl_key(full_name: &str) -> String {
    let mut key = String::with_capacity(full_name.len());
    let mut depth = 0usize;
    for c in full_name.chars() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            _ if depth == 0 => key.push(c),
            _ => {}
        }
    }
    key
}

/// The attribute that marks a constant for the host, `orr_shaders.abi`'s `HostAttribute`.
const HOST_ATTRIBUTE: &str = "Host";

/// The scalar and value of module-scope variable `decl` where it is marked `[Host]`, or an error
/// where it is marked but is no integer or `float` constant.
///
/// # Safety
/// `decl` is a variable declaration of a module the session owns.
unsafe fn host_const(
    api: &sys::SlangLib,
    decl: *mut sys::SlangReflectionDecl,
) -> Option<Result<(Scalar, i64), ()>> {
    // SAFETY: as the caller guarantees.
    unsafe {
        let var = api.spReflectionDecl_castToVariable(decl);
        if var.is_null() {
            return None;
        }
        let marked = (0..api.spReflectionVariable_GetUserAttributeCount(var)).any(|i| {
            let a = api.spReflectionVariable_GetUserAttribute(var, i);
            !a.is_null() && text(api.spReflectionUserAttribute_GetName(a)) == HOST_ATTRIBUTE
        });
        if !marked {
            return None;
        }
        let ty = api.spReflectionVariable_GetType(var);
        if api.spReflectionType_GetKind(ty) != sys::SlangTypeKind::SLANG_TYPE_KIND_SCALAR {
            return Some(Err(()));
        }
        let scalar = Scalar::from_slang(api.spReflectionType_GetScalarType(ty));
        let (mut value, mut float) = (0i64, 0f32);
        let folded = match scalar {
            None | Some(Scalar::Bool | Scalar::F16 | Scalar::F64) => false,
            Some(Scalar::F32) => {
                let folded = api.spReflectionVariable_GetDefaultValueFloat(var, &raw mut float);
                value = i64::from(float.to_bits());
                folded >= 0
            }
            Some(_) => api.spReflectionVariable_GetDefaultValueInt(var, &raw mut value) >= 0,
        };
        Some(scalar.filter(|_| folded).map(|s| (s, value)).ok_or(()))
    }
}

impl Extract<'_> {
    unsafe fn run(&mut self) -> Result<Model, String> {
        // SAFETY: every reflection pointer below comes from `self.layout`.
        unsafe {
            let api = self.api;
            let l = self.layout;
            let spec_defaults = self.spv.map(spirv::Module::spec_defaults);
            let mut root = None;
            let mut inline_root = false;
            let mut spec = Vec::new();
            let mut stray_params = Vec::new();
            for i in 0..api.spReflection_GetParameterCount(l) {
                let vl = api.spReflection_GetParameterByIndex(l, i);
                let var = api.spReflectionVariableLayout_GetVariable(vl);
                let name = text(api.spReflectionVariable_GetName(var));
                let tl = api.spReflectionVariableLayout_GetTypeLayout(vl);
                let category = api.spReflectionTypeLayout_GetParameterCategory(tl);
                let ty = api.spReflectionTypeLayout_GetType(tl);
                let kind = api.spReflectionType_GetKind(ty);
                use sys::SlangParameterCategory as C;
                if category == C::SLANG_PARAMETER_CATEGORY_SPECIALIZATION_CONSTANT {
                    let id = api.spReflectionVariableLayout_GetOffset(vl, category) as u32;
                    let scalar = Scalar::from_slang(api.spReflectionType_GetScalarType(ty))
                        .ok_or_else(|| format!("specialization constant {name} is not a scalar"))?;
                    let default = match &spec_defaults {
                        Some(defaults) => defaults.get(&id).map_or_default(|(_, w)| {
                            u64::from(w[0]) | w.get(1).map_or_default(|&h| u64::from(h) << 32)
                        }),
                        None => reflected_default(api, var, scalar, &name)?,
                    };
                    spec.push(SpecConstant {
                        name,
                        id,
                        scalar,
                        default,
                    });
                } else if root.is_none()
                    && kind == sys::SlangTypeKind::SLANG_TYPE_KIND_CONSTANT_BUFFER
                    && (category == C::SLANG_PARAMETER_CATEGORY_PUSH_CONSTANT_BUFFER
                        || category == C::SLANG_PARAMETER_CATEGORY_DESCRIPTOR_TABLE_SLOT
                            && api.spReflectionVariableLayout_GetOffset(vl, category) == 0
                            && api.spReflectionVariableLayout_GetSpace(vl, category) == 0)
                {
                    inline_root = category == C::SLANG_PARAMETER_CATEGORY_PUSH_CONSTANT_BUFFER;
                    let root_ty = match self.spv {
                        Some(spv) => {
                            let block = spv.root_block(inline_root).ok_or_else(|| {
                                format!("root {name} is unused by every entry point, so the SPIR-V has no layout for it")
                            })?;
                            let element = api.spReflectionType_GetElementType(ty);
                            self.reflected(element, block, None, &name)?
                        }
                        None => {
                            self.c_type(api.spReflectionTypeLayout_GetElementTypeLayout(tl), &name)?
                        }
                    };
                    match root_ty {
                        Ty::Struct(s) => root = Some(s),
                        _ => return Err(format!("the root {name} is not a struct")),
                    }
                } else {
                    let file = self.decls.globals.get(&name).cloned();
                    stray_params.push(StrayParam {
                        name,
                        entry: None,
                        file,
                    });
                }
            }
            spec.sort_by_key(|s| s.id);

            let mut entries = Vec::new();
            for i in 0..api.spReflection_getEntryPointCount(l) {
                let ep = api.spReflection_getEntryPointByIndex(l, i);
                let name = text(api.spReflectionEntryPoint_getName(ep));
                use sys::SlangStage as S;
                let stage = match api.spReflectionEntryPoint_getStage(ep) {
                    S::SLANG_STAGE_COMPUTE => Stage::Compute,
                    S::SLANG_STAGE_AMPLIFICATION => Stage::Task,
                    S::SLANG_STAGE_MESH => Stage::Mesh,
                    S::SLANG_STAGE_VERTEX => Stage::Vertex,
                    S::SLANG_STAGE_FRAGMENT => Stage::Pixel,
                    S::SLANG_STAGE_RAY_GENERATION => Stage::RayGen,
                    S::SLANG_STAGE_CLOSEST_HIT => Stage::ClosestHit,
                    S::SLANG_STAGE_ANY_HIT => Stage::AnyHit,
                    S::SLANG_STAGE_INTERSECTION => Stage::Intersection,
                    S::SLANG_STAGE_MISS => Stage::Miss,
                    S::SLANG_STAGE_CALLABLE => Stage::Callable,
                    other => {
                        return Err(format!(
                            "entry point {name} has stage {}, which orr does not create pipelines for",
                            other.0
                        ));
                    }
                };
                let workgroup = if matches!(stage, Stage::Compute | Stage::Task | Stage::Mesh) {
                    let mut size = [0u64; 3];
                    api.spReflectionEntryPoint_getComputeThreadGroupSize(ep, 3, size.as_mut_ptr());
                    size.map(|s| s as u32)
                } else {
                    [1, 1, 1]
                };
                let mut record_bytes = 0;
                let mut params = Vec::new();
                for p in 0..api.spReflectionEntryPoint_getParameterCount(ep) {
                    let vl = api.spReflectionEntryPoint_getParameterByIndex(ep, p);
                    let tl = api.spReflectionVariableLayout_GetTypeLayout(vl);
                    use sys::SlangParameterCategory as C;
                    let category = api.spReflectionTypeLayout_GetParameterCategory(tl);
                    let uniform = C::SLANG_PARAMETER_CATEGORY_UNIFORM;
                    let record = stage.ray_tracing()
                        && matches!(category, C::SLANG_PARAMETER_CATEGORY_UNIFORM)
                        || matches!(category, C::SLANG_PARAMETER_CATEGORY_SHADER_RECORD);
                    if stage.ray_tracing() {
                        let role = match category {
                            _ if record => Some(ParamRole::Record(
                                api.spReflectionVariableLayout_GetOffset(vl, uniform) as u32,
                            )),
                            C::SLANG_PARAMETER_CATEGORY_RAY_PAYLOAD
                            | C::SLANG_PARAMETER_CATEGORY_CALLABLE_PAYLOAD => Some(ParamRole::Data),
                            C::SLANG_PARAMETER_CATEGORY_HIT_ATTRIBUTES => {
                                Some(ParamRole::Attributes)
                            }
                            _ => None,
                        };
                        if let Some(role) = role {
                            params.push(EntryParam {
                                role,
                                ty: self.full_name(api.spReflectionTypeLayout_GetType(tl)),
                            });
                        }
                    }
                    if record {
                        let end = api.spReflectionVariableLayout_GetOffset(vl, uniform)
                            + api.spReflectionTypeLayout_GetSize(tl, uniform);
                        record_bytes = record_bytes.max(end as u32);
                    } else if !matches!(
                        category,
                        C::SLANG_PARAMETER_CATEGORY_NONE
                            | C::SLANG_PARAMETER_CATEGORY_VARYING_INPUT
                            | C::SLANG_PARAMETER_CATEGORY_VARYING_OUTPUT
                            | C::SLANG_PARAMETER_CATEGORY_RAY_PAYLOAD
                            | C::SLANG_PARAMETER_CATEGORY_HIT_ATTRIBUTES
                            | C::SLANG_PARAMETER_CATEGORY_CALLABLE_PAYLOAD
                    ) {
                        let var = api.spReflectionVariableLayout_GetVariable(vl);
                        stray_params.push(StrayParam {
                            name: text(api.spReflectionVariable_GetName(var)),
                            entry: Some(name.clone()),
                            file: None,
                        });
                    }
                }
                entries.push(Entry {
                    name,
                    stage,
                    workgroup,
                    record_bytes,
                    params,
                });
            }

            if !self.decls.errors.is_empty() {
                return Err(self.decls.errors.join("\n"));
            }
            Ok(Model {
                entries,
                root,
                structs: std::mem::take(&mut self.structs),
                spec,
                consts: self.decls.consts.clone(),
                stray_params,
                inline_root,
            })
        }
    }

    /// The code the SPIR-V walk reads; only [`check`] walks it.
    fn code(&self) -> &spirv::Module {
        self.spv.expect("only the SPIR-V walk reads the code")
    }

    fn spirv(&self, id: u32) -> Result<&Type, String> {
        self.code()
            .types
            .get(&id)
            .ok_or_else(|| format!("SPIR-V type %{id} is not declared"))
    }

    /// The SPIR-V struct behind `id`: itself, or the `data` member of a layout wrapper.
    fn unwrap_storage(&self, id: u32) -> u32 {
        match self.code().types.get(&id) {
            Some(Type::Struct { members }) if members.len() == 1 => {
                let wrapper =
                    self.code().names.get(&id).is_some_and(|n| {
                        n.starts_with("_MatrixStorage_") || n.starts_with("_Array_")
                    });
                if wrapper { members[0] } else { id }
            }
            _ => id,
        }
    }

    fn is_column_major_storage(&self, id: u32) -> bool {
        self.code()
            .names
            .get(&id)
            .is_some_and(|n| n.starts_with("_MatrixStorage_") && n.contains("ColMajor"))
    }

    /// A type of the interface, from its reflected layout `tl`, with every struct it reaches
    /// laid out by C rules.
    unsafe fn c_type(
        &mut self,
        tl: *mut sys::SlangReflectionTypeLayout,
        context: &str,
    ) -> Result<Ty, String> {
        // SAFETY: `tl` comes from the live program layout.
        unsafe {
            let api = self.api;
            use sys::SlangTypeKind as K;
            let rt = api.spReflectionTypeLayout_GetType(tl);
            let scalar_of = |rt| {
                Scalar::from_slang(api.spReflectionType_GetScalarType(rt))
                    .ok_or_else(|| format!("{context}: unsupported scalar type"))
            };
            Ok(match api.spReflectionType_GetKind(rt) {
                K::SLANG_TYPE_KIND_SCALAR | K::SLANG_TYPE_KIND_ENUM => Ty::Scalar(scalar_of(rt)?),
                K::SLANG_TYPE_KIND_VECTOR => Ty::Vector(
                    scalar_of(api.spReflectionType_GetElementType(rt))?,
                    api.spReflectionType_GetElementCount(rt) as u32,
                ),
                K::SLANG_TYPE_KIND_MATRIX => {
                    let scalar = scalar_of(api.spReflectionType_GetElementType(rt))?;
                    let (rows, cols) = (
                        api.spReflectionType_GetRowCount(rt),
                        api.spReflectionType_GetColumnCount(rt),
                    );
                    // Slang's row-major is the source's: rows are the vectors in memory.
                    let column_major = api.spReflectionTypeLayout_GetMatrixLayoutMode(tl)
                        == sys::SlangMatrixLayoutMode::SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;
                    Ty::Matrix {
                        scalar,
                        rows,
                        cols,
                        stride: scalar.size() * if column_major { rows } else { cols },
                        column_major,
                    }
                }
                K::SLANG_TYPE_KIND_ARRAY => {
                    let len = api.spReflectionType_GetElementCount(rt) as u32;
                    if len == 0 {
                        return Err(format!("{context}: an array without a length"));
                    }
                    let element =
                        self.c_type(api.spReflectionTypeLayout_GetElementTypeLayout(tl), context)?;
                    let (size, align) = self.c_layout(&element);
                    Ty::Array {
                        element: Box::new(element),
                        len,
                        stride: size.next_multiple_of(align),
                    }
                }
                K::SLANG_TYPE_KIND_STRUCT => self.c_struct(tl, context)?,
                K::SLANG_TYPE_KIND_POINTER => {
                    let mut pointee = api.spReflectionTypeLayout_GetElementTypeLayout(tl);
                    if pointee.is_null() {
                        return Err(format!("{context}: reflection has no pointee layout"));
                    }
                    // A pointer to `T[]` points at a `T`.
                    let pointee_type = api.spReflectionTypeLayout_GetType(pointee);
                    if api.spReflectionType_GetKind(pointee_type) == K::SLANG_TYPE_KIND_ARRAY
                        && api.spReflectionType_GetElementCount(pointee_type) == 0
                    {
                        pointee = api.spReflectionTypeLayout_GetElementTypeLayout(pointee);
                    }
                    Ty::Pointer(Box::new(self.c_type(pointee, context)?))
                }
                other => {
                    return Err(format!(
                        "{context}: type kind {} is not allowed in roots or records",
                        other.0
                    ));
                }
            })
        }
    }

    /// A struct of the interface, laid out by C rules: each field at the next multiple of its
    /// alignment, the size a multiple of the largest.
    unsafe fn c_struct(
        &mut self,
        tl: *mut sys::SlangReflectionTypeLayout,
        context: &str,
    ) -> Result<Ty, String> {
        // SAFETY: `tl` comes from the live program layout.
        unsafe {
            let api = self.api;
            let rt = api.spReflectionTypeLayout_GetType(tl);
            let name = self.full_name(rt);
            let short = text(api.spReflectionType_GetName(rt));
            let count = api.spReflectionTypeLayout_GetFieldCount(tl);
            if let Some(h) = Handle::from_name(&short) {
                let one = (count == 1).then(|| {
                    let field = api.spReflectionTypeLayout_GetFieldByIndex(tl, 0);
                    let ty = api.spReflectionTypeLayout_GetType(
                        api.spReflectionVariableLayout_GetTypeLayout(field),
                    );
                    Scalar::from_slang(api.spReflectionType_GetScalarType(ty))
                });
                return match one.flatten() {
                    Some(s)
                        if s == h.scalar() || (h.scalar() == Scalar::U32 && s == Scalar::I32) =>
                    {
                        Ok(Ty::Handle(h))
                    }
                    _ => Err(format!(
                        "{context}: {h:?} must be a struct of one {:?}",
                        h.scalar()
                    )),
                };
            }
            if self.structs.contains_key(&name) {
                return Ok(Ty::Struct(name));
            }
            // In the map before its fields, for a field that points back at it.
            self.structs
                .insert(name.clone(), self.declared(name.clone()));
            let mut fields = Vec::new();
            let (mut end, mut align) = (0u32, 1u32);
            for i in 0..count {
                let vl = api.spReflectionTypeLayout_GetFieldByIndex(tl, i);
                let field =
                    text(api.spReflectionVariable_GetName(
                        api.spReflectionVariableLayout_GetVariable(vl),
                    ));
                let ty = self.c_type(
                    api.spReflectionVariableLayout_GetTypeLayout(vl),
                    &format!("{name}.{field}"),
                )?;
                let (size, field_align) = self.c_layout(&ty);
                let offset = end.next_multiple_of(field_align);
                end = offset + size;
                align = align.max(field_align);
                fields.push(Field {
                    doc: self.field_doc(&name, &field),
                    name: field,
                    ty,
                    offset,
                });
            }
            let def = self.structs.get_mut(&name).expect("inserted above");
            def.fields = fields;
            def.size = Some(end.next_multiple_of(align));
            Ok(Ty::Struct(name))
        }
    }

    /// The C layout (size, alignment) of an interface type. A struct's is complete: only a
    /// pointer reaches a struct whose fields are still being read, and a pointer's layout does
    /// not depend on what it points at.
    fn c_layout(&self, ty: &Ty) -> (u32, u32) {
        match ty {
            Ty::Scalar(s) => (s.size(), s.size()),
            Ty::Vector(s, n) => (s.size() * n, s.size()),
            Ty::Matrix {
                scalar, rows, cols, ..
            } => (scalar.size() * rows * cols, scalar.size()),
            Ty::Array {
                element,
                len,
                stride,
            } => (stride * len, self.c_layout(element).1),
            Ty::Struct(name) => {
                let def = &self.structs[name];
                let align = def
                    .fields
                    .iter()
                    .map(|f| self.c_layout(&f.ty).1)
                    .max()
                    .unwrap_or(1);
                (
                    def.size.expect("a struct reached by value is complete"),
                    align,
                )
            }
            Ty::Pointer(_) => (8, 8),
            Ty::Handle(h) => (h.scalar().size(), h.scalar().size()),
        }
    }

    fn record_size(&mut self, ty: &Ty, size: Option<u32>) {
        if let (Ty::Struct(name), Some(size)) = (ty, size)
            && let Some(def) = self.structs.get_mut(name)
        {
            def.size = Some(size);
        }
    }

    /// A type from reflection, laid out by the SPIR-V type `id`. `member` is the SPIR-V
    /// struct and member index holding it, for member decorations.
    unsafe fn reflected(
        &mut self,
        rt: *mut sys::SlangReflectionType,
        id: u32,
        member: Option<(u32, u32)>,
        context: &str,
    ) -> Result<Ty, String> {
        // SAFETY: `rt` comes from the live program layout.
        unsafe {
            let api = self.api;
            use sys::SlangTypeKind as K;
            let kind = api.spReflectionType_GetKind(rt);
            match kind {
                K::SLANG_TYPE_KIND_SCALAR | K::SLANG_TYPE_KIND_ENUM => {
                    let scalar = Scalar::from_slang(api.spReflectionType_GetScalarType(rt))
                        .or_else(|| self.spirv(id).ok().and_then(Scalar::from_spirv))
                        .ok_or_else(|| format!("{context}: unsupported scalar type"))?;
                    if scalar != Scalar::Bool {
                        self.expect_scalar(id, scalar, context)?;
                    }
                    Ok(Ty::Scalar(scalar))
                }
                K::SLANG_TYPE_KIND_VECTOR => {
                    let element = api.spReflectionType_GetElementType(rt);
                    let scalar = Scalar::from_slang(api.spReflectionType_GetScalarType(element))
                        .ok_or_else(|| format!("{context}: unsupported vector element"))?;
                    let count = api.spReflectionType_GetElementCount(rt) as u32;
                    match self.spirv(id)? {
                        Type::Vector { count: c, .. } if *c == count => {}
                        other => {
                            return Err(format!(
                                "{context}: reflection says a {count}-vector, SPIR-V says {other:?}"
                            ));
                        }
                    }
                    Ok(Ty::Vector(scalar, count))
                }
                K::SLANG_TYPE_KIND_MATRIX => {
                    let rows = api.spReflectionType_GetRowCount(rt);
                    let cols = api.spReflectionType_GetColumnCount(rt);
                    let element = api.spReflectionType_GetElementType(rt);
                    let scalar = Scalar::from_slang(api.spReflectionType_GetScalarType(element))
                        .ok_or_else(|| format!("{context}: unsupported matrix element"))?;
                    let (vectors, len, stride, column_major) =
                        self.matrix_memory(id, member, context)?;
                    let column_major = column_major || (vectors, len) != (rows, cols);
                    Ok(Ty::Matrix {
                        scalar,
                        rows,
                        cols,
                        stride,
                        column_major,
                    })
                }
                K::SLANG_TYPE_KIND_ARRAY => {
                    let len = api.spReflectionType_GetElementCount(rt) as u32;
                    let element = api.spReflectionType_GetElementType(rt);
                    let array = self.unwrap_storage(id);
                    let (element_id, spirv_len) = match self.spirv(array)? {
                        Type::Array { element, length } => (*element, *length),
                        other => {
                            return Err(format!(
                                "{context}: reflection says an array, SPIR-V says {other:?}"
                            ));
                        }
                    };
                    if spirv_len != len {
                        return Err(format!(
                            "{context}: reflection says {len} elements, SPIR-V says {spirv_len}"
                        ));
                    }
                    let stride = self
                        .code()
                        .decoration(array, decoration::ARRAY_STRIDE)
                        .and_then(|d| d.first().copied())
                        .ok_or_else(|| format!("{context}: array has no stride"))?;
                    let element = self.reflected(element, element_id, None, context)?;
                    self.record_size(&element, Some(stride));
                    Ok(Ty::Array {
                        element: Box::new(element),
                        len,
                        stride,
                    })
                }
                K::SLANG_TYPE_KIND_STRUCT => self.struct_from_reflection(rt, id, context),
                K::SLANG_TYPE_KIND_POINTER => self.pointer(rt, id, context),
                other => Err(format!(
                    "{context}: type kind {} is not allowed in roots or records",
                    other.0
                )),
            }
        }
    }

    fn expect_scalar(&self, id: u32, scalar: Scalar, context: &str) -> Result<(), String> {
        let found = self.spirv(id)?;
        match Scalar::from_spirv(found) {
            Some(s) if s.size() == scalar.size() => Ok(()),
            _ => Err(format!(
                "{context}: reflection says {scalar:?}, SPIR-V says {found:?}"
            )),
        }
    }

    /// (vectors in memory, scalars per vector, vector stride, SPIR-V says column-major).
    fn matrix_memory(
        &self,
        id: u32,
        member: Option<(u32, u32)>,
        context: &str,
    ) -> Result<(u32, u32, u32, bool), String> {
        let vector_len = |v: u32| match self.code().types.get(&v) {
            Some(Type::Vector { count, .. }) => Ok(*count),
            other => Err(format!("{context}: matrix vector is {other:?}")),
        };
        match self.spirv(id)? {
            Type::Matrix { column, count } => {
                let (parent, index) =
                    member.ok_or_else(|| format!("{context}: matrix outside a struct"))?;
                let stride = self
                    .code()
                    .member_decoration(parent, index, decoration::MATRIX_STRIDE)
                    .ok_or_else(|| format!("{context}: matrix has no stride"))?;
                let len = vector_len(*column)?;
                if self.code().member_has(parent, index, decoration::ROW_MAJOR) {
                    // Slang's column-major matrices are SPIR-V row-major.
                    Ok((len, *count, stride, true))
                } else {
                    Ok((*count, len, stride, false))
                }
            }
            Type::Struct { .. } => {
                let data = self.unwrap_storage(id);
                let Type::Array { element, length } = self.spirv(data)? else {
                    return Err(format!("{context}: matrix storage without a data array"));
                };
                let stride = self
                    .code()
                    .decoration(data, decoration::ARRAY_STRIDE)
                    .and_then(|d| d.first().copied())
                    .ok_or_else(|| format!("{context}: matrix rows have no stride"))?;
                Ok((
                    *length,
                    vector_len(*element)?,
                    stride,
                    self.is_column_major_storage(id),
                ))
            }
            other => Err(format!(
                "{context}: reflection says a matrix, SPIR-V says {other:?}"
            )),
        }
    }

    /// Slang's full name of a type (`Pair<float>`, `Ptr<View, ...>`).
    unsafe fn full_name(&self, rt: *mut sys::SlangReflectionType) -> String {
        // SAFETY: `rt` comes from the live program layout.
        unsafe { full_name(self.api, rt) }
    }

    unsafe fn struct_from_reflection(
        &mut self,
        rt: *mut sys::SlangReflectionType,
        id: u32,
        context: &str,
    ) -> Result<Ty, String> {
        // SAFETY: `rt` comes from the live program layout.
        unsafe {
            let api = self.api;
            let name = self.full_name(rt);
            let short = text(api.spReflectionType_GetName(rt));
            if let Some(h) = Handle::from_name(&short) {
                return self.handle(h, id, context);
            }
            if self.structs.contains_key(&name) {
                return Ok(Ty::Struct(name));
            }
            let Type::Struct { members } = self.spirv(id)?.clone() else {
                return Err(format!(
                    "{context}: reflection says struct {name}, SPIR-V says otherwise"
                ));
            };
            let count = api.spReflectionType_GetFieldCount(rt);
            if count as usize != members.len() {
                return Err(format!(
                    "struct {name}: reflection has {count} fields, SPIR-V has {}",
                    members.len()
                ));
            }
            self.structs
                .insert(name.clone(), self.declared(name.clone()));
            let mut fields = Vec::new();
            for (i, &member) in members.iter().enumerate() {
                let var = api.spReflectionType_GetFieldByIndex(rt, i as u32);
                let field = text(api.spReflectionVariable_GetName(var));
                let context = format!("{name}.{field}");
                let ty = self.reflected(
                    api.spReflectionVariable_GetType(var),
                    member,
                    Some((id, i as u32)),
                    &context,
                )?;
                let doc = self.field_doc(&name, &field);
                fields.push(self.field(id, i as u32, field, ty, doc)?);
            }
            self.structs.get_mut(&name).expect("inserted above").fields = fields;
            Ok(Ty::Struct(name))
        }
    }

    fn field(
        &self,
        id: u32,
        index: u32,
        name: String,
        ty: Ty,
        doc: Option<String>,
    ) -> Result<Field, String> {
        let offset = self
            .code()
            .member_decoration(id, index, decoration::OFFSET)
            .ok_or_else(|| format!("field {name} has no offset in the SPIR-V"))?;
        Ok(Field {
            name,
            ty,
            offset,
            doc,
        })
    }

    /// The struct of full name `name`, with no fields yet.
    fn declared(&self, name: String) -> StructDef {
        let decl = self.decls.structs.get(&decl_key(&name));
        StructDef {
            name,
            fields: Vec::new(),
            size: None,
            file: decl.map(|d| d.file.clone()),
            doc: decl.and_then(|d| d.doc.clone()),
            public: decl.is_some_and(|d| d.public),
        }
    }

    /// The doc of field `field` of the struct of full name `name`.
    fn field_doc(&self, name: &str, field: &str) -> Option<String> {
        self.decls
            .structs
            .get(&decl_key(name))?
            .fields
            .get(field)
            .cloned()
    }

    fn handle(&self, h: Handle, id: u32, context: &str) -> Result<Ty, String> {
        let ok = match self.spirv(id)? {
            Type::Struct { members } if members.len() == 1 => self
                .code()
                .types
                .get(&members[0])
                .and_then(Scalar::from_spirv)
                .is_some_and(|s| {
                    s == h.scalar() || (h.scalar() == Scalar::U32 && s == Scalar::I32)
                }),
            _ => false,
        };
        if ok {
            Ok(Ty::Handle(h))
        } else {
            Err(format!(
                "{context}: {h:?} must be a struct of one {:?}",
                h.scalar()
            ))
        }
    }

    /// A pointer: reflection names the pointee in the pointer's full name, the SPIR-V
    /// pointer type gives its layout and, as its stride, its size.
    unsafe fn pointer(
        &mut self,
        rt: *mut sys::SlangReflectionType,
        id: u32,
        context: &str,
    ) -> Result<Ty, String> {
        let Type::Pointer { storage, pointee } = *self.spirv(id)? else {
            return Err(format!(
                "{context}: reflection says a pointer, SPIR-V says otherwise"
            ));
        };
        if storage != spirv::STORAGE_PHYSICAL {
            return Err(format!(
                "{context}: pointer is not a physical storage buffer pointer"
            ));
        }
        let size = self
            .code()
            .decoration(id, decoration::ARRAY_STRIDE)
            .and_then(|d| d.first().copied());
        // SAFETY: `rt` comes from the live program layout.
        let full = unsafe { self.full_name(rt) };
        let target = first_type_argument(&full)
            .ok_or_else(|| format!("{context}: cannot read the pointee of {full}"))?;
        let (target, pointee) = match (target.strip_suffix("[]"), self.spirv(pointee)?) {
            (Some(element), Type::RuntimeArray { element: id }) => (element, *id),
            _ => (target, pointee),
        };
        let cname = std::ffi::CString::new(target).expect("no nul in type names");
        // SAFETY: `layout` is the live program layout.
        let prt = unsafe {
            self.api
                .spReflection_FindTypeByName(self.layout, cname.as_ptr())
        };
        if prt.is_null() {
            return Err(format!(
                "{context}: reflection cannot find the pointee type {target}"
            ));
        }
        // SAFETY: as above.
        let ty = unsafe { self.reflected(prt, pointee, None, context)? };
        self.record_size(&ty, size);
        Ok(Ty::Pointer(Box::new(ty)))
    }
}

/// The bits of a specialization constant's declared default, which reflection reads only from a
/// literal.
///
/// # Safety
/// `var` comes from a live program layout.
unsafe fn reflected_default(
    api: &sys::SlangLib,
    var: *mut sys::SlangReflectionVariable,
    scalar: Scalar,
    name: &str,
) -> Result<u64, String> {
    // SAFETY: as the caller guarantees.
    unsafe {
        if !api.spReflectionVariable_HasDefaultValue(var) {
            return Ok(0);
        }
        let not_literal = || {
            format!(
                "specialization constant {name}: its default is no {scalar:?} literal, which the interface needs to read it"
            )
        };
        match scalar {
            Scalar::F32 => {
                let mut value = 0f32;
                if api.spReflectionVariable_GetDefaultValueFloat(var, &raw mut value) < 0 {
                    return Err(not_literal());
                }
                Ok(u64::from(value.to_bits()))
            }
            Scalar::F16 | Scalar::F64 => Err(not_literal()),
            _ => {
                let mut value = 0i64;
                if api.spReflectionVariable_GetDefaultValueInt(var, &raw mut value) < 0 {
                    return Err(not_literal());
                }
                let bits = scalar.size() * 8;
                Ok(match scalar {
                    Scalar::Bool => u64::from(value != 0),
                    _ if bits == 64 => value as u64,
                    _ => value as u64 & ((1 << bits) - 1),
                })
            }
        }
    }
}

/// `X` in `Ptr<X, ...>`, with any brackets inside `X` kept.
fn first_type_argument(full: &str) -> Option<&str> {
    let open = full.find('<')?;
    let mut depth = 0;
    for (i, c) in full[open + 1..].char_indices() {
        match c {
            '<' => depth += 1,
            '>' | ',' if depth == 0 => return Some(full[open + 1..open + 1 + i].trim()),
            '>' => depth -= 1,
            _ => {}
        }
    }
    None
}
