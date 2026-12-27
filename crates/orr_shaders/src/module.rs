use core::ffi::CStr;

/// A kernel module's interface, and what its code is found by ([`ShaderModule::code`]).
#[derive(Debug)]
pub struct ShaderModule {
    /// Unique within a build: the kernel path under its shader root, without extension.
    pub name: &'static str,
    /// The kernel file the module was compiled from, as a path under its shader root.
    pub kernel: &'static str,
    /// What compiling the module reads, hashed: the compiler, its options, the layout of the
    /// shader roots, and the path and contents of every source file. Paths are as the compiler
    /// sees them, under the roots' fixed mount points, so a key does not depend on where the
    /// sources are. `None` where the build ran with `ORR_KERNEL_KEYS=0`: the program hashes the
    /// sources the manifest names instead, so it only runs where they are.
    pub key: Option<&'static str>,
    /// Compiled with its build's linked types, as a [`KernelSet`]'s modules are.
    pub linked: bool,
    /// A hash of all of the kernel that this Rust has to agree with. Code of sources that hash
    /// otherwise takes a rebuild.
    pub rust: u64,
    /// The size of the root the kernel holds in the push data (`ORR_ROOT_INLINE`); 0 for a root
    /// in GPU memory (`ORR_ROOT`).
    pub inline_root_bytes: u32,
    /// The path of the build manifest, which says how to compile the module again.
    pub manifest: &'static str,
    /// The module's entry points.
    pub entry_points: &'static [EntryPoint],
}

impl ShaderModule {
    /// The entry point named `name`.
    pub fn entry_point(&self, name: &str) -> Option<&EntryPoint> {
        self.entry_points
            .iter()
            .find(|e| e.name.to_bytes() == name.as_bytes())
    }
}

/// One entry point of a [`ShaderModule`].
#[derive(Clone, Copy, Debug)]
pub struct EntryPoint {
    /// The entry's function in the kernel source, which [`ShaderModule::entry_point`] finds it by.
    pub name: &'static CStr,
    /// The entry's name in the SPIR-V, which pipelines select it by and profilers show for it:
    /// the kernel's module name as dependents import it (`orr_lighting.path.staged.trace`) for
    /// `main`, followed by `.<name>` for any other entry.
    pub spirv_name: &'static CStr,
    /// The pipeline stage the entry runs in.
    pub stage: Stage,
    /// The workgroup size; `[1, 1, 1]` for ray tracing and pixel entries.
    pub workgroup: [u32; 3],
    /// The bytes of shader record data a ray tracing entry reads after its group handle: the
    /// extent of the entry's `uniform` parameters. 0 for other entries.
    pub record_bytes: u32,
    /// A hash of the root type's layout, the specialization constants and the entries' record
    /// sizes. Two builds whose hashes match can swap SPIR-V without rebuilding the Rust that
    /// fills the root and the records.
    pub interface: u64,
}

/// The pipeline stage of an entry point.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "build", derive(serde::Serialize, serde::Deserialize))]
pub enum Stage {
    /// A compute kernel.
    Compute,
    /// A task (amplification) shader.
    Task,
    /// A mesh shader.
    Mesh,
    /// A vertex shader.
    Vertex,
    /// A pixel (fragment) shader.
    Pixel,
    /// A ray generation shader.
    RayGen,
    /// A closest-hit shader.
    ClosestHit,
    /// An any-hit shader.
    AnyHit,
    /// An intersection shader.
    Intersection,
    /// A miss shader.
    Miss,
    /// A callable shader.
    Callable,
}

impl Stage {
    /// A stage of a ray tracing pipeline.
    pub const fn ray_tracing(self) -> bool {
        matches!(
            self,
            Self::RayGen
                | Self::ClosestHit
                | Self::AnyHit
                | Self::Intersection
                | Self::Miss
                | Self::Callable
        )
    }

    /// A stage that runs for a record of its own: a hit's, a miss's or a callable's.
    pub const fn called(self) -> bool {
        matches!(self, Self::ClosestHit | Self::Miss | Self::Callable)
    }
}

/// The Slang type of the environment kernels declare, which reads null data as black.
pub const DEFAULT_ENVIRONMENT: &str = "EnvironmentMap";
/// The Slang type of the medium kernels declare, which reads no data.
pub const DEFAULT_MEDIUM: &str = "NoMedium";

/// What a linked surface type declares by the optional methods of `ISurface` it has: each lobe
/// its materials may show beyond the plain surface, that one may share a triangle with a
/// material of another surface id, and each part of a hit's shading or coverage it takes over
/// from the standard surface.
pub mod surface_declares {
    /// Its materials may transmit (`transmission`).
    pub const TRANSMISSION: u32 = 1 << 0;
    /// Its materials may scatter under the surface (`subsurface`).
    pub const SUBSURFACE: u32 = 1 << 1;
    /// Its materials may have a coat (`coat`).
    pub const COAT: u32 = 1 << 2;
    /// Its materials may have fuzz (`fuzz`).
    pub const FUZZ: u32 = 1 << 3;
    /// Its materials may have a thin film (`thin_film`).
    pub const THIN_FILM: u32 = 1 << 4;
    /// Its materials may emit (`emission`).
    pub const EMISSION: u32 = 1 << 5;
    /// Its materials may be anisotropic (`anisotropy`).
    pub const ANISOTROPY: u32 = 1 << 6;
    /// It may share a triangle with a material of another surface id (`other_side`).
    pub const OTHER_SIDE: u32 = 1 << 7;
    /// The type shades every hit itself (`always_shades`).
    pub const ALWAYS_SHADES: u32 = 1 << 8;
    /// The type shades the hits it is asked for (`surface`).
    pub const SURFACE: u32 = 1 << 9;
    /// It changes the standard surface's plain part (`adjust`).
    pub const ADJUST: u32 = 1 << 10;
    /// It reports what its shading reads to the texture feedback (`feedback`).
    pub const FEEDBACK: u32 = 1 << 11;
    /// It decides its triangles' coverage (`coverage`, `coverage_feedback` or `coverage_reads`).
    pub const COVERAGE: u32 = 1 << 12;
    /// It has the standard surface shade its hits as other materials (`pick`).
    pub const PICK: u32 = 1 << 13;
    /// Everything a hit's shading calls of the type: one that declares none of it shades its hits
    /// as the standard surface does.
    pub const SHADING: u32 = TRANSMISSION
        | SUBSURFACE
        | COAT
        | FUZZ
        | THIN_FILM
        | EMISSION
        | ANISOTROPY
        | SURFACE
        | PICK
        | ADJUST
        | FEEDBACK;
}

/// Kernels compiled by a consumer's build with its own link-time types: `KERNELS` in the
/// build's `orr_kernels.rs`. Empty ([`Self::NONE`]) when nothing links.
#[derive(Clone, Copy, Debug)]
pub struct KernelSet {
    /// The modules compiled with the linked types.
    pub modules: &'static [&'static ShaderModule],
    /// Linked surfaces: their ids are `1..=surfaces`.
    pub surfaces: u32,
    /// What each linked surface type declares ([`surface_declares`]), by id from 1.
    pub surface_declares: &'static [u32],
    /// The Slang type linked as each surface, by id from 1.
    pub surface_types: &'static [&'static str],
    /// The Slang type linked as the environment; [`DEFAULT_ENVIRONMENT`] when none is.
    pub environment: &'static str,
    /// The Slang type linked as the medium; [`DEFAULT_MEDIUM`] when none is.
    pub medium: &'static str,
}

impl Default for KernelSet {
    fn default() -> Self {
        Self::NONE
    }
}

impl KernelSet {
    /// Nothing linked, for `static`s and promoted literals, where [`Default::default`] can't run.
    pub const NONE: Self = Self {
        modules: &[],
        surfaces: 0,
        surface_declares: &[],
        surface_types: &[],
        environment: DEFAULT_ENVIRONMENT,
        medium: DEFAULT_MEDIUM,
    };

    /// The module to create pipelines from in place of `own`: the set's module compiled from
    /// the same kernel file, else `own`. Fails when that module's entry points differ from
    /// `own`'s in name, stage, workgroup or interface hash.
    pub fn module(
        &self,
        own: &'static ShaderModule,
    ) -> Result<&'static ShaderModule, KernelMismatch> {
        let Some(m) = self.modules.iter().find(|m| m.kernel == own.kernel) else {
            return Ok(own);
        };
        let mismatch = |reason| KernelMismatch {
            kernel: own.kernel,
            reason,
        };
        if m.entry_points.len() != own.entry_points.len() {
            return Err(mismatch(Mismatch::EntryPoints));
        }
        for e in own.entry_points {
            let r = m
                .entry_points
                .iter()
                .find(|r| r.name == e.name)
                .ok_or_else(|| mismatch(Mismatch::EntryPoints))?;
            if r.stage != e.stage || r.workgroup != e.workgroup {
                return Err(mismatch(Mismatch::Stage { entry: e.name }));
            }
            if r.interface != e.interface {
                return Err(mismatch(Mismatch::Interface { entry: e.name }));
            }
        }
        Ok(m)
    }

    /// Checks every module of the set against the compiled-in module of the same kernel
    /// file in `builtin`, as [`module`](Self::module) does, so a renderer can fail before it
    /// creates any pipeline.
    pub fn check(&self, builtin: &[&'static ShaderModule]) -> Result<(), KernelMismatch> {
        for m in self.modules {
            let own = builtin
                .iter()
                .find(|b| b.kernel == m.kernel)
                .ok_or(KernelMismatch {
                    kernel: m.kernel,
                    reason: Mismatch::UnknownKernel,
                })?;
            self.module(own)?;
        }
        Ok(())
    }
}

/// A [`KernelSet`] module that cannot replace the compiled-in module of its kernel: the set
/// was built against other sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelMismatch {
    /// The kernel file, as [`ShaderModule::kernel`].
    pub kernel: &'static str,
    /// How the module differs.
    pub reason: Mismatch,
}

/// Why a [`KernelSet`] module does not match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mismatch {
    /// No compiled-in module has this kernel.
    UnknownKernel,
    /// The entry point names differ.
    EntryPoints,
    /// An entry point's stage or workgroup size differs.
    Stage {
        /// The entry point's name.
        entry: &'static CStr,
    },
    /// An entry point's root layout or specialization constants differ.
    Interface {
        /// The entry point's name.
        entry: &'static CStr,
    },
}

impl core::fmt::Display for KernelMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let k = self.kernel;
        match self.reason {
            Mismatch::UnknownKernel => write!(f, "kernel set module {k} matches no kernel"),
            Mismatch::EntryPoints => write!(f, "kernel {k}: entry points differ"),
            Mismatch::Stage { entry } => write!(
                f,
                "kernel {k}: entry point {entry:?} differs in stage or workgroup"
            ),
            Mismatch::Interface { entry } => write!(
                f,
                "kernel {k}: entry point {entry:?} differs in root layout or specialization constants; rebuild against this renderer"
            ),
        }
    }
}

impl std::error::Error for KernelMismatch {}
