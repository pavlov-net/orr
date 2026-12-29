//! Types shared by Rust and Slang: GPU addresses, heap slots and specialization data.

use core::ffi::CStr;
use core::fmt;
use core::marker::PhantomData;

use bytemuck::{Pod, Zeroable};

/// A GPU virtual address; 0 is null.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug, Pod, Zeroable)]
pub struct GpuAddress(pub u64);

/// A typed GPU address: a `T*` in Slang.
#[repr(transparent)]
pub struct GpuPtr<T: 'static>(u64, PhantomData<fn() -> T>);

impl<T> GpuPtr<T> {
    /// The null pointer.
    pub const NULL: Self = Self(0, PhantomData);

    /// The untyped address.
    pub const fn address(self) -> GpuAddress {
        GpuAddress(self.0)
    }

    /// The pointer `elements` values of `T` further on.
    pub const fn offset(self, elements: u64) -> Self {
        Self(self.0 + elements * size_of::<T>() as u64, PhantomData)
    }

    /// The same address as a pointer to `U`.
    pub const fn cast<U>(self) -> GpuPtr<U> {
        GpuPtr(self.0, PhantomData)
    }

    /// Types an address.
    ///
    /// # Safety
    /// The address must be null or point at memory laid out as `T` for as long as a shader
    /// reads or writes it through this pointer.
    pub const unsafe fn from_address(address: GpuAddress) -> Self {
        Self(address.0, PhantomData)
    }
}

impl<T> Clone for GpuPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for GpuPtr<T> {}
impl<T> PartialEq for GpuPtr<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<T> Eq for GpuPtr<T> {}
impl<T> Default for GpuPtr<T> {
    fn default() -> Self {
        Self::NULL
    }
}
impl<T> fmt::Debug for GpuPtr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GpuPtr({:#x})", self.0)
    }
}
// SAFETY: a single u64 with no padding; PhantomData is zero-sized; all bit patterns valid.
unsafe impl<T> Zeroable for GpuPtr<T> {}
// SAFETY: as above; `fn() -> T` keeps the type Send, Sync and 'static regardless of `T`.
unsafe impl<T: 'static> Pod for GpuPtr<T> {}

macro_rules! image_slot {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Pod, Zeroable)]
        pub struct $name(pub u32);

        impl $name {
            /// No image: slot 0, which the heap never hands out, so a zeroed record names no
            /// image.
            pub const NONE: Self = Self(0);
        }
    };
}

/// The first of the image slots orr_lighting's tables (the OpenPBR tables, then the spectral
/// one) stay in on every device. A fixed slot keeps the specialization constant of the kernels
/// that read them, and so their pipelines, the same across table sets and runs.
pub const LIGHTING_TABLE_SLOT: u32 = 1;
/// How many image slots orr_lighting's tables take.
pub const LIGHTING_TABLE_SLOTS: u32 = 9;
/// The first image slot the heap hands out, past the empty slot and orr_lighting's tables.
pub const FIRST_FREE_IMAGE_SLOT: u32 = LIGHTING_TABLE_SLOT + LIGHTING_TABLE_SLOTS;

image_slot!(
    /// A sampled image view's slot in the resource heap.
    TextureIndex
);
image_slot!(
    /// A storage image view's slot in the resource heap; shares the slot space of
    /// [`TextureIndex`]. Shaders name the image's dimension and texel type with it, as `WImage2D`,
    /// `WImage2DArray`, `WImage3D` or `RWImage2D`.
    StorageImageIndex
);

/// The largest root a kernel can hold in the push data (`ORR_ROOT_INLINE`): the 256 bytes every
/// device with descriptor heaps offers, less the last 8, which GPU-assisted validation uses.
pub const MAX_INLINE_ROOT_BYTES: usize = 248;

/// The shaders every module with ray tracing entries has beside them in code without
/// [`Variant::cluster_structures`](crate::Variant::cluster_structures), by their names in the
/// SPIR-V: the miss shader of a pipeline's miss record 0, the closest-hit shader of its hit groups
/// and the any-hit shader of those that have none (`pipeline.portable.slang`).
pub const PORTABLE_ENTRIES: [&CStr; 3] = [c"orr_record_miss", c"orr_record_hit", c"orr_decide"];

/// The intersection tags of every intersector and intersection function of a Metal ray tracing
/// pipeline, which must all match. The build defines them as `ORR_INTERSECTION_TAGS` atop the MSL
/// it writes.
pub const METAL_INTERSECTION_TAGS: &str = "metal::raytracing::triangle_data, metal::raytracing::instancing, metal::raytracing::world_space_data, metal::raytracing::intersection_function_buffer";

/// The bytes of `abi.slang`'s `PipelineLaunch` on Metal, which a launch kernel's root follows. The
/// build checks it, [`METAL_LAUNCH_FIELDS`] and the MSL `orr_launch` of [`METAL_TRACE`] against
/// the Slang layout, and defines it as `ORR_LAUNCH_BYTES` atop the MSL it writes.
pub const METAL_LAUNCH_BYTES: u32 = 128;

/// The fields of `abi.slang`'s `PipelineLaunch` on Metal and their offsets, in order, for the
/// Rust that writes it to check itself against.
pub const METAL_LAUNCH_FIELDS: [(&str, u32); 19] = [
    ("table", 0),
    ("hits", 8),
    ("pool", 16),
    ("samplers", 24),
    ("hit_stride", 32),
    ("hit_count", 36),
    ("raygen", 40),
    ("misses", 48),
    ("callables", 56),
    ("extent_address", 64),
    ("checks", 72),
    ("linked", 80),
    ("miss_stride", 88),
    ("miss_count", 92),
    ("callable_stride", 96),
    ("callable_count", 100),
    ("reserved0", 104),
    ("reserved1", 108),
    ("extent", 112),
];

/// The offset of field `name` in [`METAL_LAUNCH_FIELDS`]; fails to evaluate for another name.
pub const fn metal_launch_offset(name: &str) -> usize {
    let mut i = 0;
    while i < METAL_LAUNCH_FIELDS.len() {
        let (field, offset) = METAL_LAUNCH_FIELDS[i];
        if field.len() == name.len() {
            let (a, b) = (field.as_bytes(), name.as_bytes());
            let mut j = 0;
            while j < a.len() && a[j] == b[j] {
                j += 1;
            }
            if j == a.len() {
                return offset as usize;
            }
        }
        i += 1;
    }
    panic!("no such field of PipelineLaunch")
}

/// The bits the Metal backend sets in an instance's user ID beside its custom index, since a trace
/// can't read an instance's options: its triangles are a cluster BLAS's, forced non-opaque, or
/// forced opaque. The build defines them as `ORR_INSTANCE_CLUSTER`, `ORR_INSTANCE_NON_OPAQUE` and
/// `ORR_INSTANCE_OPAQUE` atop the MSL it writes.
pub const METAL_INSTANCE_BITS: [(&str, u32); 3] = [
    ("ORR_INSTANCE_CLUSTER", 1 << 31),
    ("ORR_INSTANCE_NON_OPAQUE", 1 << 30),
    ("ORR_INSTANCE_OPAQUE", 1 << 29),
];

/// The lines that define `ORR_INTERSECTION_TAGS` ([`METAL_INTERSECTION_TAGS`]), `ORR_LAUNCH_BYTES`
/// ([`METAL_LAUNCH_BYTES`]), `ORR_TRIANGLE_WORDS` ([`METAL_TRIANGLE_WORDS`]), `ORR_CORNER_WORDS`
/// ([`METAL_CORNER_WORDS`]), [`METAL_INSTANCE_BITS`] and [`METAL_TRIANGLE_BITS`] atop MSL.
pub fn metal_defines() -> String {
    let mut s = format!(
        "#define ORR_INTERSECTION_TAGS {METAL_INTERSECTION_TAGS}\n\
         #define ORR_LAUNCH_BYTES {METAL_LAUNCH_BYTES}\n\
         #define ORR_TRIANGLE_WORDS {METAL_TRIANGLE_WORDS}\n\
         #define ORR_CORNER_WORDS {METAL_CORNER_WORDS}\n"
    );
    for (name, bit) in (METAL_INSTANCE_BITS.into_iter()).chain(METAL_TRIANGLE_BITS) {
        s += &format!("#define {name} {bit}u\n");
    }
    s
}

/// MSL that every trace on Metal shares, for atop a program after [`metal_defines`]: a ray tracing
/// pipeline's launch block (`orr_launch`, which the build checks against `abi.slang`'s
/// `PipelineLaunch`), and, named `orr_ray_*`, what a stage reads of it, the head of the ray data a
/// trace hands its intersection functions, the flags Metal's traversal takes, and `orr_ray_triangle_opacity`, which finds what a ray makes
/// of a triangle candidate as Vulkan does: its opacity micromap first, then its instance's and the
/// ray's overrides, then the ray's culling by opacity. Metal has no micromaps and knows no more
/// than each geometry's opacity.
pub const METAL_TRACE: &str = include_str!("trace.msl");

/// The words of the primitive data the Metal backend gives each triangle of an acceleration
/// structure, as `orr_shaders.metal_triangle` lays them out. What [`METAL_TRIANGLE_BITS`] say of the last
/// follows them. A structure keeps the data of all its triangles, so it is small: a cluster's
/// triangle finds its corners in its CLAS, and only its micromap, which rays read at each candidate,
/// is copied.
pub const METAL_TRIANGLE_WORDS: u32 = 4;

/// The words that name a triangle's micromap, as [`METAL_TRACE`] reads them.
pub const METAL_MICROMAP_WORDS: u32 = 2;

/// The words of a triangle's three corners.
pub const METAL_CORNER_WORDS: u32 = 9;

/// The bits of the last of [`METAL_TRIANGLE_WORDS`] that say what
/// follows them: [`METAL_MICROMAP_WORDS`], or the [`METAL_CORNER_WORDS`] of a triangle outside
/// clusters.
pub const METAL_TRIANGLE_BITS: [(&str, u32); 2] = [
    ("ORR_TRIANGLE_MICROMAP", 1 << 20),
    ("ORR_TRIANGLE_CORNERS", 1 << 21),
];

/// A sampler's slot in the sampler heap.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Pod, Zeroable)]
pub struct SamplerIndex(pub u32);

/// The device address of a TLAS or partitioned TLAS. Never 0 when traced.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Pod, Zeroable)]
pub struct Tlas(pub u64);

/// One specialization constant's place in a [`SpecData`] byte block.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Pod, Zeroable)]
pub struct SpecEntry {
    /// The specialization constant's id, as the kernel declares it.
    pub constant_id: u32,
    /// Where its value starts in [`SpecData::bytes`].
    pub offset: u32,
    /// Its value's size in bytes.
    pub size: u32,
}

/// Specialization constant values: [`Self::entries`] index into [`Self::bytes`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecData<'a> {
    /// Where each constant's value is in [`Self::bytes`].
    pub entries: &'a [SpecEntry],
    /// The constants' values, back to back.
    pub bytes: &'a [u8],
}
