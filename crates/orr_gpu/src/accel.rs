//! Descriptions of classic acceleration structures and opacity micromaps, alike on every
//! backend.

use std::time::Duration;

use bytemuck::{Pod, Zeroable};

use crate::backend::Shared;
use crate::{
    Allocation, ClassicAs, Device, Error, GpuAddress, GpuPtr, MemoryKind, QueueKind, RtasFlags,
};

bitflags::bitflags! {
    /// Per-instance flags of a [`ClassicInstance`].
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct InstanceFlags: u8 {
        /// Both triangle faces hit.
        const CULL_DISABLE = 1 << 0;
        /// Counter-clockwise triangles face front.
        const FLIP_FACING = 1 << 1;
        /// Every triangle of the instance is opaque.
        const FORCE_OPAQUE = 1 << 2;
        /// No triangle of the instance is opaque.
        const FORCE_NO_OPAQUE = 1 << 3;
    }
}

/// One classic build: [`Self::desc`] into [`Self::dst`], with scratch at [`Self::scratch`].
#[derive(Clone, Copy)]
pub struct ClassicBuild<'a> {
    /// What is built.
    pub desc: &'a ClassicDesc,
    /// The structure built into, at least [`RtasSizes::result_max`](crate::RtasSizes::result_max)
    /// bytes of [`Device::classic_sizes`](crate::Device::classic_sizes) for [`Self::desc`].
    pub dst: &'a ClassicAs,
    /// [`RtasSizes::scratch`](crate::RtasSizes::scratch) bytes, aligned as the backend asks.
    pub scratch: GpuAddress,
}

/// A classic (BLAS or TLAS) acceleration structure build: what it is built from and how.
#[derive(Clone, Copy, Debug)]
pub struct ClassicDesc {
    /// BLAS or TLAS; a TLAS takes [`ClassicGeometry::Instances`] and a BLAS any other geometry.
    pub kind: ClassicKind,
    /// Build preferences and allowances.
    pub flags: RtasFlags,
    /// What it is built from.
    pub geometry: ClassicGeometry,
}

/// What a classic acceleration structure is built from.
#[derive(Clone, Copy, Debug)]
pub enum ClassicGeometry {
    /// One triangle geometry.
    Triangles {
        /// The vertex positions.
        positions: GpuPtr<[f32; 3]>,
        /// How many positions there are.
        vertex_count: u32,
        /// Three vertex indices per triangle; null for unindexed triangles, each three
        /// successive positions.
        indices: GpuPtr<[u32; 3]>,
        /// How many triangles there are.
        triangle_count: u32,
        /// The triangles are opaque and run no any-hit.
        opaque: bool,
    },
    /// One linear-swept-sphere geometry of `segment_count` segments, each a capsule-like
    /// sweep between two vertices of `positions` with the vertices' `radii`. Needs
    /// [`Caps::lss`](crate::Caps::lss). The primitive index of a hit is the segment's.
    Lss {
        /// The vertex positions.
        positions: GpuPtr<[f32; 3]>,
        /// A radius per vertex.
        radii: GpuPtr<f32>,
        /// How many vertices there are.
        vertex_count: u32,
        /// One index `k` per segment, which runs from vertex `k` to vertex `k + 1`: a strand of
        /// `n` vertices is `n - 1` successive indices.
        indices: GpuPtr<u32>,
        /// How many segments there are.
        segment_count: u32,
        /// Which segment ends are capped.
        end_caps: LssEndCaps,
        /// The segments are opaque and run no any-hit.
        opaque: bool,
    },
    /// `count` axis-aligned boxes, each `[min x, min y, min z, max x, max y, max z]`. Rays
    /// see each box they cross as a procedural candidate whose primitive index is the box's.
    Aabbs {
        /// The boxes.
        boxes: GpuPtr<[f32; 6]>,
        /// How many boxes there are.
        count: u32,
        /// The boxes are opaque and run no any-hit.
        opaque: bool,
    },
    /// `capacity` [`ClassicInstance`] records at `records`; a record with BLAS address 0 is
    /// inactive and invisible to every ray.
    Instances {
        /// The records.
        records: GpuAddress,
        /// How many records there are.
        capacity: u32,
    },
}

impl Shared {
    /// Panics unless what `b` reads, and the `scratch` bytes of scratch memory it takes, lie in
    /// live memory.
    pub(crate) fn locate_classic(&self, b: &ClassicBuild<'_>, scratch: u64) {
        let locate = |address: GpuAddress, stride: usize, count: u32| {
            if count > 0 {
                self.locate(address, stride as u64 * u64::from(count));
            }
        };
        self.locate(b.scratch, scratch);
        match b.desc.geometry {
            ClassicGeometry::Triangles {
                positions,
                vertex_count,
                indices,
                triangle_count,
                ..
            } => {
                locate(positions.address(), size_of::<[f32; 3]>(), vertex_count);
                if indices != GpuPtr::NULL {
                    locate(indices.address(), size_of::<[u32; 3]>(), triangle_count);
                }
            }
            ClassicGeometry::Lss {
                positions,
                radii,
                vertex_count,
                indices,
                segment_count,
                ..
            } => {
                locate(positions.address(), size_of::<[f32; 3]>(), vertex_count);
                locate(radii.address(), size_of::<f32>(), vertex_count);
                locate(indices.address(), size_of::<u32>(), segment_count);
            }
            ClassicGeometry::Aabbs { boxes, count, .. } => {
                locate(boxes.address(), size_of::<[f32; 6]>(), count);
            }
            ClassicGeometry::Instances { records, capacity } => {
                locate(records, size_of::<ClassicInstance>(), capacity);
            }
        }
    }

    /// Panics unless the triangles `d` lists and the start of its states lie in live memory.
    pub(crate) fn locate_micromap(&self, d: &MicromapDesc<'_>) {
        let triangles: u64 = d.usage.iter().map(|u| u64::from(u.count)).sum();
        let bytes = size_of::<MicromapTriangle>() as u64 * triangles;
        self.locate(d.triangles.address(), bytes);
        // Only the triangles say how far the states reach.
        self.locate(d.data, 1);
    }
}

/// One instance of a classic TLAS, laid out as `VkAccelerationStructureInstanceKHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClassicInstance {
    /// Row-major $3 \times 4$ object-to-world transform.
    pub transform: [f32; 12],
    /// Custom index in bits 0-23, visibility mask in bits 24-31.
    pub custom_index_and_mask: u32,
    /// The instance's contribution to its hit record index in bits 0-23, flags in bits 24-31.
    pub sbt_offset_and_flags: u32,
    /// The BLAS address; 0 makes the instance inactive.
    pub blas: u64,
}

impl ClassicInstance {
    /// An instance of the BLAS at `blas` with a row-major object-to-world `transform`, a
    /// `custom_index` of at most 24 bits, a visibility `mask` and `flags`, and hit group
    /// contribution 0 ([`Self::with_hit_group`]).
    pub fn new(
        transform: [[f32; 4]; 3],
        custom_index: u32,
        mask: u8,
        flags: InstanceFlags,
        blas: GpuAddress,
    ) -> Self {
        assert!(
            custom_index < 1 << 24,
            "custom index {custom_index} needs more than 24 bits"
        );
        Self {
            transform: bytemuck::cast(transform),
            custom_index_and_mask: custom_index | u32::from(mask) << 24,
            sbt_offset_and_flags: u32::from(flags.bits()) << 24,
            blas: blas.0,
        }
    }

    /// The instance with `hit_group` as its contribution to its hit record index
    /// ([`crate::HitTable`]).
    pub fn with_hit_group(self, hit_group: u32) -> Self {
        assert!(
            hit_group < 1 << 24,
            "hit group contribution {hit_group} needs more than 24 bits"
        );
        Self {
            sbt_offset_and_flags: self.sbt_offset_and_flags & 0xff00_0000 | hit_group,
            ..self
        }
    }
}

/// The level of a classic acceleration structure.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ClassicKind {
    /// A bottom-level structure over geometry.
    Blas,
    /// A top-level structure over instances of bottom-level ones.
    Tlas,
}

/// Which [`ClassicGeometry::Lss`] segment ends are closed by a sphere.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LssEndCaps {
    /// No end is capped.
    None,
    /// The ends of each chain of successive segments are capped.
    Chained,
}

/// An opacity micromap build: [`Self::triangles`] describe the states packed in [`Self::data`].
#[derive(Clone, Copy, Debug)]
pub struct MicromapDesc<'a> {
    /// Build preferences.
    pub flags: RtasFlags,
    /// How many triangles of each subdivision level and format [`Self::triangles`] holds.
    pub usage: &'a [MicromapUsage],
    /// The packed opacity states.
    pub data: GpuAddress,
    /// One record per micromap triangle, as many as [`Self::usage`] counts.
    pub triangles: GpuPtr<MicromapTriangle>,
}

/// One micromap triangle, laid out as `VkMicromapTriangleKHR`: its states start at byte
/// [`Self::data_offset`] of the build's data.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct MicromapTriangle {
    /// Where the triangle's states start in [`MicromapDesc::data`].
    pub data_offset: u32,
    /// The subdivision level: $4^{\mathit{level}}$ micro-triangles.
    pub level: u16,
    /// The [`OmmFormat`] as `VkOpacityMicromapFormatKHR` numbers it; [`Self::new`] sets it.
    pub format: u16,
}

impl MicromapTriangle {
    /// A triangle whose states start at `data_offset`, at subdivision `level` in `format`.
    pub fn new(data_offset: u32, level: u16, format: OmmFormat) -> Self {
        Self {
            data_offset,
            level,
            format: format.bits(),
        }
    }
}

/// How many micromap triangles of one subdivision level and format a build holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MicromapUsage {
    /// How many triangles.
    pub count: u32,
    /// Their subdivision level.
    pub level: u32,
    /// Their format.
    pub format: OmmFormat,
}

/// The opacity states a micromap stores per micro-triangle.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum OmmFormat {
    /// Transparent or opaque, one bit each.
    TwoState,
    /// Transparent, opaque, unknown-transparent or unknown-opaque, two bits each.
    FourState,
}

impl OmmFormat {
    /// The bits of a state, which are also the format's `VkOpacityMicromapFormatKHR`.
    pub(crate) fn bits(self) -> u16 {
        match self {
            Self::TwoState => 1,
            Self::FourState => 2,
        }
    }
}

/// An acceleration structure's range: 256-byte aligned and inside `block`.
pub(crate) fn check_as_range(size: u64, block: &Allocation<u8>, offset: u64) -> Result<(), Error> {
    if !offset.is_multiple_of(256) || offset + size > block.size() {
        return Err(Error::Invalid(format!(
            "{size} bytes at offset {offset} in a block of {}",
            block.size()
        )));
    }
    Ok(())
}

/// [`Device::empty_tlas`]'s TLAS and its memory.
pub(crate) struct EmptyTlas {
    pub(crate) tlas: ClassicAs,
    _storage: Allocation<u8>,
}

/// Builds a TLAS with one inactive instance on the render queue and waits for it.
pub(crate) fn build_empty_tlas(device: &Device) -> Result<EmptyTlas, Error> {
    let mut instances =
        device.gpu_malloc::<ClassicInstance>(MemoryKind::Upload, 1, "orr empty TLAS instance")?;
    instances.as_mut_slice().unwrap()[0] = ClassicInstance::zeroed();
    let desc = ClassicDesc {
        kind: ClassicKind::Tlas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Instances {
            records: instances.gpu().address(),
            capacity: 1,
        },
    };
    let sizes = device.classic_sizes(&desc);
    let storage =
        device.gpu_malloc::<u8>(MemoryKind::DeviceLocal, sizes.result_max, "orr empty TLAS")?;
    let scratch = device.gpu_malloc::<u8>(
        MemoryKind::DeviceLocal,
        sizes.scratch.max(1),
        "orr empty TLAS scratch",
    )?;
    let tlas = device.create_classic_as(ClassicKind::Tlas, sizes.result_max, &storage, 0)?;
    let queue = device
        .queue(QueueKind::Render)
        .expect("the render queue always exists");
    let mut list = queue.command_list()?;
    list.build_classic(&ClassicBuild {
        desc: &desc,
        dst: &tlas,
        scratch: scratch.gpu().address(),
    });
    let point = queue.submit(vec![list], &[])?;
    queue.wait(point, Duration::from_secs(10))?;
    Ok(EmptyTlas {
        tlas,
        _storage: storage,
    })
}
