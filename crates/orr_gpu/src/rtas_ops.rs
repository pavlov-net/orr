//! Cluster and partitioned acceleration-structure operations over the records of
//! [`crate::rtas`].

use crate::{GpuAddress, GpuPtr};

bitflags::bitflags! {
    /// Build preferences and allowances of an acceleration structure.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct RtasFlags: u32 {
        /// Prefer a structure that traces fast over one that builds fast.
        const FAST_TRACE = 1 << 0;
        /// Prefer a structure that builds fast over one that traces fast.
        const FAST_BUILD = 1 << 1;
        /// Triangle positions can be fetched from hits.
        const ALLOW_DATA_ACCESS = 1 << 2;
        /// Cluster triangles may carry opacity micromaps; classic builds ignore it.
        const ALLOW_OMM = 1 << 3;
        /// The result is rebuilt within a few frames. Backends without cluster acceleration
        /// structures build a cluster BLAS so marked for a cheap build over a fast trace;
        /// others ignore it.
        const TRANSIENT = 1 << 4;
        /// A cluster op's CLAS only go into cluster BLAS built without [`Self::TRANSIENT`].
        /// Backends without cluster acceleration structures then need no structure per CLAS;
        /// others ignore it.
        const FLAT_ONLY = 1 << 5;
        /// [`CommandList::update_classic`](crate::CommandList::update_classic) can move a classic
        /// structure to new positions; cluster operations ignore it.
        const ALLOW_UPDATE = 1 << 6;
    }
}

/// Result and scratch sizes of a build.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RtasSizes {
    /// Bytes the result takes at most: every result packed together, or for an
    /// [`RtasMode::Explicit`] build of CLAS or templates the most one result takes.
    pub result_max: u64,
    /// Bytes of scratch memory the build needs ([`RtasIo::scratch`]).
    pub scratch: u64,
}

/// An operation [`crate::CommandList::rtas_execute`] records.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RtasOp {
    /// Cluster level acceleration structures (CLAS) from [`ClasBuild`](crate::rtas::ClasBuild)
    /// records.
    BuildClas,
    /// Cluster templates from [`TemplateBuild`](crate::rtas::TemplateBuild) records.
    BuildTemplates,
    /// CLAS from templates and positions, from [`Instantiate`](crate::rtas::Instantiate)
    /// records.
    InstantiateTemplates,
    /// Cluster BLAS over CLAS addresses, from [`ClusterBlas`](crate::rtas::ClusterBlas) records.
    BuildClusterBlas,
    /// Copies CLAS, templates or cluster BLAS to new addresses, from
    /// [`Move`](crate::rtas::Move) records.
    Move,
    /// A partitioned TLAS build from [`PtlasCommand`](crate::rtas::PtlasCommand) records.
    Ptlas,
}

/// Where cluster operations put their results.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RtasMode {
    /// Packed into [`RtasIo::dst_implicit`]; addresses and sizes come out in
    /// [`RtasIo::dst_addresses`] and [`RtasIo::dst_sizes`].
    Implicit,
    /// At the addresses kernels wrote into [`RtasIo::dst_addresses`].
    Explicit,
    /// Nothing is built; [`RtasIo::dst_sizes`] receives each result's size.
    GetSizes,
}

/// Vertex formats cluster builds read.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ClusterVertexFormat {
    /// Three f32 with a 12-byte stride.
    F32x3,
}

/// Capacities of a CLAS, template or instantiation batch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ClusterLimits {
    /// Records in the batch.
    pub max_args: u32,
    /// Triangles in any one cluster, at most [`ClusterCaps::max_tris`].
    pub max_tris_per_cluster: u32,
    /// Vertices in any one cluster, at most [`ClusterCaps::max_verts`].
    pub max_verts_per_cluster: u32,
    /// Triangles over every cluster of the batch.
    pub max_total_tris: u32,
    /// Vertices over every cluster of the batch.
    pub max_total_verts: u32,
    /// Largest geometry index any triangle ends up with.
    pub max_geometry_index: u32,
    /// Distinct geometry indices in one cluster.
    pub max_geometries_per_cluster: u32,
    /// Smallest [`ClasBuild::truncate_bits`](crate::rtas::ClasBuild::truncate_bits) in the
    /// batch.
    pub min_truncate_bits: u32,
}

/// Capacities of a cluster BLAS batch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlasLimits {
    /// Records (cluster BLAS) in the batch.
    pub max_args: u32,
    /// CLAS in any one cluster BLAS.
    pub max_clas_per_blas: u32,
    /// CLAS over every cluster BLAS of the batch.
    pub max_total_clas: u32,
}

/// Capacities of a partitioned TLAS, fixed when it is created: a change is a full rebuild.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PtlasLimits {
    /// Instance indices run over `[0, instances)`.
    pub instances: u32,
    /// Partitions besides the global one, at most [`ClusterCaps::max_partitions`].
    pub partitions: u32,
    /// Instances in any one partition.
    pub max_per_partition: u32,
    /// Instances in the global partition
    /// ([`PTLAS_GLOBAL_PARTITION`](crate::rtas::consts::PTLAS_GLOBAL_PARTITION)).
    pub global_instances: u32,
    /// Commands one build may carry; at most one per op type.
    pub max_ops: u32,
    /// Partitions take translations ([`PtlasTranslate`](crate::rtas::PtlasTranslate)).
    pub translation: bool,
}

/// What a move copies.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MoveKind {
    /// CLAS.
    Clas,
    /// Cluster templates.
    Template,
    /// Cluster BLAS.
    ClusterBlas,
}

/// Capacities of a move batch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MoveLimits {
    /// Records (objects moved) in the batch.
    pub max_args: u32,
    /// Bytes moved in total.
    pub max_bytes: u64,
    /// What every record of the batch moves.
    pub kind: MoveKind,
    /// No destination overlaps a source of the batch.
    pub no_overlap: bool,
}

/// The capacities of an [`RtasOpDesc`], one kind per op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RtasLimits {
    /// [`RtasOp::BuildClas`], [`RtasOp::BuildTemplates`] and
    /// [`RtasOp::InstantiateTemplates`].
    Cluster(ClusterLimits),
    /// [`RtasOp::BuildClusterBlas`].
    Blas(BlasLimits),
    /// [`RtasOp::Ptlas`].
    Ptlas(PtlasLimits),
    /// [`RtasOp::Move`].
    Move(MoveLimits),
}

/// One operation with its capacities. The same desc sizes it ([`crate::Device::rtas_sizes`]) and
/// records it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RtasOpDesc {
    /// The operation.
    pub op: RtasOp,
    /// Ignored for [`RtasOp::Ptlas`].
    pub mode: RtasMode,
    /// Build preferences and allowances of what the operation builds.
    pub flags: RtasFlags,
    /// The format of the positions cluster builds and instantiations read; one of
    /// [`ClusterCaps::formats`].
    pub vertex_format: ClusterVertexFormat,
    /// The capacities, of the kind [`Self::op`] takes.
    pub limits: RtasLimits,
}

impl RtasOpDesc {
    /// Panics where the op asks for more than a device of `c` takes.
    pub(crate) fn check(&self, c: &ClusterCaps) {
        assert!(
            !self.flags.contains(RtasFlags::ALLOW_OMM) || c.omm_in_clusters,
            "RtasFlags::ALLOW_OMM needs ClusterCaps::omm_in_clusters"
        );
        match self.limits {
            RtasLimits::Cluster(l) => assert!(
                l.max_tris_per_cluster <= c.max_tris
                    && l.max_verts_per_cluster <= c.max_verts
                    && l.max_geometry_index <= c.max_geometry_index,
                "cluster limits {l:?} beyond the device's {c:?}"
            ),
            RtasLimits::Ptlas(l) => assert!(
                u64::from(l.partitions) + u64::from(l.global_instances)
                    <= u64::from(c.max_partitions)
                    && l.max_ops <= 3,
                "PTLAS limits {l:?}: partitions and global instances at most {} together, and 3 \
                 commands",
                c.max_partitions
            ),
            _ => {}
        }
    }
}

/// The memory of one [`crate::CommandList::rtas_execute`].
///
/// Cluster ops read [`Self::count`] records from [`Self::args`] and write per record an address
/// ([`Self::dst_addresses`]) and a size ([`Self::dst_sizes`]). A PTLAS build reads
/// [`Self::count`] [`PtlasCommand`](crate::rtas::PtlasCommand) records from [`Self::args`],
/// builds into [`Self::dst_implicit`] and starts from [`Self::src`].
#[derive(Clone, Copy, Debug)]
pub struct RtasIo {
    /// The argument records, at the stride
    /// [`Device::rtas_args_stride`](crate::Device::rtas_args_stride) gives.
    pub args: GpuAddress,
    /// How many records [`Self::args`] holds, at most the desc's `max_args` (or `max_ops`).
    pub count: GpuPtr<u32>,
    /// The packed results of [`RtasMode::Implicit`] ([`RtasSizes::result_max`] bytes, aligned as
    /// [`ClusterCaps`] says), or the PTLAS (256-byte aligned).
    pub dst_implicit: GpuAddress,
    /// One address per record: written with each result's address under
    /// [`RtasMode::Implicit`], read as each result's destination under [`RtasMode::Explicit`].
    pub dst_addresses: GpuPtr<u64>,
    /// One size in bytes per record, written by the op; null when not wanted outside
    /// [`RtasMode::GetSizes`].
    pub dst_sizes: GpuPtr<u32>,
    /// [`RtasSizes::scratch`] bytes of [`crate::Device::rtas_sizes`], aligned to
    /// [`ClusterCaps::align_scratch`].
    pub scratch: GpuAddress,
    /// PTLAS only: the PTLAS this build updates (`dst_implicit` for an update in place), or
    /// 0 to build from nothing.
    pub src: GpuAddress,
}

/// The record arrays a PTLAS build's commands point at, whose strides
/// [`Device::ptlas_args_stride`](crate::Device::ptlas_args_stride) gives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PtlasArgs {
    /// [`PtlasWrite`](crate::rtas::PtlasWrite) records.
    Write,
    /// [`PtlasUpdate`](crate::rtas::PtlasUpdate) records.
    Update,
    /// [`PtlasTranslate`](crate::rtas::PtlasTranslate) records.
    Translate,
}

/// Cluster and partitioned acceleration-structure facts of the device.
#[derive(Clone, Copy, Debug)]
pub struct ClusterCaps {
    /// The vertex formats cluster builds read.
    pub formats: &'static [ClusterVertexFormat],
    /// Triangles one cluster holds at most.
    pub max_tris: u32,
    /// Vertices one cluster holds at most.
    pub max_verts: u32,
    /// Alignment of CLAS addresses and implicit CLAS results.
    pub align_clas: u32,
    /// Alignment of cluster template addresses.
    pub align_template: u32,
    /// Alignment of cluster BLAS addresses.
    pub align_blas: u32,
    /// Alignment of [`RtasIo::scratch`].
    pub align_scratch: u32,
    /// Alignment of template bounds.
    pub align_bounds: u32,
    /// The largest geometry index a cluster triangle may have.
    pub max_geometry_index: u32,
    /// CLAS can reference opacity micromaps ([`RtasFlags::ALLOW_OMM`]).
    pub omm_in_clusters: bool,
    /// Partitions a PTLAS holds at most ([`PtlasLimits::partitions`]).
    pub max_partitions: u32,
}
