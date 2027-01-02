//! Cluster and partitioned acceleration-structure operations over the records of
//! [`crate::rtas`].

use crate::backend::Shared;
use crate::shaders::rtas as records;
use crate::{CommandList, Device, GpuAddress, GpuPtr, clusters};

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
        /// The result is rebuilt within a few frames. A device without cluster acceleration
        /// structures of its own builds a cluster BLAS so marked for a cheap build over a fast
        /// trace, and keeps memory from build to build; others ignore it.
        const TRANSIENT = 1 << 4;
        /// [`CommandList::update_classic`](crate::CommandList::update_classic) can move a classic
        /// structure to new positions; cluster operations ignore it.
        const ALLOW_UPDATE = 1 << 5;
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
    /// [`Move`](crate::rtas::Move) records. What was built over the old addresses needs a new
    /// build.
    Move,
    /// A partitioned TLAS build from [`PtlasCommand`](crate::rtas::PtlasCommand) records.
    Ptlas,
}

impl RtasOp {
    /// Bytes of one of its records.
    pub(crate) fn args_stride(self) -> u32 {
        match self {
            RtasOp::BuildClas => records::CLAS_BUILD_STRIDE,
            RtasOp::BuildTemplates => records::TEMPLATE_BUILD_STRIDE,
            RtasOp::InstantiateTemplates => records::INSTANTIATE_STRIDE,
            RtasOp::BuildClusterBlas => records::CLUSTER_BLAS_STRIDE,
            RtasOp::Move => records::MOVE_STRIDE,
            RtasOp::Ptlas => records::PTLAS_COMMAND_STRIDE,
        }
    }

    /// Alignment of its implicit results.
    fn result_align(self, c: &ClusterCaps) -> u32 {
        match self {
            RtasOp::BuildClas | RtasOp::InstantiateTemplates => c.align_clas,
            RtasOp::BuildTemplates => c.align_template,
            RtasOp::BuildClusterBlas => c.align_blas,
            RtasOp::Move => c.align_clas.max(c.align_template).max(c.align_blas),
            RtasOp::Ptlas => 256,
        }
    }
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
    /// Largest geometry index any triangle ends up with; for templates, with the
    /// [`geometry_index_offset`](crate::rtas::Instantiate::geometry_index_offset) of any
    /// instantiation.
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
    /// Instance indices run over `[0, instances)`, at most [`ClusterCaps::max_instances`].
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
    /// Records of the op at most; panics where the limits are another op's.
    pub(crate) fn max_args(&self) -> u32 {
        match (self.op, self.limits) {
            (
                RtasOp::BuildClas | RtasOp::BuildTemplates | RtasOp::InstantiateTemplates,
                RtasLimits::Cluster(l),
            ) => l.max_args,
            (RtasOp::BuildClusterBlas, RtasLimits::Blas(l)) => l.max_args,
            (RtasOp::Move, RtasLimits::Move(l)) => l.max_args,
            (RtasOp::Ptlas, RtasLimits::Ptlas(l)) => l.max_ops,
            (op, limits) => panic!("{op:?} takes other limits than {limits:?}"),
        }
    }

    /// Panics where the op asks for more than a device of `c` takes, or its limits are another's.
    fn check(&self, c: &ClusterCaps) {
        self.max_args();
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
                l.instances <= c.max_instances
                    && u64::from(l.partitions) + u64::from(l.global_instances)
                        <= u64::from(c.max_partitions)
                    && l.max_ops <= 3,
                "PTLAS limits {l:?}: at most {} instances, {} partitions and global instances \
                 together, and 3 commands",
                c.max_instances,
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
///
/// Each array of a cluster op has room for all the `max_args` records of the desc. A PTLAS
/// build's [`Self::args`] needs room for its [`Self::count`] commands only.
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
    /// Instances a PTLAS holds at most ([`PtlasLimits::instances`]).
    pub max_instances: u32,
}

impl Device {
    /// The memory `d` needs at most: the implicit result (or the PTLAS) and scratch. One
    /// query sizes a whole batch; for an [`RtasMode::Explicit`] build of CLAS or templates,
    /// `result_max` is the most one of its results takes.
    pub fn rtas_sizes(&self, d: &RtasOpDesc) -> RtasSizes {
        d.check(&self.caps().cluster);
        self.shared.rtas_sizes(d)
    }

    /// Bytes the CLAS of `clusters` clusters holding `tris` triangles and `verts` vertices in
    /// all are expected to take, each rounded up to a multiple of `align`, for budgets set
    /// before they are built. The total is a multiple of `align`.
    pub fn clas_estimate(&self, clusters: u32, tris: u32, verts: u32, align: u64) -> u64 {
        #[cfg(not(target_vendor = "apple"))]
        if self.shared.native_clusters.is_some() {
            return (256 * u64::from(clusters) + 32 * u64::from(tris)).next_multiple_of(align);
        }
        clusters::clas_estimate(&self.caps().cluster, clusters, tris, verts, align)
    }

    /// Bytes per argument record of `op` in the backend's layout: the stride `rtas` `store`
    /// writes at. For [`RtasOp::Ptlas`], the command record.
    pub fn rtas_args_stride(&self, op: RtasOp) -> u32 {
        op.args_stride()
    }

    /// Bytes per record of the arrays PTLAS commands point at.
    pub fn ptlas_args_stride(&self, args: PtlasArgs) -> u32 {
        match args {
            PtlasArgs::Write => records::PTLAS_WRITE_STRIDE,
            PtlasArgs::Update => records::PTLAS_UPDATE_STRIDE,
            PtlasArgs::Translate => records::PTLAS_TRANSLATE_STRIDE,
        }
    }

    /// Where the PTLAS of `d` at `ptlas` keeps its instances, for kernels to write them in place with
    /// `rtas` `store`. The arrays of writes and updates then hold only the instances' names, at
    /// [`Self::ptlas_named_stride`]. `None` with the device's own cluster structures
    /// ([`Variant::cluster_structures`](crate::Variant::cluster_structures)), whose builds take
    /// whole records.
    ///
    /// Kernels can write there from [`CommandList::clear_ptlas`] on. An instance written has to be
    /// named in the next build.
    pub fn ptlas_instances(&self, d: &RtasOpDesc, ptlas: GpuAddress) -> Option<GpuPtr<u32>> {
        let RtasLimits::Ptlas(limits) = d.limits else {
            panic!("{:?} makes no PTLAS", d.op)
        };
        #[cfg(not(target_vendor = "apple"))]
        if self.shared.native_clusters.is_some() {
            return None;
        }
        Some(clusters::ptlas_instances(&self.shared, limits, ptlas))
    }

    /// Bytes per record of the arrays that name instances written in place
    /// ([`Self::ptlas_instances`]).
    pub fn ptlas_named_stride(&self) -> u32 {
        records::PTLAS_NAMED_STRIDE
    }
}

impl Shared {
    fn rtas_sizes(&self, d: &RtasOpDesc) -> RtasSizes {
        #[cfg(not(target_vendor = "apple"))]
        if let Some(sizes) = self.native_rtas_sizes(d) {
            return sizes;
        }
        clusters::sizes(self, d)
    }

    /// Panics unless what `d` reads and writes at `io` lies in live memory. The addresses inside
    /// the records are not checked: a kernel may have written them.
    fn locate_rtas(&self, d: &RtasOpDesc, io: &RtasIo) {
        let sizes = self.rtas_sizes(d);
        self.locate(io.count.address(), 4);
        if sizes.scratch > 0 {
            self.locate(io.scratch, sizes.scratch);
        }
        if d.op == RtasOp::Ptlas {
            // Only the GPU knows how many commands there are.
            self.locate(io.args, 1);
            self.locate(io.dst_implicit, sizes.result_max);
            if io.src.0 != 0 {
                self.locate(io.src, sizes.result_max);
            }
            return;
        }
        let n = u64::from(d.max_args());
        let (addresses, built) = (io.dst_addresses.address(), io.dst_sizes.address());
        self.locate(io.args, u64::from(d.op.args_stride()) * n);
        if d.mode == RtasMode::Implicit {
            self.locate(io.dst_implicit, sizes.result_max);
        }
        if d.mode == RtasMode::Explicit || addresses.0 != 0 {
            self.locate(addresses, 8 * n);
        }
        if d.mode == RtasMode::GetSizes || built.0 != 0 {
            self.locate(built, 4 * n);
        }
    }
}

impl CommandList<'_> {
    /// Records `d` over the records and count kernels wrote at `io`, then makes the results
    /// visible to traces, builds and kernels. Order the argument writes before it with a
    /// barrier into [`Stages::AS_BUILD`](crate::Stages::AS_BUILD). In debug builds a PTLAS build
    /// whose commands exceed `max_ops`, repeat an op type or name an unknown op is rejected on
    /// the GPU: it builds nothing and counts in [`Device::validation_messages`].
    pub fn rtas_execute(&mut self, d: &RtasOpDesc, io: &RtasIo) {
        self.rtas_execute_all(&[(*d, *io)]);
    }

    /// [`rtas_execute`](Self::rtas_execute) for each of `ops`, of which none reads another's results
    /// or shares its scratch memory: they can run at the same time. Where builds of cluster BLAS have
    /// the CPU wait for the GPU, as on Metal, all of `ops` share one wait.
    pub fn rtas_execute_all(&mut self, ops: &[(RtasOpDesc, RtasIo)]) {
        if ops.is_empty() {
            return;
        }
        for (d, io) in ops {
            self.check_rtas(d, io);
        }
        #[cfg(not(target_vendor = "apple"))]
        if self.native_rtas_execute(ops) {
            return;
        }
        clusters::execute(self, ops);
    }

    /// Empties the PTLAS of `d` at `ptlas`, so that kernels recorded later can write its instances in
    /// place ([`Device::ptlas_instances`]). Its first build updates it: [`RtasIo::src`] is `ptlas`.
    pub fn clear_ptlas(&mut self, d: &RtasOpDesc, ptlas: GpuAddress) {
        let RtasLimits::Ptlas(limits) = d.limits else {
            panic!("{:?} makes no PTLAS", d.op)
        };
        clusters::clear_ptlas(self, limits, ptlas);
    }

    fn check_rtas(&mut self, d: &RtasOpDesc, io: &RtasIo) {
        let caps = self.cluster_caps();
        d.check(&caps);
        let align = u64::from(caps.align_scratch);
        assert!(
            io.scratch.0.is_multiple_of(align),
            "scratch {:#x} is not aligned to {align}",
            io.scratch.0
        );
        let align = u64::from(d.op.result_align(&caps));
        let packed = d.op == RtasOp::Ptlas || d.mode == RtasMode::Implicit;
        assert!(
            !packed || io.dst_implicit.0.is_multiple_of(align),
            "{:?} result {:#x} is not aligned to {align}",
            d.op,
            io.dst_implicit.0
        );
        self.clusters().0.locate_rtas(d, io);
        if cfg!(debug_assertions)
            && let RtasLimits::Ptlas(limits) = d.limits
        {
            clusters::check(self, limits, io);
        }
    }
}
