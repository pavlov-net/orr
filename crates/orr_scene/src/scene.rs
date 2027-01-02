//! A scene's GPU tables, its CPU bookkeeping and the writer consumers fill it through.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use orr_gpu::{
    Allocation, Device, DispatchArgs, GpuAddress, GpuPtr, KernelSet, LinkPoint, MemoryKind,
    MemoryPriority, check_data,
};
use orr_math::{DVec3, IVec3, Vec3, Vec4};
use orr_pack::instance::Prototype;
use orr_pack::mesh::{Section, SurfaceClass};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::FocusPoint;
use crate::air::{Air, HeldCells, Wind};
use crate::awake::{Awake, blocks_of, most_room};
use crate::decals::{Bins, Decal, DecalChannels, DecalId, Listing, decal_gpu, listing};
use crate::domes::{Dome, DomeId};
use crate::groom::{self, GroomDesc, GroomPose};
use crate::lights::{EMISSIVE_PRODUCER, GatheredList, Light, LightId, LightTables, light_gpu};
use crate::material::{MaterialId, MaterialTable};
use crate::medium_proxy::{MediumProxy, MediumProxyId, proxy_gpu};
use crate::memory::{RangeAllocator, TableFill, UploadWindow};
use crate::mount::{InstancePage, ModelRow, MountId, Mounts, PageId, PagePrototype, RowRun};
use crate::producer::{
    self, CopyForm, ModelCopy, ModelForms, Opacity, Palette, Producer, ProducerDesc, ProducerId,
    ProducerUpdate,
};
use crate::producer_blocks::ClusterBlocks;
use crate::ptlas::{Ptlas, SlotHome};
use crate::shaders::emissive::EmissiveBlock;
use crate::shaders::groom_seen::GroomSeenGpu;
use crate::shaders::instance_page::PagePrototypeGpu;
use crate::shaders::runs::{
    FIXED_RUNS, RAY_TYPES, ROW_ATTRIBUTES_SHIFT, ROW_CLASS_SHIFT, ROW_FIXED, ROW_MODEL, ROW_PAGE,
    ROW_PRODUCER, ROW_SET, ROW_SLOT_SHIFT, ROW_SOLID,
};
use crate::shaders::tables::{
    BLOCK_ARGS, BLOCK_FIRST, BLOCK_WORDS, CHAIN_RUNS, CHAIN_STILL_RUNS, COPY_CHOSEN, COPY_PAGED,
    COPY_PLACED, PAGE_COPY_AGGREGATED, PAGE_COPY_FLAGGED, SLOT_BLOCK,
};
use crate::shaders::types::{FocusGpu, RunGpu};
use crate::shares::scene_malloc;
use crate::skin::{CopyArrays, SkinFrame, SkinnedDesc};
use crate::splats::{SplatField, SplatsDesc};
use crate::subd::{self, SubdDesc};
use crate::table::{Column, Landing, Table, TableRoom, grow, grow_large, grown, grown_to_hold};
use crate::tessellate::Patterns;
use crate::time::FrameTime;
use crate::traverse::Cuts;
use crate::upload::{Op, Record};
use crate::view::ViewHistoryId;
use crate::work::{CopyWork, DetailTarget, Work};
use crate::world::WorldPos;
use crate::{
    CopyGpu, DecalBinGpu, DecalGpu, DomeGpu, EmissiveGpu, Error, GroupGpu, LightGpu,
    MediumProxyGpu, PlacedGpu, ProducerBatch, ProducerGpu, ProducerStateGpu, Result, SceneRoot,
    SkinStateGpu, SkinnedGpu, SkyStats, SlotPtlasGpu, SlotStateGpu, SpinGpu, TessStateGpu,
    ViewConstants,
};

/// `tables.slang` `NO_MATERIAL_SET`.
const NO_MATERIAL_SET: u32 = u32::MAX;

/// `tables.slang` `PAGE_MATERIAL_SET`: the bit above a base in either table of material sets.
const PAGE_MATERIAL_SET: u32 = 1 << 31;

/// Instance slots a scene holds at most: `tables.slang` `COPY_FAR` is the bit above a copy's
/// slot.
const MAX_SLOTS: u32 = 1 << 31;

/// Seconds of an animated page's rows wanted ahead of its clock.
const MOTION_AHEAD: f64 = 1.0;

/// `tables.slang` `GROUP_QUANTIZED_PAGE`.
const GROUP_QUANTIZED_PAGE: u32 = 1;

/// A scene in [`crate::Scenes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SceneId(pub u32);

/// What a scene's ray tracing holds at most, fixed at creation. Its instance slots, transform
/// groups, material sets, decals, skinned copies, medium proxies, lights, producers and
/// emissive list take what the scene's content needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneDesc {
    /// Instances the copies of one PTLAS partition count, at most: their bodies and part runs.
    /// A copy fading between two chain steps holds one more. A write rebuilds its partition,
    /// so this sets how much a frame rebuilds for one copy that changes; the PTLAS holds as
    /// many partitions as the copies placed fill.
    pub partition_instances: u32,
    /// Split initial CPU placements by surface area. Uses more partitions when room
    /// permits. By default, fill partitions in Morton order.
    pub partition_sah: bool,
    /// Instances the PTLAS global partition holds, at most: copies that move and have no parts of
    /// their own go there, so that those at rest around them stay as built. Movers beyond it stay in
    /// their cell partitions, and all of those that a kernel places stay among their neighbors
    /// while more copies move than it holds.
    pub global_instances: u32,
    /// Clusters all skinned copies skin and instantiate in one frame until they ask for more:
    /// the room then grows to what they asked, and in the frames before it has, the copies
    /// farthest from the foci are refused.
    pub skinned_clusters: u32,
    /// Part instances all copies' runs hold at once, at most: their elements and posed parts.
    /// Beyond it the copies nearest the foci keep their runs, and the rest trace at rest, those
    /// with elements the model that stands in for theirs
    /// ([`ModelHeader::stand_in`](orr_pack::model::ModelHeader::stand_in)), in its own materials
    /// with every section shown, or the level of their mesh that holds its elements in its
    /// clusters. By default the pool grows to what the copies ask, up to the $2^{24}$ a run's
    /// start is named in.
    pub part_instances: Option<u32>,
}

impl Default for SceneDesc {
    fn default() -> Self {
        Self {
            partition_instances: 1000,
            partition_sah: false,
            global_instances: 4096,
            skinned_clusters: 8192,
            part_instances: None,
        }
    }
}

use orr_pack::{AffineRows, AssetId};

mod copies;
mod placed;
mod placements;
use copies::Copies;
pub(crate) use placed::{Placed, PlacedRows};
pub(crate) use placements::InitialPlacements;

/// What the copies of one prototype of a placed page take of the emissive list: `stride`
/// entries each for its `records`, after the entries of the prototypes before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrototypeEntries {
    pub(crate) records: u32,
    pub(crate) stride: u32,
}

/// The emissive list entries of a page whose prototypes take `entries`.
fn page_entries(entries: &[PrototypeEntries]) -> u32 {
    entries.iter().map(|e| e.records * e.stride).sum()
}

/// The prototypes of page `id` and the emissive list entries of each, with the chains its
/// models have now: every copy takes an entry for each emissive and each caster section of the
/// most emissive step of its model's chain.
fn page_prototypes(
    mounts: &Mounts,
    model_cpu: &[ModelCpu],
    id: PageId,
) -> Result<(Vec<PrototypeEntries>, Vec<PagePrototype>)> {
    let protos = mounts.page_prototypes(id)?;
    let entries: Vec<PrototypeEntries> = protos
        .iter()
        .map(|p| PrototypeEntries {
            records: p.records,
            stride: model_cpu
                .get(p.model.0 as usize)
                .map_or_default(|m| m.emissive_stride),
        })
        .collect();
    Ok((entries, protos))
}

/// A transform group in one scene. Group 0 is the null group: it holds nothing and hides
/// whatever names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TransformGroupId(pub u32);

/// Who writes a group's transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupWriter {
    /// [`SceneWriter::transforms`]; previous transforms are kept for motion.
    Cpu,
    /// Consumer kernels in scene compute, through [`GroupGpu::current`]. The previous
    /// frame's transforms become `previous` each frame the scene is updated, so a GPU
    /// writer rewrites every transform each such frame. A kernel removes an entry's motion
    /// (a teleport) by writing the same transform to `previous` as well.
    Gpu,
    /// A cooked instance page's records, from [`SceneWriter::add_instance_page`]. Its copies
    /// are hidden while the page is not resident.
    Page,
}

/// How a group's entries are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// Copies' and producer entries' transforms, relative to the group's anchor
    /// ([`InstancesDesc::transforms`], [`SkinnedDesc::transforms`], [`ProducerDesc::transform`],
    /// [`SubdDesc::transform`]). [`SceneWriter::move_transform_group`] moves its anchor.
    Placements,
    /// Mesh-space transforms: part poses ([`Pose`]), skinning palettes and the joints pages
    /// hang from. The anchor places only the space of the pages that hang from its joints.
    Poses,
}

/// What [`SceneWriter::create_transform_group`] makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformGroupDesc {
    /// Transforms the group holds.
    pub count: u32,
    /// Who writes its transforms.
    pub writer: GroupWriter,
    /// How its entries are read.
    pub kind: GroupKind,
    /// The group's transforms are relative to this world position.
    pub anchor: DVec3,
}

/// Slots `first..first + count` of a scene's instance table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceRange {
    /// The first slot.
    pub first: u32,
    /// Slots in the range.
    pub count: u32,
}

/// A cooked model.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
pub struct ModelId(pub u32);

/// A debug hold on the level of detail of copies, in raster and ray tracing alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DebugLod {
    /// DAG meshes draw the part stage's clusters made by this many simplification steps
    /// (and coarser terminal groups where the DAG stops earlier); discrete meshes draw this
    /// level, or their coarsest.
    Level(u8),
    /// Scales the error threshold: above 1 coarser, below 1 finer.
    ErrorScale(f32),
}

impl DebugLod {
    /// `CopyGpu::debug_lod`.
    fn bits(lod: Option<Self>) -> u16 {
        const LEVEL: u16 = 0x8000;
        match lod {
            None => 0,
            Some(Self::Level(l)) => LEVEL | u16::from(l),
            // A positive f16 below LEVEL; 0 stands for none.
            Some(Self::ErrorScale(s)) => half::f16::from_f32(s.clamp(1e-4, 65504.0)).to_bits(),
        }
    }
}

/// [`CopyGpu::flags`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceFlags(pub u8);

impl InstanceFlags {
    /// The camera sees its opaque and alpha-tested clusters, by its rays or by the raster
    /// (`orr_lighting`'s `ViewLighting::traced_primary`).
    pub const RASTER: Self = Self(1);
    /// The rays a path scatters and shadow rays meet its clusters, and every ray its dielectric and
    /// presence clusters. Without it the copy is in no reflection, casts no shadow and lights
    /// nothing.
    pub const RAY: Self = Self(2);
    /// The camera does not see its opaque clusters, whatever [`Self::RASTER`] says.
    pub const CAST_ONLY: Self = Self(4);
    /// Its opaque clusters are hidden from the rays a path scatters. With [`Self::RAY`], this,
    /// [`Self::NO_SHADOW`] and [`Self::NO_CAMERA`] make a copy or a producer entry that some kinds
    /// of ray trace and others do not, so another can stand in for it there.
    pub const NO_SCATTER: Self = Self(16);
    /// Its opaque clusters are hidden from shadow rays, as [`Self::NO_SCATTER`].
    pub const NO_SHADOW: Self = Self(32);
    /// Its opaque clusters are hidden from the camera, as [`Self::NO_SCATTER`].
    pub const NO_CAMERA: Self = Self(64);
    /// The bits consumers set; orr keeps the others.
    const CONSUMER: u8 = 7 | 16 | 32 | 64;
    /// `tables.slang` `INSTANCE_SKINNED`.
    const SKINNED: u8 = 8;

    /// Whether some ray meets what has these (`ray_traced` in `tables.slang`).
    pub(crate) fn traced(self) -> bool {
        self.0 & Self::RAY.0 != 0 || self.seen()
    }

    /// Whether the camera sees the opaque clusters of what has these (`opaque_rastered` in
    /// `tables.slang`).
    pub(crate) fn seen(self) -> bool {
        self.0 & Self::RASTER.0 != 0 && self.0 & (Self::CAST_ONLY.0 | Self::NO_CAMERA.0) == 0
    }
}

impl std::ops::BitOr for InstanceFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// Where a copy's part poses live:
/// `group[(index + copy * stride + pose_variant) * parts + part]`, with `copy` the copy's
/// transform index in its group and `parts` the mesh's part count. Each entry is the part's
/// mesh-space transform from its rest pose; the pose group's anchor is not used. Only
/// clusters of animated parts take their pose. An all-zero entry, or one past the group's
/// count, hides its part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pose {
    /// The pose group.
    pub group: TransformGroupId,
    /// The pose block of transform index 0 at variant 0.
    pub index: u32,
    /// Pose variants per copy, which [`CopyVariant::pose`] picks from.
    pub variants: u32,
    /// Pose blocks between one transform index of the group and the next.
    pub stride: u32,
}

/// A cooked instance page placed in a scene with [`SceneWriter::add_instance_page`].
#[derive(Clone, Copy, Debug)]
pub struct InstancePageRef<'a> {
    /// The page to place.
    pub page: PageId,
    /// The palette group and entry of the joint the page hangs from, for a page that names one
    /// (`InstancePageHeader::frame_skeleton`): the entry takes its records from the joint's bind
    /// space to its pose. The palette's space is the skeleton's, which stands at the palette
    /// group's anchor: for a skeleton cooked with the page, at its origin
    /// ([`SkeletonRef::origin`](crate::SkeletonRef::origin)) as the page is placed. None places
    /// them as stored.
    pub frame: Option<(TransformGroupId, u32)>,
    /// Where copies of each model take their part poses; the copy's index in its pose block
    /// is its record index. Models not listed take none.
    pub poses: &'a [(ModelId, Pose)],
    /// Replaces a prototype's material set by a base in the scene's material-set table, the
    /// prototype by its index in the page's prototypes, each at most once.
    pub material_sets: &'a [(u16, u32)],
    /// A copy's flags are its prototype's and these; a prototype's flags of 0 take these.
    pub flags: InstanceFlags,
    /// m from the nearest focus within which rays other than the camera's meet the copies: past it
    /// they are in no reflection and cast no shadow, and the camera sees only their opaque and
    /// alpha-tested clusters.
    pub rt_range: f32,
    /// m from the nearest focus within which the copies take their pose, as
    /// [`InstancesDesc::animation_range`].
    pub animation_range: f32,
    /// Never read by orr.
    pub user_tag: u32,
}

/// A cooked instance page of a skinned model, placed in a scene with
/// [`SceneWriter::add_skinned_page`]: its records are the copies, as [`SkinnedDesc`] places them,
/// each taking `joints` palette entries from [`palette_first`](SkinnedPageRef::palette_first) on in
/// record order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedPageRef {
    /// The page to place.
    pub page: PageId,
    /// As [`InstancePageRef::frame`].
    pub frame: Option<(TransformGroupId, u32)>,
    /// The group of the copies' skinning palettes.
    pub palette: TransformGroupId,
    /// The palette entry of the first record's first joint.
    pub palette_first: u32,
    /// Base in the scene's material-set table; None: the model's own materials.
    pub material_set: Option<u32>,
    /// The flags of every copy.
    pub flags: InstanceFlags,
    /// m from the nearest focus within which rays other than the camera's meet the copies: past it
    /// they are in no reflection and cast no shadow, and the camera sees only their opaque and
    /// alpha-tested clusters.
    pub rt_range: f32,
    /// Never read by orr.
    pub user_tag: u32,
}

/// Per-copy variety: pose variant, material set and hidden sections (bit set = hidden). Set `k`
/// of a copy whose base is `b` and whose model has `n` sections is entries
/// `b + k * n..b + (k + 1) * n` of the scene's material-set table; a cooked page's base holds set
/// 0 only.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CopyVariant {
    /// The pose variant the copy takes, below [`Pose::variants`].
    pub pose: u8,
    /// The set `k` the copy takes from its material-set base.
    pub material_set: u8,
    /// The model's sections the copy hides, a bit per section.
    pub section_mask: u16,
}

/// [`copies`](InstancesDesc::copies) copies of [`model`](InstancesDesc::model), one instance slot
/// each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstancesDesc {
    /// The model to place.
    pub model: ModelId,
    /// Copies to place.
    pub copies: u32,
    /// One anchor-relative transform per copy, from [`first`](InstancesDesc::first) on. It places
    /// the model's mesh space, which for a model with a skeleton is the skeleton's: a copy at `T`
    /// stands where $T \times \mathit{translation}(\mathit{origin})$ would put the model as it was
    /// cooked ([`SkeletonRef::origin`](crate::SkeletonRef::origin)).
    pub transforms: TransformGroupId,
    /// The first of the copies' transforms in [`Self::transforms`].
    pub first: u32,
    /// None: no animated parts.
    pub pose: Option<Pose>,
    /// Base in the scene's material-set table; None: the model's own materials. Light sampling
    /// takes what the set's materials emit on the sections the model cooked as emissive; a
    /// set that makes another section emit leaves it to BSDF rays, at full weight.
    pub material_set: Option<u32>,
    /// The flags of every copy.
    pub flags: InstanceFlags,
    /// m from the nearest focus within which rays other than the camera's meet the copies: past it
    /// they are in no reflection and cast no shadow, and the camera sees only their opaque and
    /// alpha-tested clusters.
    pub rt_range: f32,
    /// m from the nearest focus within which the copies take their pose; beyond it they take
    /// the rest pose in raster and ray tracing. Copies that sway in the wind
    /// ([`SceneCompute::sway`]) come to rest over its outer half.
    ///
    /// [`SceneCompute::sway`]: crate::SceneCompute::sway
    pub animation_range: f32,
    /// Never read by orr.
    pub user_tag: u32,
}

/// Copies that each show one of [`models`](Self::models), which the application's kernels choose
/// in scene compute with `choose_model` (`orr_scene.tables`), one instance slot each: what a
/// kernel that places copies ([`GroupWriter::Gpu`]) needs to pick their detail or variant too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChosenInstancesDesc<'a> {
    /// What a copy may show, at rest and with its own materials; the first until a kernel chooses.
    pub models: &'a [ModelId],
    /// Copies to place.
    pub copies: u32,
    /// As [`InstancesDesc::transforms`].
    pub transforms: TransformGroupId,
    /// The first of the copies' transforms in [`Self::transforms`].
    pub first: u32,
    /// The flags of every copy.
    pub flags: InstanceFlags,
    /// m from the nearest focus within which the copies are traced.
    pub rt_range: f32,
    /// Never read by orr.
    pub user_tag: u32,
}

/// Words of `SceneRoot.blocks` for `slots` instance slots.
fn block_words(slots: u32) -> u32 {
    BLOCK_FIRST + BLOCK_WORDS * slots.div_ceil(SLOT_BLOCK)
}

pub(crate) struct Tables {
    pub(crate) root: Allocation<SceneRoot>,
    /// By slot, like `slot_state`, `slot_ptlas` and the PTLAS slot table, which grow together.
    pub(crate) copies: Column<CopyGpu>,
    /// What copies share ([`PlacedRows`]).
    pub(crate) placed: Table<PlacedGpu>,
    pub(crate) slot_state: Column<SlotStateGpu>,
    pub(crate) slot_ptlas: Column<SlotPtlasGpu>,
    /// `SceneRoot.blocks`, which grow with them.
    pub(crate) blocks: Column<u32>,
    pub(crate) groups: Column<GroupGpu>,
    /// [`Groups::turned`].
    pub(crate) turned: Column<u32>,
    /// The consumer's material sets, which hold every entry a write or a copy has named.
    pub(crate) material_sets: Column<MaterialId>,
    /// The material sets of placed pages' prototypes, below the $2^{31}$ a base names.
    pub(crate) page_sets: Table<MaterialId>,
    /// The lists of models that kernels choose from ([`Choice`]).
    pub(crate) choices: Table<ModelId>,
    /// The runs of the scene's hit tables (`orr_scene.runs`), by run: the fixed runs, then each
    /// row's from when it was made until it goes. Below what an instance's 24-bit contribution
    /// names.
    pub(crate) runs: Table<RunGpu>,
    /// By `ModelId`, the first of the model's own runs (`model_rows`).
    pub(crate) model_runs: Column<u32>,
    /// By `LightId`: an entry for every id set.
    pub(crate) lights: Column<LightGpu>,
    /// The entries of producers and of copies, from one allocator. By entry, like
    /// `emissive_lists`: the two grow together.
    pub(crate) emissive: Column<EmissiveGpu>,
    /// Per entry, the list an instance entry's copy's traversal gathers
    /// (`SceneRoot.emissive_lists`).
    pub(crate) emissive_lists: Column<GatheredList>,
    /// By producer entry, like `batches`, `patches`, `tess_state` and `producer_state`: the
    /// five grow together.
    pub(crate) producers: Column<ProducerGpu>,
    pub(crate) batches: Column<ProducerBatch>,
    /// Tessellated entries' patch batches, zero for others.
    pub(crate) patches: Column<ProducerBatch>,
    pub(crate) tess_state: Column<TessStateGpu>,
    pub(crate) producer_state: Column<ProducerStateGpu>,
    /// What the scene's lighting writes, for even and odd frames, as the output passes of the
    /// frame before may still read theirs.
    pub(crate) sky_stats: Allocation<SkyStats>,
    /// `SceneRoot.interior`: the box of the PTLAS's instances of dielectric-class geometry.
    pub(crate) interior: Allocation<u32>,
    /// By skinned-copy entry, like `skin_state`: the two grow together.
    pub(crate) skinned: Column<SkinnedGpu>,
    pub(crate) skin_state: Column<SkinStateGpu>,
    /// By `DecalId`: an entry for every id set.
    pub(crate) decals: Column<DecalGpu>,
    /// By `MediumProxyId`: an entry for every id set.
    pub(crate) proxies: Column<MediumProxyGpu>,
}

impl Tables {
    /// What each holds.
    pub(crate) fn fills(&self, scene: Option<SceneId>) -> [TableFill; 24] {
        // Every field by name, so that this names each table.
        let Self {
            root: _,
            copies,
            placed,
            slot_state,
            slot_ptlas,
            blocks,
            groups,
            turned,
            material_sets,
            page_sets,
            choices,
            runs,
            model_runs,
            lights,
            emissive,
            emissive_lists,
            producers,
            batches,
            patches,
            tess_state,
            producer_state,
            sky_stats: _,
            interior: _,
            skinned,
            skin_state,
            decals,
            proxies,
        } = self;
        [
            copies.fill(scene),
            placed.fill(scene),
            slot_state.fill(scene),
            slot_ptlas.fill(scene),
            blocks.fill(scene),
            groups.fill(scene),
            turned.fill(scene),
            material_sets.fill(scene),
            page_sets.fill(scene),
            choices.fill(scene),
            runs.fill(scene),
            model_runs.fill(scene),
            lights.fill(scene),
            emissive.fill(scene),
            emissive_lists.fill(scene),
            producers.fill(scene),
            batches.fill(scene),
            patches.fill(scene),
            tess_state.fill(scene),
            producer_state.fill(scene),
            skinned.fill(scene),
            skin_state.fill(scene),
            decals.fill(scene),
            proxies.fill(scene),
        ]
    }

    /// The grid over the scene's awake blocks of slots, as this frame's animation pass sizes it.
    pub(crate) fn awake(&self) -> GpuPtr<DispatchArgs> {
        self.blocks.entry(BLOCK_ARGS).cast()
    }
}

/// Which of a group's buffers holds the transforms of which frame.
#[derive(Clone, Copy)]
pub(crate) struct BufferOrder {
    pub(crate) current: usize,
    /// Last frame's: the current ones where nothing changed since, or it has none.
    previous: usize,
    /// Those of the frame before last, where they are known.
    before: Option<usize>,
}

impl BufferOrder {
    /// Of a new group.
    const FIRST: Self = Self {
        current: 0,
        previous: 0,
        before: None,
    };
}

pub(crate) struct Group {
    pub(crate) writer: GroupWriter,
    /// The kind [`SceneWriter::create_transform_group`] made it as; none for orr's own groups.
    kind: Option<GroupKind>,
    pub(crate) count: u32,
    pub(crate) anchor: WorldPos,
    /// The anchor before this frame's moves, from its first move this frame until the frame's
    /// update.
    pub(crate) moved_from: Option<WorldPos>,
    /// Runs of instance slots whose copies it places or poses, as counts by first slot.
    slots: BTreeMap<u32, u32>,
    /// Producer entries, pages and hung groups that read it.
    users: u32,
    /// The buffers of this frame's and last frame's transforms, and while a view of the scene has
    /// motion blur a third of the frame before's; each updated frame they change places. A
    /// CPU-written group has the second from its first write or move after the frame that made it.
    pub(crate) buffers: Vec<Allocation<u8>>,
    pub(crate) order: BufferOrder,
    /// Its [`GroupGpu::spins`], from the first [`SceneWriter::spins`].
    pub(crate) spins: Option<Allocation<SpinGpu>>,
    /// The frame wrote it without memory for last frame's transforms.
    pub(crate) anew: bool,
    /// [`Groups::listed`] holds its id, as it does while an update has anything to do for it.
    listed: bool,
    /// Its place in [`Groups::turned`], and [`Groups::turns`] when `order` last held, where kernels
    /// turn its buffers.
    turned: Option<(u32, u64)>,
    /// The next update writes its record, whatever else it does for it.
    pub(crate) rewrite: bool,
    /// The first frame that may try [`Self::make_previous`] again after one found no memory for it.
    pub(crate) motion_retry: u64,
    pub(crate) created_frame: u64,
    /// No submitted frame has updated it: it has no transforms of a frame before.
    pub(crate) fresh: bool,
    /// The box of its transforms' translations, m from its anchor, while the CPU knows it: a
    /// page's, and those of a group whose transforms were all written in the frame it was made.
    pub(crate) extent: Option<(Vec3, Vec3)>,
    pub(crate) written: bool,
    /// Entries written without motion this frame, as runs of (first, count): the frame's
    /// update copies their final transforms to the previous buffer.
    pub(crate) still: Vec<(u32, u32)>,
    /// A page group's record; its buffers are empty.
    pub(crate) page: Option<PageGroup>,
    /// The joint it hangs from.
    pub(crate) frame: Option<GroupFrame>,
}

/// The palette group [`GroupGpu::frame`] leads to, `frame_index` and `frame_origin`.
#[derive(Clone, Copy)]
pub(crate) struct GroupFrame {
    palette: TransformGroupId,
    index: u32,
    origin: [f32; 3],
}

/// An animated page placed in a scene.
pub(crate) struct PageMotion {
    pub(crate) range: InstanceRange,
    /// Names no page once its pack unmounts, when its copies hide for good.
    pub(crate) page: PageId,
    /// The page's records.
    pub(crate) records: TransformGroupId,
    /// The transforms its copies read.
    pub(crate) group: TransformGroupId,
    pub(crate) times: Vec<f64>,
    pub(crate) left: [[f32; 4]; 3],
    pub(crate) right: [[f32; 4]; 3],
    pub(crate) count: u32,
    /// s of the page's clock, from [`SceneWriter::set_page_time`].
    pub(crate) time: f64,
    /// Whether the clock last ran forward, the way its windows stream ahead.
    pub(crate) forward: bool,
    /// The interval and seconds into it last posed, where copies hold while the window of the
    /// clock is on its way.
    pub(crate) held: Option<(u32, f64)>,
}

impl PageMotion {
    /// Sets its clock to `seconds` ([`SceneWriter::set_page_time`]).
    pub(crate) fn set_time(&mut self, seconds: f64) {
        if seconds != self.time {
            self.forward = seconds > self.time;
        }
        self.time = seconds;
    }

    /// The windows of rows wanted now, with their rank: the clock's, then the one copies hold in
    /// while that is on its way, then those [`MOTION_AHEAD`] seconds on along the clock. A pool
    /// with room for one window gives it to the clock's, or copies would hold for good.
    pub(crate) fn windows(&self, per_window: u32) -> Vec<(u32, f64)> {
        let window =
            |t: f64| orr_pack::instance::motion_interval(&self.times, t).0 as u32 / per_window;
        let now = window(self.time);
        let last = (self.times.len() as u32 - 1) / per_window;
        let (first, end) = if self.forward {
            let far = window(self.time + MOTION_AHEAD);
            (now, far.max(now + 1).min(last))
        } else {
            let far = window(self.time - MOTION_AHEAD);
            (far.min(now.saturating_sub(1)), now)
        };
        let rank = |w: u32| f64::from(w.abs_diff(now));
        let mut out: Vec<(u32, f64)> = (first..=end).map(|w| (w, rank(w))).collect();
        out.extend(self.held.map(|h| (h.0 / per_window, 0.5)));
        out
    }
}

/// What a cooked page's transform group holds.
#[derive(Clone, Copy)]
pub(crate) struct PageGroup {
    pub(crate) page: PageId,
    /// Where its records are resident; 0: not resident, which hides its copies.
    pub(crate) records: u64,
    origin: [f32; 3],
    step: [f32; 3],
    log2_scale_min: f32,
    log2_scale_step: f32,
    aggregate_start: f32,
}

/// `bytes` of transforms of a group.
fn transform_buffer(device: &Device, bytes: u64) -> Result<Allocation<u8>> {
    Ok(scene_malloc(
        device,
        MemoryPriority::Normal,
        bytes,
        "transforms",
    )?)
}

impl Group {
    /// Lists it, which is group `id`, among the `listed` unless it is there.
    fn list(&mut self, id: u32, listed: &mut Vec<u32>) {
        if !std::mem::replace(&mut self.listed, true) {
            listed.push(id);
        }
    }

    /// Whether an update has anything to do for it.
    fn turns(&self) -> bool {
        self.fresh
            || self.written
            || self.rewrite
            || match self.writer {
                GroupWriter::Cpu => self.order.previous != self.order.current || self.anew,
                GroupWriter::Gpu => self.turned.is_none(),
                GroupWriter::Page => false,
            }
    }

    /// Whether all its record needs from now on is that its buffers turn, as a
    /// [`GroupWriter::Gpu`] group's do each frame: each holds a frame's transforms, three of them where
    /// the scene `keeps_before`.
    fn only_turns(&self, keeps_before: bool) -> bool {
        let order = self.order;
        let full = if keeps_before {
            order.before.is_some()
        } else {
            order.previous != order.current
        };
        self.writer == GroupWriter::Gpu && !self.rewrite && full
    }

    /// What an update of it as group `id` may change.
    pub(crate) fn before_turn(&self, id: u32) -> TurnedGroup {
        TurnedGroup {
            id,
            buffers: self.buffers.len(),
            order: self.order,
            anew: self.anew,
        }
    }

    /// Ends what an update did for it, whose list was submitted.
    fn submitted(&mut self) {
        self.moved_from = None;
        self.rewrite = false;
        self.fresh = false;
        self.written = false;
        self.still.clear();
    }

    /// The buffer last frame's transforms are in.
    pub(crate) fn previous(&self) -> &Allocation<u8> {
        &self.buffers[self.order.previous]
    }

    /// The buffer of the transforms of the frame before last, where it is neither of the others.
    pub(crate) fn before(&self) -> Option<&Allocation<u8>> {
        let BufferOrder {
            current,
            previous,
            before,
        } = self.order;
        before
            .filter(|&b| b != current && b != previous)
            .map(|b| &self.buffers[b])
    }

    /// Makes room for the transforms of the frame before last, which it keeps from then on; the words
    /// to zero before kernels write them, if any.
    pub(crate) fn keep_before(&mut self, device: &Device) -> Result<Option<(GpuPtr<u8>, u32)>> {
        if self.buffers.len() != 2 {
            return Ok(None);
        }
        let bytes = self.buffers[0].size();
        let buffer = transform_buffer(device, bytes)?;
        let at = buffer.gpu();
        self.buffers.push(buffer);
        // A CPU group's buffers are copied whole before anything reads them.
        Ok((self.writer == GroupWriter::Gpu).then(|| (at, words(bytes as usize))))
    }

    /// The buffer that the next frame needs least: neither the current one nor, of three, last frame's.
    fn spare(&self) -> usize {
        let three = self.buffers.len() == 3;
        (0..self.buffers.len())
            .rev()
            .find(|&i| i != self.order.current && !(three && i == self.order.previous))
            .expect("two buffers or three")
    }

    /// Moves a [`GroupWriter::Cpu`] group on by a frame, whose current transforms stay where they are.
    /// Where it `changes` them, the caller copies them, as they were last frame, into
    /// [`previous`](Self::previous).
    pub(crate) fn step_cpu(&mut self, changes: bool) {
        let BufferOrder {
            current, previous, ..
        } = self.order;
        let last = if changes { self.spare() } else { current };
        let before = if changes && previous != current {
            previous
        } else {
            last
        };
        self.order = BufferOrder {
            current,
            previous: last,
            before: (!changes || self.buffers.len() == 3).then_some(before),
        };
    }

    /// Moves a [`GroupWriter::Gpu`] group on by a frame, whose kernels write every transform.
    pub(crate) fn step_gpu(&mut self) {
        let BufferOrder {
            current, previous, ..
        } = self.order;
        let next = self.spare();
        self.order = BufferOrder {
            current: next,
            previous: current,
            before: Some(previous).filter(|&b| b != current && b != next),
        };
    }

    /// Whether it has a buffer for last frame's transforms.
    pub(crate) fn has_previous(&self) -> bool {
        self.buffers.len() > 1
    }

    /// Makes the buffer for last frame's transforms of a CPU-written group that has none. Fails
    /// without device memory, leaving the group as it was.
    pub(crate) fn make_previous(&mut self, device: &Device) -> Result<()> {
        let bytes = self.buffers[0].size();
        self.buffers.push(transform_buffer(device, bytes)?);
        Ok(())
    }

    /// Drops slots `first..end` from the runs it places or poses.
    fn leave_slots(&mut self, first: u32, end: u32) {
        let before = self.slots.range(..first).next_back();
        let reaching = before.filter(|&(&a, &n)| a + n > first);
        let cut: Vec<(u32, u32)> = reaching
            .into_iter()
            .chain(self.slots.range(first..end))
            .map(|(&a, &n)| (a, n))
            .collect();
        for (a, n) in cut {
            self.slots.remove(&a);
            if a < first {
                self.slots.insert(a, first - a);
            }
            if a + n > end {
                self.slots.insert(end, a + n - end);
            }
        }
    }

    /// The group of `page`'s records.
    fn of_page(id: PageId, page: &InstancePage, frame: u64) -> Self {
        let header = page.info.header;
        let origin = Vec3::from_array(header.origin);
        Self {
            writer: GroupWriter::Page,
            kind: None,
            moved_from: None,
            slots: BTreeMap::new(),
            users: 0,
            count: u32::from(header.record_count),
            anchor: WorldPos {
                cell: IVec3::from_array(header.cell),
                offset: Vec3::ZERO,
            },
            buffers: Vec::new(),
            order: BufferOrder::FIRST,
            spins: None,
            anew: false,
            listed: false,
            turned: None,
            rewrite: false,
            motion_retry: 0,
            created_frame: frame,
            fresh: true,
            extent: Some((origin, origin + Vec3::from_array(header.extent))),
            written: false,
            still: Vec::new(),
            frame: None,
            page: Some(PageGroup {
                page: id,
                records: page.records.address().0,
                origin: header.origin,
                step: header.step,
                log2_scale_min: header.log2_scale_min,
                log2_scale_step: header.log2_scale_step,
                aggregate_start: header.aggregate_start,
            }),
        }
    }

    /// The record of the group as entry `id` of the group table.
    pub(crate) fn record(&self, id: u32) -> GroupGpu {
        let (frame, frame_index, frame_origin) = match self.frame {
            Some(f) => {
                let entries = i64::from(f.palette.0) - i64::from(id);
                (entries * size_of::<GroupGpu>() as i64, f.index, f.origin)
            }
            None => (0, 0, [0.0; 3]),
        };
        if let Some(p) = &self.page {
            // SAFETY: the records stay resident while this record names them: their eviction
            // and their pack's unmount write it null first.
            let records = unsafe { GpuPtr::from_address(GpuAddress(p.records)) };
            return GroupGpu {
                frame,
                frame_index,
                frame_origin,
                current: records,
                previous: records,
                before: records,
                spins: GpuPtr::NULL,
                count: self.count,
                format: GROUP_QUANTIZED_PAGE,
                anchor_cell: self.anchor.cell.to_array(),
                anchor_offset: self.anchor.offset.to_array(),
                origin: p.origin,
                step: p.step,
                log2_scale_min: p.log2_scale_min,
                log2_scale_step: p.log2_scale_step,
                aggregate_start: p.aggregate_start,
                anew: 0,
            };
        }
        GroupGpu {
            current: self.buffers[self.order.current].gpu(),
            previous: self.previous().gpu(),
            before: self
                .order
                .before
                .map_or(GpuPtr::NULL, |b| self.buffers[b].gpu()),
            spins: self.spins.as_ref().map_or(GpuPtr::NULL, Allocation::gpu),
            count: self.count,
            format: 0,
            anew: self.anew.into(),
            anchor_cell: self.anchor.cell.to_array(),
            anchor_offset: self.anchor.offset.to_array(),
            frame,
            frame_index,
            frame_origin,
            ..Zeroable::zeroed()
        }
    }
}

/// What writers know of a resident model.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ModelCpu {
    pub(crate) sections: u32,
    /// Transforms per pose block: its mesh's parts, at least 1; 0 without a mesh.
    pub(crate) parts: u32,
    /// `MeshGpu::run_parts`.
    pub(crate) run_parts: u32,
    /// Its mesh's elements, an instance each in its copies' runs.
    pub(crate) elements: u32,
    /// Its mesh's emissive section ranks and then its caster section ranks, an emissive list
    /// entry each.
    pub(crate) emissive_sections: u32,
    /// The emissive list entries of each copy: the most of `emissive_sections` of its mesh and
    /// of its chain's.
    pub(crate) emissive_stride: u32,
    pub(crate) skeleton: Option<AssetId>,
    /// Its skeleton's joints; 0 without a skeleton.
    pub(crate) joints: u32,
    /// Set when its mesh is skinned.
    pub(crate) skin: Option<SkinShape>,
    /// It is an edit of another model's mesh.
    pub(crate) edit: bool,
    /// It has a representation chain, so its copies may fade between two steps.
    pub(crate) chained: bool,
    /// Its copies that take a pose may hold runs (`ModelGpu::chain_flags` `CHAIN_RUNS`).
    pub(crate) runs: bool,
    /// So may those that take none (`CHAIN_STILL_RUNS`).
    pub(crate) still_runs: bool,
    /// Its mesh has a caster section.
    pub(crate) casts: bool,
    /// One of those is of the opaque class: a photon's chain goes on at an opaque vertex.
    pub(crate) opaque_casts: bool,
    /// The most a copy of it alone asks of the work lists.
    pub(crate) work: CopyWork,
    /// What a pixel chain switches to it by and how far its copies sway.
    pub(crate) errors: StepErrors,
}

impl ModelCpu {
    /// Whether what it traces itself has instances for a run: elements, or parts a posed copy
    /// holds in its run.
    pub(crate) fn traces_runs(&self) -> bool {
        self.elements > 0 || self.run_parts > 0
    }

    /// Has its copies hold runs where they trace what a run holds: what its own mesh has, or what
    /// a chain adds, for copies that take a pose where `posed_adds` and for all of them where
    /// `still_adds`. A skinned copy traces the BLAS its skinning builds, whole.
    pub(crate) fn set_runs(&mut self, posed_adds: bool, still_adds: bool) {
        let rigid = self.skin.is_none();
        self.still_runs = rigid && (self.elements > 0 || still_adds);
        self.runs = rigid && (self.traces_runs() || posed_adds || still_adds);
    }

    /// Whether a copy of it, `posed` where it takes a pose, may hold runs (`may_hold_runs`).
    pub(crate) fn holds_runs(&self, posed: bool) -> bool {
        if posed { self.runs } else { self.still_runs }
    }

    /// `CHAIN_RUNS` and `CHAIN_STILL_RUNS` in the `ModelGpu::chain_flags` of its record.
    pub(crate) fn run_flags(&self) -> u32 {
        let still = if self.still_runs { CHAIN_STILL_RUNS } else { 0 };
        still | if self.runs { CHAIN_RUNS } else { 0 }
    }
}

/// A model's cooked errors, m in mesh space: the geometric error of its single discrete level,
/// the swing its first part level loses, and the swing its copies lose standing still; 0 where
/// it has none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct StepErrors {
    pub(crate) geometry: f32,
    pub(crate) motion: f32,
    pub(crate) still: f32,
}

/// A cooked page placed in a scene: its prototypes until its records first land, which write
/// its slots, and what its removal frees. Its copies' emissive list entries are one range from
/// `first_entry`, by prototype, and in a prototype's by record rank, which `CopyGpu.own` holds once
/// the page's slots are written.
pub(crate) struct PagePlacement {
    pub(crate) range: InstanceRange,
    pub(crate) group: TransformGroupId,
    pub(crate) page: PageId,
    pub(crate) prototypes: Allocation<u8>,
    pub(crate) prototype_count: u32,
    pub(crate) first_entry: u32,
    pub(crate) exact_rows: u32,
    pub(crate) entries: Vec<PrototypeEntries>,
    pub(crate) expanded: bool,
    /// Its prototypes' entries of the pages' material sets.
    pub(crate) sets: (u32, u32),
    /// Per prototype, its copies' entry of `SceneCpu::placed`.
    pub(crate) placed: Vec<u32>,
    /// The groups its copies take their part poses from.
    pub(crate) poses: Vec<u32>,
    /// The blocks at most that writing its slots wakes: those of copies its aggregate does not
    /// stand in for.
    pub(crate) woken: u32,
    /// Whether they wait for memory for those blocks, as the last update found it.
    pub(crate) waits: bool,
}

/// A scene's transform groups by id. None is the null group's, 0.
pub(crate) struct Groups {
    all: Vec<Option<Group>>,
    /// Every id below it but 0 holds a group.
    free_from: u32,
    /// The ids of the groups with [`Group::listed`], and of some since taken, in any order.
    listed: Vec<u32>,
    /// The groups whose buffers `group_turn.slang` turns each update, as [`Group::step_gpu`] would:
    /// those that need nothing else. An update writes none of their records.
    turned: Vec<u32>,
    /// The entries of `turned` the GPU's list may not hold yet: the first, and the end.
    unsent: (u32, u32),
    /// The updates submitted.
    turns: u64,
    /// The groups keep the transforms of the frame before last ([`SceneCpu::keeps_before`]).
    keeps_before: bool,
}

/// No entry of [`Groups::turned`].
const ALL_SENT: (u32, u32) = (u32::MAX, 0);

impl Groups {
    fn new() -> Self {
        Self {
            all: vec![None],
            free_from: 1,
            listed: Vec::new(),
            turned: Vec::new(),
            unsent: ALL_SENT,
            turns: 0,
            keeps_before: false,
        }
    }

    pub(crate) fn get(&self, id: TransformGroupId) -> Option<&Group> {
        self.all.get(id.0 as usize)?.as_ref()
    }

    pub(crate) fn get_mut(&mut self, id: TransformGroupId) -> Option<&mut Group> {
        let group = self.all.get_mut(id.0 as usize)?.as_mut()?;
        group.list(id.0, &mut self.listed);
        Some(group)
    }

    /// The lowest id no group holds.
    fn free(&mut self) -> u32 {
        while matches!(self.all.get(self.free_from as usize), Some(Some(_))) {
            self.free_from += 1;
        }
        self.free_from
    }

    /// Puts `group` at `id`, which [`Self::free`] gave.
    fn put(&mut self, id: u32, mut group: Group) {
        group.list(id, &mut self.listed);
        let at = id as usize;
        if at == self.all.len() {
            self.all.push(Some(group));
        } else {
            self.all[at] = Some(group);
        }
    }

    fn take(&mut self, id: TransformGroupId) -> Option<Group> {
        let group = self.all.get_mut(id.0 as usize)?.take()?;
        self.free_from = self.free_from.min(id.0);
        if let Some((at, _)) = group.turned {
            self.leave(at);
        }
        Some(group)
    }

    /// Takes the group at `at` of [`Self::turned`] off it.
    fn leave(&mut self, at: u32) {
        self.turned.swap_remove(at as usize);
        if let Some(&moved) = self.turned.get(at as usize) {
            let g = self.all[moved as usize].as_mut().expect("a group turns");
            g.turned.as_mut().expect("a group of the list").0 = at;
            self.unsent = (self.unsent.0.min(at), self.unsent.1.max(at + 1));
        }
    }

    /// Has the next update write the record of group `id`, whose buffers kernels turn no longer until
    /// it has.
    fn rewrite(&mut self, id: TransformGroupId) {
        let turns = self.turns;
        let Some(g) = self.get_mut(id) else {
            return;
        };
        g.rewrite = true;
        let Some((at, held)) = g.turned.take() else {
            return;
        };
        for _ in 0..(turns - held) % g.buffers.len() as u64 {
            g.step_gpu();
        }
        self.leave(at);
    }

    /// Has the groups keep the transforms of the frame before last from now on.
    pub(crate) fn keep_before(&mut self) {
        if !std::mem::replace(&mut self.keeps_before, true) {
            while let Some(&id) = self.turned.last() {
                self.rewrite(TransformGroupId(id));
            }
        }
    }

    /// Leaves to kernels, from this update on, the groups that only turn their buffers, as far as
    /// `list`, the GPU's list of them, takes more; the record that writes its entries not sent yet.
    pub(crate) fn turn(
        &mut self,
        device: &Device,
        window: &UploadWindow,
        list: &Column<u32>,
        seq: u64,
    ) -> Result<Option<Record>> {
        let held = self.turned.len() as u32;
        self.listed.sort_unstable();
        self.listed.dedup();
        let joins = |id: &u32| {
            let group = self.all[*id as usize].as_ref();
            group.is_some_and(|g| g.turned.is_none() && g.only_turns(self.keeps_before))
        };
        let mut joining: Vec<u32> = self.listed.iter().copied().filter(joins).collect();
        let more = (held + joining.len() as u32).saturating_sub(list.capacity());
        if more > 0 {
            let room = |n| list.room(device, n);
            match grow("turned groups", list.capacity(), more, list.limit(), room) {
                Ok((capacity, room)) => list.grow(room, capacity),
                // The update turns the rest itself.
                Err(e) if e.is_out_of_memory() => {
                    joining.truncate((list.capacity() - held) as usize);
                }
                Err(e) => return Err(e),
            }
        }
        for (at, id) in (held..).zip(joining) {
            let g = self.all[id as usize].as_mut().expect("a listed group");
            g.turned = Some((at, self.turns));
            self.turned.push(id);
            self.unsent = (self.unsent.0.min(at), at + 1);
        }
        let (first, end) = self.unsent;
        let end = end.min(self.turned.len() as u32);
        if first >= end {
            return Ok(None);
        }
        let src = window.put_slice(device, &self.turned[first as usize..end as usize])?;
        Ok(Some(Record::values(
            seq,
            list.entry(first),
            src,
            end - first,
        )))
    }

    /// How many groups kernels turn the buffers of.
    pub(crate) fn turned(&self) -> u32 {
        self.turned.len() as u32
    }

    /// An update was submitted.
    fn submitted(&mut self) {
        self.turns += 1;
        self.unsent = ALL_SENT;
    }

    /// The groups an update has anything to do for ([`Group::turns`]), by rising id, once
    /// [`Self::turn`] has left the others to kernels.
    pub(crate) fn turning(&mut self) -> impl Iterator<Item = (u32, &mut Group)> {
        let all = &mut self.all;
        self.listed.retain(|&id| {
            let group = all[id as usize].as_mut();
            group.is_some_and(|g| {
                g.listed = g.turns();
                g.listed
            })
        });
        let (mut rest, mut first) = (&mut self.all[..], 0);
        self.listed.iter().filter_map(move |&id| {
            let (_, from_id) = std::mem::take(&mut rest).split_at_mut((id - first) as usize);
            let (group, after) = from_id.split_first_mut()?;
            (rest, first) = (after, id + 1);
            Some((id, group.as_mut()?))
        })
    }

    /// Where the records of the page lie whose transforms group `id` holds: 0 while they are not
    /// resident.
    pub(crate) fn page_records(&self, id: TransformGroupId) -> u64 {
        let page = self.get(id).and_then(|g| g.page.as_ref());
        page.map_or_default(|p| p.records)
    }

    /// Points the groups of each page of `at` at its records there.
    pub(crate) fn land_pages(&mut self, at: &FxHashMap<PageId, u64>) {
        for (id, group) in (0..).zip(&mut self.all) {
            if let Some(g) = group
                && let Some(p) = &mut g.page
                && let Some(&records) = at.get(&p.page)
            {
                p.records = records;
                g.rewrite = true;
                g.list(id, &mut self.listed);
            }
        }
    }
}

impl PagePlacement {
    /// Per prototype, its copies' first entry of the emissive list and the entries of each, for a page
    /// whose prototypes take `entries` from `first` on.
    fn entry_layout(first: u32, entries: &[PrototypeEntries]) -> impl Iterator<Item = (u32, u32)> {
        entries.iter().scan(first, |at, e| {
            let first = *at;
            *at += e.records * e.stride;
            Some((first, e.stride))
        })
    }
}

/// A cooked page of skinned copies placed in a scene.
pub(crate) struct SkinnedPage {
    pub(crate) range: InstanceRange,
    pub(crate) group: TransformGroupId,
    pub(crate) page: PageId,
    /// Its prototype's entries of the pages' material sets.
    pub(crate) sets: (u32, u32),
}

/// The vertex and cluster counts of a skinned mesh.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SkinShape {
    pub(crate) vertices: u32,
    pub(crate) clusters: u32,
}

/// The copies of one `add_skinned` call: their slots, skinned-copy entries and vertex arrays.
struct SkinRange {
    slots: InstanceRange,
    entry: u32,
    arrays: CopyArrays,
    /// Copies not yet removed.
    live: u32,
}

/// The detail a scene's work lists are sized for before its first focus
/// ([`crate::Frame::add_focus`]).
const DEFAULT_PIXELS_PER_RADIAN: f32 = 1000.0;

/// Emissive list ranges taken for a chain that grows a model's copies to more entries.
#[derive(Default)]
pub(crate) struct EntryGrowth {
    /// Consecutive slots of copies placed by hand with one entry of `SceneCpu::placed`, and the one
    /// they take for their new range.
    runs: Vec<(InstanceRange, u32)>,
    /// Pages by index, with their prototypes' new entries and the first of their range.
    pages: Vec<(usize, Vec<PrototypeEntries>, u32)>,
}

/// The id a new group takes, with the memory of a group table that holds its entry where the
/// table does not, and the entries of that table.
struct GroupRoom {
    id: u32,
    table: Option<TableRoom<GroupGpu>>,
    capacity: u32,
}

/// A producer entry a scene holds for a caller, and what taking it changes.
struct ProducerRoom {
    entry: u32,
    /// Entries of the producer tables when the entry was held.
    held: u32,
    /// The memory of grown tables, where the entry is past what they hold.
    tables: Option<ProducerTables>,
    ptlas: crate::ptlas::Room,
}

/// The memory of producer tables grown to `entries` entries; a table holds as many where it
/// has none.
struct ProducerTables {
    entries: u32,
    producers: Option<TableRoom<ProducerGpu>>,
    batches: Option<TableRoom<ProducerBatch>>,
    patches: Option<TableRoom<ProducerBatch>>,
    tess_state: Option<TableRoom<TessStateGpu>>,
    producer_state: Option<TableRoom<ProducerStateGpu>>,
}

/// What a slot's copy shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Shown {
    /// There is no copy, or a page says what its copies show.
    Nothing,
    Model(ModelId),
    /// The model a kernel chooses of a list of `SceneCpu::choices`.
    OneOf(u32),
}

impl Shown {
    /// The models a copy that shows this may show.
    fn models<'a>(&'a self, choices: &'a BTreeMap<u32, Choice>) -> &'a [ModelId] {
        match self {
            Self::Nothing => &[],
            Self::Model(model) => std::slice::from_ref(model),
            Self::OneOf(list) => &choices[list].models,
        }
    }
}

/// What a copy shows and whether it takes a pose or a palette.
type CopyKey = (Shown, bool);

/// A list of models that copies show one of.
struct Choice {
    models: Vec<ModelId>,
    /// The first frame begun with no copy of it.
    unused: Option<u64>,
}

/// What a slot holds; nothing of a copy on a page, which holds them for its slots.
#[derive(Clone, Copy)]
struct SlotHold {
    /// Its copy's entry of `SceneCpu::placed`; 0 without one.
    placed: u32,
    /// The sections its copy hides.
    mask: u16,
}

impl SlotHold {
    /// A slot that holds nothing.
    const FREE: Self = Self { placed: 0, mask: 0 };
}

/// A model and a section mask its copies name.
pub(crate) type MaskKey = (ModelId, u16);

/// How many hold each key; a key none holds is absent.
#[derive(Debug)]
pub(crate) struct Counts<K>(FxHashMap<K, u32>);

impl<K> Default for Counts<K> {
    fn default() -> Self {
        Self(FxHashMap::default())
    }
}

impl<K: Copy + Eq + std::hash::Hash> Counts<K> {
    /// Counts `n` more holders of `key`; whether they are its first.
    pub(crate) fn hold(&mut self, key: K, n: u32) -> bool {
        if n == 0 {
            return false;
        }
        let c = self.0.entry(key).or_default();
        *c += n;
        *c == n
    }

    /// Counts `n` holders of `key` gone; whether they were its last.
    pub(crate) fn leave(&mut self, key: K, n: u32) -> bool {
        if n == 0 {
            return false;
        }
        let c = self.0.get_mut(&key).expect("a held key");
        *c -= n;
        let last = *c == 0;
        if last {
            self.0.remove(&key);
        }
        last
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn contains(&self, key: K) -> bool {
        self.0.contains_key(&key)
    }

    /// How many hold `key`.
    fn count(&self, key: K) -> u32 {
        self.0.get(&key).copied().unwrap_or(0)
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.0.keys().copied()
    }
}

/// A row of runs that copies with a material set show: of a model's sections, from a base of
/// the consumer's material sets or with PAGE_MATERIAL_SET of the pages', at one set.
type SetKey = (ModelId, u32, u8);

/// A row of runs and what holds it.
pub(crate) struct SetRow {
    first: u32,
    count: u32,
    /// Its model's sections: the stride of its base's sets.
    sections: u32,
    /// The entries of `SceneCpu::placed` whose copies show it.
    refs: u32,
    /// A section of its model cooked as a dielectric may show a material that bounds no
    /// interior: any section so cooked under a consumer's set, and under a page's set one whose
    /// material bounds none.
    glass: bool,
}

/// A model's own row of runs in a scene, from `Mounts::rows`' row made at `made`.
pub(crate) struct ModelRows {
    first: u32,
    count: u32,
    made: u64,
}

impl SceneCpu {
    /// Keeps what a page's material sets hold from entry `first` of their table on.
    fn note_page_sets(&mut self, first: u32, set: impl Iterator<Item = MaterialId>) {
        for (at, m) in (first as usize..).zip(set) {
            if self.page_sets.len() <= at {
                self.page_sets.resize(at + 1, MaterialId(0));
            }
            self.page_sets[at] = m;
        }
    }

    /// What the scene itself may hold, beside what the material table's records may show.
    pub(crate) fn features(&self) -> crate::SceneFeatures {
        let mut out = self.lights.features();
        if self.ptlas.has_medium_proxies() {
            out |= crate::SceneFeatures::MEDIUM_PROXIES;
        }
        if self.producers.iter().flatten().any(|p| p.smoke) {
            out |= crate::SceneFeatures::SMOKE;
        }
        // A replaced entry's geometry stays until its frame has completed.
        let retired = self.retired.iter().map(|(_, p)| p);
        for p in self.producers.iter().flatten().chain(retired) {
            out |= p.features;
        }
        // The bins a frame's kernels read are remade from the list once it has changed.
        if self.decals_changed || self.decal_globals > 0 || self.decal_bin_slots > 0 {
            out |= crate::SceneFeatures::DECALS;
        }
        // The table the frame's kernels read is remade from the list whenever it has changed.
        if self.domes.iter().any(Option::is_some) {
            out |= crate::SceneFeatures::DOMES | crate::SceneFeatures::ENVIRONMENT;
        }
        if self.skinning {
            out |= crate::SceneFeatures::SKINNING;
        }
        if self.glass_rows > 0 {
            out |= crate::SceneFeatures::THIN_DIELECTRICS;
        }
        out
    }
}

pub(crate) struct SceneCpu {
    /// A view of the scene has had motion blur, so its groups keep the transforms of the frame before
    /// last.
    pub(crate) keeps_before: bool,
    /// Some group has had [`SceneWriter::spins`].
    pub(crate) spins: bool,
    pub(crate) slots: RangeAllocator,
    /// By slot.
    slot_holds: Vec<SlotHold>,
    /// What the copies share.
    pub(crate) placed: PlacedRows,
    /// The copies placed by hand and on pages.
    copies: Copies,
    /// The lists of models that copies show one of, by their first entry in `Tables::choices`.
    choices: BTreeMap<u32, Choice>,
    /// What the scene's last update sized its work lists from, which its views' lists follow
    /// that frame.
    pub(crate) sized: Option<(Work, DetailTarget)>,
    /// By model and section mask other than 0, its copies that hide those sections: page
    /// prototypes and slots placed by hand.
    masks: Counts<MaskKey>,
    /// The keys of `masks` the mounts last counted for this scene.
    pub(crate) masks_counted: FxHashSet<MaskKey>,
    /// A key of `masks` has come or gone since the mounts last counted them.
    pub(crate) masks_changed: bool,
    /// Ranges removed in a frame, freed once that frame has completed.
    pub(crate) removed: Vec<(u64, InstanceRange)>,
    /// Entries of the emissive list.
    pub(crate) emissive: RangeAllocator,
    /// Entry ranges removed in a frame, freed once that frame has completed.
    pub(crate) emissive_removed: Vec<(u64, u32, u32)>,
    /// Slots of written copies whose emissive list entries the next update writes as new.
    pub(crate) entry_jobs: Vec<InstanceRange>,
    /// By entry of the producer table.
    pub(crate) producers: Vec<Option<Producer>>,
    /// Entries of the producer table.
    pub(crate) producer_entries: RangeAllocator,
    /// The runs of each resident model's own materials, by `ModelId`, as of `Mounts::rows_epoch`
    /// `rows_epoch`.
    model_rows: FxHashMap<u32, ModelRows>,
    rows_epoch: u64,
    /// The rows of material sets copies show, and how many of them are glass ([`SetRow`]).
    set_rows: FxHashMap<SetKey, SetRow>,
    glass_rows: u32,
    /// What the pages' material sets hold, by entry of the table, from a page's placement on.
    page_sets: Vec<MaterialId>,
    /// The hit tables frames asked for.
    pub(crate) hits: crate::hits::HitTables,
    /// The entry each of the consumer's producers holds, by `ProducerId`.
    pub(crate) producer_ids: FxHashMap<u32, u32>,
    /// Producer entries cleared in a frame as (frame, first, count), freed once that frame has
    /// completed.
    pub(crate) producers_removed: Vec<(u64, u32, u32)>,
    /// Memory of replaced or cleared producer entries, freed once that frame has completed.
    pub(crate) retired: Vec<(u64, Producer)>,
    /// The clusters the set producers' batches hold at most, summed, and the clusters whoever
    /// keeps a list per producer cluster holds room for, which grows as [`grown`] says.
    pub(crate) producer_clusters: u32,
    pub(crate) producer_cluster_room: u32,
    /// Producer figures copied back each frame; made at the first update.
    pub(crate) producer_readback: Option<producer::Readback>,
    /// Which grooms something sees, from the first frame with a posed one on.
    pub(crate) grooms_seen: Option<groom::Seen>,
    /// Where views said that they render the scene from next ([`crate::Frame::expect_view`]), one a
    /// history.
    pub(crate) expected: Vec<Expected>,
    pub(crate) groups: Groups,
    pub(crate) records: Vec<Record>,
    /// The focus set the last update took, the render origin's anchor first.
    pub(crate) foci: Vec<FocusPoint>,
    /// The foci added since the last update, each with its place in the next update's set
    /// ([`crate::scenes::focus_rank`]) and the frame that added it.
    pub(crate) pending_foci: Vec<(u8, u64, FocusPoint)>,
    /// `foci` as kernels read them (`SceneRoot::foci`).
    pub(crate) focus_table: Allocation<FocusGpu>,
    pub(crate) origin_cell: IVec3,
    /// `None` until `set_environment`: a data-free type's call sets null.
    pub(crate) environment: Option<u64>,
    /// The environment's data is for a type whose exact radiance is drawn
    /// ([`EnvironmentData::DRAWN`]).
    pub(crate) environment_drawn: bool,
    /// The medium's data is [`MediumData::LAYERED`].
    pub(crate) medium_layered: bool,
    /// `None` until `set_medium`: a data-free type's call sets null.
    pub(crate) medium: Option<u64>,
    pub(crate) surface_data: u64,
    pub(crate) air: Air,
    /// The air of the scene's last update.
    pub(crate) air_shown: Option<Air>,
    pub(crate) air_cells: HeldCells,
    pub(crate) near_range: f32,
    pub(crate) ptlas: Ptlas,
    pub(crate) lights: crate::lights::LightKinds,
    /// Made at the scene's first update.
    pub(crate) cuts: Option<Cuts>,
    /// The blocks of its slots that may be awake, which the slots' tables in `cuts` have room for.
    pub(crate) awake: Awake,
    /// Skinned-copy entries.
    pub(crate) skinned: RangeAllocator,
    /// One past the highest skinned-copy entry in use.
    pub(crate) skinned_end: u32,
    /// The most sections of a skinned copy's mesh.
    pub(crate) skinned_sections: u32,
    /// A skinned copy was placed, or a group hung from a palette's joint. It stays once they are
    /// gone: each time they came back, views would run slower general pipelines until their own
    /// had compiled again.
    pub(crate) skinning: bool,
    skins: Vec<SkinRange>,
    /// Entry ranges and vertex arrays of removed skinned copies, freed once that frame has
    /// completed.
    pub(crate) skins_removed: Vec<(u64, u32, u32, Option<CopyArrays>)>,
    /// Made at the first update with skinned copies.
    pub(crate) skin_frame: Option<SkinFrame>,
    /// Each view history's last render of the scene, in the order the renders ran: the
    /// traversal tests what they saw, the tessellator's edge factors what last frame's first
    /// saw.
    pub(crate) seen_by: Vec<LastView>,
    /// The last frame that rendered the scene, and `seen_by` as it found it.
    seen_before: (u64, Vec<LastView>),
    /// Where each decal is listed, by `DecalId`; none for an id that holds no decal.
    pub(crate) decals: Vec<Option<Listing>>,
    /// Only decals that write emission can turn a non-emitting hit into a light.
    pub(crate) emission_decals: FxHashMap<DecalId, MaterialId>,
    /// The ids of the light and decal tables the scene handed out.
    pub(crate) light_ids: Ids,
    pub(crate) decal_ids: Ids,
    /// Placed partitions, by `PartitionId`.
    pub(crate) partitions: Vec<Option<crate::partition::PlacedPartition>>,
    /// The bin table and run list the frame's kernels read, each written whole when a decal
    /// has changed, and the slots and words they hold room for.
    pub(crate) decal_bins: Allocation<DecalBinGpu>,
    pub(crate) decal_refs: Allocation<u32>,
    /// Set when a decal changed since the bin table was last written.
    pub(crate) decals_changed: bool,
    pub(crate) decal_bin_slots: u32,
    pub(crate) decal_globals: u32,
    /// The domes, by `DomeId`; none for an id that holds no dome.
    pub(crate) domes: Vec<Option<Dome>>,
    pub(crate) dome_ids: Ids,
    /// The domes the frame's kernels read, packed and written whole when one has changed, and
    /// how many it holds.
    pub(crate) dome_table: Allocation<DomeGpu>,
    pub(crate) dome_count: u32,
    /// Set when a dome changed since the table was last written.
    pub(crate) domes_changed: bool,
    /// The traced producer entries' clusters in blocks for the emissive pass, which sums each
    /// block's power.
    pub(crate) emissive_blocks: ClusterBlocks<EmissiveBlock>,
    /// The last frame `update_scenes` updated the scene.
    pub(crate) last_update: u64,
    /// What the last update did, until its frame is submitted or lost.
    pub(crate) update: Option<Update>,
    /// Cooked pages placed in the scene.
    pub(crate) pages: Vec<PagePlacement>,
    /// The first slot, count and index of each of `pages`. Pages without copies share a range.
    page_at: BTreeSet<(u32, u32, usize)>,
    /// Pages removed in a frame, freed once that frame has completed.
    pub(crate) pages_removed: Vec<(u64, PagePlacement)>,
    pub(crate) skinned_pages: Vec<SkinnedPage>,
    /// A page has come to `pages` or `skinned_pages`, or gone from them, since the wanted pages
    /// were last gathered.
    pub(crate) pages_changed: bool,
    /// Animated pages, which a kernel poses every frame.
    pub(crate) page_motions: Vec<PageMotion>,
    /// Groups removed in a frame, whose memory that frame's records may still write.
    pub(crate) groups_removed: Vec<(u64, Group)>,
    /// Entries of skinned pages' material sets by the frames that removed them, freed once
    /// those have completed.
    pub(crate) skinned_sets_removed: Vec<(u64, (u32, u32))>,
}

/// What an update of a scene in a frame not submitted yet did on the CPU. The frame's first
/// submit ends what the update recorded ([`SceneCpu::submitted`]); a frame lost before it leaves
/// the GPU's scene as it was, and so the CPU's ([`SceneCpu::lost`]).
pub(crate) struct Update {
    /// The entries of `pending_foci` it took: the frame may add others after it.
    pub(crate) foci: usize,
    /// The groups it did anything for, as they were before.
    pub(crate) groups: Vec<TurnedGroup>,
    /// The pages it expanded.
    pub(crate) pages: Vec<u32>,
    /// These as they were before it, the foci where it took others.
    pub(crate) focused: Option<Vec<FocusPoint>>,
    origin_cell: IVec3,
    air: Air,
}

/// What an update changes of group `id`, as it was before.
pub(crate) struct TurnedGroup {
    id: u32,
    /// How many buffers it had.
    buffers: usize,
    order: BufferOrder,
    anew: bool,
}

impl SceneCpu {
    /// Opens a frame's update.
    pub(crate) fn begin_update(&mut self) {
        self.update = Some(Update {
            foci: 0,
            groups: Vec::new(),
            pages: Vec::new(),
            focused: None,
            origin_cell: self.origin_cell,
            air: self.air,
        });
    }

    /// Whether an expected view may see anything, also since it hasn't rendered the scene lately.
    pub(crate) fn expects_all(&self) -> bool {
        self.expected
            .iter()
            .any(|e| e.all || !self.seen_by.iter().any(|s| s.history == e.history))
    }

    /// Whether no view saw some skinned copy or posed groom, in the last update the GPU answered.
    pub(crate) fn unseen(&self) -> bool {
        (self.skinned_end > 0 && self.skin_frame.as_ref().is_some_and(|s| s.unseen > 0))
            || self.producers.iter().flatten().any(|p| p.rest.unseen > 0)
    }

    /// Keeps `seen_by` as `frame` finds it, before its first render of the scene.
    pub(crate) fn begin_seen(&mut self, frame: u64) {
        if self.seen_before.0 != frame {
            self.seen_before.0 = frame;
            self.seen_before.1.clone_from(&self.seen_by);
        }
    }

    /// Ends the work of its update in `frame`, whose list was submitted.
    fn submitted(&mut self, frame: u64) {
        let Some(update) = self.update.take() else {
            return;
        };
        self.last_update = frame;
        self.records.clear();
        self.pending_foci.drain(..update.foci);
        // One update may give every copy new entries, the next ones none.
        self.entry_jobs = Vec::new();
        self.placed.submitted();
        for turned in update.groups {
            if let Some(g) = self.groups.get_mut(TransformGroupId(turned.id)) {
                g.submitted();
            }
        }
        self.groups.submitted();
        for page in update.pages {
            self.pages[page as usize].expanded = true;
        }
        self.air_shown = Some(self.air);
        self.decals_changed = false;
        self.domes_changed = false;
        for p in self.producers.iter_mut().flatten() {
            p.updated = true;
            p.rest.submitted();
        }
        self.ptlas.submitted(frame);
        if let Some(cuts) = &mut self.cuts {
            cuts.submitted();
        }
    }

    /// Takes back what `frame`, the scene's `clock`th, did beside its writes, which stay for the
    /// next update: its last list was never submitted.
    pub(crate) fn lost(&mut self, frame: u64, clock: u64) {
        self.pending_foci.retain(|&(_, added, _)| added != clock);
        self.hits.lost(frame);
        if self.seen_before.0 == frame {
            std::mem::swap(&mut self.seen_by, &mut self.seen_before.1);
        }
        let Some(update) = self.update.take() else {
            return;
        };
        self.awake.lost(frame);
        for turned in update.groups {
            if let Some(g) = self.groups.get_mut(TransformGroupId(turned.id)) {
                // What fills one it made was lost too.
                g.buffers.truncate(turned.buffers);
                g.order = turned.order;
                g.anew = turned.anew;
            }
        }
        if let Some(foci) = update.focused {
            self.foci = foci;
        }
        self.origin_cell = update.origin_cell;
        // The wind is the writers'.
        let wind = std::mem::replace(&mut self.air, update.air).wind;
        self.air.wind = wind;
    }
}

/// A view that renders a scene from the update of frame `clock` or the one after on.
#[derive(Clone, Copy)]
pub(crate) struct Expected {
    pub(crate) clock: u64,
    pub(crate) history: ViewHistoryId,
    /// [`camera_constants`](crate::view::camera_constants) of the view.
    pub(crate) camera: ViewConstants,
    /// Its camera in the update before this one's, where it was expected then.
    pub(crate) before: Option<ViewConstants>,
    /// It may see anything: it cuts to another place, or gathers a reference.
    pub(crate) all: bool,
}

impl Expected {
    /// Whether the view's frustum takes in `sphere`, which it didn't hold whole before.
    pub(crate) fn turns_to(&self, sphere: &GroomSeenGpu) -> bool {
        let holds = |v: &ViewConstants, side: f32| {
            let [x, y, z, cell_log2] = v.eye_cell;
            let cells = IVec3::from(sphere.cell) - IVec3::new(x, y, z);
            let eye = Vec4::from(v.eye_offset).truncate();
            let at = cells.as_vec3() * (cell_log2 as f32).exp2() + Vec3::from(sphere.center) - eye;
            let rotation = v.view_from_world_rotation.map(Vec4::from);
            let at = Vec3::from(rotation.map(|r| r.truncate().dot(at))).extend(1.0);
            let [x, y, z, w] = v.clip_from_view_jittered.map(Vec4::from);
            [w + x, w - x, w + y, w - y, w - z]
                .iter()
                .all(|q| q.dot(at) >= -side * sphere.radius * q.truncate().length())
        };
        sphere.radius > 0.0
            && holds(&self.camera, 1.0)
            && !self.before.is_some_and(|v| holds(&v, -1.0))
    }
}

/// A view of a scene: its history, the frame and its constants.
#[derive(Clone, Copy)]
pub(crate) struct LastView {
    pub(crate) history: ViewHistoryId,
    pub(crate) frame: u64,
    pub(crate) constants: ViewConstants,
}

pub(crate) struct Scene {
    pub(crate) desc: SceneDesc,
    pub(crate) tables: Tables,
    pub(crate) cpu: Mutex<SceneCpu>,
    /// Set while a writer for this scene is alive.
    pub(crate) writing: AtomicBool,
}

/// The ids a scene hands out of one of its tables, lowest free first: the PTLAS takes a proxy
/// instance for every light id up to the highest, so ids stay compact.
#[derive(Default)]
pub(crate) struct Ids {
    /// By id, whether it is handed out.
    held: Vec<bool>,
    /// Ids below `held.len()` free to hand out.
    free: BTreeSet<u32>,
    /// Ids removed in a frame, free once that frame has completed.
    removed: Vec<(u64, u32)>,
}

/// A table of `name` for `needed` entries where `held` has room for fewer, grown as [`grow`]
/// says, which a record writes whole.
fn larger<T>(
    device: &Device,
    held: &Allocation<T>,
    needed: usize,
    name: &'static str,
) -> Result<Option<Allocation<T>>> {
    // The scatter counts the words of the record that writes the table whole in 32 bits.
    let limit = u32::MAX / words(size_of::<T>());
    let room = (held.size() / size_of::<T>() as u64) as u32;
    let more = (needed as u64).saturating_sub(u64::from(room));
    if more == 0 {
        return Ok(None);
    }
    let more = u32::try_from(more).unwrap_or(u32::MAX);
    let (_, table) = grow(name, room, more, limit, |n| {
        Ok(scene_malloc(
            device,
            MemoryPriority::Normal,
            u64::from(n),
            name,
        )?)
    })?;
    Ok(Some(table))
}

impl Ids {
    /// The id handed out next.
    fn next(&self) -> u32 {
        self.free.first().copied().unwrap_or(self.held.len() as u32)
    }

    /// Hands out `id`, which [`Self::next`] named.
    fn take(&mut self, id: u32) {
        if id as usize == self.held.len() {
            self.held.push(true);
        } else {
            self.free.remove(&id);
            self.held[id as usize] = true;
        }
    }

    fn holds(&self, id: u32) -> bool {
        self.held.get(id as usize).is_some_and(|&h| h)
    }

    /// Takes back `id`, removed in `frame`.
    fn remove(&mut self, id: u32, frame: u64) {
        self.held[id as usize] = false;
        self.removed.push((frame, id));
    }

    /// Frees the ids removed in frames at or before `completed`.
    pub(crate) fn retire(&mut self, completed: u64) {
        let free = &mut self.free;
        self.removed.retain(|&(frame, id)| {
            let done = frame <= completed;
            if done {
                free.insert(id);
            }
            !done
        });
    }
}

/// 32-bit words in `bytes`.
fn words(bytes: usize) -> u32 {
    (bytes / 4) as u32
}

impl SceneCpu {
    /// Frees the lists of `table` that no copy has shown a model of since a frame at or before
    /// `completed`, as `frame` begins.
    pub(crate) fn retire_choices(&mut self, table: &Table<ModelId>, frame: u64, completed: u64) {
        self.choices.retain(|&first, list| {
            if self.copies.held.contains((Shown::OneOf(first), false)) {
                list.unused = None;
                return true;
            }
            let unused = *list.unused.get_or_insert(frame);
            if unused <= completed {
                table.free(first, list.models.len() as u32);
            }
            unused > completed
        });
    }

    /// The runs of slots whose copies placed by hand share an entry of `placed` and may show a model
    /// `which` takes, in order, each with that entry.
    fn slots_showing(
        &self,
        which: impl Fn(ModelId) -> bool,
    ) -> impl Iterator<Item = (InstanceRange, u32)> {
        let shows = |shown: &Shown| shown.models(&self.choices).iter().any(|&m| which(m));
        let shown = self.copies.held.keys().map(|(shown, _)| shown);
        let shown: FxHashSet<Shown> = shown.filter(shows).collect();
        let holds = if shown.is_empty() {
            &[]
        } else {
            &self.slot_holds[..]
        };
        holds
            .chunk_by(|a, b| a.placed == b.placed)
            .scan(0, |end, run| {
                let (first, count) = (*end, run.len() as u32);
                *end += count;
                Some((InstanceRange { first, count }, run[0].placed))
            })
            .filter(move |&(_, placed)| shown.contains(&self.placed.get(placed).shown))
    }

    /// The slots of the copies of `model` that may hold runs as `of` says, and of the pages with
    /// such a prototype, each with the group that places it, in order.
    fn copies_with_runs(&self, model: ModelId, of: &ModelCpu) -> Vec<(u32, u32)> {
        let mut slots: Vec<(u32, u32)> = Vec::new();
        let mut add = |range: InstanceRange, group| {
            let range = range.first..range.first + range.count;
            slots.extend(range.map(|slot| (slot, group)));
        };
        for (range, placed) in self.slots_showing(|m| m == model) {
            let placed = self.placed.get(placed);
            if of.holds_runs(placed.posed()) {
                add(range, placed.groups()[0]);
            }
        }
        let with_runs = |&placed: &u32| {
            let placed = self.placed.get(placed);
            placed.model() == Some(model) && of.holds_runs(placed.posed())
        };
        for p in self.pages.iter().filter(|p| p.placed.iter().any(with_runs)) {
            add(p.range, p.group.0);
        }
        slots.sort_unstable();
        slots
    }

    /// Tells the zone tree where group `group` places the copies of slots `first..first + count`,
    /// where the CPU knows.
    fn bound_zone(&mut self, first: u32, count: u32, group: u32) {
        let g = self.groups.get(TransformGroupId(group));
        if let Some((anchor, (lo, hi))) = g.and_then(|g| Some((g.anchor, g.extent?))) {
            let bounds = (anchor.offset + lo, anchor.offset + hi);
            self.ptlas.bound_zone(first, count, anchor.cell, bounds);
        }
    }

    /// Counts `n` new copies of `model` hiding the sections of `mask`.
    fn hold_mask(&mut self, model: Option<ModelId>, mask: u16, n: u32) {
        if let Some(model) = model.filter(|_| mask != 0) {
            self.masks_changed |= self.masks.hold((model, mask), n);
        }
    }

    /// Counts `n` copies of `model` hiding the sections of `mask` removed or turned to another.
    fn leave_mask(&mut self, model: Option<ModelId>, mask: u16, n: u32) {
        if let Some(model) = model.filter(|_| mask != 0) {
            self.masks_changed |= self.masks.leave((model, mask), n);
        }
    }

    /// Whether a copy hides sections ([`SceneFeatures::SECTION_MASKS`]), as the mounts last
    /// counted.
    pub(crate) fn hides_sections(&self) -> bool {
        !self.masks_counted.is_empty()
    }

    /// The section masks copies name that the mounts have not counted for the scene, and those
    /// they counted that no copy names any more; the mounts count them so from now on.
    pub(crate) fn take_mask_changes(&mut self) -> (Vec<MaskKey>, Vec<MaskKey>) {
        if !std::mem::take(&mut self.masks_changed) {
            return (Vec::new(), Vec::new());
        }
        let added = (self.masks.keys())
            .filter(|k| !self.masks_counted.contains(k))
            .collect();
        let gone = (self.masks_counted.iter())
            .filter(|k| !self.masks.contains(**k))
            .copied()
            .collect();
        self.masks_counted = self.masks.keys().collect();
        (added, gone)
    }

    /// The most the scene's copies ask of its work lists in a frame. A copy of a model with a
    /// chain asks what two of its steps do, and one that shows one of several models what the
    /// most demanding of them does.
    pub(crate) fn work(
        &mut self,
        models: &[ModelCpu],
        chains: &BTreeMap<ModelId, Vec<ModelId>>,
    ) -> Work {
        let choices = &self.choices;
        self.copies.work(|(shown, posed)| {
            let mut most = CopyWork::default();
            let (mut casts, mut opaque_casts, mut runs) = (false, false, false);
            for model in shown.models(choices) {
                let own = &models[model.0 as usize];
                let mut steps = [own.work; 1 + crate::scenes::MAX_CHAIN];
                let mut n = 1;
                // A copy holds a caster entry for the step of its chain it traces.
                casts |= own.casts;
                opaque_casts |= own.opaque_casts;
                runs |= own.holds_runs(posed);
                for step in chains.get(model).into_iter().flatten() {
                    let step = &models[step.0 as usize];
                    steps[n] = step.work;
                    casts |= step.casts;
                    opaque_casts |= step.opaque_casts;
                    n += 1;
                }
                most = most.or(CopyWork::fading(&steps[..n]));
            }
            Work {
                caster_copies: casts.into(),
                opaque_caster_copies: opaque_casts.into(),
                run_copies: runs.into(),
                ..Work::of_copy(most)
            }
        })
    }

    /// A chain or the models that are live have changed, so what the copies ask has too.
    pub(crate) fn models_changed(&mut self) {
        self.copies.recount();
    }

    /// Gives the bin table and run list room for `bins`, each grown as [`grown`] says when it
    /// holds too little, before the frame records anything that reads them. Fails past the
    /// words one record writes or without device memory, leaving both as they were.
    pub(crate) fn fit_decal_bins(&mut self, device: &Device, bins: &Bins) -> Result<()> {
        let bin_table = larger(device, &self.decal_bins, bins.slots.len(), "decal bins")?;
        let run_list = larger(device, &self.decal_refs, bins.refs.len(), "decal runs")?;
        if let Some(table) = bin_table {
            self.decal_bins = table;
        }
        if let Some(list) = run_list {
            self.decal_refs = list;
        }
        Ok(())
    }

    /// Gives the dome table room for `domes` records, as [`Self::fit_decal_bins`] does the
    /// bins.
    pub(crate) fn fit_domes(&mut self, device: &Device, domes: usize) -> Result<()> {
        if let Some(table) = larger(device, &self.dome_table, domes, "domes")? {
            self.dome_table = table;
        }
        Ok(())
    }

    /// The most blocks' room that the instance slots the scene's tables hold can take.
    pub(crate) fn most_room(&self) -> u32 {
        most_room(self.slot_capacity())
    }

    /// Whether the tables of the awake blocks, once the scene has them, have room for every block
    /// that can be awake and `more`.
    fn awake_fits(&self, more: u32) -> bool {
        let total = self.most_room();
        (self.cuts.as_ref()).is_none_or(|cuts| self.awake.fits(cuts.blocks(), total, more))
    }

    /// As [`Awake::fit`], once the scene has the tables of the awake blocks.
    fn fit_awake(&mut self, device: &Device, more: u32) -> Result<Option<Error>> {
        let total = self.most_room();
        let Some(cuts) = &mut self.cuts else {
            return Ok(None);
        };
        let held = cuts.blocks();
        let ptlas = &mut self.ptlas;
        self.awake.fit(held, total, more, |blocks| {
            let list = ptlas.list_room(device, blocks)?;
            cuts.fit_blocks(device, blocks)?;
            if let Some(room) = list {
                ptlas.take_list(device, room);
            }
            Ok(())
        })
    }

    /// Gives the tables of the awake blocks the room that `frame` wants, and has the pages whose
    /// records have landed write their copies where the blocks these wake find room; the others
    /// wait. Returns what found no device memory, which is asked for again once `period` frames
    /// have passed.
    pub(crate) fn wake_landed(
        &mut self,
        device: &Device,
        frame: u64,
        period: u64,
    ) -> Result<Option<Error>> {
        let landed: Vec<usize> = (self.pages.iter().enumerate())
            .filter(|(_, p)| !p.expanded && self.groups.page_records(p.group) != 0)
            .map(|(i, _)| i)
            .collect();
        let mut short = None;
        if frame >= self.awake.retry || !self.awake_fits(0) {
            let mut more = landed.iter().map(|&i| self.pages[i].woken).sum();
            loop {
                match self.fit_awake(device, more) {
                    Ok(lacked) => {
                        short = short.or(lacked);
                        break;
                    }
                    // The copies written already cannot wait.
                    Err(e) if e.is_out_of_memory() && more > 0 => {
                        short.get_or_insert(e);
                        more /= 2;
                    }
                    Err(e) => return Err(e),
                }
            }
            if short.is_some() {
                self.awake.retry = frame + period;
            }
        }
        for i in landed {
            let woken = self.pages[i].woken;
            let fits = self.awake_fits(woken);
            self.pages[i].waits = !fits;
            if fits {
                self.awake.land(frame, woken);
            }
        }
        Ok(short)
    }

    /// Instance slots the scene's tables hold room for.
    pub(crate) fn slot_capacity(&self) -> u32 {
        self.slot_holds.len() as u32
    }

    /// Counts `delta` more producer entries, pages or hung groups reading each group of
    /// `groups`; 0 names none.
    fn count_users(&mut self, groups: impl IntoIterator<Item = u32>, delta: i32) {
        for id in groups {
            if let Some(g) = self.groups.get_mut(TransformGroupId(id)) {
                g.users = g.users.checked_add_signed(delta).expect("counted users");
            }
        }
    }

    /// Notes that the copies in slots `first..first + n` read `groups`; 0 names none.
    fn hold_slots(&mut self, groups: [u32; 2], first: u32, n: u32) {
        if n == 0 {
            return;
        }
        for id in groups {
            if let Some(g) = self.groups.get_mut(TransformGroupId(id)) {
                g.slots.insert(first, n);
            }
        }
    }

    /// The pixels per radian of each focus, or before the first focus the detail the work
    /// lists are sized for.
    pub(crate) fn detail(&self) -> impl Iterator<Item = f32> + '_ {
        let default = self.foci.is_empty().then_some(DEFAULT_PIXELS_PER_RADIAN);
        self.foci.iter().map(|f| f.pixels_per_radian).chain(default)
    }

    /// The largest of [`Self::detail`].
    pub(crate) fn pixels_per_radian(&self) -> f32 {
        self.detail().fold(0.0, f32::max)
    }

    /// Makes the focus table hold `foci` entries.
    pub(crate) fn fit_foci(&mut self, device: &Device, foci: usize) -> Result<()> {
        if let Some(table) = larger(device, &self.focus_table, foci, "foci")? {
            self.focus_table = table;
        }
        Ok(())
    }
}

impl Scene {
    /// The first of `count` consecutive free slots. Without a free run that long the slot
    /// tables grow as [`grow_large`] says. Fails past [`MAX_SLOTS`] or what a slot table or the
    /// device's PTLAS can hold, or without device memory for the grown tables, leaving them as they
    /// were.
    fn take_slots(&self, cpu: &mut SceneCpu, device: &Device, count: u32) -> Result<u32> {
        // A run of no slots takes none, and its start names no slot.
        if count == 0 {
            return Ok(0);
        }
        if let Some(first) = cpu.slots.alloc(count) {
            return Ok(first);
        }
        let held = cpu.slot_holds.len() as u32;
        let t = &self.tables;
        let limit = MAX_SLOTS
            .min(t.copies.limit())
            .min(t.slot_state.limit())
            .min(t.slot_ptlas.limit())
            .min(cpu.ptlas.slot_limit(device));
        let (slots, (copies, slot_state, slot_ptlas, blocks, partitions)) =
            grow_large("instance slots", held, count, limit, |slots| {
                Ok((
                    t.copies.room(device, slots)?,
                    t.slot_state.room(device, slots)?,
                    t.slot_ptlas.room(device, slots)?,
                    t.blocks.room(device, block_words(slots))?,
                    cpu.ptlas.slot_table.room(device, slots)?,
                ))
            })?;
        let records = &mut cpu.records;
        t.copies.grow_with(device, copies, slots, records);
        t.slot_state.grow_with(device, slot_state, slots, records);
        t.slot_ptlas.grow_with(device, slot_ptlas, slots, records);
        t.blocks
            .grow_with(device, blocks, block_words(slots), records);
        cpu.ptlas.grow_slots(device, partitions, slots, records);
        cpu.slot_holds.resize(slots as usize, SlotHold::FREE);
        cpu.awake.grow(most_room(held));
        cpu.slots.grow(held, slots);
        Ok(cpu
            .slots
            .alloc(count)
            .expect("the grown tables have a free run of `count`"))
    }

    /// As [`Self::take_slots`], for copies of `frame` that wake their blocks, for which the tables
    /// of the awake blocks take room.
    fn take_awake_slots(
        &self,
        cpu: &mut SceneCpu,
        device: &Device,
        count: u32,
        frame: u64,
    ) -> Result<u32> {
        let first = self.take_slots(cpu, device, count)?;
        let blocks = cpu.awake.blocks(frame, InstanceRange { first, count });
        if !cpu.awake_fits(blocks) {
            (cpu.fit_awake(device, blocks)).inspect_err(|_| cpu.slots.free(first, count))?;
        }
        Ok(first)
    }

    /// The id a new group takes and, where the group table holds no entry for it, the
    /// memory of a table that does, grown as [`grown`] says. Fails past what the table can hold
    /// or without device memory, changing nothing.
    fn group_room(&self, cpu: &mut SceneCpu, device: &Device) -> Result<GroupRoom> {
        let id = cpu.groups.free();
        let groups = &self.tables.groups;
        let held = groups.capacity();
        let (capacity, table) = if id < held {
            (held, None)
        } else {
            let room = |n| groups.room(device, n);
            grow("transform groups", held, 1, groups.limit(), room)?
        };
        Ok(GroupRoom {
            id,
            table,
            capacity,
        })
    }

    /// Puts `group` at the id of `room`.
    fn put_group(&self, cpu: &mut SceneCpu, room: GroupRoom, group: Group) {
        self.tables.groups.grow(room.table, room.capacity);
        cpu.skinning |= group.frame.is_some();
        cpu.count_users(group.frame.map(|f| f.palette.0), 1);
        cpu.groups.put(room.id, group);
    }

    /// Gives the consumer's material sets every entry below `end`, growing the table as
    /// [`grown`] says. Fails for an entry past the $2^{31}$ a base names, or without device memory.
    fn reserve_material_sets(&self, device: &Device, end: u64) -> Result<()> {
        let sets = &self.tables.material_sets;
        let held = sets.capacity();
        if end <= u64::from(held) {
            return Ok(());
        }
        let limit = PAGE_MATERIAL_SET;
        let more = u32::try_from(end - u64::from(held)).unwrap_or(u32::MAX);
        let (entries, room) = grow("material sets", held, more, limit, |n| sets.room(device, n))?;
        sets.grow(room, entries);
        Ok(())
    }

    /// The first of `count` consecutive free skinned-copy entries, which the device's PTLAS
    /// takes in its global partition beside what else is in use: a skinned copy traces from
    /// there and may hold a far instance beside it. Without a free run that long the skinned
    /// tables grow as [`grown`] says. Fails past the device's PTLAS or what a table can hold,
    /// or without device memory for the grown tables and the frame's skinning, leaving the
    /// tables as they were.
    fn take_skinned(&self, cpu: &mut SceneCpu, device: &Device, count: u32) -> Result<u32> {
        // A run of no entries takes none, and its start names no entry.
        if count == 0 {
            return Ok(0);
        }
        cpu.ptlas.hold_skinned(device, count)?;
        let taken = self.skinned_entries(cpu, device, count);
        if taken.is_err() {
            cpu.ptlas.release_skinned(count);
        }
        taken
    }

    /// [`Self::take_skinned`] once the PTLAS counts the entries.
    fn skinned_entries(&self, cpu: &mut SceneCpu, device: &Device, count: u32) -> Result<u32> {
        if let Some(first) = cpu.skinned.alloc(count) {
            return Ok(first);
        }
        let t = &self.tables;
        let held = t.skinned.capacity();
        let limit = t.skinned.limit().min(t.skin_state.limit());
        let (entries, (skinned, skin_state)) =
            grow("skinned copies", held, count, limit, |entries| {
                let skinned = t.skinned.room(device, entries)?;
                let skin_state = t.skin_state.room(device, entries)?;
                // No frame has recorded its skinning while the scene is written.
                if let Some(frame) = &mut cpu.skin_frame {
                    frame.follow_copies(device, entries)?;
                }
                Ok((skinned, skin_state))
            })?;
        t.skinned.grow(skinned, entries);
        t.skin_state.grow(skin_state, entries);
        cpu.skinned.grow(held, entries);
        Ok(cpu
            .skinned
            .alloc(count)
            .expect("the grown tables have a free run of `count`"))
    }

    /// The first of `rows.len()` runs taken for a row whose runs serve `rows`, written in the
    /// frame's update with sequence `seq`. Fails, taking none, past what the runs can hold or
    /// without memory.
    fn take_runs(
        &self,
        cpu: &mut SceneCpu,
        device: &Device,
        window: &UploadWindow,
        seq: u64,
        rows: &[RunGpu],
    ) -> Result<u32> {
        let n = rows.len() as u32;
        let (src, out) = window.slice::<RunGpu>(device, n)?;
        let first = self.tables.runs.alloc(device, n)?;
        out.copy_from_slice(rows);
        cpu.records
            .push(Record::values(seq, self.tables.runs.entry(first), src, n));
        cpu.hits.note(first, n);
        Ok(first)
    }

    /// Gives back `count` runs from `first`, which serve nothing from the frame's update on.
    fn free_runs(&self, cpu: &mut SceneCpu, seq: u64, first: u32, count: u32) {
        if count == 0 {
            return;
        }
        let at = self.tables.runs.entry(first).address().0;
        cpu.records
            .push(Record::fill(seq, at, count * words(size_of::<RunGpu>()), 0));
        self.tables.runs.free(first, count);
        cpu.hits.note(first, count);
    }

    /// One more hold on the set row of `key`, over `sections` sections of a model whose
    /// own row is `model`, which takes its runs the first time: its first run.
    #[allow(clippy::too_many_arguments)]
    fn hold_set_row(
        &self,
        cpu: &mut SceneCpu,
        device: &Device,
        window: &UploadWindow,
        seq: u64,
        key: SetKey,
        sections: u32,
        model: &ModelRow,
        materials: &MaterialTable,
    ) -> Result<u32> {
        if let Some(row) = cpu.set_rows.get_mut(&key) {
            row.refs += 1;
            return Ok(row.first);
        }
        let (_, base, set) = key;
        let (kind, base) = if base & PAGE_MATERIAL_SET != 0 {
            (ROW_PAGE, base & !PAGE_MATERIAL_SET)
        } else {
            (ROW_SET, base)
        };
        let at = base + u32::from(set) * sections;
        let rows: Vec<RunGpu> = (model.runs.iter())
            .map(|r| RunGpu {
                source: at + r.section,
                word: kind | copy_word(*r),
            })
            .collect();
        let first = self.take_runs(cpu, device, window, seq, &rows)?;
        // A consumer writes its sets when it likes, so nothing here knows what one holds; a
        // page's set holds what its pack gave it.
        let glass = model.runs.iter().any(|r| {
            SurfaceClass::from_flags(r.cooked) == Some(SurfaceClass::Dielectric)
                && (kind == ROW_SET
                    || !materials.bounds_interior(cpu.page_sets[(at + r.section) as usize]))
        });
        cpu.glass_rows += u32::from(glass);
        cpu.set_rows.insert(
            key,
            SetRow {
                first,
                count: rows.len() as u32,
                sections,
                refs: 1,
                glass,
            },
        );
        Ok(first)
    }

    /// Counts `count` copies of entry `placed` of `SceneCpu::placed` gone in `frame`. The last gives up
    /// the set row they show.
    fn leave_placed(&self, cpu: &mut SceneCpu, seq: u64, placed: u32, count: u32, frame: u64) {
        let gone = cpu.placed.leave(placed, count, frame);
        if let Some(key) = gone.and_then(|p| p.row()) {
            self.release_set_row(cpu, seq, key);
        }
    }

    /// Drops a hold on the set row of `key`; the last frees its runs.
    fn release_set_row(&self, cpu: &mut SceneCpu, seq: u64, key: SetKey) {
        let row = cpu.set_rows.get_mut(&key).expect("a held set row");
        row.refs -= 1;
        if row.refs == 0 {
            let (first, count) = (row.first, row.count);
            cpu.glass_rows -= u32::from(row.glass);
            cpu.set_rows.remove(&key);
            self.free_runs(cpu, seq, first, count);
        }
    }

    /// Logs the set rows that read entries `first..first + count` of the consumer's material
    /// sets, which a write changed.
    fn note_material_sets(cpu: &mut SceneCpu, first: u32, count: u32) {
        let end = u64::from(first) + u64::from(count);
        let rows: Vec<(u32, u32)> = cpu
            .set_rows
            .iter()
            .filter(|((_, base, set), row)| {
                let at = u64::from(*base) + u64::from(*set) * u64::from(row.sections);
                base & PAGE_MATERIAL_SET == 0
                    && at < end
                    && u64::from(first) < at + u64::from(row.sections)
            })
            .map(|(_, row)| (row.first, row.count))
            .collect();
        for (first, count) in rows {
            cpu.hits.note(first, count);
        }
    }

    /// Gives every model of `mounts.rows` its own row of runs and takes them from the models it
    /// no longer holds, where those changed since the scene last looked, with records in the
    /// order of `seq`.
    pub(crate) fn sync_model_rows(
        &self,
        cpu: &mut SceneCpu,
        device: &Device,
        window: &UploadWindow,
        seq: &AtomicU64,
        mounts: &Mounts,
    ) -> Result<()> {
        let next = || seq.fetch_add(1, Ordering::Relaxed);
        if cpu.rows_epoch == mounts.rows_epoch {
            return Ok(());
        }
        self.tables
            .model_runs
            .reserve(device, mounts.models.capacity())?;
        let gone: Vec<u32> = cpu
            .model_rows
            .iter()
            .filter(|(m, r)| {
                mounts
                    .rows
                    .get(&ModelId(**m))
                    .is_none_or(|row| row.made != r.made)
            })
            .map(|(&m, _)| m)
            .collect();
        for m in gone {
            let r = cpu.model_rows.remove(&m).expect("listed above");
            self.free_runs(cpu, next(), r.first, r.count);
        }
        for (model, row) in &mounts.rows {
            if cpu.model_rows.contains_key(&model.0) {
                continue;
            }
            let rows: Vec<RunGpu> = (row.runs.iter())
                .map(|r| RunGpu {
                    source: row.materials + r.section,
                    word: ROW_MODEL | copy_word(*r),
                })
                .collect();
            let first = self.take_runs(cpu, device, window, next(), &rows)?;
            let src = window.put(device, &first)?;
            cpu.records.push(Record::values(
                next(),
                self.tables.model_runs.entry(model.0),
                src,
                1,
            ));
            cpu.model_rows.insert(
                model.0,
                ModelRows {
                    first,
                    count: rows.len() as u32,
                    made: row.made,
                },
            );
        }
        cpu.rows_epoch = mounts.rows_epoch;
        Ok(())
    }

    /// Gives back `count` skinned-copy entries from `first`, which the PTLAS counts no more.
    pub(crate) fn free_skinned(&self, cpu: &mut SceneCpu, first: u32, count: u32) {
        cpu.skinned.free(first, count);
        cpu.skinned_end = cpu.skinned.end(self.tables.skinned.capacity());
        cpu.ptlas.release_skinned(count);
    }

    /// Moves the scene's tables that grew since its last update: see [`Column::land`].
    pub(crate) fn land(&self, cpu: &SceneCpu, to: &mut Landing<'_>) -> Result<()> {
        self.tables.copies.land(to)?;
        self.tables.placed.land(to)?;
        self.tables.slot_state.land(to)?;
        self.tables.slot_ptlas.land(to)?;
        self.tables.blocks.land(to)?;
        cpu.ptlas.land(to)?;
        cpu.cuts.as_ref().map_or(Ok(()), |c| c.land(to))?;
        self.tables.groups.land(to)?;
        self.tables.turned.land(to)?;
        self.tables.material_sets.land(to)?;
        self.tables.page_sets.land(to)?;
        self.tables.choices.land(to)?;
        self.tables.runs.land(to)?;
        self.tables.model_runs.land(to)?;
        self.tables.decals.land(to)?;
        self.tables.skinned.land(to)?;
        self.tables.skin_state.land(to)?;
        self.tables.proxies.land(to)?;
        self.tables.lights.land(to)?;
        self.tables.emissive.land(to)?;
        self.tables.emissive_lists.land(to)?;
        self.tables.producers.land(to)?;
        self.tables.batches.land(to)?;
        self.tables.patches.land(to)?;
        self.tables.tess_state.land(to)?;
        self.tables.producer_state.land(to)?;
        Ok(())
    }

    /// Ends the work of its update in `frame`, whose list was submitted.
    pub(crate) fn submitted(&mut self, frame: u64) {
        self.cpu.get_mut().unwrap().submitted(frame);
        self.tables.copies.submitted();
        self.tables.placed.submitted();
        self.tables.slot_state.submitted();
        self.tables.slot_ptlas.submitted();
        self.tables.blocks.submitted();
        self.tables.groups.submitted();
        self.tables.turned.submitted();
        self.tables.material_sets.submitted();
        self.tables.page_sets.submitted();
        self.tables.choices.submitted();
        self.tables.runs.submitted();
        self.tables.model_runs.submitted();
        self.tables.decals.submitted();
        self.tables.skinned.submitted();
        self.tables.skin_state.submitted();
        self.tables.proxies.submitted();
        self.tables.lights.submitted();
        self.tables.emissive.submitted();
        self.tables.emissive_lists.submitted();
        self.tables.producers.submitted();
        self.tables.batches.submitted();
        self.tables.patches.submitted();
        self.tables.tess_state.submitted();
        self.tables.producer_state.submitted();
    }

    /// What the root of the scene's next update says its light tables hold, and the root of
    /// its last once the frame's writes are over.
    pub(crate) fn light_tables(&self, cpu: &SceneCpu) -> LightTables {
        LightTables {
            lights: self.tables.lights.capacity(),
            entries: self.tables.emissive.capacity(),
            producers: self.tables.producers.capacity(),
            producer_clusters: cpu.producer_cluster_room,
            brightness_changes: cpu.lights.brightness.changes,
        }
    }

    /// Entry `entry` of the emissive list.
    fn emissive_entry(&self, entry: u32) -> GpuPtr<EmissiveGpu> {
        self.tables.emissive.entry(entry)
    }

    /// Empties group `id` and its record.
    fn clear_group(&self, cpu: &mut SceneCpu, frame: u64, id: TransformGroupId, seq: u64) {
        let group = cpu.groups.take(id);
        cpu.count_users(
            group.as_ref().and_then(|g| g.frame).map(|f| f.palette.0),
            -1,
        );
        cpu.groups_removed.extend(group.map(|g| (frame, g)));
        let at = self.tables.groups.gpu().offset(u64::from(id.0));
        let n = words(size_of::<GroupGpu>());
        cpu.records.push(Record::fill(seq, at.address().0, n, 0));
    }

    /// Ends what the slots of `range` hold, and leaves them with their owner, who still removes
    /// them.
    fn empty_slots(&self, cpu: &mut SceneCpu, range: InstanceRange, frame: u64, seq: u64) {
        let end = range.first + range.count;
        cpu.entry_jobs = std::mem::take(&mut cpu.entry_jobs)
            .into_iter()
            .flat_map(|r| {
                let last = r.first + r.count;
                [(r.first, last.min(range.first)), (r.first.max(end), last)]
            })
            .filter(|(first, end)| first < end)
            .map(|(first, end)| InstanceRange {
                first,
                count: end - first,
            })
            .collect();
        let n = range.count * words(size_of::<CopyGpu>());
        cpu.records
            .push(Record::fill(seq, self.copy_word(range.first, 0), n, 0));
        let mut entries: Vec<(u32, u32)> = Vec::new();
        let key = |r: InstanceRange, i| (r.first, r.count, i);
        let held = (cpu.page_at.range(key(range, 0)..=key(range, usize::MAX)))
            .next()
            .copied();
        if let Some(held) = held {
            let i = held.2;
            let p = cpu.pages.swap_remove(i);
            cpu.pages_changed = true;
            cpu.page_at.remove(&held);
            if let Some(moved) = cpu.pages.get(i) {
                cpu.page_at.remove(&key(moved.range, cpu.pages.len()));
                cpu.page_at.insert(key(moved.range, i));
            }
            for (&placed, e) in p.placed.iter().zip(&p.entries) {
                let alike = *cpu.placed.get(placed);
                cpu.copies.leave(alike.copy(), e.records);
                cpu.leave_mask(alike.model(), alike.page_mask(), 1);
                self.leave_placed(cpu, seq, placed, e.records, frame);
            }
            self.clear_group(cpu, frame, p.group, seq);
            cpu.count_users(p.poses.iter().copied(), -1);
            let n = page_entries(&p.entries);
            if n > 0 {
                entries.push((p.first_entry, n));
            }
            cpu.pages_removed.push((frame, p));
        }
        if let Some(i) = cpu.page_motions.iter().position(|m| m.range == range) {
            let m = cpu.page_motions.swap_remove(i);
            self.clear_group(cpu, frame, m.group, seq);
        }
        if let Some(i) = cpu.skinned_pages.iter().position(|p| p.range == range) {
            let p = cpu.skinned_pages.swap_remove(i);
            cpu.pages_changed = true;
            self.clear_group(cpu, frame, p.group, seq);
            cpu.skinned_sets_removed.push((frame, p.sets));
        }
        let mut i = 0;
        while i < cpu.skins.len() {
            let r = &mut cpu.skins[i];
            let (a, b) = (
                range.first.max(r.slots.first),
                end.min(r.slots.first + r.slots.count),
            );
            if a >= b {
                i += 1;
                continue;
            }
            let entry = r.entry + (a - r.slots.first);
            let n = b - a;
            r.live -= n;
            let at = self.tables.skinned.gpu().offset(u64::from(entry));
            let w = n * words(size_of::<SkinnedGpu>());
            cpu.records.push(Record::fill(seq, at.address().0, w, 0));
            let arrays = if r.live == 0 {
                Some(cpu.skins.swap_remove(i).arrays)
            } else {
                i += 1;
                None
            };
            cpu.skins_removed.push((frame, entry, n, arrays));
        }
        let slots = range.first as usize..end as usize;
        let holds = std::mem::take(&mut cpu.slot_holds);
        let mut gone: BTreeMap<u32, u32> = BTreeMap::new();
        let mut at = range.first;
        for run in holds[slots.clone()].chunk_by(|a, b| a.placed == b.placed) {
            let (first, count) = (at, run.len() as u32);
            at += count;
            let placed = run[0].placed;
            if placed == 0 {
                continue;
            }
            *gone.entry(placed).or_default() += count;
            let alike = *cpu.placed.get(placed);
            for hold in run {
                cpu.leave_mask(alike.model(), hold.mask, 1);
            }
            let (first, count) = alike.entries(first, count);
            match entries.last_mut() {
                Some((start, n)) if *start + *n == first => *n += count,
                _ if count > 0 => entries.push((first, count)),
                _ => {}
            }
        }
        cpu.slot_holds = holds;
        cpu.slot_holds[slots].fill(SlotHold::FREE);
        let mut left: BTreeSet<u32> = BTreeSet::new();
        for (placed, count) in gone {
            let alike = *cpu.placed.get(placed);
            left.extend(alike.groups());
            cpu.copies.leave(alike.copy(), count);
            self.leave_placed(cpu, seq, placed, count, frame);
        }
        for id in left {
            if let Some(g) = cpu.groups.get_mut(TransformGroupId(id)) {
                g.leave_slots(range.first, end);
            }
        }
        for (entry, count) in entries {
            let at = self.emissive_entry(entry).address().0;
            let n = count * words(size_of::<EmissiveGpu>());
            cpu.records.push(Record::fill(seq, at, n, 0));
            cpu.emissive_removed.push((frame, entry, count));
        }
    }

    /// Takes the emissive list ranges that give every copy placed by hand that may show `model`
    /// `stride` entries where it holds fewer, and every page a range for its prototypes' strides from
    /// `page_strides` where one is larger than the page holds, as a chain that grows the model's
    /// most emissive step asks. `page_strides` gives one per prototype, or `None` for a page
    /// the chain leaves alone. Fails, taking no range, past what the list can hold or without
    /// device memory for it.
    pub(crate) fn reserve_entries(
        &self,
        device: &Device,
        model: ModelId,
        stride: u32,
        page_strides: impl Fn(PageId) -> Option<Vec<u32>>,
        frame: u64,
    ) -> Result<EntryGrowth> {
        let cpu = &mut *self.cpu.lock().unwrap();
        let mut growth = EntryGrowth::default();
        match self.take_growth(cpu, device, model, stride, page_strides, &mut growth) {
            Ok(()) => Ok(growth),
            Err(e) => {
                Self::give_back_entries(cpu, growth, frame);
                Err(e)
            }
        }
    }

    /// Adds to `growth` what [`Self::reserve_entries`] takes, until something finds no room.
    fn take_growth(
        &self,
        cpu: &mut SceneCpu,
        device: &Device,
        model: ModelId,
        stride: u32,
        page_strides: impl Fn(PageId) -> Option<Vec<u32>>,
        growth: &mut EntryGrowth,
    ) -> Result<()> {
        let runs: Vec<(InstanceRange, u32)> = (cpu.slots_showing(|m| m == model))
            .filter(|&(_, p)| cpu.placed.get(p).record.emissive_count < stride)
            .collect();
        for (range, held) in runs {
            let entries = (range.count.checked_mul(stride)).ok_or_else(|| Error::Capacity {
                what: "emissive list entries",
                capacity: self.tables.emissive.limit(),
            })?;
            let entry = self.take_entries(cpu, device, entries)?;
            let mut placed = *cpu.placed.get(held);
            placed.take_entries(range.first, entry, stride);
            let held = (cpu.placed).add(device, &self.tables.placed, placed, range.count, true);
            let to = held.inspect_err(|_| cpu.emissive.free(entry, entries))?;
            if let Some(key) = placed.row() {
                cpu.set_rows.get_mut(&key).expect("a held set row").refs += 1;
            }
            growth.runs.push((range, to));
        }
        for i in 0..cpu.pages.len() {
            let p = &cpu.pages[i];
            let Some(strides) = page_strides(p.page) else {
                continue;
            };
            let mut grown = p.entries.clone();
            for (e, stride) in grown.iter_mut().zip(strides) {
                e.stride = e.stride.max(stride);
            }
            if grown != p.entries {
                let first = self.take_entries(cpu, device, page_entries(&grown))?;
                growth.pages.push((i, grown, first));
            }
        }
        Ok(())
    }

    /// Frees what a growth that is not applied took in `frame`.
    pub(crate) fn release_entries(&self, growth: EntryGrowth, frame: u64) {
        Self::give_back_entries(&mut self.cpu.lock().unwrap(), growth, frame);
    }

    fn give_back_entries(cpu: &mut SceneCpu, growth: EntryGrowth, frame: u64) {
        for (range, placed) in growth.runs {
            let (first, n) = (cpu.placed.get(placed)).entries(range.first, range.count);
            cpu.emissive.free(first, n);
            // The entry its copies still hold keeps the set row.
            let gone = cpu.placed.leave(placed, range.count, frame);
            if let Some(key) = gone.and_then(|p| p.row()) {
                cpu.set_rows.get_mut(&key).expect("a held set row").refs -= 1;
            }
        }
        for (_, entries, first) in growth.pages {
            cpu.emissive.free(first, page_entries(&entries));
        }
    }

    /// Makes room for [`Self::zone_copies`] of the copies of `model` that may hold runs as `of`
    /// says and of every page with such a prototype, so it cannot fail; gives those copies.
    pub(crate) fn reserve_zone_copies(
        &self,
        device: &Device,
        model: ModelId,
        of: &ModelCpu,
    ) -> Result<Vec<(u32, u32)>> {
        let cpu = &mut *self.cpu.lock().unwrap();
        let slots = cpu.copies_with_runs(model, of);
        cpu.ptlas
            .reserve_zone(device, slots.iter().map(|&(slot, _)| slot))?;
        Ok(slots)
    }

    /// Moves `slots`, the copies [`Self::reserve_zone_copies`] gave of a model that has come to
    /// hold runs, into the zone tree in `frame`.
    pub(crate) fn zone_copies(&self, slots: &[(u32, u32)], frame: u64, seq: &AtomicU64) {
        let cpu = &mut *self.cpu.lock().unwrap();
        let moved = cpu.ptlas.zone(slots.iter().map(|s| s.0), frame);
        for run in slots.chunk_by(|a, b| a.0 + 1 == b.0 && a.1 == b.1) {
            cpu.bound_zone(run[0].0, run.len() as u32, run[0].1);
        }
        let seq = seq.fetch_add(1, Ordering::Relaxed);
        for (first, n) in moved {
            let at = cpu.ptlas.slot_table.entry(first).address().0;
            cpu.records
                .push(Record::fill(seq, at, n, SlotHome::ZONE.word()));
        }
    }

    /// Moves the copies of a growth from [`reserve_entries`](Self::reserve_entries) to its
    /// ranges, whose entries the next update writes, or for a page whose records have not landed yet
    /// the one that writes its slots. The old ones are emptied and freed once this frame has
    /// completed.
    pub(crate) fn grow_entries(&self, growth: EntryGrowth, frame: u64, seq: &AtomicU64) {
        let cpu = &mut *self.cpu.lock().unwrap();
        let seq = seq.fetch_add(1, Ordering::Relaxed);
        let retire = |cpu: &mut SceneCpu, first: u32, count: u32| {
            if count == 0 {
                return;
            }
            let at = self.emissive_entry(first).address().0;
            cpu.records.push(Record::fill(
                seq,
                at,
                count * words(size_of::<EmissiveGpu>()),
                0,
            ));
            cpu.emissive_removed.push((frame, first, count));
        };
        for (range, to) in growth.runs {
            let slots = range.first..range.first + range.count;
            let from = cpu.slot_holds[range.first as usize].placed;
            let (first, n) = cpu.placed.get(from).entries(range.first, range.count);
            retire(cpu, first, n);
            self.leave_placed(cpu, seq, from, range.count, frame);
            for hold in &mut cpu.slot_holds[slots.start as usize..slots.end as usize] {
                hold.placed = to;
            }
            cpu.records.push(Record {
                seq,
                dst: self.copy_word(range.first, std::mem::offset_of!(CopyGpu, placed)),
                count: range.count,
                stride: words(size_of::<CopyGpu>()),
                op: Op::Fill(to),
            });
            cpu.entry_jobs.push(range);
        }
        for (i, entries, first) in growth.pages {
            let p = &mut cpu.pages[i];
            let (range, expanded) = (p.range, p.expanded);
            let layout = PagePlacement::entry_layout(first, &entries);
            for (&placed, (first, each)) in p.placed.iter().zip(layout) {
                cpu.placed.move_entries(placed, first, each);
            }
            let old = std::mem::replace(&mut p.entries, entries);
            let from = std::mem::replace(&mut p.first_entry, first);
            retire(cpu, from, page_entries(&old));
            if expanded {
                cpu.entry_jobs.push(range);
            }
        }
    }

    /// The address `byte` bytes into the record of slot `slot`'s copy.
    fn copy_word(&self, slot: u32, byte: usize) -> u64 {
        self.tables.copies.entry(slot).address().0 + byte as u64
    }

    /// Zeroes light `id` from the frame of `seq` on; its holder keeps the id.
    pub(crate) fn empty_light(&self, cpu: &mut SceneCpu, id: LightId, seq: u64) {
        let at = self.tables.lights.entry(id.0).address().0;
        cpu.records
            .push(Record::fill(seq, at, words(size_of::<LightGpu>()), 0));
        cpu.lights.set(id.0, None);
        cpu.ptlas.set_light(id.0, false);
    }

    /// Zeroes decal `id` from the frame of `seq` on; its holder keeps the id.
    pub(crate) fn empty_decal(&self, cpu: &mut SceneCpu, id: DecalId, seq: u64) {
        let at = self.tables.decals.entry(id.0).address().0;
        cpu.records
            .push(Record::fill(seq, at, words(size_of::<DecalGpu>()), 0));
        cpu.decals[id.0 as usize] = None;
        cpu.emission_decals.remove(&id);
        cpu.decals_changed = true;
    }

    /// Empties what names mount `m`, which is about to go: every decal of one of its
    /// `materials`, every dome whose map is one of its `textures`, every producer entry of one of its
    /// `splats`, and the lights, decals, domes and splats of the partitions placed from its layouts.
    /// Entries end as `frame` does. Their holders keep the ids of the rest.
    pub(crate) fn empty_mount(
        &self,
        m: MountId,
        materials: &FxHashSet<u32>,
        textures: &FxHashSet<u32>,
        splats: &[Arc<SplatField>],
        frame: u64,
        seq: &AtomicU64,
    ) {
        let cpu = &mut *self.cpu.lock().unwrap();
        let mut lights = Vec::new();
        let shows = |p: &Option<Producer>| {
            let field = p.as_ref().and_then(|p| p.splats.as_ref());
            field.is_some_and(|f| splats.iter().any(|s| Arc::ptr_eq(s, f)))
        };
        let shown = (0..).zip(&cpu.producers).filter(|(_, p)| shows(p));
        let mut fields: BTreeSet<u32> = shown.map(|(i, _)| i).collect();
        let mut held = FxHashSet::default();
        let mut placed = FxHashSet::default();
        for p in cpu.partitions.iter_mut().flatten() {
            for s in &mut p.splats {
                if let Some(i) = s.entry.take_if(|i| p.mount == m || fields.contains(i)) {
                    fields.insert(i);
                }
            }
            if p.mount != m {
                continue;
            }
            lights.extend_from_slice(&p.lights);
            held.extend(p.decals.iter().map(|d| d.0));
            placed.extend(p.domes.iter().map(|d| d.0));
        }
        for (id, dome) in (0..).zip(&mut cpu.domes) {
            if dome.is_some_and(|d| placed.contains(&id) || textures.contains(&d.map.0)) {
                *dome = None;
                cpu.domes_changed = true;
            }
        }
        let decals: Vec<DecalId> = (0..cpu.decals.len() as u32)
            .filter(|&id| {
                cpu.decals[id as usize]
                    .is_some_and(|l| held.contains(&id) || materials.contains(&l.material.0))
            })
            .map(DecalId)
            .collect();
        for id in lights {
            self.empty_light(cpu, id, seq.fetch_add(1, Ordering::Relaxed));
        }
        for id in decals {
            self.empty_decal(cpu, id, seq.fetch_add(1, Ordering::Relaxed));
        }
        for i in fields {
            let seq = seq.fetch_add(1, Ordering::Relaxed);
            self.end_producer(cpu, i as usize, frame, seq);
        }
    }

    /// Empties every copy of `gone`, whose memory is about to go: placed by hand, or on a page
    /// `holds` says names one of them. Their ranges stay with their owners.
    pub(crate) fn empty_copies(
        &self,
        gone: &FxHashSet<ModelId>,
        holds: impl Fn(PageId) -> bool,
        frame: u64,
        seq: &AtomicU64,
    ) {
        let cpu = &mut *self.cpu.lock().unwrap();
        let pages = cpu.pages.iter().map(|p| (p.page, p.range));
        let skinned = cpu.skinned_pages.iter().map(|p| (p.page, p.range));
        let ranges: Vec<InstanceRange> = pages
            .chain(skinned)
            .filter(|p| holds(p.0))
            .map(|p| p.1)
            .collect();
        let empty = |cpu: &mut SceneCpu, r: InstanceRange| {
            self.empty_slots(cpu, r, frame, seq.fetch_add(1, Ordering::Relaxed));
            cpu.ptlas.touch(r.first, r.count);
        };
        for r in ranges {
            empty(cpu, r);
        }
        let runs: Vec<InstanceRange> = (cpu.slots_showing(|m| gone.contains(&m)))
            .map(|(range, _)| range)
            .collect();
        for runs in runs.chunk_by(|a, b| a.first + a.count == b.first) {
            let count = runs.iter().map(|r| r.count).sum();
            empty(
                cpu,
                InstanceRange {
                    first: runs[0].first,
                    count,
                },
            );
        }
        for i in 0..cpu.producers.len() {
            let held = cpu.producers[i].as_ref().and_then(|p| p.model);
            if held.is_some_and(|m| gone.contains(&m)) {
                self.end_producer(cpu, i, frame, seq.fetch_add(1, Ordering::Relaxed));
            }
        }
    }

    /// Clears producer entry `i`, which leaves its consumer's id at once and gives up its
    /// entries of the producer table and of the emissive list once `frame` has completed. An
    /// entry that holds nothing stays as it is.
    fn end_producer(&self, cpu: &mut SceneCpu, i: usize, frame: u64, seq: u64) {
        let Some(old) = cpu.producers[i].take() else {
            return;
        };
        cpu.count_users(old.groups, -1);
        self.free_runs(cpu, seq, old.runs.0, old.runs.1);
        let t = &self.tables;
        let at = i as u32;
        let state = t.producer_state.entry(at).address().0;
        let blas = std::mem::offset_of!(ProducerStateGpu, blas) as u64;
        let clusters = std::mem::offset_of!(ProducerStateGpu, clusters) as u64;
        let zeroed = [
            (
                t.producers.entry(at).address().0,
                words(size_of::<ProducerGpu>()),
            ),
            (
                t.batches.entry(at).address().0,
                words(size_of::<ProducerBatch>()),
            ),
            (
                t.patches.entry(at).address().0,
                words(size_of::<ProducerBatch>()),
            ),
            (
                t.tess_state.entry(at).address().0,
                words(size_of::<TessStateGpu>()),
            ),
            (
                self.emissive_entry(old.emissive).address().0,
                words(size_of::<EmissiveGpu>()),
            ),
            (state + blas, 2),
            (state + clusters, 1),
        ];
        for (dst, n) in zeroed {
            cpu.records.push(Record::fill(seq, dst, n, 0));
        }
        if let Some(id) = old.id {
            cpu.producer_ids.remove(&id.0);
        }
        cpu.producer_clusters -= old.max_clusters;
        cpu.emissive_removed.push((frame, old.emissive, 1));
        cpu.producers_removed.push((frame, at, 1));
        cpu.retired.push((frame, old));
    }

    /// The room for an entry of the producer table, which the device's PTLAS takes in its
    /// global partition, every entry up to the highest held, beside what else is in use: a
    /// producer traces from there. Without a free entry the producer tables grow as [`grown`]
    /// says. The entry is the caller's, to take with [`Self::take_producer`] or give back with
    /// [`Self::release_producer`], and until then the tables and the PTLAS are as they were.
    /// Fails past the device's PTLAS or what a table can hold, or without device memory for
    /// the grown tables, changing nothing.
    fn producer_room(&self, cpu: &mut SceneCpu, device: &Device) -> Result<ProducerRoom> {
        let t = &self.tables;
        let held = t.producers.capacity();
        let mut tables = None;
        let entry = match cpu.producer_entries.alloc(1) {
            Some(entry) => entry,
            None => {
                let limit = t
                    .producers
                    .limit()
                    .min(t.batches.limit())
                    .min(t.tess_state.limit())
                    .min(t.producer_state.limit());
                let (entries, room) = grow("producer entries", held, 1, limit, |entries| {
                    Ok(ProducerTables {
                        entries,
                        producers: t.producers.room(device, entries)?,
                        batches: t.batches.room(device, entries)?,
                        patches: t.patches.room(device, entries)?,
                        tess_state: t.tess_state.room(device, entries)?,
                        producer_state: t.producer_state.room(device, entries)?,
                    })
                })?;
                tables = Some(room);
                cpu.producer_entries.grow(held, entries);
                cpu.producer_entries
                    .alloc(1)
                    .expect("the grown tables have a free entry")
            }
        };
        match cpu.ptlas.producer_room(device, entry) {
            Ok(ptlas) => Ok(ProducerRoom {
                entry,
                held,
                tables,
                ptlas,
            }),
            Err(e) => {
                self.release_producer(cpu, entry, held, tables.as_ref());
                Err(e)
            }
        }
    }

    /// Gives back `entry`, held by [`Self::producer_room`] of tables of `held` entries that
    /// were to grow to `tables`, and not taken.
    fn release_producer(
        &self,
        cpu: &mut SceneCpu,
        entry: u32,
        held: u32,
        tables: Option<&ProducerTables>,
    ) {
        cpu.producer_entries.free(entry, 1);
        if let Some(t) = tables {
            let taken = cpu.producer_entries.take(held, t.entries - held);
            assert!(taken, "the entries the tables did not grow by are free");
        }
    }

    /// Takes `room`, from [`Self::producer_room`]; returns its entry.
    fn take_producer(&self, cpu: &mut SceneCpu, room: ProducerRoom) -> u32 {
        let t = &self.tables;
        let mut capacity = room.held;
        if let Some(grown) = room.tables {
            capacity = grown.entries;
            t.producers.grow(grown.producers, capacity);
            t.batches.grow(grown.batches, capacity);
            t.patches.grow(grown.patches, capacity);
            t.tess_state.grow(grown.tess_state, capacity);
            t.producer_state.grow(grown.producer_state, capacity);
            cpu.producers.resize_with(capacity as usize, || None);
        }
        cpu.ptlas.take_room(room.ptlas);
        cpu.ptlas.set_producers(cpu.producer_entries.end(capacity));
        room.entry
    }

    /// Gives back `count` producer entries from `first`, which the PTLAS counts no more.
    pub(crate) fn free_producers(&self, cpu: &mut SceneCpu, first: u32, count: u32) {
        cpu.producer_entries.free(first, count);
        let capacity = self.tables.producers.capacity();
        cpu.ptlas.set_producers(cpu.producer_entries.end(capacity));
    }

    /// The entry of the producer table that the consumer's producer `id` holds.
    pub(crate) fn producer_entry(&self, id: ProducerId) -> Option<u32> {
        self.cpu.lock().unwrap().producer_ids.get(&id.0).copied()
    }

    /// The first of `count` consecutive free entries of the emissive list. Without a free run
    /// that long the list grows as [`grow_large`] says. Fails past what the list can hold or
    /// without device memory for the grown list, leaving it as it was.
    fn take_entries(&self, cpu: &mut SceneCpu, device: &Device, count: u32) -> Result<u32> {
        // A run of no entries takes none, and its start names no entry.
        if count == 0 {
            return Ok(0);
        }
        if let Some(first) = cpu.emissive.alloc(count) {
            return Ok(first);
        }
        let t = &self.tables;
        let held = t.emissive.capacity();
        let limit = t.emissive.limit().min(t.emissive_lists.limit());
        let (entries, (list, gathered)) =
            grow_large("emissive list entries", held, count, limit, |entries| {
                Ok((
                    t.emissive.room(device, entries)?,
                    t.emissive_lists.room(device, entries)?,
                ))
            })?;
        let records = &mut cpu.records;
        t.emissive.grow_with(device, list, entries, records);
        t.emissive_lists
            .grow_with(device, gathered, entries, records);
        cpu.emissive.grow(held, entries);
        Ok(cpu
            .emissive
            .alloc(count)
            .expect("the grown list has a free run of `count`"))
    }

    /// A scene whose first records take sequence `seq`, after the zeroing of the tables they
    /// write.
    pub(crate) fn new(device: &Device, desc: &SceneDesc, seq: u64) -> Result<Self> {
        let dl = MemoryKind::DeviceLocal;
        // A scene without copies dispatches over no blocks.
        let blocks = Column::new(device, MemoryPriority::Normal, "slot blocks", true)?;
        blocks.reserve(device, block_words(0))?;
        let tables = Tables {
            root: device.gpu_malloc(dl, 1, "scene root")?,
            copies: Column::new(device, MemoryPriority::Normal, "instances", true)?,
            placed: Table::new(device, MemoryPriority::Normal, "what instances share")?.zeroed(),
            slot_state: Column::new(device, MemoryPriority::Normal, "slot state", true)?,
            slot_ptlas: Column::new(device, MemoryPriority::Normal, "slot PTLAS state", true)?,
            blocks,
            groups: Column::new(device, MemoryPriority::Normal, "transform groups", true)?,
            turned: Column::new(device, MemoryPriority::Normal, "turned groups", false)?,
            material_sets: Column::new(device, MemoryPriority::Normal, "material sets", true)?,
            page_sets: Table::below(
                device,
                MemoryPriority::Normal,
                "page material sets",
                PAGE_MATERIAL_SET,
            )?,
            choices: Table::new(device, MemoryPriority::Normal, "model choices")?,
            runs: Table::below(
                device,
                MemoryPriority::Normal,
                "hit table runs",
                (1 << 24) / RAY_TYPES,
            )?
            .zeroed(),
            model_runs: Column::new(device, MemoryPriority::Normal, "model runs", false)?,
            lights: Column::new(device, MemoryPriority::Normal, "lights", true)?,
            emissive: Column::new(device, MemoryPriority::Normal, "emissive list", true)?,
            emissive_lists: Column::new(
                device,
                MemoryPriority::Normal,
                "gathered emissive lists",
                false,
            )?,
            producers: Column::new(device, MemoryPriority::Normal, "producers", true)?,
            batches: Column::new(device, MemoryPriority::Normal, "producer batches", true)?,
            patches: Column::new(device, MemoryPriority::Normal, "producer patches", true)?,
            tess_state: Column::new(device, MemoryPriority::Normal, "tessellation state", true)?,
            producer_state: Column::new(device, MemoryPriority::Normal, "producer state", true)?,
            sky_stats: device.gpu_malloc(dl, 2, "sky stats")?,
            interior: device.gpu_malloc(dl, 8, "interior bounds")?,
            skinned: Column::new(device, MemoryPriority::Normal, "skinned copies", true)?,
            skin_state: Column::new(device, MemoryPriority::Normal, "skin state", true)?,
            decals: Column::new(device, MemoryPriority::Normal, "decals", true)?,
            proxies: Column::new(device, MemoryPriority::Normal, "medium proxies", true)?,
        };
        // The null group.
        tables.groups.reserve(device, 1)?;
        // The sky statistics start zeroed, before any write (sequence 0).
        let sky = &tables.sky_stats;
        let mut records = vec![Record::fill(
            0,
            sky.gpu().address().0,
            words(sky.size() as usize),
            0,
        )];
        // The box of the instances of dielectric-class geometry holds everything until the
        // PTLAS kernels first rebuild it: its low corner at -infinity, its high one at +infinity,
        // as `ordered` floats.
        let interior = tables.interior.gpu().address().0;
        records.push(Record::fill(0, interior, 3, !f32::NEG_INFINITY.to_bits()));
        records.push(Record::fill(
            0,
            interior + 16,
            3,
            f32::INFINITY.to_bits() | 0x8000_0000,
        ));
        // The fixed runs, by their index.
        let fixed = tables.runs.alloc(device, FIXED_RUNS)?;
        records.push(Record {
            seq,
            dst: tables.runs.entry(fixed).address().0 + std::mem::offset_of!(RunGpu, word) as u64,
            count: FIXED_RUNS,
            stride: words(size_of::<RunGpu>()),
            op: Op::Fill(ROW_FIXED),
        });
        let placed = PlacedRows::new(device, &tables.placed)?;
        Ok(Self {
            desc: *desc,
            tables,
            cpu: Mutex::new(SceneCpu {
                keeps_before: false,
                spins: false,
                slots: RangeAllocator::new(0),
                slot_holds: Vec::new(),
                placed,
                copies: Copies::default(),
                choices: BTreeMap::new(),
                sized: None,
                masks: Counts::default(),
                masks_counted: FxHashSet::default(),
                masks_changed: false,
                removed: Vec::new(),
                emissive: RangeAllocator::new(0),
                emissive_removed: Vec::new(),
                entry_jobs: Vec::new(),
                producers: Vec::new(),
                producer_entries: RangeAllocator::new(0),
                model_rows: FxHashMap::default(),
                rows_epoch: 0,
                set_rows: FxHashMap::default(),
                glass_rows: 0,
                page_sets: Vec::new(),
                hits: crate::hits::HitTables::default(),
                producer_ids: FxHashMap::default(),
                producers_removed: Vec::new(),
                retired: Vec::new(),
                producer_clusters: 0,
                producer_cluster_room: 0,
                producer_readback: None,
                grooms_seen: None,
                expected: Vec::new(),
                groups: Groups::new(),
                records,
                foci: Vec::new(),
                pending_foci: Vec::new(),
                focus_table: device.gpu_malloc(dl, 1, "foci")?,
                origin_cell: IVec3::ZERO,
                environment: None,
                environment_drawn: false,
                medium_layered: false,
                medium: None,
                surface_data: 0,
                air: Air::default(),
                air_shown: None,
                air_cells: HeldCells::default(),
                near_range: 256.0,
                ptlas: Ptlas::new(device, desc)?,
                lights: crate::lights::LightKinds::default(),
                cuts: None,
                awake: Awake::new(),
                skinned: RangeAllocator::new(0),
                skinned_end: 0,
                skinned_sections: 0,
                skinning: false,
                skins: Vec::new(),
                skins_removed: Vec::new(),
                skin_frame: None,
                seen_by: Vec::new(),
                seen_before: (0, Vec::new()),
                decals: Vec::new(),
                emission_decals: FxHashMap::default(),
                light_ids: Ids::default(),
                decal_ids: Ids::default(),
                partitions: Vec::new(),
                decal_bins: device.gpu_malloc(dl, 1, "decal bins")?,
                decal_refs: device.gpu_malloc(dl, 1, "decal runs")?,
                decals_changed: false,
                decal_bin_slots: 0,
                decal_globals: 0,
                domes: Vec::new(),
                dome_ids: Ids::default(),
                dome_table: device.gpu_malloc(dl, 1, "domes")?,
                dome_count: 0,
                domes_changed: false,
                emissive_blocks: ClusterBlocks::new(device, 0, 0, "emissive cluster blocks")?,
                last_update: 0,
                update: None,
                pages: Vec::new(),
                page_at: BTreeSet::new(),
                pages_removed: Vec::new(),
                skinned_pages: Vec::new(),
                pages_changed: false,
                page_motions: Vec::new(),
                groups_removed: Vec::new(),
                skinned_sets_removed: Vec::new(),
            }),
            writing: AtomicBool::new(false),
        })
    }
}

/// A record a linked environment reads; `TYPE` is the Slang type that reads it.
pub trait EnvironmentData: 'static {
    /// The Slang type's name.
    const TYPE: &'static str;
    /// `TYPE` is safe on a null pointer, as it reads no data or checks for null, so
    /// [`SceneWriter::set_environment`] takes one.
    const NULL_SAFE: bool = false;
    /// `TYPE`'s exact radiance is a draw that path traces it (`IEnvironment::reference_radiance`),
    /// too costly for every vertex's next-event estimation: the accumulation reference takes it
    /// by its paths' rays alone.
    const DRAWN: bool = false;
}

/// A record a linked medium reads; `TYPE` is the Slang type that reads it.
pub trait MediumData: 'static {
    /// The Slang type's name.
    const TYPE: &'static str;
    /// `TYPE` is safe on a null pointer, as it reads no data or checks for null, so
    /// [`SceneWriter::set_medium`] takes one.
    const NULL_SAFE: bool = false;
    /// The medium holds a layer that view rays march (`IMedium::layer`). Two records of one `TYPE`
    /// may differ in it: a scene given the one without compiles none of the layer's code.
    const LAYERED: bool = false;
}

/// Writes one scene's changes into this frame's upload window. Returned slices are
/// write-only (write-combined memory) and live until
/// [`update_scenes`](crate::Frame::update_scenes). Send: different scenes' writers, and disjoint
/// pieces of one returned slice, can be filled on different threads.
pub struct SceneWriter<'f> {
    pub(crate) scene: &'f Scene,
    pub(crate) placements: &'f InitialPlacements,
    pub(crate) device: &'f Device,
    pub(crate) kernels: &'static KernelSet,
    pub(crate) window: &'f UploadWindow,
    pub(crate) seq: &'f AtomicU64,
    pub(crate) frame: u64,
    pub(crate) time: FrameTime,
    pub(crate) cell_log2: u32,
    /// Sections and animated parts by `ModelId`.
    pub(crate) model_cpu: &'f [ModelCpu],
    /// What producer entries draw of each model, by `ModelId`.
    pub(crate) forms: &'f [ModelForms],
    pub(crate) patterns: &'f Patterns,
    pub(crate) mounts: &'f Mounts,
    pub(crate) materials: &'f MaterialTable,
}

impl Drop for SceneWriter<'_> {
    fn drop(&mut self) {
        self.scene.writing.store(false, Ordering::Release);
    }
}

impl<'f> SceneWriter<'f> {
    /// Window space for `count` values of `T`, recorded as a copy to `dst`.
    fn upload<T: Pod>(&self, dst: GpuPtr<T>, count: u32) -> Result<&'f mut [T]> {
        let (src, out) = self.window.slice::<T>(self.device, count)?;
        self.push(Record::values(self.next_seq(), dst, src, count));
        Ok(out)
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed)
    }

    fn push(&self, r: Record) {
        self.scene.cpu.lock().unwrap().records.push(r);
    }

    /// `value` in the window and its copy to `dst`, for the caller to push once nothing it
    /// does after can fail.
    fn staged<T: Pod>(&self, dst: GpuPtr<T>, value: &T) -> Result<Record> {
        let src = self.window.put(self.device, value)?;
        Ok(Record::values(self.next_seq(), dst, src, 1))
    }

    /// The model `id` of mount `m`.
    pub fn model(&self, m: MountId, id: AssetId) -> Result<ModelId> {
        self.mounts.lookup(m, id, |r| &r.models)
    }

    /// A new transform group; its transforms start all-zero (hidden).
    pub fn create_transform_group(
        &mut self,
        desc: &TransformGroupDesc,
    ) -> Result<TransformGroupId> {
        self.create_group(desc, None, Some(desc.kind))
    }

    /// A new group, hung from `frame`'s joint if any; `kind` for one the consumer made.
    fn create_group(
        &self,
        desc: &TransformGroupDesc,
        frame: Option<GroupFrame>,
        kind: Option<GroupKind>,
    ) -> Result<TransformGroupId> {
        let bytes = u64::from(desc.count.max(1)) * size_of::<AffineRows>() as u64;
        let count = match desc.writer {
            GroupWriter::Cpu => 1,
            GroupWriter::Gpu | GroupWriter::Page => 2,
        };
        let buffers = (0..count)
            .map(|_| transform_buffer(self.device, bytes))
            .collect::<Result<Vec<_>>>()?;
        let group = Group {
            writer: desc.writer,
            kind,
            moved_from: None,
            slots: BTreeMap::new(),
            users: 0,
            count: desc.count,
            anchor: WorldPos::new(desc.anchor, self.cell_log2),
            buffers,
            order: BufferOrder::FIRST,
            spins: None,
            anew: false,
            listed: false,
            turned: None,
            rewrite: false,
            motion_retry: 0,
            created_frame: self.frame,
            fresh: true,
            extent: None,
            written: false,
            still: Vec::new(),
            page: None,
            frame,
        };
        let (record_src, record) = self.window.slice::<GroupGpu>(self.device, 1)?;
        let zero = Record::fill(
            self.next_seq(),
            group.buffers[0].gpu().address().0,
            words(bytes as usize),
            0,
        );
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let room = self.scene.group_room(cpu, self.device)?;
        let id = room.id;
        record[0] = group.record(id);
        self.scene.put_group(cpu, room, group);
        cpu.records.push(zero);
        cpu.records.push(Record::values(
            self.next_seq(),
            self.scene.tables.groups.entry(id),
            record_src,
            1,
        ));
        Ok(TransformGroupId(id))
    }

    /// Transforms `first..first + count` of a CPU-written group, relative to its anchor.
    pub fn transforms(
        &mut self,
        group: TransformGroupId,
        first: u32,
        count: u32,
    ) -> Result<&'f mut [AffineRows]> {
        self.write_transforms(group, first, count, false)
    }

    /// Like [`transforms`](Self::transforms), but these entries have no motion this frame
    /// (teleports, respawns, entries taken over by new instances): their previous transform is
    /// the one they hold once the frame's writes and anchor moves are done, before or after
    /// this call.
    pub fn transforms_without_motion(
        &mut self,
        group: TransformGroupId,
        first: u32,
        count: u32,
    ) -> Result<&'f mut [AffineRows]> {
        self.write_transforms(group, first, count, true)
    }

    /// Moves `group`'s anchor to `anchor` from this frame on. Its transforms are relative to
    /// the new anchor, both those written from now on and those it holds, and last frame's
    /// keep their place in the world: an entry left as it was moves with the anchor and shows
    /// that as motion, one written with [`transforms`](Self::transforms) shows its motion from
    /// where it was, and one written with
    /// [`transforms_without_motion`](Self::transforms_without_motion) shows none. A GPU writer's
    /// kernels find last frame's entries in `previous` relative to the new anchor. Its copies
    /// in the PTLAS's cell partitions move to partitions of the new anchor's cell; that fails
    /// past what the PTLAS can take, leaving the group as it was. Pages hung from a joint stand
    /// at their palette group's anchor, so they stay where they are.
    ///
    /// Panics unless `group` is a [`GroupKind::Placements`] group from
    /// [`create_transform_group`](SceneWriter::create_transform_group) written by
    /// [`GroupWriter::Cpu`] or [`GroupWriter::Gpu`].
    pub fn move_transform_group(&mut self, group: TransformGroupId, anchor: DVec3) -> Result<()> {
        assert_ne!(group.0, 0, "the null group has no anchor");
        self.check_groups([(group, GroupKind::Placements)]);
        let to = WorldPos::new(anchor, self.cell_log2);
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let g = cpu.groups.get(group).expect("checked");
        assert!(
            !matches!(g.writer, GroupWriter::Page),
            "{group:?} holds page records, which have no anchor to move"
        );
        let from = g.anchor;
        if to.cell != from.cell {
            let mut slots: Vec<u32> = g
                .slots
                .iter()
                .flat_map(|(&first, &n)| first..first + n)
                .filter(|&i| cpu.ptlas.in_cells(i))
                .collect();
            // Runs of consecutive slots, a record each.
            let mut runs: Vec<(u32, u32)> = Vec::new();
            for &slot in &slots {
                match runs.last_mut() {
                    Some((first, n)) if *first + *n == slot => *n += 1,
                    _ => runs.push((slot, 1)),
                }
            }
            cpu.ptlas
                .reserve_replace(self.device, &mut slots, to.cell)?;
            let rooms = runs
                .iter()
                .map(|&(_, n)| self.window.slice::<u32>(self.device, n))
                .collect::<Result<Vec<_>>>()?;
            cpu.ptlas.replace(&slots, to.cell, self.frame);
            let table = cpu.ptlas.slot_table.gpu();
            for (&(first, n), (src, out)) in runs.iter().zip(rooms) {
                out.copy_from_slice(cpu.ptlas.assignments(first, n));
                cpu.records.push(Record::values(
                    self.next_seq(),
                    table.offset(u64::from(first)),
                    src,
                    n,
                ));
            }
        }
        cpu.groups.rewrite(group);
        let g = cpu.groups.get_mut(group).expect("checked");
        g.moved_from.get_or_insert(from);
        g.anchor = to;
        Ok(())
    }

    /// Removes `group`: its id names nothing from this frame on, and a group created later may
    /// take it. Its memory is freed once this frame has completed; kernels write it no more
    /// from this frame on.
    ///
    /// Panics unless `group` is one from
    /// [`create_transform_group`](SceneWriter::create_transform_group) that no copy, producer entry
    /// or page reads: remove those first.
    pub fn remove_transform_group(&mut self, group: TransformGroupId) {
        let seq = self.next_seq();
        // Found under the lock and raised after it, so a refused call leaves the scene usable.
        let refused = {
            let cpu = &mut *self.scene.cpu.lock().unwrap();
            let held = cpu.groups.get(group);
            match held {
                Some(g) if g.kind.is_some() && (g.users > 0 || !g.slots.is_empty()) => {
                    let copies: u32 = g.slots.values().sum();
                    Some(format!(
                        "{group:?} is read by {copies} copies and {} producer entries, pages or \
                         hung groups",
                        g.users
                    ))
                }
                Some(g) if g.kind.is_some() => {
                    self.placements.remove(group);
                    self.scene.clear_group(cpu, self.frame, group, seq);
                    None
                }
                _ => Some(format!("{group:?} is not a group the consumer made")),
            }
        };
        if let Some(why) = refused {
            panic!("{why}");
        }
    }

    fn write_transforms(
        &self,
        group: TransformGroupId,
        first: u32,
        count: u32,
        without_motion: bool,
    ) -> Result<&'f mut [AffineRows]> {
        let (src, out) = self.window.slice::<AffineRows>(self.device, count)?;
        let (current, initial) = {
            let mut cpu = self.scene.cpu.lock().unwrap();
            let g = cpu
                .groups
                .get_mut(group)
                .unwrap_or_else(|| panic!("{group:?} does not exist"));
            assert_eq!(
                g.writer,
                GroupWriter::Cpu,
                "{group:?} is written on the GPU"
            );
            assert!(
                u64::from(first) + u64::from(count) <= u64::from(g.count),
                "transforms {first}+{count} outside {group:?} of {}",
                g.count
            );
            g.written = true;
            g.extent = None;
            // A copy moves at least one byte.
            if without_motion && count > 0 {
                g.still.push((first, count));
            }
            let current = g.buffers[g.order.current]
                .gpu()
                .cast::<AffineRows>()
                .offset(u64::from(first));
            (
                current,
                g.created_frame == self.frame && g.kind == Some(GroupKind::Placements),
            )
        };
        self.push(Record::values(self.next_seq(), current, src, count));
        if initial {
            Ok(self.placements.write(group, first, count, src))
        } else {
            Ok(out)
        }
    }

    /// How fast the transforms `first..first + count` of `group` turn, where the transforms alone
    /// can't say: motion blur takes a turn from one frame's to the next as the shorter way round, so
    /// it needs this for what turns half a revolution or more in a frame. Each entry holds from this
    /// frame until it is written again; a `rate` of 0, as all start, takes the turn from the
    /// transforms. A [`GroupWriter::Gpu`] group's kernels may write them too, at
    /// [`GroupGpu::spins`], from the frame after the first call.
    pub fn spins(
        &mut self,
        group: TransformGroupId,
        first: u32,
        count: u32,
    ) -> Result<&'f mut [SpinGpu]> {
        let (src, out) = self.window.slice::<SpinGpu>(self.device, count)?;
        let mut cpu = self.scene.cpu.lock().unwrap();
        cpu.spins = true;
        let g = cpu
            .groups
            .get_mut(group)
            .unwrap_or_else(|| panic!("{group:?} does not exist"));
        assert_ne!(g.writer, GroupWriter::Page, "{group:?} holds page records");
        assert!(
            u64::from(first) + u64::from(count) <= u64::from(g.count),
            "spins {first}+{count} outside {group:?} of {}",
            g.count
        );
        let (at, fresh) = match &g.spins {
            Some(spins) => (spins.gpu(), false),
            None => {
                let n = u64::from(g.count.max(1));
                let spins =
                    scene_malloc(self.device, MemoryPriority::Normal, n, "transform spins")?;
                let at = spins.gpu();
                g.spins = Some(spins);
                (at, true)
            }
        };
        let words = words(g.count.max(1) as usize * size_of::<SpinGpu>());
        if fresh {
            cpu.groups.rewrite(group);
        }
        drop(cpu);
        if fresh {
            self.push(Record::fill(self.next_seq(), at.address().0, words, 0));
        }
        self.push(Record::values(
            self.next_seq(),
            at.offset(u64::from(first)),
            src,
            count,
        ));
        Ok(out)
    }

    /// `desc.copies` new instance slots, and an emissive list entry per copy for each
    /// emissive section of the model. With a pose, each copy's PTLAS partition keeps room for
    /// its part run. Each cluster takes the class its section cooked with (a `material_set`
    /// does not change it): dielectric and presence sections are traced by rays that look for
    /// them and never rasterized into the visibility buffer, and one model may mix them with
    /// opaque sections. Fails with [`Error::NotResident`] for a model no ready mount or live
    /// edit holds.
    ///
    /// Panics if `desc.transforms` or the pose's group is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn add_instances(&mut self, desc: &InstancesDesc) -> Result<InstanceRange> {
        self.add_copies(desc, None)
    }

    /// `desc.copies` new instance slots, whose copies show the models that the application's
    /// kernels choose for them, as [`Self::add_instances`] adds copies of one model. Each copy
    /// holds an emissive list entry per emissive section of the model with the most. The copies
    /// are emptied when a pack that holds one of the models is unmounted.
    ///
    /// Panics if `desc.models` is empty, or as [`Self::add_instances`] does.
    pub fn add_chosen_instances(
        &mut self,
        desc: &ChosenInstancesDesc<'_>,
    ) -> Result<InstanceRange> {
        let one = InstancesDesc {
            model: *desc.models.first().expect("a copy shows one of the models"),
            copies: desc.copies,
            transforms: desc.transforms,
            first: desc.first,
            pose: None,
            material_set: None,
            flags: desc.flags,
            rt_range: desc.rt_range,
            animation_range: 0.0,
            user_tag: desc.user_tag,
        };
        self.add_copies(&one, Some(desc.models))
    }

    /// The first entry of the list of `models` in [`Tables::choices`], a new one where none is.
    fn choice(&self, cpu: &mut SceneCpu, models: &[ModelId]) -> Result<u32> {
        if let Some((&first, _)) = cpu.choices.iter().find(|(_, c)| c.models == models) {
            return Ok(first);
        }
        let count = models.len() as u32;
        let (src, out) = self.window.slice::<ModelId>(self.device, count)?;
        out.copy_from_slice(models);
        let table = &self.scene.tables.choices;
        let first = table.alloc(self.device, count)?;
        let to = table.entry(first);
        cpu.records
            .push(Record::values(self.next_seq(), to, src, count));
        let list = Choice {
            models: models.to_vec(),
            unused: None,
        };
        cpu.choices.insert(first, list);
        Ok(first)
    }

    /// `desc`'s copies, which show one of the models of `among` where there are any.
    fn add_copies(
        &mut self,
        desc: &InstancesDesc,
        among: Option<&[ModelId]>,
    ) -> Result<InstanceRange> {
        let pose = desc.pose.map(|p| (p.group, GroupKind::Poses));
        self.check_groups(std::iter::once((desc.transforms, GroupKind::Placements)).chain(pose));
        let models = among.unwrap_or_else(|| std::slice::from_ref(&desc.model));
        for &model in models {
            self.placeable(model)?;
        }
        if let Some(base) = desc.material_set {
            self.hold_material_set(desc.model, base, 0)?;
        }
        let groups = [desc.transforms.0, desc.pose.map_or(0, |p| p.group.0)];
        let posed = groups[1] != 0;
        let of = || models.iter().map(|m| &self.model_cpu[m.0 as usize]);
        let ranks = of().map(|m| m.emissive_stride).max().unwrap_or(0);
        let runs = of().any(|m| m.holds_runs(posed));
        // Window room comes first, so nothing fails once the copies hold slots.
        let (partitions_src, partitions_out) =
            self.window.slice::<u32>(self.device, desc.copies)?;
        let (records_src, records) = self.window.slice::<CopyGpu>(self.device, desc.copies)?;
        let pose = desc.pose.unwrap_or(Pose {
            group: TransformGroupId(0),
            index: 0,
            variants: 0,
            stride: 0,
        });
        let (range, placed) = {
            let cpu = &mut *self.scene.cpu.lock().unwrap();
            let shown = match among {
                None => Shown::Model(desc.model),
                Some(models) => Shown::OneOf(self.choice(cpu, models)?),
            };
            let group = cpu.groups.get(desc.transforms);
            let cell = group.map_or(IVec3::ZERO, |g| g.anchor.cell);
            let initial = group
                .is_some_and(|g| g.created_frame == self.frame && g.writer == GroupWriter::Cpu);
            // Only the GPU can sort copies by place that a kernel places.
            let zone = runs || group.is_some_and(|g| g.writer == GroupWriter::Gpu);
            cpu.ptlas
                .reserve_place(self.device, desc.copies, cell, zone)?;
            let first = self
                .scene
                .take_awake_slots(cpu, self.device, desc.copies, self.frame)?;
            let entry = match self
                .scene
                .take_entries(cpu, self.device, desc.copies * ranks)
            {
                Ok(entry) => entry,
                Err(e) => {
                    cpu.slots.free(first, desc.copies);
                    return Err(e);
                }
            };
            let mut alike = Placed {
                record: PlacedGpu {
                    group: desc.transforms.0,
                    model: match shown {
                        Shown::OneOf(list) => list,
                        _ => desc.model.0,
                    },
                    material_base: desc.material_set.unwrap_or(NO_MATERIAL_SET),
                    pose_group: pose.group.0,
                    pose_index: pose.index,
                    rt_range: half::f16::from_f32(desc.rt_range).to_bits(),
                    animation_range: half::f16::from_f32(desc.animation_range).to_bits(),
                    pose_variants: pose.variants as u16,
                    pose_stride: pose.stride as u16,
                    user_tag: desc.user_tag,
                    first_emissive: 0,
                    emissive_count: 0,
                    run: 0,
                    shared: among.map_or(0, |models| models.len() as u32),
                },
                shown,
                set: 0,
            };
            alike.take_entries(first, entry, ranks);
            let placed = match self.hold_placed(cpu, alike, desc.copies) {
                Ok(placed) => placed,
                Err(e) => {
                    cpu.slots.free(first, desc.copies);
                    cpu.emissive.free(entry, desc.copies * ranks);
                    return Err(e);
                }
            };
            cpu.copies.hold(alike.copy(), desc.copies);
            cpu.slot_holds[first as usize..(first + desc.copies) as usize]
                .fill(SlotHold { placed, mask: 0 });
            cpu.hold_slots(groups, first, desc.copies);
            let range = InstanceRange {
                first,
                count: desc.copies,
            };
            cpu.awake.wake(self.frame, range);
            if ranks > 0 {
                cpu.entry_jobs.push(range);
            }
            cpu.ptlas.place(first, desc.copies, cell, zone);
            if initial {
                self.placements.add(desc, first, partitions_src);
            } else {
                cpu.bound_zone(first, desc.copies, desc.transforms.0);
                partitions_out.copy_from_slice(cpu.ptlas.assignments(first, desc.copies));
                cpu.records.push(Record::values(
                    self.next_seq(),
                    cpu.ptlas.slot_table.entry(first),
                    partitions_src,
                    desc.copies,
                ));
            }
            (range, placed)
        };
        let first = range.first;
        self.push(Record::values(
            self.next_seq(),
            self.scene.tables.copies.entry(first),
            records_src,
            desc.copies,
        ));
        let (chosen, own) = among.map_or((0, 0), |models| (COPY_CHOSEN, models[0].0));
        for (copy, r) in (0..).zip(records.iter_mut()) {
            *r = CopyGpu {
                placed,
                group_index: desc.first + copy,
                flags: desc.flags.0 & InstanceFlags::CONSUMER,
                page_flags: (COPY_PLACED | chosen) as u8,
                debug_lod: 0,
                own,
            };
        }
        self.reset_slot_state(range);
        Ok(range)
    }

    /// One slot per record of a cooked instance page, partitioned as the cook laid them out,
    /// in a transform group of its own over the page's records. The page's records load on
    /// the loading side: the scene wants them every frame, nearest a focus first, within
    /// the instance page budget, and its copies are hidden while they are not resident. The
    /// range stays valid as the page leaves and returns. Its slots take their records from the
    /// page's prototypes the first time the records land, so their variants, flags and other
    /// per-copy settings come from the page, but for what
    /// [`set_instance_flags`](SceneWriter::set_instance_flags) and
    /// [`debug_lod`](SceneWriter::debug_lod) have set by then.
    ///
    /// Panics if `r.material_sets` names a prototype the page lacks or one prototype twice, or
    /// if a group in `r.poses` is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn add_instance_page(&mut self, r: &InstancePageRef<'_>) -> Result<InstanceRange> {
        let poses = r.poses.iter().map(|(_, pose)| pose.group);
        let frame = r.frame.map(|f| f.0);
        self.check_groups(poses.chain(frame).map(|g| (g, GroupKind::Poses)));
        let page = page_prototypes(self.mounts, self.model_cpu, r.page)?;
        let protos = &page.1;
        let mut named = vec![None; protos.len()];
        for &(index, base) in r.material_sets {
            let i = usize::from(index);
            assert!(
                i < protos.len(),
                "material set for prototype {index} of a page of {} prototypes",
                protos.len()
            );
            assert!(
                named[i].is_none(),
                "two material sets for prototype {index}"
            );
            self.hold_material_set(protos[i].model, base, 0)?;
            named[i] = Some(base);
        }
        let motion = self.motion_group(r.page, r.frame)?;
        let placed = self.place_instance_page(r, page, &named, motion);
        self.settle_motion(r.page, motion, placed)
    }

    fn place_instance_page(
        &self,
        r: &InstancePageRef<'_>,
        (entries, protos): (Vec<PrototypeEntries>, Vec<PagePrototype>),
        named: &[Option<u32>],
        motion: Option<TransformGroupId>,
    ) -> Result<(InstanceRange, TransformGroupId)> {
        let page = self.mounts.page(r.page).ok_or(Error::UnknownPage(r.page))?;
        if let Some(p) = protos.iter().find(|p| self.is_skinned(p.model)) {
            return Err(Error::SkinnedPage(p.model));
        }
        let header = page.info.header;
        let exact_rows = header.exact_rows(page.bytes as usize)? as u32;
        let count = u32::from(header.record_count);
        let emissive = page_entries(&entries);
        let set_entries = protos
            .iter()
            .zip(named)
            .filter(|(_, base)| base.is_none())
            .map(|(p, _)| p.sets.as_ref().map_or_default(|s| s.len() as u32))
            .sum();
        // Window room comes first, so nothing fails once the page holds slots.
        let (sets_src, sets_out) = self.window.slice::<u32>(self.device, set_entries)?;
        let (slots_src, slots_out) = self.window.slice::<u32>(self.device, count)?;
        let (group_src, group_out) = self.window.slice::<GroupGpu>(self.device, 1)?;
        let copy_bytes = (protos.len() * size_of::<PagePrototypeGpu>()) as u64;
        let mut table = self.device.gpu_malloc::<u8>(
            MemoryKind::Upload,
            copy_bytes.max(16),
            "page prototypes",
        )?;

        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let cell = IVec3::from_array(header.cell);
        let frame = r
            .frame
            .map(|f| self.group_frame(cpu, f, cell))
            .transpose()?;
        let group_room = self.scene.group_room(cpu, self.device)?;
        let group_id = group_room.id;
        let mut ends: Vec<u32> = page.info.partitions.iter().map(|&p| u32::from(p)).collect();
        ends.push(count);
        let mut runs: Vec<u32> = ends
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&n| n > 0)
            .collect();
        if runs.is_empty() && count > 0 {
            runs.push(count);
        }
        let posed = |m| {
            r.poses
                .iter()
                .find(|p| p.0 == m)
                .is_some_and(|p| p.1.group.0 != 0)
        };
        // The CPU cannot tell which records name which prototype, so a page with copies that may
        // hold runs puts all its copies in the zone tree. So does one whose copies a kernel moves.
        let runs_held = |p: &PagePrototype| {
            let model = &self.model_cpu[p.model.0 as usize];
            model.holds_runs(posed(p.model))
        };
        let zone = motion.is_some() || protos.iter().any(runs_held);
        cpu.ptlas.reserve_runs(self.device, &runs, zone)?;
        let first = self.scene.take_slots(cpu, self.device, count)?;
        let set_base = match self.scene.tables.page_sets.alloc(self.device, set_entries) {
            Ok(base) => base,
            Err(e) => {
                cpu.slots.free(first, count);
                return Err(e);
            }
        };
        let entry = match self.scene.take_entries(cpu, self.device, emissive) {
            Ok(entry) => entry,
            Err(e) => {
                cpu.slots.free(first, count);
                self.scene.tables.page_sets.free(set_base, set_entries);
                return Err(e);
            }
        };
        // Each prototype with a material set shows its row: the consumer's named one or the
        // page's own set from `set_base` on.
        let first_set = PAGE_MATERIAL_SET | set_base;
        let mut bases = Vec::with_capacity(protos.len());
        let mut at = 0;
        for (p, &named) in protos.iter().zip(named) {
            bases.push(match (named, &p.sets) {
                (Some(base), _) => base,
                (None, Some(set)) => {
                    at += set.len();
                    first_set + (at - set.len()) as u32
                }
                (None, None) => NO_MATERIAL_SET,
            });
        }
        cpu.note_page_sets(
            set_base,
            protos
                .iter()
                .zip(named)
                .filter(|(_, base)| base.is_none())
                .flat_map(|(p, _)| p.sets.iter().flatten().copied()),
        );
        let mut placed = Vec::with_capacity(protos.len());
        let layout = PagePlacement::entry_layout(entry, &entries);
        for ((p, &base), (own_entry, each)) in protos.iter().zip(&bases).zip(layout) {
            let pose = r.poses.iter().find(|(m, _)| *m == p.model).map(|&(_, q)| q);
            let mut alike = Placed {
                record: PlacedGpu {
                    group: motion.map_or(group_id, |m| m.0),
                    model: p.model.0,
                    material_base: base,
                    pose_group: pose.map_or_default(|q| q.group.0),
                    pose_index: pose.map_or_default(|q| q.index),
                    rt_range: half::f16::from_f32(r.rt_range).to_bits(),
                    animation_range: half::f16::from_f32(r.animation_range).to_bits(),
                    pose_variants: pose.map_or_default(|q| q.variants as u16),
                    pose_stride: pose.map_or_default(|q| q.stride as u16),
                    user_tag: r.user_tag,
                    first_emissive: 0,
                    emissive_count: 0,
                    run: 0,
                    shared: u32::from(p.pose) | u32::from(p.mask) << 16,
                },
                shown: Shown::Model(p.model),
                set: 0,
            };
            alike.take_entries(0, own_entry, each);
            let held = self.add_placed(cpu, alike, p.records, false);
            match held {
                Ok(held) => placed.push(held),
                Err(e) => {
                    let seq = self.next_seq();
                    for (&held, p) in placed.iter().zip(&protos) {
                        (self.scene).leave_placed(cpu, seq, held, p.records, self.frame);
                    }
                    cpu.slots.free(first, count);
                    self.scene.tables.page_sets.free(set_base, set_entries);
                    cpu.emissive.free(entry, emissive);
                    return Err(e);
                }
            }
        }
        if emissive > 0 {
            let at = self.scene.emissive_entry(entry).address().0;
            let n = emissive * words(size_of::<EmissiveGpu>());
            cpu.records.push(Record::fill(self.next_seq(), at, n, 0));
        }
        cpu.slot_holds[first as usize..(first + count) as usize].fill(SlotHold::FREE);

        let mut copies = Vec::with_capacity(protos.len());
        let mut at = 0;
        for ((p, &named), &placed) in protos.iter().zip(named).zip(&placed) {
            if let (None, Some(set)) = (named, &p.sets) {
                for (o, m) in sets_out[at..at + set.len()].iter_mut().zip(set) {
                    *o = m.0;
                }
                at += set.len();
            }
            let own = p.flags & !Prototype::AGGREGATED;
            let flags = if own == 0 {
                r.flags.0
            } else {
                own as u8 & r.flags.0
            };
            let aggregated = if p.flags & Prototype::AGGREGATED != 0 {
                PAGE_COPY_AGGREGATED
            } else {
                0
            };
            copies.push(PagePrototypeGpu {
                placed,
                flags: u32::from(flags & InstanceFlags::CONSUMER),
                page_flags: COPY_PLACED | COPY_PAGED | aggregated,
                records: p.records,
            });
        }
        if set_entries > 0 {
            cpu.records.push(Record::values(
                self.next_seq(),
                self.scene.tables.page_sets.entry(set_base).cast::<u32>(),
                sets_src,
                set_entries,
            ));
        }
        let out = table.as_mut_slice().expect("upload is mapped");
        out[..copy_bytes as usize].copy_from_slice(bytemuck::cast_slice(&copies));
        let origin = Vec3::from_array(header.origin);
        let bounds = (origin, origin + Vec3::from_array(header.extent));
        cpu.ptlas.place_runs(first, &runs, cell, bounds, zone);
        for (&held, e) in placed.iter().zip(&entries) {
            let alike = *cpu.placed.get(held);
            cpu.copies.hold(alike.copy(), e.records);
            cpu.hold_mask(alike.model(), alike.page_mask(), 1);
        }
        let mut group = Group::of_page(r.page, page, self.frame);
        group.frame = frame;
        let record = group.record(group_id);
        self.scene.put_group(cpu, group_room, group);
        let range = InstanceRange { first, count };
        // Copies of an animated page read its motion's group, which has no aggregate.
        let alone = if header.aggregate_start > 0.0 && motion.is_none() {
            (protos.iter())
                .filter(|p| p.flags & Prototype::AGGREGATED == 0)
                .map(|p| p.records)
                .sum()
        } else {
            count
        };
        let woken = blocks_of(range).min(alone);
        let seq = self.next_seq();
        let n = count * words(size_of::<CopyGpu>());
        cpu.records
            .push(Record::fill(seq, self.scene.copy_word(first, 0), n, 0));
        let slot_table = cpu.ptlas.slot_table.gpu();
        let poses: Vec<u32> = r.poses.iter().map(|(_, pose)| pose.group.0).collect();
        (cpu.page_at).insert((range.first, range.count, cpu.pages.len()));
        cpu.pages_changed = true;
        cpu.pages.push(PagePlacement {
            range,
            group: TransformGroupId(group_id),
            page: r.page,
            prototypes: table,
            prototype_count: copies.len() as u32,
            first_entry: entry,
            exact_rows,
            entries,
            expanded: false,
            sets: (set_base, set_entries),
            placed,
            poses: poses.clone(),
            woken,
            waits: false,
        });
        cpu.count_users(poses, 1);
        slots_out.copy_from_slice(cpu.ptlas.assignments(first, count));
        cpu.records.push(Record::values(
            self.next_seq(),
            slot_table.offset(u64::from(first)),
            slots_src,
            count,
        ));
        group_out[0] = record;
        cpu.records.push(Record::values(
            self.next_seq(),
            self.scene.tables.groups.entry(group_id),
            group_src,
            1,
        ));
        Self::reset_slot_state_with(&self.scene.tables, self.next_seq(), range, &mut cpu.records);
        Ok((range, TransformGroupId(group_id)))
    }

    /// What hangs a group anchored at `cell` from entry `frame.1` of palette group `frame.0`. A
    /// page's group holds records, not the matrices a palette entry is read as.
    fn group_frame(
        &self,
        cpu: &SceneCpu,
        (palette, index): (TransformGroupId, u32),
        cell: IVec3,
    ) -> Result<GroupFrame> {
        let anchor = cpu
            .groups
            .get(palette)
            .filter(|g| g.page.is_none() && index < g.count)
            .ok_or(Error::NoFrameJoint(palette, index))?
            .anchor;
        let edge = 2f64.powi(self.cell_log2 as i32);
        let cells = (cell - anchor.cell).as_dvec3() * edge - anchor.offset.as_dvec3();
        Ok(GroupFrame {
            palette,
            index,
            origin: cells.as_vec3().to_array(),
        })
    }

    /// The group an animated page's copies read, hung as the page is; `None` for a page that
    /// holds still. A kernel writes it every frame, from [`Self::set_page_time`].
    fn motion_group(
        &self,
        page: PageId,
        frame: Option<(TransformGroupId, u32)>,
    ) -> Result<Option<TransformGroupId>> {
        let held = self.mounts.page(page).ok_or(Error::UnknownPage(page))?;
        if held.info.motion_times.is_empty() {
            return Ok(None);
        }
        let header = held.info.header;
        let cell = IVec3::from_array(header.cell);
        let edge = 2f64.powi(self.cell_log2 as i32);
        let hung = {
            let cpu = self.scene.cpu.lock().unwrap();
            frame.map(|f| self.group_frame(&cpu, f, cell)).transpose()?
        };
        let desc = TransformGroupDesc {
            count: u32::from(header.record_count),
            writer: GroupWriter::Gpu,
            kind: GroupKind::Placements,
            anchor: cell.as_dvec3() * edge,
        };
        self.create_group(&desc, hung, None).map(Some)
    }

    /// Lists the animated page just placed, or frees its group if that failed. `placed` is the
    /// page's range and the group of its records.
    fn settle_motion(
        &self,
        page: PageId,
        motion: Option<TransformGroupId>,
        placed: Result<(InstanceRange, TransformGroupId)>,
    ) -> Result<InstanceRange> {
        let Some(group) = motion else {
            return placed.map(|p| p.0);
        };
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let (range, records) = match placed {
            Ok(p) => p,
            Err(e) => {
                self.scene
                    .clear_group(cpu, self.frame, group, self.next_seq());
                return Err(e);
            }
        };
        let p = self.mounts.page(page).ok_or(Error::UnknownPage(page))?;
        let h = p.info.header;
        cpu.page_motions.push(PageMotion {
            range,
            page,
            records,
            group,
            times: p.info.motion_times.clone(),
            left: h.motion_left.rows,
            right: h.motion_right.rows,
            count: u32::from(h.record_count),
            time: h.motion_start,
            forward: true,
            held: None,
        });
        Ok(range)
    }

    /// Sets the clock of the animated page placed at `range`, in seconds, on the timeline of its
    /// skeleton clips. Copies of a page that holds still ignore it. A clock that wraps reads as a
    /// seek: the page can't know it loops, so its copies hold until the rows of the new time land.
    pub fn set_page_time(&mut self, range: InstanceRange, seconds: f64) {
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        if let Some(m) = cpu.page_motions.iter_mut().find(|m| m.range == range) {
            m.set_time(seconds);
        }
    }

    /// Whether `model` has a skinned mesh.
    fn is_skinned(&self, model: ModelId) -> bool {
        let cpu = self.model_cpu.get(model.0 as usize);
        cpu.is_some_and(|m| m.skin.is_some())
    }

    /// The copies of a page of one skinned model, one instance slot each, posed like
    /// [`Self::add_skinned`]'s from the page's records, and hidden while those are not resident.
    /// They take the page's flags, section mask and materials as [`Self::add_instance_page`]'s
    /// do, unless `r` names a material set. A page of anything else fails with
    /// [`Error::NotSkinnedPage`].
    ///
    /// Panics if `r.palette` is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn add_skinned_page(&mut self, r: &SkinnedPageRef) -> Result<InstanceRange> {
        let frame = r.frame.map(|f| f.0);
        self.check_groups(
            std::iter::once(r.palette)
                .chain(frame)
                .map(|g| (g, GroupKind::Poses)),
        );
        let protos = self.mounts.page_prototypes(r.page)?;
        let [proto] = protos.as_slice() else {
            return Err(Error::NotSkinnedPage(r.page));
        };
        if let Some(base) = r.material_set {
            self.hold_material_set(proto.model, base, 0)?;
        }
        let motion = self.motion_group(r.page, r.frame)?;
        let placed = self.place_skinned_page(r, proto, motion);
        self.settle_motion(r.page, motion, placed)
    }

    fn place_skinned_page(
        &mut self,
        r: &SkinnedPageRef,
        proto: &PagePrototype,
        motion: Option<TransformGroupId>,
    ) -> Result<(InstanceRange, TransformGroupId)> {
        let page = self.mounts.page(r.page).ok_or(Error::UnknownPage(r.page))?;
        let posable = |m: &ModelCpu| m.skin.is_some() && m.joints > 0;
        if !self
            .model_cpu
            .get(proto.model.0 as usize)
            .is_some_and(posable)
        {
            return Err(Error::NotSkinnedPage(r.page));
        }
        let mut group = Group::of_page(r.page, page, self.frame);
        let cell = IVec3::from_array(page.info.header.cell);
        group.frame = {
            let cpu = self.scene.cpu.lock().unwrap();
            r.frame
                .map(|f| self.group_frame(&cpu, f, cell))
                .transpose()?
        };
        let copies = group.count;
        let cooked = proto.sets.as_ref().filter(|_| r.material_set.is_none());
        let set_entries = cooked.map_or_default(|s| s.len() as u32);
        let (sets_src, sets_out) = self.window.slice::<u32>(self.device, set_entries)?;
        let (group_src, group_out) = self.window.slice::<GroupGpu>(self.device, 1)?;
        let (id, sets) = {
            let cpu = &mut *self.scene.cpu.lock().unwrap();
            let room = self.scene.group_room(cpu, self.device)?;
            let id = room.id;
            let set_base = self
                .scene
                .tables
                .page_sets
                .alloc(self.device, set_entries)?;
            if let Some(set) = cooked {
                cpu.note_page_sets(set_base, set.iter().copied());
                for (o, m) in sets_out.iter_mut().zip(set) {
                    *o = m.0;
                }
                cpu.records.push(Record::values(
                    self.next_seq(),
                    self.scene.tables.page_sets.entry(set_base).cast::<u32>(),
                    sets_src,
                    set_entries,
                ));
            }
            group_out[0] = group.record(id);
            self.scene.put_group(cpu, room, group);
            cpu.records.push(Record::values(
                self.next_seq(),
                self.scene.tables.groups.entry(id),
                group_src,
                1,
            ));
            (TransformGroupId(id), (set_base, set_entries))
        };
        let cooked_set = cooked.map(|_| PAGE_MATERIAL_SET | sets.0);
        let flags = match proto.flags {
            0 => r.flags,
            f => InstanceFlags(f as u8 & r.flags.0),
        };
        let desc = SkinnedDesc {
            model: proto.model,
            copies,
            transforms: motion.unwrap_or(id),
            first: 0,
            palette: r.palette,
            palette_first: r.palette_first,
            material_set: r.material_set.or(cooked_set),
            flags,
            rt_range: r.rt_range,
            user_tag: r.user_tag,
        };
        let placed = self.place_skinned(&desc, proto.mask);
        let range = match placed {
            Ok(range) => range,
            Err(e) => {
                let seq = self.next_seq();
                let cpu = &mut *self.scene.cpu.lock().unwrap();
                self.scene.clear_group(cpu, self.frame, id, seq);
                cpu.skinned_sets_removed.push((self.frame, sets));
                return Err(e);
            }
        };
        let placement = SkinnedPage {
            range,
            group: id,
            page: r.page,
            sets,
        };
        let mut cpu = self.scene.cpu.lock().unwrap();
        cpu.skinned_pages.push(placement);
        cpu.pages_changed = true;
        Ok((range, id))
    }

    /// Zeroes the slot state of new slots. Its `runs` describe runs the PTLAS kernels still
    /// release.
    fn reset_slot_state(&self, range: InstanceRange) {
        let mut records = Vec::new();
        Self::reset_slot_state_with(&self.scene.tables, self.next_seq(), range, &mut records);
        self.scene.cpu.lock().unwrap().records.append(&mut records);
    }

    fn reset_slot_state_with(
        tables: &Tables,
        seq: u64,
        range: InstanceRange,
        records: &mut Vec<Record>,
    ) {
        let state = tables.slot_state.entry(range.first).address().0;
        for word in 0..words(std::mem::offset_of!(SlotStateGpu, runs)) {
            records.push(Record {
                seq,
                dst: state + 4 * u64::from(word),
                count: range.count,
                stride: words(size_of::<SlotStateGpu>()),
                op: Op::Fill(0),
            });
        }
        let held = tables.slot_ptlas.entry(range.first).address().0;
        let n = range.count * words(size_of::<SlotPtlasGpu>());
        records.push(Record::fill(seq, held, n, 0));
    }

    /// `desc.copies` skinned copies of a model with a skinned mesh, one instance slot each.
    /// Every frame the scene is updated each copy takes one cut by its distance from the
    /// focus, skins it with its palette entries into its own vertex arrays, rasters it and,
    /// inside `rt_range`, traces it through a cluster BLAS built from the cut's cluster
    /// templates, in the PTLAS global partition. Copies skin whether or not a view shows
    /// them, and take the candidate class of the model's own materials as in
    /// [`Self::add_instances`]. Fails with [`Error::NotResident`] as that does. Panics if the
    /// model's mesh has no skin or the model no skeleton, or if `desc.transforms` or
    /// `desc.palette` is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn add_skinned(&mut self, desc: &SkinnedDesc) -> Result<InstanceRange> {
        self.check_groups([
            (desc.transforms, GroupKind::Placements),
            (desc.palette, GroupKind::Poses),
        ]);
        self.placeable(desc.model)?;
        if let Some(base) = desc.material_set {
            self.hold_material_set(desc.model, base, 0)?;
        }
        self.place_skinned(desc, 0)
    }

    /// [`Self::add_skinned`] for a base that may name the pages' material sets, with every copy
    /// hiding the sections of `section_mask`.
    fn place_skinned(&mut self, desc: &SkinnedDesc, section_mask: u16) -> Result<InstanceRange> {
        let model = self.model_cpu[desc.model.0 as usize];
        let shape = model
            .skin
            .unwrap_or_else(|| panic!("{:?} has no skinned mesh", desc.model));
        assert!(model.joints > 0, "{:?} has no skeleton", desc.model);
        let arrays = CopyArrays::new(self.device, desc.copies, shape.vertices, shape.clusters)?;
        let ranks = model.emissive_stride;
        // Window room comes first, so nothing fails once the copies hold slots.
        let (records_src, records) = self.window.slice::<CopyGpu>(self.device, desc.copies)?;
        let (skinned_src, skinned) = self.window.slice::<SkinnedGpu>(self.device, desc.copies)?;
        let (states_src, states) = self
            .window
            .slice::<SkinStateGpu>(self.device, desc.copies)?;
        let (range, entry, placed) = {
            let cpu = &mut *self.scene.cpu.lock().unwrap();
            let first = self
                .scene
                .take_awake_slots(cpu, self.device, desc.copies, self.frame)?;
            let entry = match self.scene.take_skinned(cpu, self.device, desc.copies) {
                Ok(entry) => entry,
                Err(e) => {
                    cpu.slots.free(first, desc.copies);
                    return Err(e);
                }
            };
            let entries = self
                .scene
                .take_entries(cpu, self.device, desc.copies * ranks);
            let emissive = match entries {
                Ok(emissive) => emissive,
                Err(e) => {
                    cpu.slots.free(first, desc.copies);
                    self.scene.free_skinned(cpu, entry, desc.copies);
                    return Err(e);
                }
            };
            let mut alike = Placed {
                record: PlacedGpu {
                    group: desc.transforms.0,
                    model: desc.model.0,
                    material_base: desc.material_set.unwrap_or(NO_MATERIAL_SET),
                    pose_group: desc.palette.0,
                    pose_index: entry.wrapping_sub(first),
                    rt_range: half::f16::from_f32(desc.rt_range).to_bits(),
                    user_tag: desc.user_tag,
                    ..Zeroable::zeroed()
                },
                shown: Shown::Model(desc.model),
                set: 0,
            };
            alike.take_entries(first, emissive, ranks);
            let placed = match self.hold_placed(cpu, alike, desc.copies) {
                Ok(placed) => placed,
                Err(e) => {
                    cpu.slots.free(first, desc.copies);
                    self.scene.free_skinned(cpu, entry, desc.copies);
                    cpu.emissive.free(emissive, desc.copies * ranks);
                    return Err(e);
                }
            };
            cpu.skinned_end = cpu.skinned.end(self.scene.tables.skinned.capacity());
            cpu.skinning |= desc.copies > 0;
            cpu.skinned_sections = cpu.skinned_sections.max(model.sections);
            cpu.slot_holds[first as usize..(first + desc.copies) as usize].fill(SlotHold {
                placed,
                mask: section_mask,
            });
            cpu.hold_slots(alike.groups(), first, desc.copies);
            let range = InstanceRange {
                first,
                count: desc.copies,
            };
            cpu.awake.wake(self.frame, range);
            if ranks > 0 {
                cpu.entry_jobs.push(range);
            }
            cpu.hold_mask(Some(desc.model), section_mask, desc.copies);
            cpu.ptlas.place_skinned(first, desc.copies);
            cpu.copies.hold(alike.copy(), desc.copies);
            (range, entry, placed)
        };
        let first = range.first;
        self.push(Record::values(
            self.next_seq(),
            self.scene.tables.copies.entry(first),
            records_src,
            desc.copies,
        ));
        for (copy, r) in (0..).zip(records.iter_mut()) {
            *r = CopyGpu {
                placed,
                group_index: desc.first + copy,
                flags: (desc.flags.0 & InstanceFlags::CONSUMER) | InstanceFlags::SKINNED,
                page_flags: COPY_PLACED as u8,
                debug_lod: 0,
                own: u32::from(section_mask) << 16,
            };
        }
        self.push(Record::values(
            self.next_seq(),
            self.scene.tables.skinned.entry(entry),
            skinned_src,
            desc.copies,
        ));
        for (copy, k) in (0..).zip(skinned.iter_mut()) {
            let [positions, previous, normals, tangents, boxes] = arrays.of(copy);
            *k = SkinnedGpu {
                positions: positions.cast(),
                previous: previous.cast(),
                normals: normals.cast(),
                tangents: tangents.cast(),
                boxes: boxes.cast(),
                slot: first + copy,
                palette_group: desc.palette.0,
                palette_first: desc.palette_first + copy * model.joints,
                joint_count: model.joints,
            };
        }
        self.push(Record::values(
            self.next_seq(),
            self.scene.tables.skin_state.entry(entry),
            states_src,
            desc.copies,
        ));
        states.fill(SkinStateGpu {
            cut: u32::MAX,
            ..Zeroable::zeroed()
        });
        self.reset_slot_state(range);
        self.scene.cpu.lock().unwrap().skins.push(SkinRange {
            slots: range,
            entry,
            arrays,
            live: desc.copies,
        });
        Ok(range)
    }

    /// One past the entries of set `set` from base `base` of the consumer's material sets, one
    /// per section of `model`.
    fn material_set_end(&self, model: ModelId, base: u32, set: u8) -> u64 {
        let sections = self
            .model_cpu
            .get(model.0 as usize)
            .map_or_default(|m| m.sections);
        u64::from(base) + (u64::from(set) + 1) * u64::from(sections)
    }

    /// Gives the consumer's material sets the entries of set `set` from base `base`, one per
    /// section of `model`, as [`Scene::reserve_material_sets`] does.
    fn hold_material_set(&self, model: ModelId, base: u32, set: u8) -> Result<()> {
        let end = self.material_set_end(model, base, set);
        self.scene.reserve_material_sets(self.device, end)
    }

    /// Panics unless each group is the null group or one the consumer made of the kind it is
    /// named as. Kernels index the group table by it unbounded, and a group created later can
    /// take an id no group holds. orr's own groups hold a page's records or what it poses, and
    /// a group read as the other kind holds transforms in another space.
    fn check_groups(&self, groups: impl IntoIterator<Item = (TransformGroupId, GroupKind)>) {
        // Found under the lock and raised after it, so a refused call leaves the scene usable.
        let refused = {
            let cpu = self.scene.cpu.lock().unwrap();
            groups.into_iter().find_map(|(group, kind)| {
                if group.0 == 0 {
                    return None;
                }
                match cpu.groups.get(group) {
                    Some(g) if g.kind == Some(kind) => None,
                    Some(Group { kind: Some(k), .. }) => {
                        Some(format!("{group:?} is a {k:?} group, not {kind:?}"))
                    }
                    _ => Some(format!("{group:?} is not a group the consumer made")),
                }
            })
        };
        if let Some(why) = refused {
            panic!("{why}");
        }
    }

    /// Refuses a model without a mesh and one no ready mount or live edit holds: the model
    /// table holds no record for it, or that of an unmounted pack's model.
    fn placeable(&self, model: ModelId) -> Result<()> {
        if self.mounts.is_live(model) {
            return Ok(());
        }
        // A resident model without a mesh keeps its forms; unmounting clears them.
        let forms = self.forms.get(model.0 as usize);
        Err(if forms.is_some_and(ModelForms::any) {
            Error::NoMesh(model)
        } else {
            Error::NotResident(model)
        })
    }

    /// Replaces the flags of every copy in `range`.
    pub fn set_instance_flags(&mut self, range: InstanceRange, flags: InstanceFlags) {
        const FLAGS: usize = std::mem::offset_of!(CopyGpu, flags);
        const PAGE_FLAGS: usize = std::mem::offset_of!(CopyGpu, page_flags);
        const { assert!(FLAGS / 4 == PAGE_FLAGS / 4, "one word holds both") };
        let shift = 8 * (FLAGS % 4);
        let flagged = PAGE_COPY_FLAGGED << (8 * (PAGE_FLAGS % 4));
        self.push(Record {
            seq: self.next_seq(),
            dst: self.scene.copy_word(range.first, FLAGS & !3),
            count: range.count,
            stride: words(size_of::<CopyGpu>()),
            op: Op::Masked {
                value: u32::from(flags.0 & InstanceFlags::CONSUMER) << shift | flagged,
                mask: u32::from(InstanceFlags::CONSUMER) << shift | flagged,
            },
        });
    }

    /// Holds the copies of `range` at one DAG level or scales their errors, in raster and ray
    /// tracing; `None` lets them choose their cuts again.
    pub fn debug_lod(&mut self, range: InstanceRange, lod: Option<DebugLod>) {
        let byte = std::mem::offset_of!(CopyGpu, debug_lod);
        let shift = 8 * (byte % 4);
        self.push(Record {
            seq: self.next_seq(),
            dst: self.scene.copy_word(range.first, byte & !3),
            count: range.count,
            stride: words(size_of::<CopyGpu>()),
            op: Op::Masked {
                value: u32::from(DebugLod::bits(lod)) << shift,
                mask: 0xffff << shift,
            },
        });
    }

    /// Sets the variant words of copies `first..` of `range`. Ray tracing hides a copy's
    /// masked sections through BLAS built per (model, cut, mask) the first frame a copy
    /// names the mask and freed once no copy names it; a mask hides an animated part's instance
    /// only when it covers every section of the part.
    ///
    /// Panics if a variant names a set other than 0 on a cooked page's base, or lands on a copy
    /// of a cooked instance page or one from
    /// [`add_chosen_instances`](Self::add_chosen_instances).
    pub fn copy_variants(
        &mut self,
        range: InstanceRange,
        first: u32,
        variants: &[CopyVariant],
    ) -> Result<()> {
        let count = variants.len() as u32;
        assert!(
            first + count <= range.count,
            "variants {first}+{count} outside {range:?}"
        );
        let slot = range.first + first;
        let slots = slot as usize..(slot + count) as usize;
        let (mut chosen, mut past, mut end) = (false, None, 0);
        let on_page = {
            let cpu = self.scene.cpu.lock().unwrap();
            for (v, hold) in variants.iter().zip(&cpu.slot_holds[slots.clone()]) {
                let alike = cpu.placed.get(hold.placed);
                chosen |= matches!(alike.shown, Shown::OneOf(_));
                match alike.row() {
                    None => {}
                    Some((_, base, _)) if base & PAGE_MATERIAL_SET != 0 => {
                        past = past.max(Some(v.material_set).filter(|&set| set != 0));
                    }
                    Some((model, base, _)) => {
                        end = end.max(self.material_set_end(model, base, v.material_set));
                    }
                }
            }
            cpu.pages
                .iter()
                .any(|p| p.range.first < slot + count && slot < p.range.first + p.range.count)
        };
        assert!(
            !on_page,
            "copies of a cooked page take their variants from the page"
        );
        assert!(
            !chosen,
            "a variant is of one model, and these copies show one of several"
        );
        if let Some(set) = past {
            panic!("material set {set} of a cooked page's base, which holds one");
        }
        self.scene.reserve_material_sets(self.device, end)?;
        let (src, out) = self.window.slice::<CopyVariant>(self.device, count)?;
        let (placed_src, placed_out) = self.window.slice::<u32>(self.device, count)?;
        out.copy_from_slice(variants);
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        // What copies turn to, by what they share now and the set they turn to, with how many do. All
        // are held before any copy leaves its own.
        let mut turned: BTreeMap<(u32, u8), (u32, u32)> = BTreeMap::new();
        let turns = |cpu: &SceneCpu, placed: u32, set: u8| {
            let alike = cpu.placed.get(placed);
            alike.row().is_some() && alike.set != set
        };
        for (v, hold) in variants.iter().zip(&cpu.slot_holds[slots.clone()]) {
            if turns(cpu, hold.placed, v.material_set) {
                turned.entry((hold.placed, v.material_set)).or_default().1 += 1;
            }
        }
        let mut short = None;
        for (&(from, set), (to, copies)) in &mut turned {
            let alike = Placed {
                set,
                ..*cpu.placed.get(from)
            };
            match self.hold_placed(cpu, alike, *copies) {
                Ok(held) => *to = held,
                Err(e) => {
                    short = Some(e);
                    break;
                }
            }
        }
        let seq = self.next_seq();
        if let Some(e) = short {
            for (to, copies) in turned.into_values().filter(|&(to, _)| to != 0) {
                self.scene.leave_placed(cpu, seq, to, copies, self.frame);
            }
            return Err(e);
        }
        for ((i, v), out) in slots.zip(variants).zip(placed_out) {
            let mut hold = cpu.slot_holds[i];
            let model = cpu.placed.get(hold.placed).model();
            let sections = model.map_or(0, |m| self.model_cpu[m.0 as usize].sections);
            let mask = (u32::from(v.section_mask) & ((1 << sections.min(16)) - 1)) as u16;
            if mask != hold.mask {
                cpu.leave_mask(model, hold.mask, 1);
                cpu.hold_mask(model, mask, 1);
                hold.mask = mask;
            }
            if turns(cpu, hold.placed, v.material_set) {
                hold.placed = turned[&(hold.placed, v.material_set)].0;
            }
            *out = hold.placed;
            cpu.slot_holds[i] = hold;
        }
        let own = (std::mem::offset_of!(CopyGpu, own), src.address().0);
        let shared = (
            std::mem::offset_of!(CopyGpu, placed),
            placed_src.address().0,
        );
        let fields = if turned.is_empty() {
            &[own][..]
        } else {
            &[own, shared][..]
        };
        for &(field, src) in fields {
            cpu.records.push(Record {
                seq: self.next_seq(),
                dst: self.scene.copy_word(range.first + first, field),
                count,
                stride: words(size_of::<CopyGpu>()),
                op: Op::Copy(src),
            });
        }
        for ((from, _), (_, copies)) in turned {
            self.scene.leave_placed(cpu, seq, from, copies, self.frame);
        }
        Ok(())
    }

    /// The entry of `SceneCpu::placed` for `copies` more copies placed by hand that share `alike`.
    fn hold_placed(&self, cpu: &mut SceneCpu, alike: Placed, copies: u32) -> Result<u32> {
        if copies == 0 {
            return Ok(0);
        }
        match cpu.placed.share(&alike, copies) {
            Some(held) => Ok(held),
            None => self.add_placed(cpu, alike, copies, true),
        }
    }

    /// A new entry of `SceneCpu::placed` for `copies` copies that share `alike`, holding the set row
    /// they show, whose run they take. Copies placed `by_hand` may share it later.
    fn add_placed(
        &self,
        cpu: &mut SceneCpu,
        mut alike: Placed,
        copies: u32,
        by_hand: bool,
    ) -> Result<u32> {
        let row = alike.row();
        if let Some(key) = row {
            let model = key.0;
            alike.record.run = self.scene.hold_set_row(
                cpu,
                self.device,
                self.window,
                self.next_seq(),
                key,
                self.model_cpu[model.0 as usize].sections,
                (self.mounts.rows.get(&model)).expect("a placeable model has a row"),
                self.materials,
            )?;
        }
        let table = &self.scene.tables.placed;
        let held = (cpu.placed).add(self.device, table, alike, copies, by_hand);
        if let (Err(_), Some(key)) = (&held, row) {
            self.scene.release_set_row(cpu, self.next_seq(), key);
        }
        held
    }

    /// Entries `first..first + count` of the scene's material sets, which hold every entry a
    /// write or a copy names; the others read as `MaterialId(0)`.
    pub fn material_sets(&mut self, first: u32, count: u32) -> Result<&'f mut [MaterialId]> {
        let end = u64::from(first) + u64::from(count);
        self.scene.reserve_material_sets(self.device, end)?;
        let out = self.upload(self.scene.tables.material_sets.entry(first), count)?;
        Scene::note_material_sets(&mut self.scene.cpu.lock().unwrap(), first, count);
        Ok(out)
    }

    /// Empties the slots of `range` and their emissive list entries; they are reused once
    /// this frame has completed.
    pub fn remove(&mut self, range: InstanceRange) {
        let seq = self.next_seq();
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        self.scene.empty_slots(cpu, range, self.frame, seq);
        cpu.removed.push((self.frame, range));
        cpu.ptlas.remove(range.first, range.count, self.frame);
    }

    /// Sets or clears producer `id`. Setting allocates its batch and build memory and resets
    /// its counts; its templates build this frame. A producer set for the first time takes an
    /// entry of the scene's producer table, which grows to hold what is set, and the device's
    /// PTLAS takes an instance in its global partition for every entry up to the highest held:
    /// a set past what it takes beside what else is in use fails. A producer set again keeps
    /// its entry, and the memory it held is freed once this frame has completed; a cleared one
    /// gives its entry up, which [`Self::producer_entry`] names no more. Panics if `desc`'s
    /// transform group is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn set_producer(&mut self, id: ProducerId, desc: Option<&ProducerDesc<'_>>) -> Result<()> {
        match desc {
            Some(d) => self.set_entry(Some(id), d, None, None).map(drop),
            None => self.clear_entry(id),
        }
    }

    /// The entry of the scene's producer table that producer `id` holds while it is set: what
    /// kernels index [`SceneRoot::producers`], [`batches`](SceneRoot::batches) and
    /// [`patches`](SceneRoot::patches) by, and how a surface's input and a drawn record name the
    /// producer.
    pub fn producer_entry(&self, id: ProducerId) -> Option<u32> {
        self.scene.producer_entry(id)
    }

    /// Sets or clears producer entry `id` as one copy of a model's subdivision cage. Every
    /// frame the scene is updated, the copy evaluates its cage's base patches on the limit
    /// surface (skinned copies after posing the cage by their palette entries) and orr's
    /// tessellator dices them at rates from the scene's foci, displaced through
    /// `desc.displacement`, into the clusters raster and ray tracing draw. Faces near
    /// extraordinary vertices and creases were refined to the cage's isolation level when
    /// it cooked; each patch dices like any other. Each diced cluster takes the class and alpha
    /// test of the material it binds. The copy ends with its model's pack or edit, and `id` then
    /// names nothing until it is set again. Panics with materials for another section count, a
    /// palette for a cage without skin or a model without a skeleton, or a transform or palette
    /// group that is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn set_subd(&mut self, id: ProducerId, desc: Option<&SubdDesc<'_>>) -> Result<()> {
        let Some(d) = desc else {
            return self.clear_entry(id);
        };
        let (forms, palette) = self.forms_of(d.model, d.palette);
        let cage = subd::check(d, forms.and_then(|f| f.cage.as_ref()), palette)?;
        let materials = if d.materials.is_empty() {
            &cage.materials[..]
        } else {
            d.materials
        };
        let producer = ProducerDesc {
            max_clusters: d.max_clusters,
            max_vertices: d.max_vertices,
            max_segments: 0,
            points: false,
            update: ProducerUpdate::EveryFrame,
            topologies: &[],
            max_direct_clusters: 0,
            tessellated: true,
            max_patch_clusters: cage.shape.clusters,
            max_patch_vertices: cage.shape.vertices,
            displacement: d.displacement,
            // The texture displacement, which also serves ids nothing links, passes its heights
            // through the frames; a linked one may or may not, so its reach only grows.
            displacement_reach: match d.displacement {
                0 => d.displacement_reach * cage.shape.stretch,
                _ => d.displacement_reach * cage.shape.stretch.max(1.0),
            } + cage.shape.deviation,
            displaced_by_place: false,
            displaced_words: false,
            opacity: Opacity::Sections,
            materials,
            transform: d.transform,
            origin: d.origin,
            previous_positions: d.palette.is_some(),
            vertex_user: false,
            vertex_colors: cage.shape.colored,
            generated_records: false,
            flags: d.flags,
            drawn: 0,
            user_tag: d.user_tag,
        };
        let copy = ModelCopy {
            model: d.model,
            palette,
            form: CopyForm::Cage(cage),
        };
        self.set_entry(Some(id), &producer, Some(&copy), None)
            .map(drop)
    }

    /// Sets or clears producer entry `id` as one copy of a section of a model's groom, whose
    /// strands raster and ray tracing draw as those of any strand entry
    /// ([`ProducerDesc::max_segments`]), each segment with its strand's index in the section as its
    /// user word. A copy with a palette is posed every frame the scene is updated, and its strands
    /// widen and thin with the joints that move them; one at rest costs later frames nothing
    /// ([`GroomPose`]). The copy ends with its model's pack, and `id` then names nothing
    /// until it is set again. Panics with a section the groom does not have, a palette for a groom
    /// without skin or a model without a skeleton, or a transform or palette group that is neither
    /// the null group nor one from [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn set_groom(&mut self, id: ProducerId, desc: Option<&GroomDesc>) -> Result<()> {
        let Some(d) = desc else {
            return self.clear_entry(id);
        };
        let palette = match d.pose {
            GroomPose::Palette(group, first) => Some((group, first)),
            GroomPose::Rest | GroomPose::Points { .. } => None,
        };
        let (forms, palette) = self.forms_of(d.model, palette);
        let groom = groom::check(d, forms.and_then(|f| f.groom.as_ref()), palette)?;
        let section = &groom.groom.sections[d.section as usize];
        let moves = d.pose != GroomPose::Rest;
        let producer = ProducerDesc {
            max_vertices: section.vertices.count,
            max_segments: section.segments(),
            update: match moves {
                true => ProducerUpdate::EveryFrame,
                false => ProducerUpdate::Static,
            },
            materials: &[d.material.unwrap_or(groom.materials[d.section as usize])],
            transform: d.transform,
            previous_positions: moves,
            vertex_colors: groom.colored(),
            flags: d.flags,
            user_tag: d.user_tag,
            ..ProducerDesc::default()
        };
        let copy = ModelCopy {
            model: d.model,
            palette,
            form: CopyForm::Groom(groom.fill(d, palette)),
        };
        self.set_entry(Some(id), &producer, Some(&copy), None)
            .map(drop)
    }

    /// Sets or clears producer entry `id` as a field of Gaussian splats, which every ray meets: the
    /// camera's where it traces them ([`crate::ViewDesc`]), reflections, bounces and shadows. A ray
    /// stops at a splat with its opacity as the chance, so a field shows through accumulated or
    /// denoised frames. Its splats emit and scatter nothing: they light other surfaces through
    /// the rays that meet them, not through light sampling, and shadow them. Panics with a transform
    /// group that is neither the null group nor one from
    /// [`create_transform_group`](SceneWriter::create_transform_group).
    pub fn set_splats(&mut self, id: ProducerId, desc: Option<&SplatsDesc<'_>>) -> Result<()> {
        match desc {
            Some(d) => self.put_splats(Some(id), d).map(drop),
            None => self.clear_entry(id),
        }
    }

    /// The field of `d` as producer entry `id`, or as one without a name of its own; returns the index
    /// of the entry.
    pub(crate) fn put_splats(&self, id: Option<ProducerId>, d: &SplatsDesc<'_>) -> Result<u32> {
        let producer = ProducerDesc {
            update: ProducerUpdate::Static,
            // For its run of hit records: its splats show nothing of the material.
            materials: &[MaterialId(0)],
            transform: d.transform,
            flags: InstanceFlags(0),
            ..ProducerDesc::default()
        };
        self.set_entry(id, &producer, None, Some(d))
    }

    /// The forms of `model`, and `palette` with the joints of the model's skeleton. Panics if the
    /// palette's group is neither the null group nor one the consumer made for poses.
    fn forms_of(
        &self,
        model: ModelId,
        palette: Option<(TransformGroupId, u32)>,
    ) -> (Option<&'f ModelForms>, Option<Palette>) {
        self.check_groups(palette.map(|(group, _)| (group, GroupKind::Poses)));
        let i = model.0 as usize;
        let joints = self.model_cpu.get(i).map_or_default(|m| m.joints);
        let palette = palette.map(|(group, first)| Palette {
            group: group.0,
            first,
            joints,
        });
        (self.forms.get(i), palette)
    }

    fn clear_entry(&self, id: ProducerId) -> Result<()> {
        if let Some(index) = self.scene.producer_entry(id) {
            self.end_entry(index);
        }
        Ok(())
    }

    /// Clears the producer entry of index `index`.
    pub(crate) fn end_entry(&self, index: u32) {
        let seq = self.next_seq();
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        self.scene
            .end_producer(cpu, index as usize, self.frame, seq);
    }

    /// Sets the producer entry named `id`, or a new one without a name; returns its index.
    fn set_entry(
        &self,
        id: Option<ProducerId>,
        d: &ProducerDesc<'_>,
        copy: Option<&ModelCopy<'_>>,
        splats: Option<&SplatsDesc<'_>>,
    ) -> Result<u32> {
        self.check_groups([(d.transform.0, GroupKind::Placements)]);
        let mut b = producer::build(self.device, d, self.patterns, copy)?;
        if let Some(s) = splats {
            s.field.fill(s.white_nits, &mut b);
        }
        // Window room comes first, then the producer's entries, so nothing is recorded unless
        // all of it is.
        let n = (b.static_bytes.len() / 4) as u32;
        let (static_src, words) = self.window.slice::<u32>(self.device, n)?;
        bytemuck::cast_slice_mut(words).copy_from_slice(&b.static_bytes);
        let (record_src, record) = self.window.slice::<ProducerGpu>(self.device, 1)?;
        let (entry_src, entry) = self.window.slice::<EmissiveGpu>(self.device, 1)?;
        let batch = self.window.put(self.device, &b.batch)?;
        let patches = self.window.put(self.device, &b.patches)?;
        let tess = self.window.put(self.device, &TessStateGpu::zeroed())?;
        let built = self.window.put(self.device, &b.state)?;
        let t = &self.scene.tables;
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let named = id.and_then(|id| cpu.producer_ids.get(&id.0));
        let held = named.map(|&index| {
            let held = cpu.producers[index as usize].as_ref();
            let held = held.expect("a named entry holds a producer");
            (index, held.emissive, held.max_clusters, held.runs)
        });
        // The lists kept per producer cluster count the set producers' clusters in 32 bits.
        let clusters = u64::from(cpu.producer_clusters) - held.map_or_default(|h| u64::from(h.2))
            + u64::from(b.producer.max_clusters);
        let clusters = u32::try_from(clusters).map_err(|_| Error::Capacity {
            what: "producer clusters",
            capacity: u32::MAX,
        })?;
        let room = cpu.producer_cluster_room;
        let cluster_room = if clusters > room {
            grown("producer clusters", room, clusters - room, u32::MAX)?
        } else {
            room
        };
        // A run per material: one set again keeps its row while its materials keep their count,
        // and its runs take its new materials. A new row's runs come first, so nothing fails once
        // the entry is taken.
        let count = d.materials.len() as u32;
        let kept = held.map(|h| h.3).filter(|&(_, n)| n == count);
        let fresh = match kept {
            Some(_) => None,
            None => {
                let (src, out) = self.window.slice::<RunGpu>(self.device, count)?;
                Some((t.runs.alloc(self.device, count)?, src, out))
            }
        };
        let (index, emissive) = match held {
            // A producer set again keeps its entries.
            Some((index, emissive, ..)) => (index, emissive),
            None => {
                let taken = self
                    .scene
                    .producer_room(cpu, self.device)
                    .and_then(|room| match self.scene.take_entries(cpu, self.device, 1) {
                        Ok(emissive) => Ok((self.scene.take_producer(cpu, room), emissive)),
                        Err(e) => {
                            let (entry, held) = (room.entry, room.held);
                            self.scene
                                .release_producer(cpu, entry, held, room.tables.as_ref());
                            Err(e)
                        }
                    });
                match taken {
                    Ok(taken) => taken,
                    Err(e) => {
                        if let Some((first, ..)) = fresh {
                            t.runs.free(first, count);
                        }
                        return Err(e);
                    }
                }
            }
        };
        if let Some(id) = id {
            cpu.producer_ids.insert(id.0, index);
        }
        cpu.producer_clusters = clusters;
        cpu.producer_cluster_room = cluster_room;
        let runs = match fresh {
            Some((first, src, out)) => {
                if let Some((old, n)) = held.map(|h| h.3) {
                    self.scene.free_runs(cpu, self.next_seq(), old, n);
                }
                out.copy_from_slice(&producer_rows(index, count));
                cpu.records.push(Record::values(
                    self.next_seq(),
                    t.runs.entry(first),
                    src,
                    count,
                ));
                first
            }
            None => kept.expect("a kept row").0,
        };
        cpu.hits.note(runs, count);
        record[0] = ProducerGpu {
            emissive,
            runs,
            ..b.record
        };
        entry[0] = EmissiveGpu {
            kind: EMISSIVE_PRODUCER,
            source: index,
            ..Zeroable::zeroed()
        };
        let mut producer = b.producer;
        // Its clusters trace as glass whatever their material.
        if d.opacity == Opacity::Dielectric
            && d.materials
                .iter()
                .any(|&m| !self.materials.bounds_interior(m))
        {
            producer.features |= crate::SceneFeatures::THIN_DIELECTRICS;
        }
        producer.emissive = emissive;
        producer.runs = (runs, count);
        producer.id = id;
        let state = t.producer_state.entry(index).address().0;
        // A tessellated entry's kernel emits against its patch batch's counts.
        let patch_counts =
            (producer.emit_counts != producer.counts).then_some(producer.emit_counts);
        let counts = std::iter::once(producer.counts).chain(patch_counts);
        cpu.records.extend([
            Record::values(self.next_seq(), b.static_at, static_src, n),
            Record::values(self.next_seq(), t.producers.entry(index), record_src, 1),
            Record::values(self.next_seq(), t.batches.entry(index), batch, 1),
            Record::values(self.next_seq(), t.patches.entry(index), patches, 1),
            Record::values(self.next_seq(), t.tess_state.entry(index), tess, 1),
            Record::values(
                self.next_seq(),
                self.scene.emissive_entry(emissive),
                entry_src,
                1,
            ),
        ]);
        for c in counts {
            cpu.records
                .push(Record::fill(self.next_seq(), c.address().0, 4, 0));
        }
        // All but what its PTLAS instance was written with, which the scene pass compares with the
        // record.
        let flags = std::mem::offset_of!(ProducerStateGpu, rt_flags);
        let key = std::mem::offset_of!(ProducerStateGpu, rt_key);
        let after_key = key + size_of_val(&ProducerStateGpu::zeroed().rt_key);
        for (at, end) in [
            (0, flags),
            (flags + size_of::<u32>(), key),
            (after_key, size_of::<ProducerStateGpu>()),
        ] {
            let (to, from) = (state + at as u64, built.address().0 + at as u64);
            cpu.records.push(Record::copy(
                self.next_seq(),
                to,
                from,
                ((end - at) / 4) as u32,
            ));
        }
        cpu.count_users(producer.groups, 1);
        if let Some(old) = cpu.producers[index as usize].replace(producer) {
            cpu.count_users(old.groups, -1);
            cpu.retired.push((self.frame, old));
        }
        Ok(index)
    }

    /// Adds `light` from this frame on, under the lowest id the scene holds free: its entry in
    /// the scene's light table, which grows to hold the highest id handed out. A sphere of
    /// non-zero radius and a rect also stand in the scene's ray tracing as a proxy that only
    /// the BSDF rays of paths meet, weighed against light sampling, and the device's PTLAS
    /// takes an instance in its global partition for every id up to the highest with a proxy:
    /// an add or set past what it takes beside what else is in use fails, leaving the scene as
    /// it was. Camera, lens, shadow and G-buffer rays do not see a proxy, so a light casts no
    /// shadow and has no body in the image; a lamp the camera sees is an emissive instance.
    pub fn add_light(&mut self, light: &Light) -> Result<LightId> {
        let id = LightId(self.scene.cpu.lock().unwrap().light_ids.next());
        self.put_light(id, light)?;
        self.scene.cpu.lock().unwrap().light_ids.take(id.0);
        Ok(id)
    }

    /// Sets light `id`, which [`Self::add_light`] handed out, to `light` from this frame on.
    pub fn set_light(&mut self, id: LightId, light: &Light) -> Result<()> {
        if !self.scene.cpu.lock().unwrap().light_ids.holds(id.0) {
            return Err(Error::UnknownLight(id));
        }
        self.put_light(id, light)
    }

    /// Removes light `id` from this frame on; the scene hands its id out again once this frame
    /// has completed.
    pub fn remove_light(&mut self, id: LightId) -> Result<()> {
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        if !cpu.light_ids.holds(id.0) {
            return Err(Error::UnknownLight(id));
        }
        let seq = self.next_seq();
        self.scene.empty_light(cpu, id, seq);
        cpu.light_ids.remove(id.0, self.frame);
        Ok(())
    }

    fn put_light(&mut self, id: LightId, light: &Light) -> Result<()> {
        let proxied = (matches!(
            light,
            Light::Sphere { radius, .. } if *radius > 0.0
        ) || matches!(light, Light::Rect { .. }))
            && crate::lights::casts_shadows(light);
        let table = &self.scene.tables.lights;
        let held = table.capacity();
        let entries = if id.0 < held {
            held
        } else {
            grown_to_hold("lights", held, id.0, table.limit())?
        };
        // Window room, then the PTLAS's, then the table's memory, each before anything
        // changes: a set that finds one missing leaves the scene as it was, and an id the PTLAS
        // refuses takes no memory.
        let (src, out) = self.window.slice::<LightGpu>(self.device, 1)?;
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let proxy = proxied
            .then(|| cpu.ptlas.light_room(self.device, id.0))
            .transpose()?;
        let room = table.room(self.device, entries)?;
        if let Some(proxy) = proxy {
            cpu.ptlas.take_room(proxy);
        }
        table.grow(room, entries);
        cpu.ptlas.set_light(id.0, proxied);
        cpu.lights.set(id.0, Some(light));
        out[0] = light_gpu(light, cpu.origin_cell, self.cell_log2);
        cpu.records
            .push(Record::values(self.next_seq(), table.entry(id.0), src, 1));
        Ok(())
    }

    /// Adds `decal` from this frame on, under the lowest id the scene holds free: its entry in
    /// the scene's decal table, which grows to hold the highest id handed out.
    pub fn add_decal(&mut self, decal: &Decal) -> Result<DecalId> {
        let id = DecalId(self.scene.cpu.lock().unwrap().decal_ids.next());
        self.put_decal(id, decal)?;
        self.scene.cpu.lock().unwrap().decal_ids.take(id.0);
        Ok(id)
    }

    /// Sets decal `id`, which [`Self::add_decal`] handed out, to `decal` from this frame on.
    pub fn set_decal(&mut self, id: DecalId, decal: &Decal) -> Result<()> {
        if !self.scene.cpu.lock().unwrap().decal_ids.holds(id.0) {
            return Err(Error::UnknownDecal(id));
        }
        self.put_decal(id, decal)
    }

    /// Removes decal `id` from this frame on; the scene hands its id out again once this frame
    /// has completed.
    pub fn remove_decal(&mut self, id: DecalId) -> Result<()> {
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        if !cpu.decal_ids.holds(id.0) {
            return Err(Error::UnknownDecal(id));
        }
        let seq = self.next_seq();
        self.scene.empty_decal(cpu, id, seq);
        cpu.decal_ids.remove(id.0, self.frame);
        Ok(())
    }

    /// Adds `dome` from this frame on, under the lowest id the scene holds free: its light adds
    /// to the linked environment's and every other dome's.
    pub fn add_dome(&mut self, dome: &Dome) -> DomeId {
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let id = cpu.dome_ids.next();
        cpu.dome_ids.take(id);
        let at = id as usize;
        if at >= cpu.domes.len() {
            cpu.domes.resize(at + 1, None);
        }
        cpu.domes[at] = Some(*dome);
        cpu.domes_changed = true;
        DomeId(id)
    }

    /// Removes dome `id` from this frame on; the scene hands its id out again once this frame
    /// has completed.
    pub fn remove_dome(&mut self, id: DomeId) -> Result<()> {
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        if !cpu.dome_ids.holds(id.0) {
            return Err(Error::UnknownDome(id));
        }
        cpu.domes[id.0 as usize] = None;
        cpu.domes_changed = true;
        cpu.dome_ids.remove(id.0, self.frame);
        Ok(())
    }

    fn put_decal(&mut self, id: DecalId, decal: &Decal) -> Result<()> {
        let table = &self.scene.tables.decals;
        let held = table.capacity();
        if id.0 >= held {
            let entries = grown_to_hold("decals", held, id.0, table.limit())?;
            table.reserve(self.device, entries)?;
        }
        let copy = self.staged(table.entry(id.0), &decal_gpu(decal, self.cell_log2))?;
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let at = id.0 as usize;
        if at >= cpu.decals.len() {
            cpu.decals.resize(at + 1, None);
        }
        cpu.decals[at] = Some(listing(decal, self.cell_log2));
        if decal.channels.0 & DecalChannels::EMISSION.0 != 0 {
            cpu.emission_decals.insert(id, decal.material);
        } else {
            cpu.emission_decals.remove(&id);
        }
        cpu.decals_changed = true;
        cpu.records.push(copy);
        Ok(())
    }

    /// Sets or clears medium proxy `id`, from this frame on. An id is the proxy's entry in the
    /// scene's proxy table, which grows to hold the highest id set, and the device's PTLAS
    /// takes an instance in its global partition for every id up to it: a set past what it
    /// takes beside what else is in use fails.
    pub fn set_medium_proxy(
        &mut self,
        id: MediumProxyId,
        proxy: Option<&MediumProxy>,
    ) -> Result<()> {
        let table = &self.scene.tables.proxies;
        let held = table.capacity();
        let entries = if id.0 < held {
            held
        } else if proxy.is_some() {
            grown_to_hold("medium proxies", held, id.0, table.limit())?
        } else {
            // An id past the table holds no proxy to clear.
            return Ok(());
        };
        // As `add_light` takes its room.
        let record = proxy.map_or_else(MediumProxyGpu::zeroed, |p| proxy_gpu(p, self.cell_log2));
        let src = self.window.put(self.device, &record)?;
        let cpu = &mut *self.scene.cpu.lock().unwrap();
        let instance = proxy
            .map(|_| cpu.ptlas.proxy_room(self.device, id.0))
            .transpose()?;
        let room = table.room(self.device, entries)?;
        if let Some(instance) = instance {
            cpu.ptlas.take_room(instance);
        }
        table.grow(room, entries);
        cpu.ptlas.set_proxy(id.0, proxy.is_some());
        cpu.records
            .push(Record::values(self.next_seq(), table.entry(id.0), src, 1));
        Ok(())
    }

    /// Consumer data for the linked environment, which kernels that link one need before the
    /// scene's first [`update_scenes`](crate::Frame::update_scenes). An environment that reads no
    /// data takes a null pointer to its `T`. Panics unless the kernels link the type that reads
    /// `T`, and on a null pointer unless `T` is [`NULL_SAFE`](EnvironmentData::NULL_SAFE).
    pub fn set_environment<T: EnvironmentData>(&mut self, data: GpuPtr<T>) {
        let linked = self.kernels.environment;
        check_data(LinkPoint::Environment, linked, T::TYPE, T::NULL_SAFE, data);
        let mut cpu = self.scene.cpu.lock().unwrap();
        cpu.environment = Some(data.address().0);
        cpu.environment_drawn = T::DRAWN;
    }

    /// Consumer data for the linked medium, which kernels that link one need before the scene's
    /// first [`update_scenes`](crate::Frame::update_scenes). A medium that reads no data takes a
    /// null pointer to its `T`. Panics unless the kernels link the type that reads `T`, and on a
    /// null pointer unless `T` is [`NULL_SAFE`](MediumData::NULL_SAFE).
    pub fn set_medium<T: MediumData>(&mut self, data: GpuPtr<T>) {
        let linked = self.kernels.medium;
        check_data(LinkPoint::Medium, linked, T::TYPE, T::NULL_SAFE, data);
        let mut cpu = self.scene.cpu.lock().unwrap();
        cpu.medium = Some(data.address().0);
        cpu.medium_layered = T::LAYERED;
    }

    /// The frame's time.
    pub fn time(&self) -> FrameTime {
        self.time
    }

    /// Consumer data for linked surfaces whose material names none (`MaterialGpu::data`).
    pub fn set_surface_data(&mut self, data: GpuAddress) {
        self.scene.cpu.lock().unwrap().surface_data = data.0;
    }

    /// Sets the wind over the scene from this frame on. Panics on a wind that is not finite and on a
    /// field without cells, whose cells have no size or whose shortest gusts have no length.
    pub fn set_wind(&mut self, wind: &Wind) {
        let field = wind.field.as_ref().is_none_or(|f| {
            f.cells != GpuPtr::NULL
                && f.size.min_element() > 0
                && f.cell > 0.0
                && f.cell.is_finite()
                && f.corner.is_finite()
                && f.gusts > 0.0
        });
        assert!(
            wind.velocity.is_finite() && wind.gustiness.is_finite() && field,
            "not a wind: {wind:?}"
        );
        self.scene.cpu.lock().unwrap().air.wind = *wind;
    }
}

/// `RunGpu::word` past its kind for run `run` of a copy's row: the class and solid bits its
/// clusters cooked with and their mesh's vertex attributes.
fn copy_word(run: RowRun) -> u32 {
    let class = u32::from(run.cooked & Section::CLASS_MASK) >> Section::CLASS_SHIFT;
    let solid = if run.cooked & Section::SOLID != 0 {
        ROW_SOLID
    } else {
        0
    };
    class << ROW_CLASS_SHIFT | solid | u32::from(run.attributes) << ROW_ATTRIBUTES_SHIFT
}

/// The runs of producer entry `entry`'s row: one per material slot.
fn producer_rows(entry: u32, materials: u32) -> Vec<RunGpu> {
    (0..materials)
        .map(|slot| RunGpu {
            source: entry,
            word: ROW_PRODUCER | slot << ROW_SLOT_SHIFT,
        })
        .collect()
}
