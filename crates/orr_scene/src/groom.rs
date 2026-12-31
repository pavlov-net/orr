//! Grooms: a mounted groom's strands, and the strand producer entries that draw a section of them.
//!
//! An entry's fill writes a section's strands into its batch, whose vertices are the section's in
//! order. What no pose changes is written once. Strands at rest write their positions and radii
//! once too, and others write them every frame.

use std::sync::Arc;

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Stages,
};
use orr_pack::groom::{GroomHeader, GroomInfo, GroomSection, StrandVertex};

use crate::material::MaterialId;
use crate::memory::{SlotFrames, UploadWindow};
use crate::pipelines::{PipelineId, Pipelines};
use crate::producer::Palette;
use crate::raster::thread_grid;
use crate::scene::{InstanceFlags, ModelId, TransformGroupId};
use crate::shaders::groom_seen::{self, GroomSeenGpu, GroomSeenRoot};
use crate::shaders::groom_strands::{
    self, GROOM_MOVE, GROOM_RISE, GROOM_SETTLE, GROOM_STAY, GroomRoot,
};
use crate::shaders::tables::{REST_AFTER, REST_PERIOD};
use crate::{Error, Result, SceneRoot, SeenView};

/// One copy of a section of a model's groom, drawn as the strand producer `id` of
/// [`crate::SceneWriter::set_groom`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroomDesc {
    /// The model whose groom the copy draws.
    pub model: ModelId,
    /// Which of the groom's sections, as [`crate::Scenes::groom_sections`] lists them.
    pub section: u32,
    /// Group and index of the copy's transform.
    pub transform: (TransformGroupId, u32),
    /// What moves the strands. They follow it in every update of the scene while a view shows them or
    /// a ray hits them. Once nothing has for a while, they stay as they are, moving with
    /// [`Self::transform`], and take their pose only now and then.
    pub pose: GroomPose,
    /// `None` takes the model's.
    pub material: Option<MaterialId>,
    /// The copy's flags.
    pub flags: InstanceFlags,
    /// Read by linked surfaces and hit shading through `SurfaceInput`, never by orr.
    pub user_tag: u32,
}

impl Default for GroomDesc {
    fn default() -> Self {
        Self {
            model: ModelId(0),
            section: 0,
            transform: (TransformGroupId(0), 0),
            pose: GroomPose::Rest,
            material: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            user_tag: 0,
        }
    }
}

/// What moves the strands of a [`GroomDesc`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum GroomPose {
    /// Nothing.
    #[default]
    Rest,
    /// A skinned groom's palette group and first entry, one skinning matrix per skeleton joint as
    /// for skinned meshes.
    Palette(TransformGroupId, u32),
    /// The consumer, as with a simulation of its own. Both hold a finite position per vertex of the
    /// whole groom, in the order of [`orr_pack::groom::Strands::vertices`], in the space of the
    /// copy's transform. Any update of the scene may read them after its scene compute, from the
    /// first one on, so they stay allocated and up to date as long as the entry is set. The strands
    /// keep their radii. On Vulkan, rays need a new acceleration structure for them every time,
    /// which costs more than for a palette.
    Points {
        /// This frame's.
        now: GpuPtr<[f32; 3]>,
        /// Last frame's.
        previous: GpuPtr<[f32; 3]>,
    },
}

/// A mounted groom.
#[derive(Clone, Debug)]
pub(crate) struct Groom {
    header: GroomHeader,
    pub(crate) sections: Arc<[GroomSection]>,
    /// Its resident [`orr_pack::groom::Strands`].
    strands: GpuPtr<u8>,
}

impl Groom {
    pub(crate) fn new(info: GroomInfo, strands: GpuPtr<u8>) -> Self {
        Self {
            header: info.header,
            sections: info.sections.into(),
            strands,
        }
    }
}

/// A model's groom as its copies take it.
#[derive(Clone, Debug)]
pub(crate) struct ModelGroom {
    pub(crate) groom: Groom,
    /// One per section.
    pub(crate) materials: Vec<MaterialId>,
}

impl ModelGroom {
    pub(crate) fn skinned(&self) -> bool {
        self.groom.header.skin.count > 0
    }

    pub(crate) fn colored(&self) -> bool {
        self.groom.header.colors.count > 0
    }

    /// What fills the entry of copy `desc`, whose palette is `palette`; its scene and entry are set
    /// where it is recorded.
    pub(crate) fn fill(&self, desc: &GroomDesc, palette: Option<Palette>) -> GroomRoot {
        let h = &self.groom.header;
        let s = &self.groom.sections[desc.section as usize];
        let table = |span: orr_pack::Span, first: u32, stride: usize| match span.count {
            0 => GpuPtr::NULL,
            _ => {
                let at = u64::from(span.first) + u64::from(first) * stride as u64;
                self.groom.strands.offset(at)
            }
        };
        let vertex = s.vertices.first;
        let first = |table: orr_pack::Span| match h.per_vertex(table) {
            true => vertex,
            false => s.strands.first,
        };
        let palette = palette.unwrap_or_default();
        let points = match desc.pose {
            GroomPose::Points { now, previous } => {
                [now, previous].map(|at| at.offset(u64::from(vertex)))
            }
            GroomPose::Rest | GroomPose::Palette(..) => [GpuPtr::NULL; 2],
        };
        GroomRoot {
            scene: GpuPtr::NULL,
            strands: table(h.strands, s.strands.first, 4).cast(),
            vertices: table(h.vertices, vertex, size_of::<StrandVertex>()).cast(),
            uvs: table(h.uvs, first(h.uvs), 8).cast(),
            colors: table(h.colors, vertex, 8).cast(),
            skin: table(h.skin, first(h.skin), 16).cast(),
            points: points[0],
            previous: points[1],
            entry: 0,
            strand_count: s.strands.count,
            vertex_count: s.vertices.count,
            vertex_uv: h.per_vertex(h.uvs).into(),
            vertex_skin: h.per_vertex(h.skin).into(),
            palette_group: palette.group,
            palette_first: palette.first,
            joint_count: palette.joints,
            fresh: 0,
            motion: GROOM_MOVE,
            _pad1: 0,
        }
    }
}

/// Checks a copy against its model's groom.
pub(crate) fn check<'a>(
    desc: &GroomDesc,
    groom: Option<&'a ModelGroom>,
    palette: Option<Palette>,
) -> Result<&'a ModelGroom> {
    let groom = groom.ok_or(Error::NoGroom(desc.model))?;
    let sections = groom.groom.sections.len();
    assert!(
        (desc.section as usize) < sections,
        "section {} of a groom with {sections}",
        desc.section
    );
    assert!(
        palette.is_none_or(|p| groom.skinned() && p.joints > 0),
        "{:?} has no skinned groom and skeleton to pose",
        desc.model
    );
    Ok(groom)
}

/// How a posed groom's strands follow its pose. Something sees most grooms, and those move with
/// every update. The strands of one that no view shows and no ray hits rest: they stay in the
/// scene as they last were, moving with the groom's transform, and take their pose once in
/// [`REST_PERIOD`] updates. A view that turns to one ends its rest at once, and a ray that hits it
/// a few frames later, when the GPU's answer is back.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rest {
    /// Updates in a row, of those the GPU has answered for, that nothing saw it.
    pub(crate) unseen: u32,
    /// Updates it has rested for, counted on from its entry, so that not all move in one update.
    rested: u32,
    /// What the last update did.
    last: Motion,
    /// What this update does.
    pub(crate) now: Motion,
    /// What the GPU found last.
    pub(crate) sphere: Option<GroomSeenGpu>,
}

/// What an update does with a groom's strands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Motion {
    /// They take their pose, as in the update before.
    #[default]
    Move,
    /// They take their pose after they stayed.
    Rise,
    /// They stay after a move, whose motion ends.
    Settle,
    /// They stay.
    Stay,
}

impl Motion {
    /// Whether they take their pose.
    pub(crate) fn moves(self) -> bool {
        matches!(self, Self::Move | Self::Rise)
    }

    /// As the kernel takes it.
    pub(crate) fn gpu(self) -> u32 {
        match self {
            Self::Move => GROOM_MOVE,
            Self::Rise => GROOM_RISE,
            Self::Settle => GROOM_SETTLE,
            Self::Stay => GROOM_STAY,
        }
    }
}

impl Rest {
    /// Decides an update for entry `entry`. With `all` it moves, and goes on to until the GPU has
    /// answered for the frames from this one on.
    pub(crate) fn decide(&mut self, entry: u32, all: bool) {
        if all {
            self.unseen = 0;
        }
        self.rested = if self.unseen < REST_AFTER {
            entry
        } else {
            self.rested.wrapping_add(1)
        };
        let rests = self.unseen >= REST_AFTER && !self.rested.is_multiple_of(REST_PERIOD);
        self.now = match (rests, self.last.moves()) {
            (false, true) => Motion::Move,
            (false, false) => Motion::Rise,
            (true, true) => Motion::Settle,
            (true, false) => Motion::Stay,
        };
    }

    /// Takes the update decided last as done.
    pub(crate) fn submitted(&mut self) {
        self.last = self.now;
    }

    /// Takes the GPU's answer of an update.
    pub(crate) fn answer(&mut self, seen: &GroomSeenGpu) {
        self.sphere = Some(*seen);
        self.unseen = if seen.seen != 0 {
            0
        } else {
            self.unseen.saturating_add(1)
        };
    }
}

/// Which entries of a scene's producer table something sees, as `groom_seen.slang` finds it, with a
/// copy per frame in flight for the CPU.
pub(crate) struct Seen {
    entries: u32,
    now: Allocation<GroomSeenGpu>,
    slots: Allocation<GroomSeenGpu>,
    /// The frame whose answer each slot holds.
    copied: SlotFrames,
}

impl Seen {
    /// For a table of `entries`.
    pub(crate) fn new(device: &Device, entries: u32, fif: u32) -> Result<Self> {
        let count = u64::from(entries);
        let slots = count * u64::from(fif);
        Ok(Self {
            entries,
            now: device.gpu_malloc(MemoryKind::DeviceLocal, count, "grooms seen")?,
            slots: device.gpu_malloc(MemoryKind::Readback, slots, "grooms seen readback")?,
            copied: SlotFrames::new(fif),
        })
    }

    pub(crate) fn entries(&self) -> u32 {
        self.entries
    }

    fn slot(&self, slot: usize) -> usize {
        slot * self.entries as usize
    }

    /// Records the look at the scene at `scene`, whose views' last renders are `views`.
    pub(crate) fn look(
        &self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        kernel: &ComputePipeline,
        scene: GpuPtr<SceneRoot>,
        (views, view_count): (GpuPtr<SeenView>, u32),
    ) -> Result<()> {
        let root = window.put_root(
            device,
            &GroomSeenRoot {
                scene,
                views,
                seen: self.now.gpu(),
                view_count,
                _pad: 0,
            },
        )?;
        list.dispatch(kernel, root, thread_grid(self.entries));
        Ok(())
    }

    /// Records frame `frame`'s copy of the answer into its slot, whose frame before has completed.
    pub(crate) fn copy(&mut self, list: &mut CommandList<'_>, frame: u64) {
        let to = self.slot(self.copied.slot(frame));
        let bytes = u64::from(self.entries) * size_of::<GroomSeenGpu>() as u64;
        let to = self.slots.gpu().offset(to as u64);
        list.copy(to.cast(), self.now.gpu().cast(), bytes);
        self.copied.set(frame);
    }

    /// By entry, the answer of `frame`, which has completed; None when it asked nothing here.
    pub(crate) fn answer(&self, frame: u64) -> Option<&[GroomSeenGpu]> {
        let first = self.slot(self.copied.get(frame)?);
        let all = self.slots.as_slice().expect("readback is mapped");
        Some(&all[first..][..self.entries as usize])
    }
}

/// The `groom_strands` and `groom_seen` pipelines.
pub(crate) struct GroomKernels {
    strands: PipelineId,
    points: PipelineId,
    pub(crate) look: PipelineId,
}

impl GroomKernels {
    pub(crate) fn new(
        device: &Device,
        kernels: &orr_gpu::KernelSet,
        p: &mut Pipelines,
    ) -> Result<Self> {
        let m = &groom_strands::MODULE;
        let mut c = |entry| p.create(device, kernels, m, entry, Default::default());
        Ok(Self {
            strands: c("strands")?,
            points: c("points")?,
            look: p.create(
                device,
                kernels,
                &groom_seen::MODULE,
                "look",
                Default::default(),
            )?,
        })
    }
}

/// Fills the batches of the entries of `roots`.
pub(crate) fn record(
    device: &Device,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    p: &Pipelines,
    k: &GroomKernels,
    roots: &[GroomRoot],
) -> Result<()> {
    list.begin_pass("grooms", false);
    for r in roots {
        // One that stays only looks whether its palette still shows it.
        if r.motion == GROOM_STAY && r.joint_count == 0 {
            continue;
        }
        let root = window.put_root(device, r)?;
        let groups = thread_grid(if r.motion == GROOM_STAY {
            1
        } else {
            r.strand_count
        });
        if r.fresh != 0 {
            list.dispatch(p.get(k.strands), root, groups);
        }
        list.dispatch(p.get(k.points), root, groups);
    }
    list.end_pass();
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    Ok(())
}
