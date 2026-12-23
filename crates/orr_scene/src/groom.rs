//! Grooms: a mounted groom's strands, and the strand producer entries that draw a section of them.
//!
//! An entry's fill writes a section's strands into its batch, whose vertices are the section's in
//! order. What no pose changes is written once. Strands at rest write their positions and radii
//! once too, and strands that a palette poses write them every frame.

use std::sync::Arc;

use orr_gpu::{CommandList, Device, GpuPtr, Hazards, Stages};
use orr_pack::groom::{GroomHeader, GroomInfo, GroomSection, StrandVertex};

use crate::material::MaterialId;
use crate::memory::UploadWindow;
use crate::pipelines::{PipelineId, Pipelines};
use crate::producer::{OriginPolicy, Palette};
use crate::raster::dispatch_grid;
use crate::scene::{InstanceFlags, ModelId, TransformGroupId};
use crate::shaders::groom_strands::{self, GroomRoot};
use crate::{Error, Result};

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
    /// A skinned groom's palette group and first entry, one skinning matrix per skeleton joint as
    /// for skinned meshes; `None` keeps the strands at rest.
    pub palette: Option<(TransformGroupId, u32)>,
    /// `None` takes the model's.
    pub material: Option<MaterialId>,
    /// Where rays leaving the copy's surface start.
    pub origin: OriginPolicy,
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
            palette: None,
            material: None,
            origin: OriginPolicy::Default,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            user_tag: 0,
        }
    }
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

    /// What fills the entry of a copy of section `section` posed by `palette`; its scene and entry
    /// are set where it is recorded.
    pub(crate) fn fill(&self, section: u32, palette: Option<Palette>) -> GroomRoot {
        let h = &self.groom.header;
        let s = &self.groom.sections[section as usize];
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
        GroomRoot {
            scene: GpuPtr::NULL,
            strands: table(h.strands, s.strands.first, 4).cast(),
            vertices: table(h.vertices, vertex, size_of::<StrandVertex>()).cast(),
            uvs: table(h.uvs, first(h.uvs), 8).cast(),
            colors: table(h.colors, vertex, 8).cast(),
            skin: table(h.skin, first(h.skin), 16).cast(),
            entry: 0,
            strand_count: s.strands.count,
            vertex_count: s.vertices.count,
            vertex_uv: h.per_vertex(h.uvs).into(),
            vertex_skin: h.per_vertex(h.skin).into(),
            palette_group: palette.group,
            palette_first: palette.first,
            joint_count: palette.joints,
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

/// The `groom_strands` pipelines.
pub(crate) struct GroomKernels {
    strands: PipelineId,
    points: PipelineId,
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
        })
    }
}

/// One groom entry to fill this frame.
pub(crate) struct Job {
    pub(crate) root: GroomRoot,
    /// Its first fill.
    pub(crate) fresh: bool,
}

/// Fills the batches of `jobs`.
pub(crate) fn record(
    device: &Device,
    window: &UploadWindow,
    list: &mut CommandList<'_>,
    p: &Pipelines,
    k: &GroomKernels,
    jobs: &[Job],
) -> Result<()> {
    list.begin_pass("grooms", false);
    for j in jobs {
        let root = window.put_root(device, &j.root)?;
        let groups = dispatch_grid(j.root.strand_count.div_ceil(64));
        if j.fresh {
            list.dispatch(p.get(k.strands), root, groups);
        }
        list.dispatch(p.get(k.points), root, groups);
    }
    list.end_pass();
    list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    Ok(())
}
