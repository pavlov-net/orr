//! Pixel probes: for one pixel of a view, what the camera saw there and why, read back a few
//! frames later like a screenshot. [`crate::Frame::probe`] records a readback of the pixel's
//! visibility buffer word, the visible cluster, its G-buffer texels, the records of its copy,
//! mesh and cluster and the resolve's texture taps; [`crate::Scenes::probes`] adds what the
//! CPU holds of them (pack names, the PROBE_DAG groups, the streamed units' states) and returns a
//! [`PixelProbe`], whose `Display` is the report. Nothing is recorded or kept without a probe.

use std::fmt;

use orr_math::{DVec3, Quat, Vec3};
use orr_pack::mesh::Group;

use crate::material::material_flags as mf;
use crate::mount::Mounts;
use crate::shaders::cut::{
    ADMIT_SHIFT, CUT_DISTANT, CUT_FELL_BACK, CUT_OWNER, CUT_PARTS, CUT_STAGE_MERGED, CUT_TRAVERSED,
    RT_CUT_BUILT,
};
use crate::shaders::gbuffer::GBUFFER_ORIGIN_SHIFT;
use crate::shaders::pixel_probe::{
    PROBE_DAG, PROBE_EDIT, PROBE_FADING, PROBE_FOCUS, PROBE_FROM_GROUP, PROBE_GEOMETRY,
    PROBE_LIST_ALPHA, PROBE_LIST_OPAQUE, PROBE_LIST_SECOND, PROBE_LIST_SOFTWARE,
    PROBE_MERGED_RASTER, PROBE_MERGED_STAGE, PROBE_PAGE_KEPT, PROBE_PAGE_READ, PROBE_PAGE_STREAMS,
    PROBE_PAGE_WANTED, PROBE_PLACED, PROBE_PRODUCER, PROBE_RAY, PROBE_RT_LEVELS,
    PROBE_RT_MERGED_STAGE, PROBE_TEXTURE_NEURAL, PROBE_TEXTURE_OUTSIDE, PROBE_TEXTURE_RECORDED,
    PROBE_TEXTURE_STREAMED, PROBE_TEXTURE_TILED, ProbeGpu, ProbeRoot, ProbeTexture,
};
use crate::shaders::tables::{
    COPY_FAR, INSTANCE_SKINNED, NO_ELEMENT, RT_ANIMATED, RT_IN_RANGE, RT_WRITTEN,
};
use crate::{DetailStats, FocusPoint, InstanceFlags, MountId, Projection, ResidencyStats};

/// `visibility.slang` `SLOT_*`.
const SLOT_NAMES: [&str; 4] = [
    "culled",
    "drawn by the first pass",
    "occluded in the first pass",
    "revealed by the second pass",
];
/// `orr_pack.mesh` `CLUSTER_MERGED`.
const CLUSTER_MERGED: u32 = 2;

/// `TEXTURE_*` slots of `material.slang`.
const SLOTS: [&str; 43] = [
    "base color",
    "opacity",
    "normal",
    "metalness",
    "roughness",
    "emission",
    "specular weight",
    "subsurface color",
    "displacement",
    "coat",
    "transmission",
    "specular color",
    "specular IOR",
    "base weight",
    "diffuse roughness",
    "anisotropy",
    "tangent",
    "transmission color",
    "subsurface weight",
    "subsurface radius",
    "subsurface radius scale",
    "subsurface anisotropy",
    "fuzz weight",
    "fuzz color",
    "fuzz roughness",
    "coat color",
    "coat roughness",
    "coat IOR",
    "coat darkening",
    "coat anisotropy",
    "coat normal",
    "coat tangent",
    "thin film weight",
    "thin film thickness",
    "thin film IOR",
    "emission luminance",
    "displacement u",
    "displacement v",
    "transmission depth",
    "transmission scatter",
    "transmission scatter anisotropy",
    "dispersion scale",
    "dispersion Abbe number",
];

/// A streamed unit's residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitState {
    /// Not resident and not loading.
    Absent,
    /// Its load is in flight.
    Loading,
    /// Resident.
    Resident,
    /// Its load or that of a unit it depends on failed: it never loads.
    Failed,
}

/// What a plan of the loading side did with a request for a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanOutcome {
    /// Its load started.
    Started,
    /// It was loading from an earlier plan.
    Loading,
    /// A unit it depends on was loading.
    DependencyLoading,
    /// The plan started units it depends on, and it waits for them.
    DependenciesFirst,
    /// The loads in flight were at their limit.
    InFlight,
    /// Its class's budget could not take it: turned down.
    OverBudget,
    /// Taken back after the plan: it waits on a tile's unbind or a dependency taken back.
    HeldWaiting,
    /// Taken back after the plan: its clusters found no run of free resident cluster ids.
    HeldClusterIds,
}

/// A streamed unit as the loading side holds it when the probe is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitStatus {
    /// Its residency.
    pub state: UnitState,
    /// Placed by the mount and never evicted.
    pub pinned: bool,
    /// Cached acceleration structures referencing it.
    pub locks: u32,
    /// The last frame a request or a traversal's read touched it.
    pub touched: u64,
    /// A request waits for the next plan.
    pub requested: bool,
    /// What the latest plan since the probe was recorded did with a request for it, and the
    /// frame of that plan.
    pub outcome: Option<(u64, PlanOutcome)>,
}

/// The tile of a streamed texture a tap wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeTile {
    /// The tile's mip.
    pub mip: u32,
    /// The tile's position in its mip, in tiles.
    pub xy: [u32; 2],
    /// The tile is bound and its texels landed.
    pub mapped: bool,
    /// The last frame whose texture feedback asked for it; [`u64::MAX`] never.
    pub heard: u64,
    /// The tile's unit.
    pub status: UnitStatus,
}

/// One texture slot the pixel's material binds.
#[derive(Clone, Debug)]
pub struct ProbeTap {
    /// The slot as the frame's GPU saw it.
    pub gpu: ProbeTexture,
    /// The texture's name in its pack; `None` for one no ready mount holds.
    pub name: Option<String>,
    /// The tile of the mip the tap wants over its cell, for a streamed texture below its tail.
    pub tile: Option<ProbeTile>,
}

/// The settings the frame chose geometry with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeSettings {
    /// [`RendererDesc::raster_error_pixels`](crate::RendererDesc::raster_error_pixels).
    pub raster_error_pixels: f32,
    /// [`RendererDesc::rt_error_pixels`](crate::RendererDesc::rt_error_pixels).
    pub rt_error_pixels: f32,
    /// [`RendererDesc::culled_error_scale`](crate::RendererDesc::culled_error_scale).
    pub culled_error_scale: f32,
    /// [`RendererDesc::rt_merge_pixels`](crate::RendererDesc::rt_merge_pixels).
    pub rt_merge_pixels: f32,
    /// [`RendererDesc::software_raster_pixels`](crate::RendererDesc::software_raster_pixels).
    pub software_raster_pixels: f32,
    /// Budget of the mesh page pool, in bytes.
    pub mesh_pool: u64,
    /// Budget of the texture pool, in bytes.
    pub texture_pool: u64,
}

/// The view the probed frame rendered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeView {
    /// [`ViewDesc::position`](crate::ViewDesc::position).
    pub position: DVec3,
    /// [`ViewDesc::rotation`](crate::ViewDesc::rotation).
    pub rotation: Quat,
    /// [`ViewDesc::projection`](crate::ViewDesc::projection).
    pub projection: Projection,
    /// [`ViewDesc::render_extent`](crate::ViewDesc::render_extent).
    pub render_extent: [u32; 2],
    /// [`ViewDesc::output_extent`](crate::ViewDesc::output_extent).
    pub output_extent: [u32; 2],
    /// [`ViewDesc::jitter`](crate::ViewDesc::jitter).
    pub jitter: [f32; 2],
    /// [`ViewDesc::mip_bias`](crate::ViewDesc::mip_bias).
    pub mip_bias: f32,
}

/// What a probe records with its dispatch.
pub(crate) struct ProbeContext {
    pub(crate) frame: u64,
    pub(crate) pixel: [u32; 2],
    pub(crate) view: ProbeView,
    pub(crate) detail: DetailStats,
    pub(crate) residency: ResidencyStats,
    pub(crate) settings: ProbeSettings,
    pub(crate) foci: Vec<FocusPoint>,
}

/// A probe recorded into a frame, read once the frame completes.
pub(crate) struct PendingProbe {
    pub(crate) readback: orr_gpu::Allocation<ProbeGpu>,
    /// Its root, in the frame's upload window.
    pub(crate) root: orr_gpu::GpuPtr<ProbeRoot>,
    pub(crate) context: ProbeContext,
}

/// One probed pixel. The GPU fields are as the frame drew it; the names, groups and unit
/// states are what the CPU held when the probe was read, frame [`read_at`](PixelProbe::read_at).
#[derive(Clone, Debug)]
pub struct PixelProbe {
    /// The frame the probe was recorded into.
    pub frame: u64,
    /// The frame the probe was read at, once its frame completed.
    pub read_at: u64,
    /// In render pixels.
    pub pixel: [u32; 2],
    /// The view the frame rendered.
    pub view: ProbeView,
    /// The detail scales in force: the scales the frame's traversal ran at, and
    /// the mesh figures of the last frame completed before it.
    pub detail: DetailStats,
    /// The residency figures of the probed frame's step 1.
    pub residency: ResidencyStats,
    /// The settings the frame chose geometry with.
    pub settings: ProbeSettings,
    /// The scene's focus set the traversal took.
    pub foci: Vec<FocusPoint>,
    /// The pixel as the frame's GPU saw it.
    pub gpu: ProbeGpu,
    /// The mount of the pixel's model; `None` for no model, such as a producer entry's cluster.
    pub mount: Option<MountId>,
    /// The pack name of the pixel's model.
    pub model_name: Option<String>,
    /// The pack name of the model's mesh.
    pub mesh_name: Option<String>,
    /// The pack name of the model of the slot's nearer chain step, which ray tracing traces.
    pub rt_model_name: Option<String>,
    /// While the slot fades, the pack name of the model of its farther chain step.
    pub far_model_name: Option<String>,
    /// The pack name of the material of the cluster's mesh section.
    pub section_material_name: Option<String>,
    /// The pack name of the material of the side the pixel shows.
    pub material_name: Option<String>,
    /// The PROBE_DAG group holding the cluster and its index.
    pub group: Option<(u32, Group)>,
    /// The group [`Self::group`] was simplified from.
    pub from_group: Option<Group>,
    /// The streamed unit of the cluster's page; `None` where
    /// the page is pinned or the mesh does not stream.
    pub page: Option<UnitStatus>,
    /// As [`Self::page`], of [`Self::from_group`]'s page.
    pub from_page: Option<UnitStatus>,
    /// The texture slots the material binds, as the frame's GPU tapped them.
    pub textures: Vec<ProbeTap>,
}

impl PixelProbe {
    /// Whether the pixel shows geometry.
    pub fn hit(&self) -> bool {
        self.gpu.flags & PROBE_GEOMETRY != 0
    }

    /// The PROBE_DAG depth of the cluster's group.
    pub fn depth(&self) -> Option<u8> {
        self.group.map(|(_, g)| g.depth)
    }

    /// Whether the cluster stands in for a finer group whose page is not resident: its own
    /// error is over the threshold at some focus.
    pub fn stands_in(&self) -> bool {
        let g = &self.gpu;
        g.flags & PROBE_PLACED != 0
            && g.debug_level < 0
            && g.parent_pixels > g.raster_threshold
            && g.self_pixels > g.raster_threshold
            && g.flags & PROBE_FROM_GROUP != 0
            && g.from_address == 0
    }
}

/// Adds what the CPU holds of the probed pixel to its readback.
pub(crate) fn resolve(p: &PendingProbe, mounts: &Mounts, read_at: u64) -> PixelProbe {
    let gpu = p.readback.as_slice().expect("readback memory")[0];
    let c = &p.context;
    let mut out = PixelProbe {
        frame: c.frame,
        read_at,
        pixel: c.pixel,
        view: c.view,
        detail: c.detail,
        residency: c.residency,
        settings: c.settings,
        foci: c.foci.clone(),
        gpu,
        mount: None,
        model_name: None,
        mesh_name: None,
        rt_model_name: None,
        far_model_name: None,
        section_material_name: None,
        material_name: None,
        group: None,
        from_group: None,
        page: None,
        from_page: None,
        textures: Vec::new(),
    };
    if gpu.flags & PROBE_GEOMETRY == 0 {
        return out;
    }
    out.section_material_name = mounts.material_name(gpu.section_material);
    out.material_name = mounts.material_name(gpu.material);
    let streaming = &mounts.streaming;
    out.textures = gpu.textures[..gpu.texture_count as usize]
        .iter()
        .map(|t| {
            let streamed =
                t.flags & PROBE_TEXTURE_STREAMED != 0 && t.flags & PROBE_TEXTURE_OUTSIDE == 0;
            let mip = t.wanted.floor().max(0.0) as u32;
            ProbeTap {
                gpu: *t,
                name: mounts.texture_name(t.texture),
                tile: streamed
                    .then(|| streaming.tile_status(t.texture, mip, t.uv))
                    .flatten(),
            }
        })
        .collect();
    if gpu.flags & PROBE_PRODUCER != 0 {
        return out;
    }
    let model_name = |id: u32| {
        mounts
            .probe_model(crate::scene::ModelId(id))
            .and_then(|m| m.model_name)
    };
    out.rt_model_name = model_name(gpu.rt_model);
    if gpu.state.fade != 0 {
        out.far_model_name = model_name(gpu.far_model);
    }
    let Some(m) = mounts.probe_model(crate::scene::ModelId(gpu.model)) else {
        return out;
    };
    out.mount = Some(m.mount);
    out.model_name = m.model_name;
    out.mesh_name = m.mesh_name;
    if gpu.flags & PROBE_DAG != 0 {
        out.group = m
            .groups
            .iter()
            .position(|g| {
                let first = u32::from(g.first_cluster);
                g.page == gpu.mesh_page
                    && (first..first + u32::from(g.cluster_count)).contains(&gpu.local)
            })
            .map(|i| (i as u32, m.groups[i]));
        if gpu.flags & PROBE_FROM_GROUP != 0 {
            out.from_group = m.groups.get(gpu.from_group as usize).copied();
        }
    }
    let streams = |page: u32| gpu.pinned_pages != gpu.page_count && page >= gpu.pinned_pages;
    if streams(gpu.mesh_page) {
        out.page = streaming.page_status(m.mount, m.mesh, gpu.mesh_page, false);
    }
    if gpu.flags & PROBE_FROM_GROUP != 0 && streams(gpu.from_page) {
        out.from_page = streaming.page_status(m.mount, m.mesh, gpu.from_page, false);
    }
    out
}

fn named(id: u32, name: &Option<String>) -> String {
    match name {
        Some(n) => format!("{id} {n}"),
        None => format!("{id} (no pack name)"),
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

impl fmt::Display for UnitStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = match self.state {
            UnitState::Absent => "absent",
            UnitState::Loading => "loading",
            UnitState::Resident => "resident",
            UnitState::Failed => "failed",
        };
        write!(f, "{state}")?;
        if self.pinned {
            write!(f, ", pinned")?;
        }
        if self.locks > 0 {
            write!(f, ", locked by {} cached cuts", self.locks)?;
        }
        write!(f, ", last touched at frame {}", self.touched)?;
        if self.requested {
            write!(f, ", a request waits for the next plan")?;
        }
        match self.outcome {
            Some((frame, o)) => {
                let what = match o {
                    PlanOutcome::Started => "started its load",
                    PlanOutcome::Loading => "found it loading",
                    PlanOutcome::DependencyLoading => "held it for a page it depends on, loading",
                    PlanOutcome::DependenciesFirst => "started the pages it depends on first",
                    PlanOutcome::InFlight => "turned it down: loads in flight at their limit",
                    PlanOutcome::OverBudget => "turned it down: over its class's budget",
                    PlanOutcome::HeldWaiting => "took its load back: waiting on an unbind",
                    PlanOutcome::HeldClusterIds => "took its load back: no free cluster ids",
                };
                write!(f, "; the plan of frame {frame} {what}")
            }
            None => write!(f, "; no plan since the probe held a request for it"),
        }
    }
}

impl fmt::Display for PixelProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = &self.gpu;
        let v = &self.view;
        writeln!(
            f,
            "frame {} (read at {}), render pixel ({}, {}) of {} x {}, output {} x {}",
            self.frame,
            self.read_at,
            self.pixel[0],
            self.pixel[1],
            v.render_extent[0],
            v.render_extent[1],
            v.output_extent[0],
            v.output_extent[1]
        )?;
        let forward = v.rotation * Vec3::NEG_Z;
        let projection = match v.projection {
            Projection::Centered { fov_y, .. } => {
                format!("vertical fov {:.2} deg", fov_y.to_degrees())
            }
            Projection::OffCenter {
                left,
                right,
                bottom,
                top,
                ..
            } => format!("slopes {left:.3} to {right:.3} across, {bottom:.3} to {top:.3} up"),
        };
        writeln!(
            f,
            "view at ({:.3}, {:.3}, {:.3}), yaw {:.2} deg (about +y, 0 down -z), pitch {:.2} deg, {}, jitter ({:.3}, {:.3}), mip bias {:.3}",
            v.position.x,
            v.position.y,
            v.position.z,
            (-forward.x).atan2(-forward.z).to_degrees(),
            forward.y.asin().to_degrees(),
            projection,
            v.jitter[0],
            v.jitter[1],
            v.mip_bias
        )?;
        let s = &self.settings;
        let d = &self.detail;
        if self.foci.is_empty() {
            writeln!(f, "no focus: every error above 0 projects to infinity")?;
        }
        for (i, focus) in self.foci.iter().enumerate() {
            let p = focus.position;
            writeln!(
                f,
                "focus {i} ({:.3}, {:.3}, {:.3}) at {:.1} px/rad",
                p.x, p.y, p.z, focus.pixels_per_radian
            )?;
        }
        writeln!(
            f,
            "detail: memory scale x{:.4} (visible x{:.4}, hidden x{:.4}), gathered cuts x{:.4}; thresholds raster {:.3} px, ray tracing {:.3} px (configured {} and {} px), merge below {} px, culled copies x{}, software raster up to {} px",
            d.memory_scale,
            d.visible_scale,
            d.hidden_scale,
            d.rt_scale,
            g.raster_threshold
                .max(s.raster_error_pixels * d.visible_scale),
            s.rt_error_pixels * d.visible_scale,
            s.raster_error_pixels,
            s.rt_error_pixels,
            s.rt_merge_pixels,
            s.culled_error_scale * d.hidden_scale,
            s.software_raster_pixels
        )?;
        let r = &self.residency;
        let class = |c: crate::ResidencyClass| {
            let c = r.class(c);
            format!(
                "{:.0} of {:.0} MiB resident, {:.0} loading",
                mib(c.resident_bytes),
                mib(c.budget),
                mib(c.loading_bytes)
            )
        };
        writeln!(
            f,
            "memory: mesh pages wanted {:.0} of {:.0} MiB, {:.0} MiB more held by ray cuts; mesh pages {}; textures {}; pools {:.0} and {:.0} MiB",
            mib(d.mesh_demand),
            mib(d.mesh_budget),
            mib(d.mesh_held),
            class(crate::ResidencyClass::MeshPages),
            class(crate::ResidencyClass::Textures),
            mib(s.mesh_pool),
            mib(s.texture_pool)
        )?;
        if !self.hit() {
            return writeln!(f, "sky: the visibility buffer holds no geometry here");
        }
        writeln!(
            f,
            "visibility word {:#018x}: visible cluster {}, triangle {}, depth {:.6}, {:.3} m along the ray",
            g.word, g.visible, g.triangle, g.depth, g.distance
        )?;
        let at = v.position + Vec3::new(g.relative[0], g.relative[1], g.relative[2]).as_dvec3();
        writeln!(f, "hit at world ({:.3}, {:.3}, {:.3})", at.x, at.y, at.z)?;
        let p = &g.placement;
        let origin = v.position + Vec3::new(p[0][3], p[1][3], p[2][3]).as_dvec3();
        writeln!(
            f,
            "placed by rows ({:.6}, {:.6}, {:.6}) ({:.6}, {:.6}, {:.6}) ({:.6}, {:.6}, {:.6}) at world ({:.4}, {:.4}, {:.4})",
            p[0][0],
            p[0][1],
            p[0][2],
            p[1][0],
            p[1][1],
            p[1][2],
            p[2][0],
            p[2][1],
            p[2][2],
            origin.x,
            origin.y,
            origin.z
        )?;
        let lists = [
            (PROBE_LIST_OPAQUE, "mesh-shader opaque"),
            (PROBE_LIST_ALPHA, "mesh-shader alpha"),
            (PROBE_LIST_SOFTWARE, "compute software"),
        ];
        let mut paths = Vec::new();
        for (bit, name) in lists {
            if g.lists & bit != 0 {
                paths.push(format!("{name}, first pass"));
            }
            if g.lists & (bit * PROBE_LIST_SECOND) != 0 {
                paths.push(format!("{name}, second pass"));
            }
        }
        if g.flags & PROBE_PRODUCER != 0 {
            writeln!(
                f,
                "drawn: producer entry {}, cluster {}; producer entries have no pack names, PROBE_DAG levels or cuts",
                g.copy, g.cluster
            )?;
        } else {
            let slot = g.copy & !COPY_FAR;
            writeln!(
                f,
                "drawn: slot {slot}{}, chain step {}{}, {}",
                if g.copy & COPY_FAR != 0 {
                    " (far step)"
                } else {
                    ""
                },
                g.step,
                if g.flags & PROBE_FADING != 0 {
                    " while fading"
                } else {
                    ""
                },
                if g.flags & PROBE_RAY != 0 {
                    "met by the camera ray"
                } else {
                    SLOT_NAMES.get(g.slot_visibility as usize).unwrap_or(&"?")
                }
            )?;
            writeln!(
                f,
                "model {}, mesh {}{}",
                named(g.model, &self.model_name),
                named(g.mesh, &self.mesh_name),
                if g.flags & PROBE_EDIT != 0 {
                    " (an edit: its copies hold what it touches at level 0)"
                } else {
                    ""
                }
            )?;
        }
        writeln!(
            f,
            "drawn by: {}",
            if g.flags & PROBE_RAY != 0 {
                "the camera ray".to_owned()
            } else if paths.is_empty() {
                "not found in the opaque, alpha or software lists".to_owned()
            } else {
                paths.join("; ")
            }
        )?;
        let mat = g.material_flags;
        let alpha = if mat & mf::ALPHA_TESTED != 0 {
            format!("alpha tested at {:.3}", g.transmission[2])
        } else {
            "opaque".to_owned()
        };
        let mut kind = vec![alpha];
        if mat & mf::DIELECTRIC != 0 {
            kind.push(format!(
                "dielectric (transmission {:.3})",
                g.transmission[0]
            ));
        }
        if mat & mf::PRESENCE != 0 {
            kind.push(format!("presence layer (opacity {:.3})", g.transmission[1]));
        }
        if mat & mf::DOUBLE_SIDED != 0 {
            kind.push("double sided".to_owned());
        }
        if mat & mf::THIN_WALLED != 0 {
            kind.push("thin walled".to_owned());
        }
        writeln!(
            f,
            "section {}: material {}{}; {}",
            g.section,
            named(g.section_material, &self.section_material_name),
            if g.material != g.section_material {
                format!(
                    ", its back material {} shows",
                    named(g.material, &self.material_name)
                )
            } else {
                String::new()
            },
            kind.join(", ")
        )?;
        if g.flags & PROBE_PRODUCER == 0 {
            self.fmt_cluster(f)?;
            self.fmt_ray_tracing(f)?;
        }
        self.fmt_gbuffer(f)?;
        self.fmt_textures(f)
    }
}

impl PixelProbe {
    fn fmt_cluster(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = &self.gpu;
        writeln!(
            f,
            "cluster: mesh cluster {}{} ({} of page {}), resident cluster id {}, triangle {} of {}{}, page at {:#x} this frame, flags {:#x}{}",
            g.cluster,
            if g.element != NO_ELEMENT {
                format!(
                    " of shape mesh {}, placed by element {}",
                    g.shape_mesh, g.element
                )
            } else {
                String::new()
            },
            g.local,
            g.mesh_page,
            g.cluster_id,
            g.triangle,
            g.tri_count,
            if g.alpha_first < g.tri_count {
                format!(", alpha-tested from triangle {}", g.alpha_first)
            } else {
                String::new()
            },
            g.page_address,
            g.cluster_flags,
            if g.cluster_flags & CLUSTER_MERGED != 0 {
                " (merged stage)"
            } else {
                ""
            }
        )?;
        if g.flags & PROBE_DAG == 0 {
            return writeln!(
                f,
                "lod: a discrete mesh of {} levels; the probe reads no level choice for it",
                g.level_count
            );
        }
        let t = g.raster_threshold;
        let skinned = g.instance.flags & INSTANCE_SKINNED as u8 != 0;
        let depth = self.group.map_or_else(
            || "unknown (no group holds it)".to_owned(),
            |(i, gr)| format!("{} (group {i})", gr.depth),
        );
        writeln!(
            f,
            "lod: PROBE_DAG depth {depth}; self error {:.6} m, parent error {:.6} m{}",
            g.self_error,
            g.parent_error,
            if g.debug_scale != 1.0 {
                format!(", debug scale x{:.3}", g.debug_scale)
            } else {
                String::new()
            }
        )?;
        if g.flags & PROBE_PLACED == 0 {
            writeln!(
                f,
                "  the copy has no placement at the first focus: no projected errors"
            )?;
        } else {
            let source = self.group.is_some_and(|(_, gr)| gr.depth == 0);
            let finer_absent = g.flags & PROBE_FROM_GROUP != 0 && g.from_address == 0;
            let merged = g.cluster_flags & CLUSTER_MERGED != 0;
            let why = if skinned {
                "a skinned copy draws the clusters its skinning took, not the traversal's rule"
                    .to_owned()
            } else if g.debug_level >= 0 {
                format!("held at debug level {}", g.debug_level)
            } else if g.flags & PROBE_FOCUS == 0 {
                "no focus".to_owned()
            } else if merged != (g.flags & PROBE_MERGED_RASTER != 0) {
                format!(
                    "the stage rule leaves it out: the cluster is of the {} stage and the raster cut takes the other; drawn from another frame's cut",
                    if merged { "merged" } else { "part" }
                )
            } else if g.parent_pixels <= t {
                format!(
                    "the rule leaves it out: parent {:.3} px <= {t:.3}; drawn from another frame's cut",
                    g.parent_pixels
                )
            } else if source {
                format!(
                    "taken: source geometry, parent {:.3} px > {t:.3}",
                    g.parent_pixels
                )
            } else if g.self_pixels <= t {
                format!(
                    "taken because parent {:.3} px > {t:.3} >= self {:.3} px",
                    g.parent_pixels, g.self_pixels
                )
            } else if finer_absent {
                format!(
                    "stands in: self {:.3} px > {t:.3}, finer group's page absent",
                    g.self_pixels
                )
            } else {
                format!(
                    "self {:.3} px > {t:.3} with the finer group's page resident this frame: finer clusters should have drawn",
                    g.self_pixels
                )
            };
            writeln!(
                f,
                "  over the foci (placement scale {:.4}): parent {:.3} px, self {:.3} px, threshold {t:.3} px: {why}",
                g.placement_scale, g.parent_pixels, g.self_pixels
            )?;
        }
        if g.flags & PROBE_MERGED_STAGE == 0 {
            writeln!(f, "  stage: the mesh has no merged stage")?;
        } else if skinned {
            writeln!(
                f,
                "  stage: merge error {:.6} m; a skinned copy takes no stage: its skinning's cut",
                g.merge_error
            )?;
        } else if g.flags & PROBE_PLACED == 0 {
            writeln!(f, "  stage: merge error {:.6} m", g.merge_error)?;
        } else if g.flags & PROBE_FOCUS == 0 {
            writeln!(
                f,
                "  stage: merge error {:.6} m, no focus: the raster cut takes the part stage",
                g.merge_error
            )?;
        } else {
            let taken = if g.flags & PROBE_MERGED_RASTER != 0 {
                "merged"
            } else {
                "part"
            };
            let held = if g.debug_level >= 0 {
                format!(", held at debug level {}", g.debug_level)
            } else {
                String::new()
            };
            writeln!(
                f,
                "  stage: merge error {:.6} m = {:.3} px over the foci, threshold {t:.3} px{held}: the raster cut takes the {taken} stage",
                g.merge_error, g.merged_pixels
            )?;
        }
        let bits = |b: u32| {
            if b & PROBE_PAGE_STREAMS == 0 {
                return "pinned".to_owned();
            }
            let mut s = Vec::new();
            if b & PROBE_PAGE_READ != 0 {
                s.push("read by the traversal");
            }
            if b & PROBE_PAGE_WANTED != 0 {
                s.push(if b & PROBE_PAGE_KEPT != 0 {
                    "wanted, kept in the frame's feedback"
                } else {
                    "wanted, lost past the frame's kept requests"
                });
            }
            if s.is_empty() {
                s.push("neither read nor wanted by the traversal");
            }
            s.join(", ")
        };
        writeln!(
            f,
            "  page {}: {}{}",
            g.mesh_page,
            bits(g.page_bits & 15),
            self.page.map_or_default(|u| format!("; loading side: {u}"))
        )?;
        if g.flags & PROBE_FROM_GROUP == 0 {
            return writeln!(f, "  source cluster: simplified from no group");
        }
        writeln!(
            f,
            "  from group {} (depth {}, error {:.6} m = {:.3} px) in page {}: {} this frame; {}{}; wanted error {:.3} px",
            g.from_group,
            self.from_group
                .map_or_else(|| "?".to_owned(), |gr| gr.depth.to_string()),
            g.from_error,
            g.from_pixels,
            g.from_page,
            if g.from_address != 0 {
                format!("resident at {:#x}", g.from_address)
            } else {
                "absent".to_owned()
            },
            bits(g.page_bits >> 4),
            self.from_page
                .map_or_default(|u| format!("; loading side: {u}")),
            g.page_wanted_error
        )?;
        writeln!(
            f,
            "  the frame's feedback kept {} of {} page requests",
            g.feedback_kept, g.feedback_requests
        )
    }

    fn fmt_ray_tracing(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = &self.gpu;
        let c = &g.cut;
        let st = &g.state;
        let inst = &g.instance;
        let shown = if g.copy & COPY_FAR != 0 {
            "the far step the pixel shows"
        } else {
            "the step the pixel shows"
        };
        let near = if st.fade == 0 {
            format!("chain step {}, {shown}", g.rt_step)
        } else if g.copy & COPY_FAR != 0 {
            format!("the near chain step {}", g.rt_step)
        } else {
            format!("the near chain step {}, {shown}", g.rt_step)
        };
        let near = format!("{near}, model {}", named(g.rt_model, &self.rt_model_name));
        // A skinned copy traces the BLAS its skinning builds, with or without cached cuts.
        let skinned = inst.flags & INSTANCE_SKINNED as u8 != 0;
        let met = InstanceFlags(inst.flags).traced();
        if !met || (!skinned && g.rt_cut_count == 0) {
            return writeln!(
                f,
                "ray tracing ({near}): the copy is not traced ({})",
                if !met {
                    "no ray meets it"
                } else {
                    "its mesh has no cached cuts"
                }
            );
        }
        let rt_range = half::f16::from_bits(inst.rt_range).to_f32();
        let in_range = c.rt_distance
            <= rt_range
                * if st.rt_flags & RT_IN_RANGE != 0 {
                    1.15
                } else {
                    1.0
                };
        // Past the range the camera's rays alone meet the copy.
        let traced = in_range || InstanceFlags(inst.flags).seen();
        let kind = if skinned {
            "the BLAS its skinning built this frame, if its skinning took it in range".to_owned()
        } else if !traced {
            format!(
                "out of its rt range ({:.1} m from the nearest focus, range {:.1} m)",
                c.rt_distance, rt_range
            )
        } else if c.rt_cut == RT_CUT_BUILT {
            let parts = if c.flags & CUT_PARTS != 0 {
                ", a BLAS per animated part and one at rest"
            } else {
                ""
            };
            let stage = if g.flags & PROBE_RT_MERGED_STAGE == 0 {
                ""
            } else if c.flags & CUT_STAGE_MERGED != 0 {
                " of the merged stage"
            } else {
                " of the part stage"
            };
            let error = format!("largest error {:.6} m", g.built_error);
            if c.flags & CUT_OWNER != 0 {
                format!(
                    "its own gathered cut{stage} of {} clusters, {error}, built this frame (job {}){parts}",
                    c.rt_count, c.rt_job
                )
            } else {
                format!(
                    "a gathered cut{stage} of {} clusters, {error}, shared with slot {}'s BLAS (job {}){parts}",
                    c.rt_count, c.owner, c.rt_job
                )
            }
        } else if c.flags & CUT_DISTANT != 0 {
            format!(
                "its model's merged cut {} (model radius {:.2} px < merge {:.1} px)",
                g.model_cut, g.model_pixels, g.merge_pixels
            )
        } else if c.flags & CUT_FELL_BACK != 0 {
            let why = if c.rt_count == 0 {
                "its gathered cut holds no cluster".to_owned()
            } else if g.rt_lost != 0 {
                "the traversal of the ray-tracing cuts dropped nodes".to_owned()
            } else if c.rt_distance.to_bits() >> ADMIT_SHIFT > g.admitted {
                format!(
                    "past the frame's admission (distance bucket {} > {})",
                    c.rt_distance.to_bits() >> ADMIT_SHIFT,
                    g.admitted
                )
            } else {
                // A cut is admitted by its nearest slot's distance, so no slot of a cut left
                // out lies in a bucket before the one the room ran out in.
                format!(
                    "the frame's admission ran out of room in its distance bucket {}, at \
                     its cut or one before it",
                    g.admitted
                )
            };
            format!("cached cut {} after gathering: fell back, {why}", c.rt_cut)
        } else if c.flags & CUT_TRAVERSED == 0 && c.rt_count > 0 {
            format!("cached cut {}, which equals the cut it gathered", c.rt_cut)
        } else {
            let why = if g.flags & PROBE_RT_LEVELS != 0 {
                if g.debug_level >= 0 {
                    format!(
                        "its mesh's discrete levels, held at debug level {}",
                        g.debug_level
                    )
                } else {
                    "its mesh's discrete levels".to_owned()
                }
            } else if st.rt_flags & RT_ANIMATED != 0 {
                "it takes its pose".to_owned()
            } else if g.rt_step > 0 {
                "a chain step past the first".to_owned()
            } else {
                "its mesh's emissive or caster sections need cached cuts".to_owned()
            };
            format!("cached cut {} ({why})", c.rt_cut)
        };
        let by = if traced && !in_range {
            format!(
                ", for camera rays alone ({:.1} m from the nearest focus, range {rt_range:.1} m)",
                c.rt_distance
            )
        } else {
            String::new()
        };
        writeln!(f, "ray tracing ({near}): traces {kind}{by}")?;
        writeln!(
            f,
            "  thresholds: cached {:.3} px{}, gathered {:.3} px (x{:.4}); {:.1} m from the nearest focus, detail distance {:.1} m, scale {:.4}",
            g.rt_cached,
            if g.seen == 0 {
                " (no view drew it last frame)"
            } else {
                ""
            },
            g.rt_gathered,
            g.gather_scale,
            c.rt_distance,
            c.rt_detail,
            c.rt_scale
        )?;
        if !skinned && traced && c.rt_cut != RT_CUT_BUILT {
            writeln!(
                f,
                "  cut {}: error {:.6} m = {:.3} px at the detail distance, BLAS {:#x}{}",
                c.rt_cut,
                g.rt_cut_error,
                g.rt_cut_pixels,
                g.rt_cut_blas,
                if c.rt_cut < g.fine_cuts {
                    " (a finer cut of a streaming mesh)"
                } else {
                    ""
                }
            )?;
        }
        let mut of = String::new();
        if g.held_step != g.rt_step {
            of += &format!(" of chain step {}", g.held_step);
        }
        if st.rt_model != g.rt_model {
            of += &format!(" of model {}", st.rt_model);
        }
        let held = if st.rt_flags & RT_WRITTEN == 0 {
            "nothing (not written)".to_owned()
        } else if u32::from(st.rt_lod) == RT_CUT_BUILT {
            format!("a BLAS{of} built that frame ({:#x})", g.held_blas)
        } else {
            format!(
                "cut {}{of} (error {:.6} m, BLAS {:#x})",
                st.rt_lod, g.held_cut_error, g.held_blas
            )
        };
        writeln!(
            f,
            "  its PTLAS instance holds {held}{}",
            if st.rt_age > 0 {
                format!(", its update {} frames late", st.rt_age)
            } else {
                String::new()
            }
        )?;
        if st.fade == 0 {
            return Ok(());
        }
        let far = format!(
            "  fading to or from the far chain step {}{}, model {}",
            g.far_step,
            if g.copy & COPY_FAR != 0 {
                ", the step the pixel shows"
            } else {
                ""
            },
            named(g.far_model, &self.far_model_name)
        );
        if g.far_cut_count == 0 {
            return writeln!(f, "{far}: its mesh has no cached cuts");
        }
        if traced {
            writeln!(
                f,
                "{far}: cut {}, error {:.6} m = {:.3} px at a detail distance of {:.1} m, BLAS {:#x}",
                c.far_cut, g.far_cut_error, g.far_cut_pixels, g.far_distance, g.far_cut_blas
            )?;
        } else {
            writeln!(f, "{far}: not traced, as the copy is out of its rt range")?;
        }
        let far_held = if g.far_run_count == 0 {
            "no far run".to_owned()
        } else {
            let of = if g.far_run_model == g.far_model {
                String::new()
            } else {
                format!(" of model {}", g.far_run_model)
            };
            format!(
                "a far run of {} pool instances from {} holding cut {}{of} (error {:.6} m)",
                g.far_run_count,
                g.far_run_start & 0xff_ffff,
                g.far_held_cut,
                g.far_held_error
            )
        };
        writeln!(f, "  the far step traces through {far_held}")
    }

    fn fmt_gbuffer(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = &self.gpu;
        let v3 = |v: [f32; 4]| format!("({:.4}, {:.4}, {:.4})", v[0], v[1], v[2]);
        writeln!(
            f,
            "gbuffer: base color {} roughness {:.3} metalness {:.3} specular weight {:.3} color {} IOR {:.3} diffuse roughness {:.3}",
            v3(g.base_color),
            g.base_color[3],
            g.emission[3],
            g.specular_color[3],
            v3(g.specular_color),
            g.normal[3],
            g.geometric_normal[3]
        )?;
        let policy = ["default", "surface", "triangle", "strand"]
            [((g.gbuffer_flags >> GBUFFER_ORIGIN_SHIFT) & 3) as usize];
        writeln!(
            f,
            "  normal {} geometric {} emission {} coat {:.3} fuzz {:.3} subsurface {:.3} anisotropy {:.3}; raster error <= {:.6} m, origin policy {policy}, flags {:#x}",
            v3(g.normal),
            v3(g.geometric_normal),
            v3(g.emission),
            g.layers[0],
            g.layers[1],
            g.layers[2],
            g.layers[3],
            g.transmission[3],
            g.gbuffer_flags
        )?;
        writeln!(
            f,
            "  words a {:08x} {:08x} {:08x} {:08x} b {:08x} {:08x} x {:08x} {:08x} {:08x} {:08x} y {:08x} {:08x} {:08x} {:08x}",
            g.a[0],
            g.a[1],
            g.a[2],
            g.a[3],
            g.b[0],
            g.b[1],
            g.x[0],
            g.x[1],
            g.x[2],
            g.x[3],
            g.y[0],
            g.y[1],
            g.y[2],
            g.y[3]
        )
    }

    fn fmt_textures(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = &self.gpu;
        if self.textures.is_empty() {
            return writeln!(f, "textures: the material binds none");
        }
        writeln!(
            f,
            "textures ({} feedback raises so far this frame, records kept from {} for {}):",
            g.texture_raises, g.texture_first, g.texture_capacity
        )?;
        let stamp = (g.frame & 0xff_ffff) << 8;
        for t in &self.textures {
            let x = &t.gpu;
            let slot = SLOTS.get(x.slot as usize).unwrap_or(&"?");
            write!(f, "  {slot}: texture {}", named(x.texture, &t.name))?;
            if x.flags & PROBE_TEXTURE_OUTSIDE != 0 {
                writeln!(
                    f,
                    " reads no texture here: {}",
                    if x.flags & PROBE_TEXTURE_TILED != 0 {
                        "its tile set has no tile here"
                    } else {
                        "past a constant edge"
                    }
                )?;
                continue;
            }
            write!(
                f,
                "{} {} x {} at ({:.4}, {:.4}), the tap wants mip {:.2}",
                if x.flags & PROBE_TEXTURE_TILED != 0 {
                    " (a tile of a tile set)"
                } else {
                    ""
                },
                x.size & 0xffff,
                x.size >> 16,
                x.uv[0],
                x.uv[1],
                x.wanted
            )?;
            if x.flags & PROBE_TEXTURE_NEURAL != 0 {
                write!(f, ", a neural set stands in")?;
            }
            if x.flags & PROBE_TEXTURE_STREAMED == 0 {
                writeln!(f, ", whole texture resident")?;
                continue;
            }
            write!(
                f,
                ", finest resident {} (tail from {})",
                x.resident, x.tail_mip
            )?;
            let wanted = x.wanted.floor().clamp(0.0, x.tail_mip as f32) as u32;
            if wanted >= x.tail_mip {
                writeln!(f, ", within the tail")?;
                continue;
            }
            let cell = if x.feedback & !0xff == stamp {
                format!(
                    "the cell {} wants mip {} this frame, {}",
                    x.cell,
                    255 - (x.feedback & 0xff),
                    if x.flags & PROBE_TEXTURE_RECORDED != 0 {
                        "its raise recorded"
                    } else {
                        "its raise lost to a full feedback"
                    }
                )
            } else {
                format!(
                    "the cell {} has no raise this frame (value {:#x})",
                    x.cell, x.feedback
                )
            };
            write!(f, "; {cell}")?;
            match t.tile {
                Some(tile) => writeln!(
                    f,
                    "; tile mip {} ({}, {}) {}, heard {}: {}",
                    tile.mip,
                    tile.xy[0],
                    tile.xy[1],
                    if tile.mapped { "mapped" } else { "unmapped" },
                    if tile.heard == u64::MAX {
                        "never".to_owned()
                    } else {
                        format!("at frame {}", tile.heard)
                    },
                    tile.status
                )?,
                None => writeln!(f, "; no tile state")?,
            }
        }
        Ok(())
    }
}
