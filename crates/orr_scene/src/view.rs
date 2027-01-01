//! Views: what a camera renders, its history between frames and the constants kernels read.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use orr_gpu::{Allocation, DispatchArgs, GpuPtr, Texture, TimelinePoint};
use orr_math::camera::rh::proj::vulkan;
use orr_math::{Affine3, DVec3, IVec3, Mat4, Quat, UVec2, Vec2, Vec4};
use orr_pack::AffineRows;

use crate::arena::ViewArena;
use crate::capacity::Capacity;
use crate::memory::SlotFrames;
use crate::raster::{ViewLists, ViewTargets};
use crate::shaders::gbuffer::VISIBLE_DRAWN_MAX;
use crate::world::WorldPos;
use crate::{Error, GBufferGpu, RasterGpu, Result, SceneId};

/// Per-view constants (`view.slang`). View space has no translation: x right, y up, looking
/// down -z. Clip space is Vulkan's (y down) with reverse Z and an infinite far plane.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ViewConstants {
    /// The projection, without jitter.
    pub clip_from_view: [[f32; 4]; 4],
    /// The projection with this frame's [`Self::jitter`].
    pub clip_from_view_jittered: [[f32; 4]; 4],
    /// Inverse of [`clip_from_view_jittered`](ViewConstants::clip_from_view_jittered).
    pub view_from_clip: [[f32; 4]; 4],
    /// Last frame's projection at this frame's output aspect, unjittered: a change of aspect
    /// moves nothing, while a change of field of view does. An off-center one's edges say nothing of
    /// another output, so it is this frame's where the output's extent changed.
    pub prev_clip_from_view: [[f32; 4]; 4],
    /// Rows of the rotation; the translation column is 0.
    pub view_from_world_rotation: [[f32; 4]; 3],
    /// Last frame's [`Self::view_from_world_rotation`].
    pub prev_view_from_world_rotation: [[f32; 4]; 3],
    /// The camera in render space.
    pub eye_render: [f32; 4],
    /// This frame's camera minus last frame's, w 0.
    pub eye_motion: [f32; 4],
    /// [`Self::view_from_world_rotation`] of the frame before last.
    pub before_view_from_world_rotation: [[f32; 4]; 3],
    /// Last frame's camera minus that of the frame before it, w 0.
    pub eye_motion_before: [f32; 4],
    /// w = cell_log2.
    pub eye_cell: [i32; 4],
    /// The camera's offset in its world cell [`Self::eye_cell`], m, w 0.
    pub eye_offset: [f32; 4],
    /// Render pixels.
    pub jitter: [f32; 2],
    /// Render pixels.
    pub extent: [u32; 2],
    /// The slots the view's renders write in turn.
    pub exposure: GpuPtr<ExposureState>,
    /// The slot this render is lit with: [`Self::exposure_newest`], or the one written before it
    /// for a view whose render may start before the last one's output passes have written theirs.
    pub exposure_slot: u32,
    /// The frame's id, counting the renderer's frames.
    pub frame_index: u32,
    /// The frame's [`FrameTime::delta`](crate::FrameTime::delta).
    pub delta_time: f32,
    /// [`ViewDesc::mip_bias`].
    pub mip_bias: f32,
    /// [`TextureFilter`] as its `view.slang` constant.
    pub texture_filter: u32,
    /// [`ViewDesc::sample_index`].
    pub sample_index: u32,
    /// [`ViewDesc::seed`].
    pub seed: u32,
    /// The slot the view's last render wrote, which exposure adapts on from.
    pub exposure_newest: u32,
    /// The slot this render writes.
    pub exposure_next: u32,
    /// 1 where the view's [`OpaqueHook`](crate::OpaqueHook) draws over what its camera rays or its
    /// raster found.
    pub drawn: u32,
    /// Half the time the shutter is open ([`Lens::shutter`]), in frames, at most; 0 for a view
    /// without motion blur, whose scene then may not keep the transforms of the frame before last.
    pub open_half: f32,
    /// How long last frame took against this one.
    pub step_ratio: f32,
    /// 1 where the camera turns enough for the paths of still points to bend.
    pub camera_turns: u32,
    /// Zero.
    pub _pad: u32,
}

/// How a view's material textures are filtered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureFilter {
    /// The samplers' trilinear and anisotropic filtering.
    #[default]
    Hardware,
    /// Under magnification, in the material resolve and at ray hits, one texel picked at
    /// random per lookup so its expected value is the bicubic (cubic B-spline) filtered
    /// texture; elsewhere the samplers' filtering. Its noise needs a temporal resolve such
    /// as DLSS ray reconstruction to average it.
    Stochastic,
}

/// One exposure slot of a view (`view.slang`); orr_output writes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ExposureState {
    /// What this render's radiance is multiplied by.
    pub pre_exposure: f32,
    /// Last render's [`Self::pre_exposure`], which histories rescale by.
    pub prev_pre_exposure: f32,
    /// The exposure eye adaptation has reached.
    pub adapted_ev100: f32,
    /// The exposure adaptation moves toward.
    pub target_ev100: f32,
    /// The slow-moving exposure local exposure is relative to.
    pub long_term_ev100: f32,
    /// The white point the view is balanced from, CIE 1931 xy.
    pub white_point_xy: [f32; 2],
    /// 0: no exposure set; 1: set, adapting.
    pub initialized: u32,
    /// The adapted exposure over [`Self::pre_exposure`], or the target's where that is lower, a half
    /// float: what brings the render's radiance to the brightness it is shown at, or soon will be.
    pub level: u32,
}

/// What a ray reconstruction takes for surfaces that glow, whose emission its diffuse albedo guide
/// holds. One that takes no such range gets albedos of at most 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlowRange {
    /// The largest channel of the diffuse albedo guide before [`Self::divisor`] divides it. A
    /// brighter color keeps its hue.
    pub albedo: f32,
    /// Both albedo guides are divided by this.
    pub divisor: f32,
    /// The largest channel of the pre-exposed radiance of a pixel whose guide shows a surface that
    /// glows brighter than this. A brighter color keeps its hue.
    pub radiance: f32,
}

/// A persistent camera's state between frames: its previous camera and exposure slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ViewHistoryId(pub u32);

/// A perspective projection with reverse Z and an infinite far plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// The camera looks through the middle of the image, whose pixels are square.
    Centered {
        /// Vertical field of view, radians.
        fov_y: f32,
        /// Near plane distance, m.
        near: f32,
    },
    /// The image's edges are where the caller puts them, as for one eye of a headset or a lens
    /// shift. The image shows what lies between them whatever its aspect ratio. Its pixels should
    /// be about square: detail and the camera's blurs go by its height.
    ///
    /// Each edge is given by its slope from the direction the camera looks: how far to the right
    /// or up it lies at a distance of 1. An angle's slope is its tangent, so a headset whose
    /// left eye sees 50° to the left has `left: -50f32.to_radians().tan()`.
    OffCenter {
        /// The left edge's slope to the right: below 0 where the camera looks into the image.
        left: f32,
        /// The right edge's slope to the right, above `left`.
        right: f32,
        /// The bottom edge's slope up: below 0 where the camera looks into the image.
        bottom: f32,
        /// The top edge's slope up, above `bottom`.
        top: f32,
        /// Near plane distance, m.
        near: f32,
    },
}

impl Projection {
    /// Near plane distance, m.
    pub fn near(self) -> f32 {
        match self {
            Self::Centered { near, .. } | Self::OffCenter { near, .. } => near,
        }
    }

    /// Clip from view for an output image of `extent`, unjittered: Vulkan clip space with y
    /// down. Only its aspect ratio matters, and that only to a centered projection.
    pub fn clip_from_view(self, extent: UVec2) -> Mat4 {
        match self {
            Self::Centered { fov_y, near } => {
                let aspect = extent.x as f32 / extent.y.max(1) as f32;
                vulkan::perspective_infinite_reverse(fov_y, aspect, near)
            }
            Self::OffCenter {
                left,
                right,
                bottom,
                top,
                near,
            } => {
                let (width, height) = (right - left, top - bottom);
                Mat4::from_cols(
                    Vec4::new(2.0 / width, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, -2.0 / height, 0.0, 0.0),
                    Vec4::new((left + right) / width, -(bottom + top) / height, 0.0, -1.0),
                    Vec4::new(0.0, 0.0, near, 0.0),
                )
            }
        }
    }

    /// Fails with [`Error::InvalidProjection`] for a projection that shows nothing.
    #[doc(hidden)]
    pub fn check(self) -> Result<()> {
        let shows = match self {
            Self::Centered { fov_y, .. } => fov_y > 0.0 && fov_y < std::f32::consts::PI,
            Self::OffCenter {
                left,
                right,
                bottom,
                top,
                ..
            } => left < right && bottom < top,
        };
        if shows && self.near() > 0.0 && self.clip_from_view(UVec2::ONE).is_finite() {
            Ok(())
        } else {
            Err(Error::InvalidProjection(self))
        }
    }

    /// The height of what the image shows at a distance of 1.
    fn height(self) -> f32 {
        match self {
            Self::Centered { fov_y, .. } => 2.0 * (0.5 * fov_y).tan(),
            Self::OffCenter { bottom, top, .. } => top - bottom,
        }
    }

    /// Pixels per radian where the camera looks, of an image `height` pixels tall.
    pub fn pixels_per_radian(self, height: u32) -> f32 {
        height as f32 / self.height()
    }

    /// [`pixels_per_radian`](Self::pixels_per_radian) as foliage pixel chains measure it: at the
    /// rendering resolution, with the field of view held between 3° and 179°.
    pub fn foliage_pixels_per_radian(self, height: u32) -> f32 {
        let [least, most] = [3f32, 179.0].map(|fov| 2.0 * (0.5 * fov.to_radians()).tan());
        height as f32 / self.height().clamp(least, most)
    }
}

/// The lens the camera effects read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    /// The height of the image on the sensor, whatever the view's aspect ratio. It gives the focal
    /// length, which for a centered projection is
    /// $\mathit{sensor\_height} / (2 \tan(\mathit{fov\_y} / 2))$. That with the f-number gives
    /// depth of field its aperture, and with the output height the pixel pitch, which sets how
    /// many pixels glare reaches.
    pub sensor_height_mm: f32,
    /// Fraction of the time between presented images the shutter is open; 0 = no motion blur.
    pub shutter: f32,
    /// Depth of field; `None` keeps everything in focus.
    pub depth_of_field: Option<DepthOfField>,
    /// Glare; `None` for none.
    pub glare: Option<Glare>,
    /// Lens distortion; `None` for none.
    pub distortion: Option<LensDistortion>,
}

impl Lens {
    /// The radius of the aperture depth of field blurs through under `projection`, m: half the
    /// focal length over the f-number. `None` without depth of field.
    pub fn aperture_radius(&self, projection: Projection) -> Option<f32> {
        let focal_length = 1e-3 * self.sensor_height_mm / projection.height();
        self.depth_of_field
            .map(|dof| 0.5 * focal_length / dof.f_number)
    }
}

impl Default for Lens {
    fn default() -> Self {
        Self {
            sensor_height_mm: 20.25,
            shutter: 0.5,
            depth_of_field: None,
            glare: Some(Glare { strength: 1.0 }),
            distortion: None,
        }
    }
}

/// A thin lens's depth of field: the blur of an aperture of the lens's focal length over
/// [`f_number`](DepthOfField::f_number) across, at the eye.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthOfField {
    /// Above 0. Depth of field only; exposure is metered.
    pub f_number: f32,
    /// The distance in focus.
    pub focus: Focus,
    /// Aperture blades; 0 = round.
    pub blades: u32,
    /// The aperture is round at or below this f-number.
    pub round_at_f_number: f32,
    /// Largest circle of confusion's diameter, as a fraction of the output height.
    pub max_coc: f32,
}

/// Where a [`DepthOfField`] focuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Focus {
    /// At a fixed distance.
    Manual {
        /// m from the camera along its view axis, above 0.
        distance_m: f32,
    },
    /// Focuses on the depth at [`uv`](Focus::Auto::uv), following it at
    /// [`speed`](Focus::Auto::speed).
    Auto {
        /// The point of the render focused on, from (0, 0) at the top left to (1, 1) at the bottom
        /// right.
        uv: [f32; 2],
        /// $\mathrm{1/s}$: each second the focus closes all but $e^{-\mathit{speed}}$ of its gap to
        /// the depth there.
        speed: f32,
    },
}

/// Light exposed past about SDR's white spreading over the image, as a lens's point spread function
/// spreads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glare {
    /// 1.0 = the fitted PSF energy. A scene with no light past about SDR's white shows no glare.
    /// The image's total energy is the same at any strength.
    pub strength: f32,
}

/// Lens distortion applied in tonemap's gather. The output pixel at radius `r` from the image's
/// center, in half-diagonals, takes green from radius $s r (1 + k_1 r^2 + k_2 r^4)$: positive
/// [`k1`](LensDistortion::k1) gives barrel distortion, negative pincushion. `s` scales the image so
/// every output pixel samples inside the rendered frame, the border reaching its edge. The radius
/// must map monotonically over the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensDistortion {
    /// Radial distortion, of $r^2$.
    pub k1: f32,
    /// Radial distortion, of $r^4$.
    pub k2: f32,
    /// Lateral chromatic aberration: red samples at green's radius times
    /// `1 + chromatic_aberration`, blue times `1 - chromatic_aberration`.
    pub chromatic_aberration: f32,
}

/// One camera rendering one scene this frame.
#[derive(Clone, Copy)]
pub struct ViewDesc {
    /// Must be listed in the frame.
    pub scene: SceneId,
    /// The view's history: its previous camera and exposure slots.
    pub history: ViewHistoryId,
    /// The camera in world space.
    pub position: DVec3,
    /// World from view.
    pub rotation: Quat,
    /// The projection.
    pub projection: Projection,
    /// The lens camera effects read.
    pub lens: Lens,
    /// The extent the view renders at.
    pub render_extent: UVec2,
    /// The extent of the image the view ends up in, whose aspect ratio a centered projection
    /// takes. An upscaler's render extent only rounds to it.
    pub output_extent: UVec2,
    /// Render pixels: each sample sits at its pixel center minus the jitter, y down.
    pub jitter: Vec2,
    /// A camera cut: the previous camera is taken to be this one; occlusion culling, frame
    /// generation and lighting drop their history. A view's first render is a cut without it.
    pub camera_cut: bool,
    /// Added to the level of detail of the texture lookups of hits the camera sees, as an
    /// upscaler asks for its render size, or as renders that jitter within the pixel to be
    /// averaged ask: an accumulation reference's, or real time's without an upscaler.
    pub mip_bias: f32,
    /// How the view filters material textures.
    pub texture_filter: TextureFilter,
    /// The sample its alpha tests and stochastic texture taps draw: a new one each render, so
    /// their noise averages out over renders.
    pub sample_index: u32,
    /// The sample set those draws come from: views that differ only in their seed draw
    /// independent alpha tests and taps.
    pub seed: u32,
}

/// What a view's raster half hands to the passes after it. Depth, motion and the HZB stay
/// valid until the frame's GPU work completes, but only to the end of [`crate::Frame::list`] for a
/// view [`crate::Frame::traced_view`] made to overlap. The
/// G-buffer textures, the visibility buffer and the visible clusters live in the view's arena:
/// when the view's render enters [`crate::ViewStep::Rr`] or a later step, other targets may have
/// taken their memory.
#[derive(Clone)]
pub struct RasterView {
    /// The view's constants.
    pub view: GpuPtr<ViewConstants>,
    /// The scene's root.
    pub scene: GpuPtr<crate::SceneRoot>,
    /// The G-buffer as kernels read it, through `load_gsurface`.
    pub gbuffer: GpuPtr<GBufferGpu>,
    /// What [`gbuffer`](RasterView::gbuffer) holds: the visibility buffer, the visible clusters and
    /// the targets' sampled views.
    pub targets: GBufferGpu,
    /// D32, reverse Z: 0 where nothing was drawn.
    pub depth: Arc<Texture>,
    /// RG16F: previous uv minus current uv, both at this frame's output aspect. An image kept
    /// from before a change of output extent is framed differently and needs a reset.
    pub motion: Arc<Texture>,
    /// The texture of [`GBufferGpu::a`].
    pub gbuf_a: Arc<Texture>,
    /// The texture of [`GBufferGpu::b`].
    pub gbuf_b: Arc<Texture>,
    /// Present while a resident material may need it.
    pub gbuf_x: Option<Arc<Texture>>,
    /// With [`gbuf_x`](RasterView::gbuf_x).
    pub gbuf_y: Option<Arc<Texture>>,
    /// R32F: the farthest reverse-Z depth per texel, mip 0 at the render extent.
    pub hzb: Arc<Texture>,
    /// Visible clusters asked for, then visible clusters and cluster work dropped for want
    /// of room, 1, cluster work items asked for, mesh-shader opaque and alpha draws,
    /// software-rastered clusters, and particle clusters in the frustum and not wholly behind
    /// [`depth`](RasterView::depth); entry 16 counts the visible
    /// dielectric and presence clusters that drew into `targets.layer_tiles`, and entry 17 the
    /// smoke clusters in the frustum. The lists hold what the scene's copies and producers can ask of
    /// them ([`crate::Budgets`]), so they drop only where that is more than a cluster to each
    /// pixel of the detail target's error over the render extent, in the frames before they
    /// have grown to what the frames ask for; while device memory has no room for them; and
    /// past the `VISIBLE_DRAWN_MAX` clusters a visibility buffer word can name. Where the view traces
    /// its camera rays, each pixel asks for a visible cluster of its own and only the clusters of
    /// particle and smoke entries are culled besides.
    pub counts: GpuPtr<u32>,
    /// The view's raster state: [`gbuffer`](RasterView::gbuffer) and the culling lists, the
    /// particle list among them.
    pub raster: GpuPtr<RasterGpu>,
    /// Workgroups of one per cluster of [`raster`](RasterView::raster)'s smoke list, when the scene
    /// holds a smoke entry.
    pub smoke_args: Option<GpuPtr<DispatchArgs>>,
    /// What the scene may hold this frame.
    pub features: crate::SceneFeatures,
    /// The view history it rendered with.
    pub history: ViewHistoryId,
    /// The scene's sky statistics, which lighting's scene pass writes and exposure reads.
    pub sky_stats: GpuPtr<crate::SkyStats>,
    /// The exposure the view was rendered with.
    pub exposure: GpuPtr<ExposureState>,
    /// The scene's first focus in render space; the view's camera while the scene has none.
    pub focus: [f32; 3],
    /// What [`scene`](RasterView::scene) says the scene's light tables hold.
    pub light_tables: crate::LightTables,
}

/// Slots of a view's exposure state: the one a render is lit with, the one its adaptation goes on
/// from and the one it writes.
pub(crate) const EXPOSURE_SLOTS: u64 = 3;

/// Where a view's camera was, and how long the frame from there to its next place took, s.
#[derive(Clone, Copy)]
struct PastCamera {
    position: DVec3,
    rotation: Quat,
    delta: f32,
}

/// What a frame that renders a view finds, which comes back when the frame is lost.
pub(crate) struct Rendering {
    frame: u64,
    slot: u32,
    previous: Option<ViewDesc>,
    before: Option<PastCamera>,
    /// [`ViewTargets::hzb_view`]: none once the targets are made anew.
    pub(crate) hzb_view: Option<(SceneId, [u32; 2])>,
}

pub(crate) struct ViewHistory {
    pub(crate) exposure: Allocation<ExposureState>,
    /// The exposure slot the view's next render writes.
    slot: u32,
    /// A render is lit with the exposure the render two before it left, not the last one, whose
    /// output passes may still run.
    exposure_delayed: bool,
    pub(crate) previous: Option<ViewDesc>,
    /// The camera before `previous`, none after a cut.
    before: Option<PastCamera>,
    /// The last frame that laid out its arena, 0 for none.
    pub(crate) laid_out: u64,
    /// What the last frame that rendered the view found.
    pub(crate) rendering: Option<Rendering>,
    pub(crate) targets: Option<ViewTargets>,
    /// The transient targets of the view's render, orr_scene's and the later passes'.
    pub(crate) arena: ViewArena,
    /// The cluster lists, the capacity of those that hold a render's visible clusters but the ones
    /// its pixels own, and the frame from which a growth that found no memory may be tried again.
    pub(crate) lists: Option<ViewLists>,
    pub(crate) listed: Capacity,
    pub(crate) lists_retry: u64,
    /// The raster records of this frame's mesh draws over the lists.
    pub(crate) draws: Vec<GpuPtr<RasterGpu>>,
    /// Per frame in flight, the visible clusters its render wanted, those of them its pixels own,
    /// and the frame that rendered into each slot.
    pub(crate) readback: Allocation<u32>,
    pub(crate) owned: Vec<u32>,
    pub(crate) rendered: SlotFrames,
    /// Pixel probes recorded into frames not yet read.
    pub(crate) probes: Vec<crate::probe::PendingProbe>,
}

impl ViewHistory {
    pub(crate) fn new(
        exposure: Allocation<ExposureState>,
        exposure_delayed: bool,
        arena: ViewArena,
        readback: Allocation<u32>,
    ) -> Self {
        Self {
            exposure,
            slot: 1,
            exposure_delayed,
            previous: None,
            before: None,
            laid_out: 0,
            rendering: None,
            targets: None,
            arena,
            lists: None,
            listed: Capacity::new(VISIBLE_DRAWN_MAX),
            lists_retry: 0,
            draws: Vec::new(),
            owned: vec![0; readback.len() as usize],
            rendered: SlotFrames::new(readback.len() as u32),
            readback,
            probes: Vec::new(),
        }
    }

    /// Keeps what `frame` finds before its first render of the view moves it on.
    pub(crate) fn begin_render(&mut self, frame: u64) {
        if self.rendering.as_ref().is_none_or(|r| r.frame != frame) {
            self.rendering = Some(Rendering {
                frame,
                slot: self.slot,
                previous: self.previous,
                before: self.before,
                hzb_view: self.targets.as_ref().and_then(|t| t.hzb_view),
            });
        }
    }

    /// The output passes of `frame` were submitted, which `point` signals.
    pub(crate) fn output_submitted(&mut self, frame: u64, point: TimelinePoint) {
        if self.rendering.as_ref().is_some_and(|r| r.frame == frame) {
            self.arena.output_submitted(point);
        }
    }

    /// Takes back the renders of `frame`, whose last work was never submitted. Where some was, the
    /// targets the view keeps may hold part of a render, so the next starts over.
    pub(crate) fn lost(&mut self, frame: u64, submitted: bool) {
        self.probes.retain(|p| p.context.frame != frame);
        let Some(r) = self.rendering.take_if(|r| r.frame == frame) else {
            return;
        };
        self.slot = r.slot;
        self.previous = r.previous.filter(|_| !submitted);
        self.before = r.before;
        if let Some(t) = &mut self.targets {
            t.hzb_view = r.hzb_view.filter(|_| !submitted);
        }
    }
}

/// Shifts the image by `jitter` render pixels, so each sample lands at its pixel center
/// minus the jitter.
fn jittered(clip_from_view: Mat4, jitter: Vec2, extent: UVec2) -> Mat4 {
    let ndc = jitter * 2.0 / extent.as_vec2();
    let mut shift = Mat4::IDENTITY;
    shift.w_axis = Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
    shift * clip_from_view
}

/// The least turn of the camera over half the open shutter, rad, that can bend a still point's path
/// past the share of its length `visibility.slang` lets pass as straight (`BEND_SHARE`): an arc leaves
/// its chord by a quarter of its angle, and perspective by half of it times the slope of what the
/// point is seen at. Up to a slope of [`WIDE`], which few corners pass.
const BENDING_CAMERA: f32 = 0.02;
const WIDE: f32 = 2.0;

/// The constants that place the camera of `desc`, the others 0.
pub(crate) fn camera_constants(desc: &ViewDesc, cell_log2: u32) -> ViewConstants {
    let clip = desc.projection.clip_from_view(desc.output_extent);
    let jittered = jittered(clip, desc.jitter, desc.render_extent);
    let eye = WorldPos::new(desc.position, cell_log2);
    let rows = |m: Mat4| m.transpose().to_cols_array_2d();
    ViewConstants {
        clip_from_view: rows(clip),
        clip_from_view_jittered: rows(jittered),
        view_from_clip: rows(jittered.inverse()),
        view_from_world_rotation: rotation_rows(desc.rotation),
        eye_cell: eye.cell.extend(cell_log2 as i32).to_array(),
        eye_offset: eye.offset.extend(0.0).to_array(),
        extent: desc.render_extent.to_array(),
        ..Zeroable::zeroed()
    }
}

/// The rows of view from world for the world from view `q`.
fn rotation_rows(q: Quat) -> [[f32; 4]; 3] {
    AffineRows::from(Affine3::from_quat(q.inverse())).rows
}

/// Builds the view's constants and moves its history on to this frame.
pub(crate) fn view_constants(
    desc: &ViewDesc,
    history: &mut ViewHistory,
    origin_cell: IVec3,
    cell_log2: u32,
    frame: u64,
    delta_time: f32,
    drawn: bool,
) -> ViewConstants {
    let clip = desc.projection.clip_from_view(desc.output_extent);
    let edges = Vec2::new(
        (1.0 + clip.z_axis.x.abs()) / clip.x_axis.x,
        (1.0 + clip.z_axis.y.abs()) / clip.y_axis.y,
    );
    let bending = BENDING_CAMERA * (WIDE / edges.length()).min(1.0);
    let previous = match history.previous {
        Some(p) if p.scene == desc.scene && !desc.camera_cut => p,
        _ => {
            history.before = None;
            *desc
        }
    };
    let previous_projection = match previous.projection {
        Projection::OffCenter { .. } if previous.output_extent != desc.output_extent => {
            desc.projection
        }
        p => p,
    };
    // A camera without a longer past has moved as it does now.
    let before = history.before.unwrap_or_else(|| {
        let turned = previous.rotation * desc.rotation.inverse();
        PastCamera {
            position: 2.0 * previous.position - desc.position,
            rotation: (turned * previous.rotation).normalize(),
            delta: delta_time,
        }
    });
    let step_ratio = if before.delta > 0.0 && delta_time > 0.0 {
        before.delta / delta_time
    } else {
        1.0
    };
    history.before = Some(PastCamera {
        position: previous.position,
        rotation: previous.rotation,
        delta: delta_time,
    });
    history.previous = Some(*desc);
    let open_half = 0.5 * desc.lens.shutter;
    let turned = desc.rotation.angle_between(previous.rotation);
    let slots = EXPOSURE_SLOTS as u32;
    let exposure_next = history.slot;
    let back = |n: u32| (exposure_next + slots - n) % slots;
    let exposure_newest = back(1);
    let exposure_slot = back(if history.exposure_delayed { 2 } else { 1 });
    history.slot = (exposure_next + 1) % slots;

    let eye = WorldPos::new(desc.position, cell_log2);
    let origin = WorldPos {
        cell: origin_cell,
        offset: orr_math::Vec3::ZERO,
    };
    let rows = |m: Mat4| m.transpose().to_cols_array_2d();
    ViewConstants {
        prev_clip_from_view: rows(previous_projection.clip_from_view(desc.output_extent)),
        prev_view_from_world_rotation: rotation_rows(previous.rotation),
        eye_render: eye.relative_to(origin, cell_log2).extend(0.0).to_array(),
        eye_motion: (desc.position - previous.position)
            .as_vec3()
            .extend(0.0)
            .to_array(),
        before_view_from_world_rotation: rotation_rows(before.rotation),
        eye_motion_before: (previous.position - before.position)
            .as_vec3()
            .extend(0.0)
            .to_array(),
        jitter: desc.jitter.to_array(),
        exposure: history.exposure.gpu(),
        exposure_slot,
        frame_index: frame as u32,
        delta_time,
        mip_bias: desc.mip_bias,
        texture_filter: match desc.texture_filter {
            TextureFilter::Hardware => 0,
            TextureFilter::Stochastic => 1,
        },
        sample_index: desc.sample_index,
        seed: desc.seed,
        exposure_newest,
        exposure_next,
        drawn: drawn.into(),
        open_half,
        step_ratio,
        camera_turns: (turned * open_half > bending).into(),
        ..camera_constants(desc, cell_log2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The edges an off-center projection is given are where its image's edges are, whatever the
    /// image's aspect ratio, and with a centered projection's edges it is that projection.
    #[test]
    fn an_off_center_projection_ends_at_its_edges() {
        let near = 0.1;
        let clip = Projection::OffCenter {
            left: -1.2,
            right: 0.8,
            bottom: -0.5,
            top: 1.1,
            near,
        }
        .clip_from_view(UVec2::new(300, 100));
        for (slope, ndc) in [
            (Vec2::new(-1.2, 1.1), Vec2::new(-1.0, -1.0)),
            (Vec2::new(0.8, -0.5), Vec2::new(1.0, 1.0)),
        ] {
            let p = clip * (slope.extend(-1.0) * 2.0 * near).extend(1.0);
            assert!((p.truncate().truncate() / p.w).distance(ndc) < 1e-6);
            assert!((p.z / p.w - 0.5).abs() < 1e-6);
        }

        let extent = UVec2::new(160, 90);
        let centered = Projection::Centered { fov_y: 0.9, near };
        let top = 0.45f32.tan();
        let right = top * 160.0 / 90.0;
        let same = Projection::OffCenter {
            left: -right,
            right,
            bottom: -top,
            top,
            near,
        };
        let (a, b) = (centered.clip_from_view(extent), same.clip_from_view(extent));
        assert!(a.abs_diff_eq(b, 1e-6), "{a} and {b}");
        assert!((centered.pixels_per_radian(90) / same.pixels_per_radian(90) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_projection_that_shows_nothing_is_an_error() {
        let near = 0.1;
        let edges = |left, right, bottom, top| Projection::OffCenter {
            left,
            right,
            bottom,
            top,
            near,
        };
        for shown in [
            Projection::Centered { fov_y: 0.9, near },
            edges(-1.2, 0.8, -0.5, 1.1),
            edges(2.0, 4.0, -3.0, -1.0),
        ] {
            assert!(shown.check().is_ok(), "{shown:?}");
        }
        for nothing in [
            Projection::Centered { fov_y: 0.0, near },
            Projection::Centered { fov_y: 3.2, near },
            Projection::Centered { fov_y: 90.0, near },
            Projection::Centered {
                fov_y: 0.9,
                near: 0.0,
            },
            edges(-1.2, 0.8, 1.1, -0.5),
            edges(0.8, 0.8, -0.5, 1.1),
            edges(f32::NAN, 0.8, -0.5, 1.1),
        ] {
            assert!(nothing.check().is_err(), "{nothing:?}");
        }
    }
}
