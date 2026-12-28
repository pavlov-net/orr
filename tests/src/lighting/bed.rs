//! The lighting test bed: analytic scenes cooked, mounted and placed through orr_scene's
//! public API, rendered from a fixed camera, with a kernel's radiance accumulated over
//! frames and compared with FLIP.

use std::any::Any;
use std::path::PathBuf;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

pub use openpbr_ref::walk::fresnel;
use orr_cook::{
    ArchiveSpec, AssetSpec, GltfSettings, GridInput, GridVoxels, LodMode, Manifest, MeshCopies,
    MeshInput, MeshParts, MeshSettings, Source, TextureRules, TextureSettings, Usage, VolumeGrids,
    VolumeInput, VolumeSettings,
};
use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Format, GpuPtr, Hazards, HitTable, KernelSet,
    MemoryKind, RayPipeline, Stages, StorageImageIndex, Texture, TextureDesc, TextureIndex,
    TextureMemory, TextureRegion, TextureUsage,
};
use orr_lighting::path_may::{MAY_BACKGROUND, MAY_PHOTON, MAY_UPDATE, MAY_VIEW};
use orr_lighting::{
    BsdfTables, CausticSettings, DofBackgroundPass, ExtraGuides, LightingKernels, LightingView,
    ParticleDraw, PathNeeds, ReferenceSettings, SceneLighting, SceneLightingSettings, ScenePass,
    ViewLighting, ViewPass,
};
use orr_math::{Affine3, DAffine3, DVec3, Mat3, Quat, UVec2, Vec2, Vec3};
use orr_pack::AffineRows;
use orr_pack::material::{Hair, Material, slot};
use orr_pack::names::MaterialName;
use orr_pack::splats::{Splat, Splats};
use orr_pack::{AssetId, Span, Target};
use orr_scene::testing::{mount_pending, renderer_desc};
use orr_scene::{
    BoundTexture, ClusterTopology, Decal, DecalChannels, FocusPoint, Frame, FrameDesc, FrameTime,
    GlowRange, GroupKind, GroupWriter, HitGroups, HitTableWriter, InstanceFlags, InstanceRange,
    InstancesDesc, Lens, LoadState, MaterialGpu, MaterialId, MaterialWriter, MediumProxy,
    MediumProxyId, ModelId, MountId, Opacity, PackSource, ProducerDesc, ProducerId, ProducerUpdate,
    Projection, RasterView, RendererDesc, SceneCompute, SceneDesc, SceneId, SceneRoot, SceneWriter,
    Scenes, SkinStateGpu, SkinnedDesc, SlotStateGpu, SplatField, SplatsDesc, TextureFilter,
    TransformGroupDesc, TransformGroupId, Urgency, ViewArena, ViewDesc, ViewHistoryId, VolumeRef,
    material_flags,
};
use orr_scene::{DirectionalLight, DiscProfile, DomeGpu, Light, LightId, SceneFeatures};
use orr_shaders::bytemuck::Zeroable;
use test_util::images::{FlipError, Image, Pixels, flip};

use super::shaders::{
    accumulate, exposure, flat_color, guide_read, particle_quads, slab_producer, strands,
};
use super::{
    ScenePermit, TestTexture, Workers, device, linear_clamp, patience, pipeline, read, render,
    texture, upload,
};

/// Render extent of every bed view.
pub const EXTENT: [u32; 2] = [128, 96];

/// Near plane of every bed view, m.
pub const NEAR: f32 = 0.05;

const PIXELS: u64 = (EXTENT[0] * EXTENT[1]) as u64;

/// How far away the bed's copies are ray traced from, m.
pub const RT_RANGE: f32 = 1000.0;

/// The scenes lighting is checked on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Analytic {
    /// A white diffuse sphere (albedo 1, no specular) in a uniform environment.
    Furnace,
    /// A diffuse Cornell box, lit only by an emissive quad under its ceiling.
    CornellBox,
    /// A tilted emissive quad over a gray ground, nothing else lit.
    EmissiveQuad,
    /// A white sphere on a gray ground under a sun and a uniform sky.
    SunAndGround,
    /// An upright alpha-tested quad of rings over the ground, sun and sky.
    AlphaQuad,
    /// A smooth glass slab over the ground, sun and sky.
    DielectricSlab,
    /// A subsurface slab on the ground, sun and sky.
    SubsurfaceSlab,
}

impl Analytic {
    pub const ALL: [Analytic; 7] = [
        Analytic::Furnace,
        Analytic::CornellBox,
        Analytic::EmissiveQuad,
        Analytic::SunAndGround,
        Analytic::AlphaQuad,
        Analytic::DielectricSlab,
        Analytic::SubsurfaceSlab,
    ];

    /// What the scene holds and where its camera stands.
    pub fn spec(self) -> Spec {
        let at = |model, at: Vec3| Item {
            model,
            linear: Mat3::IDENTITY,
            at,
        };
        let floor = at(FLOOR, Vec3::ZERO);
        let lit = |copies: Vec<Item>, eye: Vec3, target: Vec3| Spec {
            copies: [vec![floor], copies].concat(),
            lights: vec![Light::Directional(SUN)],
            environment: Some(SKY),
            eye,
            target,
            fov_y: 0.8,
            focus: None,
        };
        match self {
            Analytic::Furnace => Spec {
                copies: vec![at(WHITE_SPHERE, Vec3::ZERO)],
                lights: Vec::new(),
                environment: Some(FURNACE_RADIANCE),
                eye: Vec3::new(0.0, 0.0, 4.0),
                target: Vec3::ZERO,
                fov_y: 0.6,
                focus: None,
            },
            Analytic::CornellBox => Spec {
                copies: vec![
                    at(CORNELL, Vec3::ZERO),
                    Item {
                        model: TALL_BOX,
                        linear: Mat3::from_rotation_y(0.3),
                        at: Vec3::new(-0.35, 0.6, -0.35),
                    },
                    Item {
                        model: SHORT_BOX,
                        linear: Mat3::from_rotation_y(-0.3),
                        at: Vec3::new(0.35, 0.3, 0.3),
                    },
                    at(EMITTER, Vec3::new(0.0, 1.98, 0.0)),
                ],
                lights: Vec::new(),
                environment: None,
                eye: Vec3::new(0.0, 1.0, 3.4),
                target: Vec3::new(0.0, 1.0, 0.0),
                fov_y: 0.75,
                focus: None,
            },
            Analytic::EmissiveQuad => Spec {
                copies: vec![
                    floor,
                    Item {
                        model: EMITTER,
                        linear: Mat3::from_rotation_x(-0.6),
                        at: Vec3::new(0.0, 1.0, 0.0),
                    },
                ],
                lights: Vec::new(),
                environment: None,
                eye: Vec3::new(0.0, 1.5, 4.0),
                target: Vec3::new(0.0, 0.5, 0.0),
                fov_y: 0.8,
                focus: None,
            },
            Analytic::SunAndGround => lit(
                vec![at(WHITE_SPHERE, Vec3::new(0.0, 1.0, 0.0))],
                Vec3::new(0.0, 2.0, 5.0),
                Vec3::new(0.0, 0.7, 0.0),
            ),
            Analytic::AlphaQuad => lit(
                vec![at(LEAF, Vec3::new(0.0, 1.1, 0.0))],
                Vec3::new(0.5, 1.5, 3.5),
                Vec3::new(0.0, 0.9, 0.0),
            ),
            Analytic::DielectricSlab => lit(
                vec![at(GLASS_SLAB, Vec3::new(0.0, 0.5, 0.0))],
                Vec3::new(0.0, 2.0, 3.5),
                Vec3::new(0.0, 0.4, 0.0),
            ),
            Analytic::SubsurfaceSlab => lit(
                vec![at(SKIN_SLAB, Vec3::new(0.0, 0.15, 0.0))],
                Vec3::new(0.0, 1.5, 3.0),
                Vec3::new(0.0, 0.2, 0.0),
            ),
        }
    }
}

/// One placed copy: a cooked model of the bed's pack, its rotation and translation.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub model: &'static str,
    pub linear: Mat3,
    pub at: Vec3,
}

/// An analytic scene: copies, lights and a uniform environment (nits, linear Rec.2020;
/// none is black), and its camera at `eye` looking at `target`, y up. With a `focus` (a
/// point and pixels per radian), ray tracing picks each copy's cut as for a primary view
/// there; without one it traces every copy's finest cut.
#[derive(Clone, Debug)]
pub struct Spec {
    pub copies: Vec<Item>,
    pub lights: Vec<Light>,
    pub environment: Option<[f32; 3]>,
    pub eye: Vec3,
    pub target: Vec3,
    /// Radians.
    pub fov_y: f32,
    pub focus: Option<(Vec3, f32)>,
}

/// A particle of the bed's particle entry: a square of half edge `size` m around `center`,
/// facing the camera.
#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub center: Vec3,
    pub size: f32,
}

/// What the bed's particles are made of: albedo (linear Rec.2020), emission (nits), opacity
/// and the Henyey-Greenstein parameter of their response to directional light, which their
/// material holds as its subsurface scatter anisotropy.
#[derive(Clone, Copy, Debug)]
pub struct ParticleLook {
    pub albedo: [f32; 3],
    pub emission: [f32; 3],
    pub opacity: f32,
    pub anisotropy: f32,
}

/// Squares of a full cluster: two triangles each.
pub const CROWD: usize = 64;

/// What the bed's particle entry emits per [`Particle`]: a square facing the eye, `size` its half
/// edge, in a cluster of its own or in one with the others of its [`CROWD`], or a point, `size` its
/// radius.
#[derive(Clone, Copy)]
pub enum Emit<'a> {
    Quads(&'a [Particle]),
    Crowds(&'a [[Particle; CROWD]]),
    Points(&'a [Particle]),
}

/// `particles` as the emit kernel reads them: center and size.
fn particle_list(particles: &[Particle]) -> Allocation<[f32; 4]> {
    let count = particles.len().max(1) as u64;
    let mut list = device()
        .gpu_malloc::<[f32; 4]>(MemoryKind::Upload, count, "bed particles")
        .unwrap();
    for (o, p) in list.as_mut_slice().unwrap().iter_mut().zip(particles) {
        *o = [p.center.x, p.center.y, p.center.z, p.size];
    }
    list
}

/// The double-sided material of a particle of `look`.
fn particle_material(look: &ParticleLook) -> MaterialGpu {
    let mut m = MaterialGpu::zeroed();
    m.base_color = look.albedo;
    m.base_weight = 1.0;
    m.geometry_opacity = look.opacity;
    m.emission_color = look.emission;
    m.emission_luminance = 1.0;
    m.subsurface_scatter_anisotropy = look.anisotropy;
    m.flags = material_flags::DOUBLE_SIDED;
    if look.emission.iter().any(|&e| e > 0.0) {
        m.flags |= material_flags::EMISSIVE;
    }
    m
}

/// `m` with its base color and emission tinted by the vertex color stream's first three
/// channels and its opacity faded by its fourth.
fn streamed(mut m: MaterialGpu) -> MaterialGpu {
    let slots = [slot::BASE_COLOR, slot::EMISSION, slot::OPACITY];
    let mut reads = Material::default();
    for (s, first) in slots.into_iter().zip([1, 1, 4]) {
        reads.textures[s].vertex = first;
    }
    let reads = MaterialGpu::new(&reads, &[BoundTexture::NONE; slot::COUNT]);
    for s in slots {
        m.samplers[s].modes = reads.samplers[s].modes;
    }
    m.flags |= material_flags::VERTEX;
    m
}

/// The bed's particle entry: its particles, their vertex color where the entry has the stream,
/// the producer kernel that emits them each frame and the stock draw at the transparency point.
struct Particles {
    list: Allocation<[f32; 4]>,
    count: u32,
    per_cluster: u32,
    color: Option<[f32; 4]>,
    emit: ComputePipeline,
    draw: ParticleDraw,
}

/// A row of straight strands, the bed's producer entry in place of particles: strand i runs
/// `along` m from `first + i * step`, a tube of `radius` m showing `albedo`, linear Rec.2020.
#[derive(Clone, Copy, Debug)]
pub struct StrandRow {
    pub count: u32,
    pub first: Vec3,
    pub step: Vec3,
    pub along: Vec3,
    pub radius: f32,
    pub albedo: [f32; 3],
}

/// Segments of each of a [`StrandRow`]'s strands.
const STRAND_SEGMENTS: u32 = 4;

/// The producer entry of the bed's particles, or of its strands.
const PARTICLES: ProducerId = ProducerId(0);
/// The producer of [`Bed::set_idle_producer`].
const IDLE: ProducerId = ProducerId(1);

/// The triangles of `squares` squares, four corners each.
fn square_triangles(squares: usize) -> Vec<[u8; 3]> {
    (0..squares)
        .flat_map(|i| [[0, 1, 2], [0, 2, 3]].map(|t| t.map(|c| (4 * i + c) as u8)))
        .collect()
}

pub const SUN: DirectionalLight = DirectionalLight {
    direction_to_light: Vec3::new(0.35043832, 0.8760958, 0.26282874),
    illuminance: Vec3::new(100_000.0, 98_000.0, 92_000.0),
    angular_radius: 4.65e-3,
    disc: DiscProfile::Uniform,
};

pub const SKY: [f32; 3] = [3000.0, 4000.0, 6000.0];
pub const FURNACE_RADIANCE: [f32; 3] = [1000.0; 3];

// Models of the bed's pack.
pub const FLOOR: &str = "floor";
/// [`FLOOR`]'s 10 m square as a diffuse surface of albedo [`WHITE_FLOOR_ALBEDO`] with no
/// specular lobe, which takes the caustic photons' irradiance exactly.
pub const WHITE_FLOOR: &str = "white floor";
pub const WHITE_FLOOR_ALBEDO: f32 = 0.8;
pub const WHITE_SPHERE: &str = "white sphere";
/// A unit sphere with no reflection at all, so only the medium in front of it shows.
pub const BLACK_SPHERE: &str = "black sphere";
/// A unit red sphere under a clear coat, a fuzz and a thin film.
pub const LAYERED_SPHERE: &str = "layered sphere";
pub const CORNELL: &str = "cornell box";
pub const TALL_BOX: &str = "tall box";
pub const SHORT_BOX: &str = "short box";
pub const EMITTER: &str = "emitter";
/// [`EMITTER`] under a full blue-tinted coat and a full fuzz, which pass its light by angle.
pub const COATED_EMITTER: &str = "coated emitter";
/// [`EMITTER`] with an emission texture of four quadrants that emit 1, 0.22, 0.05 and 0 of its
/// luminance, so no flip or swap of its uv leaves the light it gives where it is.
pub const QUADRANT_EMITTER: &str = "quadrant emitter";
/// A 0.8 x 0.3 m strip along x facing -y, emitting [`EMITTER_LUMINANCE`] nits, skinned to two
/// joints at its origin: the first holds x = -0.4, and the second's weight grows to 1 at
/// x = 0.4. Placed with [`Bed::add_skinned`].
pub const SKINNED_EMITTER: &str = "skinned emitter";
/// The alpha-tested 2 m quad of rings, facing +z, with opacity micromaps.
pub const LEAF: &str = "leaf";
/// A 3 m square of upright diffuse blades 25 cm tall and 1.5 cm wide, double-sided, one on each
/// point of a 4 cm grid around its origin, jittered and turned about y: a dense patch, whose
/// rays between blades are short.
pub const GRASS: &str = "grass";
/// A 3 m square of diffuse V-grooves 4 cm wide along x, around its origin and below it, their
/// faces 35 degrees off up: a concave surface whose faces share a world cache normal bucket.
pub const GROOVES: &str = "grooves";
/// [`LEAF`] cooked without opacity micromaps.
pub const BARE_LEAF: &str = "bare leaf";
/// An upright green 2 m square facing +z, thin-walled with a full subsurface, which carries light
/// diffusely through it, and double-sided.
pub const TRANSLUCENT_SHEET: &str = "translucent sheet";
/// [`LEAF`] as thin-walled clear glass of IOR 1.5, cut out by the same rings, in one model with
/// a small opaque quad 2 m below it.
pub const MASKED_PANE: &str = "masked pane";
/// [`LEAF`] without its opacity texture, its material naming linked surface 2, whose
/// coverage works the texture's alpha test out from the uv.
pub const RINGS_LEAF: &str = "rings leaf";
/// [`LEAF`] without its opacity texture, its material naming linked surface 3, whose
/// coverage is a quarter everywhere.
pub const VEIL: &str = "veil";
pub const GLASS_SLAB: &str = "glass slab";
/// A black 2 m square 1 m up, facing down, in one model with a slab of [`GLASS_SLAB`]'s glass as
/// wide under it.
pub const GLAZED_CEILING: &str = "glazed ceiling";
pub const SKIN_SLAB: &str = "skin slab";
/// An upright 2 m square perfect mirror (metal), facing +z.
pub const MIRROR: &str = "mirror";
/// [`MIRROR`] of roughness [`SMOOTH_ROUGHNESS`], as smooth as calm water.
pub const SMOOTH_MIRROR: &str = "smooth mirror";
/// [`MIRROR`] of roughness 0.08, glossy enough that light sampling serves its lobe, smooth
/// enough that the camera sees through it.
pub const GLOSSY_MIRROR: &str = "glossy mirror";
/// [`MIRROR`] of roughness 0.25, through which the camera sees no image.
pub const BLURRY_MIRROR: &str = "blurry mirror";
pub const SMOOTH_ROUGHNESS: f32 = 0.05;
/// [`MIRROR`]'s square as an ideal window: thin-walled clear glass of IOR 1, double-sided,
/// which passes every ray on unbent.
pub const IDEAL_WINDOW: &str = "ideal window";
/// [`IDEAL_WINDOW`] of roughness [`SMOOTH_ROUGHNESS`].
pub const SMOOTH_WINDOW: &str = "smooth window";
/// [`FLOOR`]'s 10 m square, diffuse, its base color a checker of 32 x 32 cells.
pub const CHECKER_FLOOR: &str = "checker floor";
/// A unit sphere of [`MIRROR`]'s material.
pub const MIRROR_SPHERE: &str = "mirror sphere";
/// [`MIRROR`]'s material in one section: a 32 m square sheet at height 0 facing +y, with a 4 m
/// square hole at its middle, and a 0.6 m square 1 m above the hole facing
/// [`MIRROR_FIELD_FACING`].
pub const MIRROR_FIELD: &str = "mirror field";
/// The way [`MIRROR_FIELD`]'s small square faces, unnormalized.
pub const MIRROR_FIELD_FACING: Vec3 = Vec3::new(0.0, 1.0, 2.0);
/// The floor as a perfectly smooth black dielectric: only its mirror reflection shows.
pub const SMOOTH_FLOOR: &str = "smooth floor";
/// The floor with a strong bump normal map.
pub const BUMPY_FLOOR: &str = "bumpy floor";
/// The floor as a glossy black dielectric, roughness [`GLOSSY_ROUGHNESS`]: it shows lights by a
/// blurred reflection that next-event estimation and BSDF rays both find.
pub const GLOSSY_FLOOR: &str = "glossy floor";
pub const GLOSSY_ROUGHNESS: f32 = 0.25;
/// The floor as a white metal brushed along its tangent, of roughness 0.4.
pub const BRUSHED_FLOOR: &str = "brushed floor";
/// A 6 m square of 48 x 48 emitting tiles facing -y around its origin, each a fifth of its
/// cell's side: a sparse field with clusters enough for its cooked set to hold a tree.
pub const EMITTER_FIELD: &str = "emitter field";
/// An upright 1 m square facing +z whose material names linked surface 1.
pub const PANEL: &str = "panel";
/// A solid 3 m across, from z = -5 to 4, from y = -0.5 up to a valley y = 0.5 x^2, finely
/// tessellated, with discrete levels of 1 cm and 3 cm error. It is closed, so its levels
/// coarsen the valley's profile, which an open border along it would keep.
pub const TROUGH: &str = "trough";
/// A 2 m square facing +y, emitting [`EMITTER_LUMINANCE`] nits, nothing else.
pub const LIGHT_FLOOR: &str = "light floor";
/// A smooth glass slab 1.6 x [`SLAB_THICKNESS`] x 1 m around its origin (IOR 1.5) whose
/// interior transmits half the light over its thickness.
pub const TINTED_SLAB: &str = "tinted slab";
/// Nine diffuse 0.3 m cubes standing on y = 0 on a 3 x 3 grid 0.6 m apart around its origin,
/// stated as copies of one cube: elements placing one shape mesh.
pub const COPIED_CUBES: &str = "copied cubes";
/// [`TINTED_SLAB`] 20 m square, so light the faces reflect inside it reaches its sides far off.
pub const WIDE_SLAB: &str = "wide slab";
/// [`TINTED_SLAB`] whose `transmission_depth` a texture of 128 / 255 multiplies.
pub const DEPTH_TEXTURED_SLAB: &str = "depth textured slab";
/// [`TINTED_SLAB`] whose `transmission_depth` a texture multiplies by 128 / 255 where its top and
/// bottom faces' u is below 1/2, which is local z below 0, and by 1 elsewhere.
pub const DEPTH_SPLIT_SLAB: &str = "depth split slab";
/// [`DEPTH_TEXTURED_SLAB`] [`SHEET_THICKNESS`] thick, with a `transmission_depth` of
/// [`SHEET_DEPTH`].
pub const DEPTH_TEXTURED_SHEET: &str = "depth textured sheet";
/// A length the mesh's position grid holds exactly, since an optical depth this steep shows its
/// rounding.
pub const SHEET_THICKNESS: f32 = 0.0625;
pub const SHEET_DEPTH: f32 = 0.06;
/// [`TINTED_SLAB`], double-sided.
pub const TWO_SIDED_SLAB: &str = "two-sided slab";
/// [`LIGHT_FLOOR`] 0.5 m below [`TINTED_SLAB`] in one model.
pub const MIXED_SLAB: &str = "mixed slab";
/// [`TINTED_SLAB`] with a small emitter at its middle, facing up, in one model.
pub const LIT_SLAB: &str = "lit slab";
pub const SLAB_THICKNESS: f32 = 0.3;
/// [`TINTED_SLAB`] with specular roughness 0.3.
pub const ROUGH_SLAB: &str = "rough slab";
/// A smooth glass sphere of radius 1 m (IOR 1.5), clear.
pub const GLASS_SPHERE: &str = "glass sphere";
/// [`GLASS_SPHERE`] with specular roughness 0.3.
pub const ROUGH_GLASS_SPHERE: &str = "rough glass sphere";
/// [`GLASS_SPHERE`] of 128 rings, whose facets bend the light within a percent of the sphere's.
pub const FINE_GLASS_SPHERE: &str = "fine glass sphere";
/// A smooth thin-walled pane 400 m square facing +y at y = 0, of IOR [`PANE_IOR`].
pub const GLASS_PANE: &str = "glass pane";
pub const PANE_IOR: f32 = 2.0;
/// [`GLASS_SPHERE`] of a dispersive glass: IOR [`PRISM_IOR`], Abbe number [`PRISM_ABBE`].
pub const DISPERSIVE_SPHERE: &str = "dispersive sphere";
/// [`WIDE_SLAB`] of the dispersive glass at half its transmission weight, white paint at the rest.
pub const HALF_DISPERSIVE_SLAB: &str = "half dispersive slab";
/// An upright prism of the dispersive glass: [`prism_corners`] at y = -1 m to 1 m.
pub const PRISM: &str = "prism";
pub const PRISM_IOR: f32 = 1.6;
pub const PRISM_ABBE: f32 = 20.0;
pub const PRISM_HALF_HEIGHT: f32 = 1.0;
/// [`PRISM`] of the clear glass of [`GLASS_SPHERE`], which disperses nothing.
pub const CLEAR_PRISM: &str = "clear prism";
/// A white emitter of [`EMITTER_LUMINANCE`] facing +z: a strip 2 [`LINE_HALF_WIDTH`] wide
/// and 2 [`LINE_HALF_HEIGHT`] tall, both on the cook's 2^-11 m position grid, so the cooked
/// strip has the size a CPU model takes from them.
pub const LINE: &str = "line";
pub const LINE_HALF_WIDTH: f32 = 20.0 / 2048.0;
pub const LINE_HALF_HEIGHT: f32 = 2.0;

/// The corners of [`PRISM`]'s cross section in the xz plane: an equilateral triangle of
/// circumradius 0.5 m around the origin, apex toward +z, on the cook's 2^-11 m position
/// grid.
pub fn prism_corners() -> [Vec3; 3] {
    let grid = |v: f32| (v * 2048.0).round() / 2048.0;
    [90.0f32, 210.0, 330.0].map(|a| {
        let a = a.to_radians();
        Vec3::new(grid(0.5 * a.cos()), 0.0, grid(0.5 * a.sin()))
    })
}

/// A smooth glass box 4 x 1 x 4 m around its origin (IOR 1.5) holding a scattering medium
/// of [`MILK_SIGMA_T`] and [`MILK_SIGMA_S`] per m, isotropic.
pub const MILKY_SLAB: &str = "milky slab";
pub const MILK_SIGMA_T: f32 = 2.0;
pub const MILK_SIGMA_S: f32 = 0.5;
/// A smooth glass sphere of radius 1 m (IOR 1.5) holding a non-absorbing medium that
/// scatters 3 times per m.
pub const CLOUD_SPHERE: &str = "cloud sphere";
/// A water box 6 x 4 x 6 m around its origin (IOR 1.33) whose transmission color over 1 m
/// is exp(-[`WATER_SIGMA`]) in Rec.709.
pub const WATER_BOX: &str = "water box";
/// A clear water box 20 x 1 x 20 m around its origin (IOR [`POOL_IOR`]), which passes all the
/// light it refracts.
pub const CLEAR_POOL: &str = "clear pool";
/// [`CLEAR_POOL`] under a surface of specular roughness [`ROUGH_POOL_ROUGHNESS`].
pub const ROUGH_POOL: &str = "rough pool";
pub const ROUGH_POOL_ROUGHNESS: f32 = 0.03;
/// [`CLEAR_POOL`] under a surface of specular roughness 0.3.
pub const FROSTED_POOL: &str = "frosted pool";
pub const POOL_IOR: f64 = 1.33;
pub const WATER_SIGMA: [f32; 3] = [0.4, 0.2, 0.1];
/// A water box 40 x 8 x 40 m around its origin (IOR 1.33), turbid: extinction
/// [`TURBID_SIGMA_T`] and isotropic scattering [`TURBID_SIGMA_S`] per m, in Rec.709.
pub const TURBID_WATER: &str = "turbid water";
/// [`TURBID_WATER`] under a surface of specular roughness [`ROUGH_WATER_ROUGHNESS`].
pub const ROUGH_TURBID_WATER: &str = "rough turbid water";
pub const ROUGH_WATER_ROUGHNESS: f32 = 0.05;
pub const TURBID_SIGMA_T: [f32; 3] = [0.45, 0.25, 0.2];
pub const TURBID_SIGMA_S: [f32; 3] = [0.1, 0.12, 0.13];

/// A smoke plume: the cooked volume's grid `density`, a column about 1.5 m across and 3 m
/// tall on 0.1 m voxels, base at the origin, thinning upward and broken into puffs under
/// 0.5 m.
pub const PLUME: &str = "plume";
const PLUME_MIN: [i32; 3] = [-12, 0, -12];
const PLUME_SIZE: [u32; 3] = [24, 30, 24];
const PLUME_VOXEL: f32 = 0.1;

/// The plume's input density at voxel `i`.
fn plume_density(i: [i32; 3]) -> f32 {
    let p = i.map(|c| c as f32 * PLUME_VOXEL);
    let radius = 0.75 - 0.15 * p[1] / 3.0;
    let r = (p[0] * p[0] + p[2] * p[2]).sqrt();
    let core = (1.0 - r / radius).clamp(0.0, 1.0);
    let puffs = 0.55 + 0.45 * (7.1 * p[0] + 3.0 * p[1]).sin() * (5.3 * p[2] - 4.1 * p[1]).sin();
    2.0 * core.powf(0.7) * puffs * (1.0 - p[1] / 3.2)
}

/// The cooked plume: blob 0 parsed and the density grid's decoded pages.
pub fn plume_volume() -> (orr_pack::volume::VolumeInfo, Vec<Vec<u8>>) {
    let a = orr_pack::Archive::from_memory(Arc::clone(pack())).unwrap();
    let e = a
        .expect(AssetId::from_name(PLUME), orr_pack::Class::Volume as u16, 1)
        .unwrap();
    let blobs = a.blobs(e);
    let read = |b: u32| {
        let mut v = vec![0; blobs[b as usize].raw_len as usize];
        a.read(&blobs[b as usize], &mut v).unwrap();
        v
    };
    let info = orr_pack::volume::VolumeInfo::parse(&read(0)).unwrap();
    let g = info.grids[0].pages;
    let pages = (g.first..g.first + g.count).map(read).collect();
    (info, pages)
}

fn plume() -> AssetSpec {
    let n = PLUME_SIZE.map(|s| s as i32);
    let mut values = Vec::new();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                values.push(plume_density([
                    PLUME_MIN[0] + x,
                    PLUME_MIN[1] + y,
                    PLUME_MIN[2] + z,
                ]));
            }
        }
    }
    AssetSpec {
        name: PLUME.into(),
        source: Source::Volume {
            input: VolumeInput::Grids(VolumeGrids {
                origin: [0.0; 3],
                voxel_size: [PLUME_VOXEL; 3],
                grids: vec![GridInput {
                    name: "density".into(),
                    background: 0.0,
                    voxels: GridVoxels::Dense {
                        min: PLUME_MIN,
                        size: PLUME_SIZE,
                        values,
                    },
                }],
            }),
            settings: VolumeSettings::default(),
        },
    }
}

/// Linear Rec.709 `c`, the space the bed's materials state their colors in, as the linear
/// Rec.2020 a material holds.
pub fn rec2020(c: [f32; 3]) -> [f32; 3] {
    orr_color::rec709_to_rec2020(Vec3::from(c))
        .as_vec3()
        .to_array()
}

/// The water box's transmission color over 1 m in the linear Rec.2020 the kernels work in.
pub fn water_transmission() -> [f64; 3] {
    let color = WATER_SIGMA.map(|s| f64::from(-s).exp());
    orr_color::rec709_to_rec2020(color).to_array()
}

/// A smooth dielectric's dense scattering interior, per m in Rec.709.
#[derive(Clone, Copy, Debug)]
pub struct DenseInterior {
    pub sigma_t: [f32; 3],
    pub sigma_s: [f32; 3],
    pub anisotropy: f32,
    pub ior: f32,
    /// The material's `transmission_depth`, m.
    pub depth: f32,
}

impl DenseInterior {
    fn material(&self, glass: Material) -> Material {
        Material {
            transmission_color: rec2020(self.sigma_t.map(|s| (-s * self.depth).exp())),
            transmission_depth: self.depth,
            transmission_scatter: rec2020(self.sigma_s.map(|s| s * self.depth)),
            transmission_scatter_anisotropy: self.anisotropy,
            specular_ior: self.ior,
            ..glass
        }
    }

    /// Extinction and single-scattering albedo in linear Rec.2020, as the material states them.
    pub fn rec2020(&self) -> (DVec3, DVec3) {
        use orr_color::rec709_to_rec2020;
        let d = f64::from(self.depth);
        let color = DVec3::from(self.sigma_t.map(|s| (f64::from(-s) * d).exp()));
        let scatter = DVec3::from(self.sigma_s.map(|s| f64::from(s) * d));
        let extinction = DVec3::from(rec709_to_rec2020(color).to_array().map(|c| -c.ln() / d));
        (extinction, rec709_to_rec2020(scatter) / d / extinction)
    }
}

/// A smooth sphere of radius 1 m holding [`MILK`].
pub const MILK_SPHERE: &str = "milk sphere";
/// Bright and forward-scattering, about 40 mean free paths to the radius.
pub const MILK: DenseInterior = DenseInterior {
    sigma_t: [40.0, 42.0, 45.0],
    sigma_s: [39.8, 41.7, 44.0],
    anisotropy: 0.7,
    ior: 1.35,
    depth: 0.02,
};
/// A smooth sphere of radius 1 m holding [`SILT`].
pub const SILT_SPHERE: &str = "silt sphere";
/// [`MILK`] scattering as sharply forward as silty water does.
pub const SILT: DenseInterior = DenseInterior {
    anisotropy: 0.92,
    ior: 1.33,
    ..MILK
};
/// [`SILT_SPHERE`] whose normal map tilts its normals in round bumps.
pub const BUMPY_SILT_SPHERE: &str = "bumpy silt sphere";
/// [`GLASS_SPHERE`] holding [`HAZY`].
pub const HAZY_SPHERE: &str = "hazy sphere";
/// [`HAZY_SPHERE`] whose normal map tilts its normals in round bumps.
pub const BUMPY_HAZY_SPHERE: &str = "bumpy hazy sphere";
/// Thin enough that light mostly scatters once in a sphere of [`HAZY_RADIUS`].
pub const HAZY: DenseInterior = DenseInterior {
    sigma_t: [1.5, 1.3, 1.2],
    sigma_s: [1.2, 1.1, 1.0],
    anisotropy: 0.3,
    ior: 1.5,
    depth: 1.0,
};
/// The radius, m, up to which no ray through [`HAZY_SPHERE`] passes a mean free path of scattering.
pub const HAZY_RADIUS: f32 = 0.35;
/// A box of [`RIPPLED_WATER`] 6 m across and [`RIPPLED_DEPTH`] deep under the origin's plane, its
/// top egg-crate ripples whose crests focus a high sun about 2 m down.
pub const RIPPLED_POOL: &str = "rippled pool";
/// A box as [`RIPPLED_POOL`], centered on the origin, whose flat top's ripples are those of the
/// linked surface 5, much finer than its triangles.
pub const LINKED_POOL: &str = "linked pool";
/// Water in which light mostly scatters at most once on its way through the pool.
pub const RIPPLED_WATER: DenseInterior = DenseInterior {
    sigma_t: [0.15, 0.1, 0.08],
    sigma_s: [0.05, 0.05, 0.05],
    anisotropy: 0.8,
    ior: 1.33,
    depth: 1.0,
};
/// m.
pub const RIPPLED_DEPTH: f32 = 2.5;
/// A smooth sphere of radius 1 m holding [`JADE`].
pub const JADE_SPHERE: &str = "jade sphere";
/// A sphere of radius 1 m holding [`JADE`] whose surface has GGX roughness
/// [`ROUGH_JADE_ROUGHNESS`].
pub const ROUGH_JADE_SPHERE: &str = "rough jade sphere";
pub const ROUGH_JADE_ROUGHNESS: f32 = 0.35;
/// A sphere of radius 1 m holding [`JADE`] whose surface has GGX roughness
/// [`VERY_ROUGH_JADE_ROUGHNESS`].
pub const VERY_ROUGH_JADE_SPHERE: &str = "very rough jade sphere";
pub const VERY_ROUGH_JADE_ROUGHNESS: f32 = 0.75;
/// [`VERY_ROUGH_JADE_SPHERE`] whose roughness a texture of 128 / 255 multiplies, to
/// [`TEXTURED_JADE_ROUGHNESS`].
pub const TEXTURED_JADE_SPHERE: &str = "textured jade sphere";
pub const TEXTURED_JADE_ROUGHNESS: f32 = VERY_ROUGH_JADE_ROUGHNESS * 128.0 / 255.0;
/// [`ROUGH_JADE_SPHERE`] whose normal map tilts its normals in round bumps.
pub const BUMPY_JADE_SPHERE: &str = "bumpy jade sphere";
/// [`JADE_SPHERE`] under a coat that passes red and holds back blue.
pub const COATED_JADE_SPHERE: &str = "coated jade sphere";
/// A smooth slab of [`JADE`] 20 m square and [`JADE_SLAB_THICKNESS`] thick, its top face at
/// y = 0: wide enough that the walks in it leave through its faces.
pub const JADE_SLAB: &str = "jade slab";
/// About 0.3 m, on the cook's 2^-11 m position grid.
pub const JADE_SLAB_THICKNESS: f32 = 614.0 / 2048.0;
/// Green, absorbing and nearly isotropic, a few mean free paths to the radius.
pub const JADE: DenseInterior = DenseInterior {
    sigma_t: [8.0, 4.0, 6.0],
    sigma_s: [5.0, 3.8, 4.5],
    anisotropy: 0.3,
    ior: 1.6,
    depth: 0.25,
};
/// A black 2 m square facing +y with opacity [`PRESENCE_VEIL_OPACITY`], blended: a presence layer.
pub const PRESENCE_VEIL: &str = "presence veil";
pub const PRESENCE_VEIL_OPACITY: f32 = 0.25;
/// Subsurface boxes 2 m square of [`walk_material`] with their top face at y = 0, a quarter,
/// 1, 4 and 16 of its longest mean free path thick, rounded to the cook's 2^-11 m position
/// grid.
pub const WALK_SLABS: [(&str, f32); 4] = [
    ("walk slab 0.25", 5.0 / 2048.0),
    ("walk slab 1", 20.0 / 2048.0),
    ("walk slab 4", 82.0 / 2048.0),
    ("walk slab 16", 328.0 / 2048.0),
];
/// A subsurface sphere of radius 1 m, of [`walk_material`].
pub const WALK_SPHERE: &str = "walk sphere";
/// A subsurface sphere of radius 1 m of [`walk_material`] without specular reflection, so
/// light crosses its surface unchanged.
pub const WALK_FURNACE: &str = "walk furnace";
/// A subsurface sphere of radius 1 m of [`walk_material`] with white subsurface color and its
/// specular reflection, which OpenPBR's white furnace returns unchanged.
pub const WHITE_WALK_FURNACE: &str = "white walk furnace";
/// Subsurface blocks 10 m square and 4 m deep with their top face at y = 0, a semi-infinite
/// medium near its center: [`walk_block_material`] without and with specular reflection.
pub const WALK_BLOCKS: [(&str, f32); 2] = [("walk block", 0.0), ("specular walk block", 1.0)];
/// The walk blocks' material of specular weight `specular_weight`: a color, anisotropy, specular
/// roughness and IOR between the entries of the subsurface color table.
pub fn walk_block_material(specular_weight: f32) -> Material {
    Material {
        subsurface_weight: 1.0,
        subsurface_color: [0.25, 0.55, 0.85],
        subsurface_radius: 0.01,
        subsurface_scatter_anisotropy: 0.5,
        specular_weight,
        specular_roughness: 0.5,
        specular_ior: 1.4,
        ..Material::default()
    }
}
/// The walk models' material: gray subsurface color 0.8, isotropic, mean free paths of
/// 10, 5 and 2.5 mm per channel, specular roughness 0.4 at IOR 1.4.
pub fn walk_material() -> Material {
    Material {
        subsurface_weight: 1.0,
        subsurface_color: [0.8; 3],
        subsurface_radius: 0.01,
        subsurface_radius_scale: [1.0, 0.5, 0.25],
        specular_roughness: 0.4,
        specular_ior: 1.4,
        ..Material::default()
    }
}

/// A dark horizontal canopy 160 m square at y = 0: slats 1 m wide along z with 1 m gaps
/// between them, faced up and down.
pub const CANOPY: &str = "canopy";

/// The bed's emitter: nits, white.
pub const EMITTER_LUMINANCE: f32 = 50.0;

/// Triangles per material section, each wound so its front faces its vertices' normal.
#[derive(Default)]
struct MeshBuilder {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    sections: Vec<Vec<[u32; 3]>>,
}

impl MeshBuilder {
    fn vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        self.positions.push(p);
        self.normals.push(n);
        self.uvs.push(uv);
        self.positions.len() as u32 - 1
    }

    fn triangle(&mut self, section: usize, t: [u32; 3]) {
        let [a, b, c] = t.map(|i| self.positions[i as usize]);
        let n = self.normals[t[0] as usize];
        let t = if (b - a).cross(c - a).dot(n) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        };
        if self.sections.len() <= section {
            self.sections.resize(section + 1, Vec::new());
        }
        self.sections[section].push(t);
    }

    /// A quad spanning `corners` in order around its edge, facing `normal`, split into
    /// `n` x `n` cells.
    fn quad(&mut self, section: usize, corners: [Vec3; 4], normal: Vec3, n: u32) {
        let first = self.uvs.len();
        self.sheet(
            section,
            [n, n],
            |i, j| {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                corners[0]
                    .lerp(corners[1], u)
                    .lerp(corners[3].lerp(corners[2], u), v)
            },
            |_, _| normal,
        );
        for uv in &mut self.uvs[first..] {
            uv.y = 1.0 - uv.y;
        }
    }

    /// A sheet of `cells[0]` x `cells[1]` cells whose vertex `(i, j)` is at `position(i, j)`
    /// with `normal(i, j)` and uv `(i, j) / cells`.
    fn sheet(
        &mut self,
        section: usize,
        cells: [u32; 2],
        position: impl Fn(u32, u32) -> Vec3,
        normal: impl Fn(u32, u32) -> Vec3,
    ) {
        let [nu, nv] = cells;
        let first = self.positions.len() as u32;
        for j in 0..=nv {
            for i in 0..=nu {
                let uv = Vec2::new(i as f32 / nu as f32, j as f32 / nv as f32);
                self.vertex(position(i, j), normal(i, j), uv);
            }
        }
        let w = nu + 1;
        for j in 0..nv {
            for i in 0..nu {
                let c = first + j * w + i;
                self.triangle(section, [c, c + 1, c + w + 1]);
                self.triangle(section, [c, c + w + 1, c + w]);
            }
        }
    }

    /// An axis-aligned box of `half` extents around the origin, faces outward.
    fn cuboid(&mut self, section: usize, half: Vec3) {
        for axis in 0..3 {
            for sign in [-1.0f32, 1.0] {
                let n = Vec3::AXES[axis] * sign;
                let (u, v) = (Vec3::AXES[(axis + 1) % 3], Vec3::AXES[(axis + 2) % 3]);
                let c = n * half;
                let (du, dv) = (u * half, v * half);
                self.quad(
                    section,
                    [c - du - dv, c + du - dv, c + du + dv, c - du + dv],
                    n,
                    1,
                );
            }
        }
    }

    /// A UV sphere of `radius` around the origin in `rings` latitude bands.
    fn sphere(&mut self, section: usize, rings: u32, radius: f32) {
        let segments = 2 * rings;
        let first = self.positions.len() as u32;
        for r in 0..=rings {
            for s in 0..=segments {
                let (v, u) = (r as f32 / rings as f32, s as f32 / segments as f32);
                let (theta, phi) = (v * std::f32::consts::PI, u * std::f32::consts::TAU);
                let n = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                );
                self.vertex(n * radius, n, Vec2::new(u, v));
            }
        }
        let w = segments + 1;
        for r in 0..rings {
            for s in 0..segments {
                let c = first + r * w + s;
                if r > 0 {
                    self.triangle(section, [c, c + 1, c + w]);
                }
                if r < rings - 1 {
                    self.triangle(section, [c + 1, c + w + 1, c + w]);
                }
            }
        }
    }

    fn finish(self) -> MeshInput {
        let mut m = MeshInput {
            positions: self.positions,
            normals: self.normals,
            uvs: Some(self.uvs),
            ..MeshInput::default()
        };
        for tris in self.sections {
            let first = m.indices.len() as u32;
            m.indices.extend(tris.iter().flatten());
            m.sections.push(Span {
                first,
                count: m.indices.len() as u32 - first,
            });
        }
        m
    }
}

/// The corners of a square of half side `half` at height `y`, in the xz plane.
fn square(half: f32, y: f32) -> [Vec3; 4] {
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, z)| Vec3::new(x * half, y, z * half))
}

/// The corners of an upright square of half side `half` around the origin, facing +z.
fn upright_square(half: f32) -> [Vec3; 4] {
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, y)| Vec3::new(x * half, y * half, 0.0))
}

/// An upright square of half side `half` around the origin, facing +z.
fn upright(half: f32) -> MeshInput {
    mesh(|b| b.quad(0, upright_square(half), Vec3::Z, 1))
}

/// [`MIRROR_FIELD`].
fn mirror_field() -> MeshInput {
    let (outer, hole) = (16.0, 2.0);
    let flat = |x0: f32, z0: f32, x1: f32, z1: f32| {
        [(x0, z1), (x1, z1), (x1, z0), (x0, z0)].map(|(x, z)| Vec3::new(x, 0.0, z))
    };
    let normal = MIRROR_FIELD_FACING.normalize();
    let right = Vec3::Y.cross(normal).normalize();
    let up = normal.cross(right);
    let center = Vec3::Y;
    let small = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(x, y)| center + (right * x + up * y) * 0.3);
    mesh(|b| {
        for corners in [
            flat(-outer, hole, outer, outer),
            flat(-outer, -outer, outer, -hole),
            flat(-outer, -hole, -hole, hole),
            flat(hole, -hole, outer, hole),
        ] {
            b.quad(0, corners, Vec3::Y, 16);
        }
        b.quad(0, small, normal, 8);
    })
}

/// [`GRASS`]: the blades' grid points are jittered by up to a third of the spacing, and the
/// blades turned about y, by a hash of the point.
fn grass() -> MeshInput {
    const SPACING: f32 = 0.04;
    let hash = |i: u32, j: u32, k: u32| {
        let mut h =
            i.wrapping_mul(0x9E37_79B9) ^ j.wrapping_mul(0x85EB_CA6B) ^ k.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846C_A68B);
        h ^= h >> 16;
        h as f32 / u32::MAX as f32
    };
    mesh(|b| {
        let n = (3.0 / SPACING) as u32;
        let up = Vec3::new(0.0, 0.25, 0.0);
        for j in 0..n {
            for i in 0..n {
                let jitter = |k| (hash(i, j, k) - 0.5) * (2.0 / 3.0) * SPACING;
                let c = Vec3::new(
                    (i as f32 + 0.5) * SPACING - 1.5 + jitter(0),
                    0.0,
                    (j as f32 + 0.5) * SPACING - 1.5 + jitter(1),
                );
                let angle = hash(i, j, 2) * std::f32::consts::PI;
                let along = Vec3::new(angle.cos(), 0.0, angle.sin()) * 0.0075;
                let normal = Vec3::new(-angle.sin(), 0.0, angle.cos());
                b.quad(
                    0,
                    [c - along, c + along, c + along + up, c - along + up],
                    normal,
                    1,
                );
            }
        }
    })
}

/// [`COPIED_CUBES`].
fn copied_cubes() -> MeshInput {
    let at = |k: usize| Vec3::new(0.6 * (k % 3) as f32 - 0.6, 0.15, 0.6 * (k / 3) as f32 - 0.6);
    let mut m = mesh(|b| {
        for k in 0..9 {
            let first = b.positions.len();
            b.cuboid(0, Vec3::splat(0.15));
            for p in &mut b.positions[first..] {
                *p += at(k);
            }
        }
    });
    let vertices = m.positions.len();
    m.parts = Some(MeshParts {
        values: vec![0; vertices],
        count: 1,
        by_section: false,
        pivots: None,
        copies: Some(MeshCopies {
            of: (0..vertices).map(|v| (9 * v / vertices) as u32).collect(),
            sources: vec![0; 9],
            placements: (0..9)
                .map(|k| DAffine3::from_translation(at(k).as_dvec3()))
                .collect(),
        }),
        ..Default::default()
    });
    m
}

/// [`GROOVES`].
fn grooves() -> MeshInput {
    let half = 0.02;
    let slope = 35f32.to_radians();
    let (s, c) = slope.sin_cos();
    let depth = half * slope.tan();
    let line = |y: f32, z: f32| (Vec3::new(-1.5, y, z), Vec3::new(1.5, y, z));
    mesh(|b| {
        for k in 0..75 {
            let z = -1.5 + 2.0 * half * k as f32;
            let (a0, a1) = line(0.0, z);
            let (m0, m1) = line(-depth, z + half);
            let (e0, e1) = line(0.0, z + 2.0 * half);
            b.quad(0, [a0, a1, m1, m0], Vec3::new(0.0, c, s), 1);
            b.quad(0, [m0, m1, e1, e0], Vec3::new(0.0, c, -s), 1);
        }
    })
}

fn mesh(build: impl FnOnce(&mut MeshBuilder)) -> MeshInput {
    let mut b = MeshBuilder::default();
    build(&mut b);
    b.finish()
}

/// [`QUADRANT_EMITTER`]'s emission texture: a 2 x 2 sRGB PNG.
fn quadrants_png() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("quadrants.png");
    let mut enc = png::Encoder::new(std::fs::File::create(&path).unwrap(), 2, 2);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .unwrap()
        .write_image_data(&[255, 128, 64, 0])
        .unwrap();
    path
}

/// [`SKINNED_EMITTER`] as a binary glTF.
fn skinned_strip_glb() -> PathBuf {
    let n = 8u32;
    let (mut positions, mut normals, mut joints, mut weights) = (
        Vec::<f32>::new(),
        Vec::<f32>::new(),
        Vec::<u8>::new(),
        Vec::<f32>::new(),
    );
    for i in 0..=n {
        let x = -0.4 + 0.8 * i as f32 / n as f32;
        let w = (x + 0.4) / 0.8;
        for z in [-0.15f32, 0.15] {
            positions.extend([x, 0.0, z]);
            normals.extend([0.0, -1.0, 0.0]);
            joints.extend([0, 1, 0, 0]);
            weights.extend([1.0 - w, w, 0.0, 0.0]);
        }
    }
    // Vertex 2 i lies at z = -0.15 and 2 i + 1 at z = 0.15; both triangles face -y.
    let indices: Vec<u32> = (0..n)
        .flat_map(|i| {
            let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
            [a, c, b, c, d, b]
        })
        .collect();
    let identity: Vec<f32> = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]
    .repeat(2);
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut add = |bytes: &[u8]| {
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            bin.len(),
            bytes.len()
        ));
        bin.extend_from_slice(bytes);
        bin.resize(bin.len().next_multiple_of(4), 0);
        views.len() - 1
    };
    let v_pos = add(bytemuck::cast_slice(&positions));
    let v_nrm = add(bytemuck::cast_slice(&normals));
    let v_jnt = add(&joints);
    let v_wgt = add(bytemuck::cast_slice(&weights));
    let v_idx = add(bytemuck::cast_slice(&indices));
    let v_ibm = add(bytemuck::cast_slice(&identity));
    let vertices = positions.len() / 3;
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"extensionsUsed":["KHR_materials_emissive_strength"],
"scene":0,"scenes":[{{"nodes":[0,2]}}],
"nodes":[{{"name":"root","children":[1]}},{{"name":"tip"}},{{"name":"strip","mesh":0,"skin":0}}],
"skins":[{{"joints":[0,1],"inverseBindMatrices":5}}],
"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0,0,0,1],"metallicFactor":0}},
"emissiveFactor":[1,1,1],"extensions":{{"KHR_materials_emissive_strength":{{"emissiveStrength":{EMITTER_LUMINANCE}}}}}}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"JOINTS_0":2,"WEIGHTS_0":3}},"indices":4,"material":0}}]}}],
"accessors":[
{{"bufferView":{v_pos},"componentType":5126,"count":{vertices},"type":"VEC3","min":[-0.4,0,-0.15],"max":[0.4,0,0.15]}},
{{"bufferView":{v_nrm},"componentType":5126,"count":{vertices},"type":"VEC3"}},
{{"bufferView":{v_jnt},"componentType":5121,"count":{vertices},"type":"VEC4"}},
{{"bufferView":{v_wgt},"componentType":5126,"count":{vertices},"type":"VEC4"}},
{{"bufferView":{v_idx},"componentType":5125,"count":{n_idx},"type":"SCALAR"}},
{{"bufferView":{v_ibm},"componentType":5126,"count":2,"type":"MAT4"}}],
"bufferViews":[{views}],
"buffers":[{{"byteLength":{len}}}]}}"#,
        n_idx = indices.len(),
        views = views.join(","),
        len = bin.len(),
    );
    let mut json = json.into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut glb = Vec::new();
    glb.extend(b"glTF");
    glb.extend(2u32.to_le_bytes());
    glb.extend(((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
    glb.extend((json.len() as u32).to_le_bytes());
    glb.extend(b"JSON");
    glb.extend(&json);
    glb.extend((bin.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(&bin);
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("skinned_strip.glb");
    std::fs::write(&path, glb).unwrap();
    path
}

/// A 16 x 16 PNG, grayscale or of three channels, `left` where u is below 1/2 and `right` elsewhere.
fn halves_png<const N: usize>(name: &str, left: [u8; N], right: [u8; N]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.png"));
    let mut enc = png::Encoder::new(std::fs::File::create(&path).unwrap(), 16, 16);
    enc.set_color(match N {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        _ => unreachable!("{N} channels"),
    });
    enc.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = (0..256)
        .flat_map(|i| if i % 16 < 8 { left } else { right })
        .collect();
    enc.write_header().unwrap().write_image_data(&data).unwrap();
    path
}

/// A grayscale PNG of 128 x 128 texels in a checker of 4-texel cells.
fn checker_png() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("checker.png");
    let n = 128;
    let data: Vec<u8> = Vec::from_fn(n * n, |i| {
        if ((i % n) / 4 + (i / n) / 4) % 2 == 0 {
            230
        } else {
            25
        }
    });
    let mut enc = png::Encoder::new(std::fs::File::create(&path).unwrap(), n as u32, n as u32);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&data).unwrap();
    path
}

/// A grayscale PNG of concentric rings, opaque on the inner 60% of each ring.
fn rings_png() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rings.png");
    let n = 128;
    let data: Vec<u8> = (0..n * n)
        .map(|i| {
            let (u, v) = (
                (i % n) as f32 / n as f32 - 0.5,
                (i / n) as f32 / n as f32 - 0.5,
            );
            if ((u * u + v * v).sqrt() * 8.0).fract() < 0.6 {
                255
            } else {
                0
            }
        })
        .collect();
    let mut enc = png::Encoder::new(std::fs::File::create(&path).unwrap(), n, n);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&data).unwrap();
    path
}

/// A tangent-space normal map of round bumps tilting normals up to about 50 degrees.
fn bumps_png() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bumps.png");
    let n = 128;
    let data: Vec<u8> = (0..n * n)
        .flat_map(|i| {
            let tau = std::f32::consts::TAU;
            let (u, v) = ((i % n) as f32 / n as f32, (i / n) as f32 / n as f32);
            let (dx, dy) = (
                1.2 * (8.0 * tau * u).cos() * (8.0 * tau * v).sin(),
                1.2 * (8.0 * tau * u).sin() * (8.0 * tau * v).cos(),
            );
            let normal = Vec3::new(-dx, -dy, 1.0).normalize();
            normal
                .to_array()
                .map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8)
        })
        .collect();
    let mut enc = png::Encoder::new(std::fs::File::create(&path).unwrap(), n, n);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&data).unwrap();
    path
}

fn diffuse(base_color: [f32; 3]) -> Material {
    Material {
        base_color,
        specular_weight: 0.0,
        ..Material::default()
    }
}

fn cook() -> Arc<[u8]> {
    let model = |name: &str, mesh: MeshInput, materials: Vec<Material>| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh,
            materials,
            settings: MeshSettings::default(),
        },
    };
    let floor = Material {
        base_color: [0.5; 3],
        specular_roughness: 0.8,
        ..Material::default()
    };
    let emitter = Material {
        base_color: [0.0; 3],
        emission_color: [1.0; 3],
        emission_luminance: EMITTER_LUMINANCE,
        ..Material::default()
    };
    let mut quadrant_emitter = emitter;
    quadrant_emitter.textures[slot::EMISSION].texture = AssetId::from_name("quadrants");
    let coated_emitter = Material {
        coat_weight: 1.0,
        coat_color: rec2020([0.4, 0.6, 1.0]),
        fuzz_weight: 1.0,
        fuzz_color: [1.0; 3],
        ..emitter
    };
    let mut leaf = Material {
        base_color: rec2020([0.2, 0.6, 0.15]),
        alpha_mode: Material::MASK,
        alpha_cutoff: 0.5,
        double_sided: 1,
        ..Material::default()
    };
    let linked_leaf = move |surface| Material { surface, ..leaf };
    let sheet = Material {
        base_color: rec2020([0.3, 0.6, 0.2]),
        subsurface_weight: 1.0,
        subsurface_color: rec2020([0.4, 0.8, 0.3]),
        specular_roughness: 0.5,
        thin_walled: 1,
        double_sided: 1,
        ..Material::default()
    };
    leaf.textures[slot::OPACITY].texture = AssetId::from_name("rings");
    let glass = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Material::default()
    };
    let masked_glass = Material {
        alpha_mode: Material::MASK,
        alpha_cutoff: 0.5,
        double_sided: 1,
        thin_walled: 1,
        textures: leaf.textures,
        ..glass
    };
    let skin = Material {
        base_color: rec2020([0.9, 0.6, 0.5]),
        subsurface_weight: 1.0,
        subsurface_color: rec2020([0.9, 0.6, 0.5]),
        subsurface_radius: 0.05,
        subsurface_radius_scale: [1.0, 0.4, 0.2],
        ..Material::default()
    };
    let white = diffuse([0.73; 3]);
    let grass_blade = Material {
        double_sided: 1,
        ..diffuse(rec2020([0.3, 0.6, 0.2]))
    };
    let mirror = Material {
        base_color: [1.0; 3],
        metalness: 1.0,
        specular_roughness: 0.0,
        ..Material::default()
    };
    let window = Material {
        specular_ior: 1.0,
        thin_walled: 1,
        double_sided: 1,
        ..glass
    };
    let mut checker = diffuse([1.0; 3]);
    checker.textures[slot::BASE_COLOR].texture = AssetId::from_name("checker");
    let smooth = Material {
        base_color: [0.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        ..Material::default()
    };
    let glossy = Material {
        specular_roughness: GLOSSY_ROUGHNESS,
        ..smooth
    };
    let brushed = Material {
        base_color: [1.0; 3],
        metalness: 1.0,
        specular_roughness: 0.4,
        specular_anisotropy: 0.9,
        ..Material::default()
    };
    let mut bumpy = floor;
    bumpy.textures[slot::NORMAL].texture = AssetId::from_name("bumps");
    let panel = Material {
        base_color: [0.0; 3],
        surface: 1,
        ..Material::default()
    };
    let trough = mesh(|b| {
        let (nx, nz) = (48u32, 18u32);
        let x = |i: u32| -1.5 + 3.0 * i as f32 / nx as f32;
        let z = |j: u32| -5.0 + 9.0 * j as f32 / nz as f32;
        let top = |i: u32| 0.5 * x(i) * x(i);
        let bottom = -0.5;
        b.sheet(
            0,
            [nx, nz],
            |i, j| Vec3::new(x(i), top(i), z(j)),
            |i, _| Vec3::new(-x(i), 1.0, 0.0).normalize(),
        );
        b.sheet(
            0,
            [nx, nz],
            |i, j| Vec3::new(x(i), bottom, z(j)),
            |_, _| -Vec3::Y,
        );
        for (i, side) in [(0, -Vec3::X), (nx, Vec3::X)] {
            let y = |k: u32| if k == 0 { bottom } else { top(i) };
            b.sheet(0, [1, nz], |k, j| Vec3::new(x(i), y(k), z(j)), |_, _| side);
        }
        for (j, end) in [(0, -Vec3::Z), (nz, Vec3::Z)] {
            let y = |i: u32, k: u32| if k == 0 { bottom } else { top(i) };
            b.sheet(
                0,
                [nx, 1],
                |i, k| Vec3::new(x(i), y(i, k), z(j)),
                |_, _| end,
            );
        }
    });
    let ripples = mesh(|b| {
        let n = 160u32;
        let at = |i: u32| -3.0 + 6.0 * i as f32 / n as f32;
        let wave = std::f32::consts::TAU / 0.6;
        let amplitude = 0.01;
        let top = |i: u32, j: u32| amplitude * ((wave * at(i)).cos() + (wave * at(j)).cos());
        let slope = |i: u32| amplitude * wave * (wave * at(i)).sin();
        b.sheet(
            0,
            [n, n],
            |i, j| Vec3::new(at(i), top(i, j), at(j)),
            |i, j| Vec3::new(slope(i), 1.0, slope(j)).normalize(),
        );
        b.sheet(
            0,
            [n, n],
            |i, j| Vec3::new(at(i), -RIPPLED_DEPTH, at(j)),
            |_, _| -Vec3::Y,
        );
        for (k, out) in [(0, -1.0), (n, 1.0)] {
            let y = |a: u32, b: u32, low: u32| if low == 0 { -RIPPLED_DEPTH } else { top(a, b) };
            b.sheet(
                0,
                [1, n],
                |low, j| Vec3::new(at(k), y(k, j, low), at(j)),
                |_, _| Vec3::X * out,
            );
            b.sheet(
                0,
                [n, 1],
                |i, low| Vec3::new(at(i), y(i, k, low), at(k)),
                |_, _| Vec3::Z * out,
            );
        }
    });
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    let cornell = mesh(|b| {
        let c = |px: f32, py: f32, pz: f32| Vec3::new(px, py, pz);
        b.quad(0, square(1.0, 0.0), y, 4);
        b.quad(0, square(1.0, 2.0), -y, 4);
        b.quad(
            0,
            [
                c(-1., 0., -1.),
                c(1., 0., -1.),
                c(1., 2., -1.),
                c(-1., 2., -1.),
            ],
            z,
            4,
        );
        b.quad(
            1,
            [
                c(-1., 0., -1.),
                c(-1., 0., 1.),
                c(-1., 2., 1.),
                c(-1., 2., -1.),
            ],
            x,
            4,
        );
        b.quad(
            2,
            [c(1., 0., -1.), c(1., 0., 1.), c(1., 2., 1.), c(1., 2., -1.)],
            -x,
            4,
        );
    });
    let slab = || mesh(|b| b.cuboid(0, Vec3::new(0.8, 0.15, 0.5)));
    let wide_slab = || mesh(|b| b.cuboid(0, Vec3::new(10.0, SLAB_THICKNESS * 0.5, 10.0)));
    let light_floor = Material {
        base_color: [0.0; 3],
        specular_weight: 0.0,
        emission_color: [1.0; 3],
        emission_luminance: EMITTER_LUMINANCE,
        ..Material::default()
    };
    let tinted = Material {
        transmission_color: [0.5; 3],
        transmission_depth: SLAB_THICKNESS,
        ..glass
    };
    let mut depth_textured = tinted;
    depth_textured.textures[slot::TRANSMISSION_DEPTH].texture = AssetId::from_name("gray");
    let mut depth_split = tinted;
    depth_split.textures[slot::TRANSMISSION_DEPTH].texture = AssetId::from_name("split");
    let mut textured_jade = Material {
        specular_roughness: VERY_ROUGH_JADE_ROUGHNESS,
        ..JADE.material(glass)
    };
    textured_jade.textures[slot::ROUGHNESS].texture = AssetId::from_name("gray");
    let mut bumpy_jade = Material {
        specular_roughness: ROUGH_JADE_ROUGHNESS,
        ..JADE.material(glass)
    };
    bumpy_jade.textures[slot::NORMAL].texture = AssetId::from_name("bumps");
    let mut bumpy_hazy = HAZY.material(glass);
    bumpy_hazy.textures[slot::NORMAL].texture = AssetId::from_name("bumps");
    let mut bumpy_silt = SILT.material(glass);
    bumpy_silt.textures[slot::NORMAL].texture = AssetId::from_name("bumps");
    let depth_textured_sheet = Material {
        transmission_depth: SHEET_DEPTH,
        ..depth_textured
    };
    let two_sided = Material {
        double_sided: 1,
        ..tinted
    };
    let rough = Material {
        specular_roughness: 0.3,
        ..tinted
    };
    // OpenPBR's interior: sigma_t = -ln(color) / depth, sigma_s = scatter / depth.
    let milk = Material {
        transmission_color: [(-MILK_SIGMA_T).exp(); 3],
        transmission_depth: 1.0,
        transmission_scatter: [MILK_SIGMA_S; 3],
        ..glass
    };
    let cloud = Material {
        transmission_color: [(-3.0f32).exp(); 3],
        transmission_depth: 1.0,
        transmission_scatter: [3.0; 3],
        ..glass
    };
    let dispersive = Material {
        specular_ior: PRISM_IOR,
        transmission_dispersion_scale: 1.0,
        transmission_dispersion_abbe_number: PRISM_ABBE,
        ..glass
    };
    let half_dispersive = Material {
        transmission_weight: 0.5,
        ..dispersive
    };
    let prism = || {
        mesh(|b| {
            let c = prism_corners();
            let h = Vec3::Y * PRISM_HALF_HEIGHT;
            for i in 0..3 {
                let (p, q) = (c[i], c[(i + 1) % 3]);
                let mid = 0.5 * (p + q);
                let n = Vec3::Y.cross(q - p).normalize();
                let n = if n.dot(mid) < 0.0 { -n } else { n };
                b.quad(0, [p - h, q - h, q + h, p + h], n, 1);
            }
            for side in [-1.0f32, 1.0] {
                let n = Vec3::Y * side;
                let v = c.map(|p| b.vertex(p + h * side, n, Vec2::ZERO));
                b.triangle(0, v);
            }
        })
    };
    let line = mesh(|b| {
        let (w, h) = (LINE_HALF_WIDTH, LINE_HALF_HEIGHT);
        b.quad(
            0,
            [
                Vec3::new(-w, -h, 0.0),
                Vec3::new(w, -h, 0.0),
                Vec3::new(w, h, 0.0),
                Vec3::new(-w, h, 0.0),
            ],
            Vec3::Z,
            1,
        );
    });
    let water = Material {
        specular_ior: 1.33,
        transmission_color: rec2020(WATER_SIGMA.map(|s| (-s).exp())),
        transmission_depth: 1.0,
        ..glass
    };
    let turbid = Material {
        transmission_color: rec2020(TURBID_SIGMA_T.map(|s| (-s).exp())),
        transmission_scatter: rec2020(TURBID_SIGMA_S),
        ..water
    };
    let veil = Material {
        base_color: [0.0; 3],
        specular_weight: 0.0,
        geometry_opacity: PRESENCE_VEIL_OPACITY,
        alpha_mode: Material::BLEND,
        double_sided: 1,
        ..Material::default()
    };
    let canopy = mesh(|b| {
        for i in 0..80 {
            let x0 = -80.0 + 2.0 * i as f32;
            let corners = [
                Vec3::new(x0, 0.0, -80.0),
                Vec3::new(x0 + 1.0, 0.0, -80.0),
                Vec3::new(x0 + 1.0, 0.0, 80.0),
                Vec3::new(x0, 0.0, 80.0),
            ];
            b.quad(0, corners, y, 1);
            b.quad(0, corners, -y, 1);
        }
    });
    let walk_slabs = WALK_SLABS.map(|(name, thickness)| {
        let slab = mesh(|b| {
            b.cuboid(0, Vec3::new(1.0, 0.5 * thickness, 1.0));
            for p in &mut b.positions {
                p.y -= 0.5 * thickness;
            }
        });
        model(name, slab, vec![walk_material()])
    });
    let walk_blocks = WALK_BLOCKS.map(|(name, specular_weight)| {
        let block = mesh(|b| {
            b.cuboid(0, Vec3::new(5.0, 2.0, 5.0));
            for p in &mut b.positions {
                p.y -= 2.0;
            }
        });
        model(name, block, vec![walk_block_material(specular_weight)])
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                AssetSpec {
                    name: "gray".into(),
                    source: Source::Texture {
                        path: halves_png("gray", [128], [128]),
                        settings: TextureSettings {
                            usage: Usage::Data(orr_cook::DataFormat::R8),
                            ..TextureSettings::default()
                        },
                    },
                },
                AssetSpec {
                    name: "split".into(),
                    source: Source::Texture {
                        path: halves_png("split", [128], [255]),
                        settings: TextureSettings {
                            usage: Usage::Data(orr_cook::DataFormat::R8),
                            ..TextureSettings::default()
                        },
                    },
                },
                AssetSpec {
                    name: "rings".into(),
                    source: Source::Texture {
                        path: rings_png(),
                        settings: TextureSettings {
                            usage: Usage::Linear1,
                            ..TextureSettings::default()
                        },
                    },
                },
                model(
                    FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![floor],
                ),
                model(
                    WHITE_FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![diffuse([WHITE_FLOOR_ALBEDO; 3])],
                ),
                model(
                    WHITE_SPHERE,
                    mesh(|b| b.sphere(0, 24, 1.0)),
                    vec![diffuse([1.0; 3])],
                ),
                model(
                    BLACK_SPHERE,
                    mesh(|b| b.sphere(0, 24, 1.0)),
                    vec![diffuse([0.0; 3])],
                ),
                model(
                    LAYERED_SPHERE,
                    mesh(|b| b.sphere(0, 24, 1.0)),
                    vec![Material {
                        base_color: rec2020([0.7, 0.1, 0.1]),
                        coat_weight: 1.0,
                        coat_roughness: 0.1,
                        fuzz_weight: 0.5,
                        fuzz_color: rec2020([0.9, 0.9, 1.0]),
                        thin_film_weight: 1.0,
                        thin_film_thickness: 0.4,
                        ..Material::default()
                    }],
                ),
                model(
                    CORNELL,
                    cornell,
                    vec![
                        white,
                        diffuse(rec2020([0.63, 0.065, 0.05])),
                        diffuse(rec2020([0.14, 0.45, 0.091])),
                    ],
                ),
                model(
                    TALL_BOX,
                    mesh(|b| b.cuboid(0, Vec3::new(0.3, 0.6, 0.3))),
                    vec![white],
                ),
                model(
                    SHORT_BOX,
                    mesh(|b| b.cuboid(0, Vec3::splat(0.3))),
                    vec![white],
                ),
                model(
                    EMITTER,
                    mesh(|b| b.quad(0, square(0.3, 0.0), -y, 1)),
                    vec![emitter],
                ),
                model(
                    COATED_EMITTER,
                    mesh(|b| b.quad(0, square(0.3, 0.0), -y, 1)),
                    vec![coated_emitter],
                ),
                AssetSpec {
                    name: "quadrants".into(),
                    source: Source::Texture {
                        path: quadrants_png(),
                        settings: TextureSettings {
                            usage: Usage::Color,
                            ..TextureSettings::default()
                        },
                    },
                },
                model(
                    QUADRANT_EMITTER,
                    mesh(|b| b.quad(0, square(0.3, 0.0), -y, 1)),
                    vec![quadrant_emitter],
                ),
                AssetSpec {
                    name: SKINNED_EMITTER.into(),
                    source: Source::Gltf {
                        path: skinned_strip_glb(),
                        settings: GltfSettings {
                            mesh: MeshSettings {
                                deformation_bound: 1.0,
                                ..MeshSettings::default()
                            },
                            ..GltfSettings::default()
                        },
                    },
                },
                model(
                    EMITTER_FIELD,
                    mesh(|b| {
                        let (n, side) = (48, 6.0f32);
                        let cell = side / n as f32;
                        for j in 0..n {
                            for i in 0..n {
                                let c = Vec3::new(
                                    (i as f32 + 0.5) * cell - 0.5 * side,
                                    0.0,
                                    (j as f32 + 0.5) * cell - 0.5 * side,
                                );
                                let tile = square(0.1 * cell, 0.0).map(|p| p + c);
                                b.quad(0, tile, -y, 1);
                            }
                        }
                    }),
                    vec![emitter],
                ),
                model(GRASS, grass(), vec![grass_blade]),
                model(GROOVES, grooves(), vec![diffuse([0.8; 3])]),
                model(LEAF, upright(1.0), vec![leaf]),
                model(TRANSLUCENT_SHEET, upright(1.0), vec![sheet]),
                AssetSpec {
                    name: BARE_LEAF.into(),
                    source: Source::Mesh {
                        mesh: upright(1.0),
                        materials: vec![leaf],
                        settings: MeshSettings {
                            omm: None,
                            ..MeshSettings::default()
                        },
                    },
                },
                model(
                    MASKED_PANE,
                    mesh(|b| {
                        b.quad(0, upright_square(1.0), Vec3::Z, 1);
                        b.quad(1, square(0.3, -2.0), y, 1);
                    }),
                    vec![masked_glass, floor],
                ),
                model(RINGS_LEAF, upright(1.0), vec![linked_leaf(2)]),
                model(VEIL, upright(1.0), vec![linked_leaf(3)]),
                model(GLASS_SLAB, slab(), vec![glass]),
                model(
                    GLAZED_CEILING,
                    mesh(|b| {
                        b.quad(0, square(1.0, 1.0), -y, 1);
                        b.cuboid(1, Vec3::new(1.0, 0.1, 1.0));
                    }),
                    vec![diffuse([0.0; 3]), glass],
                ),
                model(SKIN_SLAB, slab(), vec![skin]),
                AssetSpec {
                    name: "bumps".into(),
                    source: Source::Texture {
                        path: bumps_png(),
                        settings: TextureSettings {
                            usage: Usage::Normal,
                            ..TextureSettings::default()
                        },
                    },
                },
                model(MIRROR, upright(1.0), vec![mirror]),
                model(
                    SMOOTH_MIRROR,
                    upright(1.0),
                    vec![Material {
                        specular_roughness: SMOOTH_ROUGHNESS,
                        ..mirror
                    }],
                ),
                model(
                    GLOSSY_MIRROR,
                    upright(1.0),
                    vec![Material {
                        specular_roughness: 0.08,
                        ..mirror
                    }],
                ),
                model(
                    BLURRY_MIRROR,
                    upright(1.0),
                    vec![Material {
                        specular_roughness: 0.25,
                        ..mirror
                    }],
                ),
                model(IDEAL_WINDOW, upright(1.0), vec![window]),
                model(
                    SMOOTH_WINDOW,
                    upright(1.0),
                    vec![Material {
                        specular_roughness: SMOOTH_ROUGHNESS,
                        ..window
                    }],
                ),
                AssetSpec {
                    name: "checker".into(),
                    source: Source::Texture {
                        path: checker_png(),
                        settings: TextureSettings {
                            usage: Usage::Color,
                            ..TextureSettings::default()
                        },
                    },
                },
                model(
                    CHECKER_FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![checker],
                ),
                model(MIRROR_SPHERE, mesh(|b| b.sphere(0, 32, 1.0)), vec![mirror]),
                model(MIRROR_FIELD, mirror_field(), vec![mirror]),
                model(
                    SMOOTH_FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![smooth],
                ),
                model(
                    GLOSSY_FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![glossy],
                ),
                model(
                    BRUSHED_FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![brushed],
                ),
                model(
                    BUMPY_FLOOR,
                    mesh(|b| b.quad(0, square(5.0, 0.0), y, 8)),
                    vec![bumpy],
                ),
                model(PANEL, upright(0.5), vec![panel]),
                model(
                    LIGHT_FLOOR,
                    mesh(|b| b.quad(0, square(1.0, 0.0), y, 1)),
                    vec![light_floor],
                ),
                model(
                    TINTED_SLAB,
                    mesh(|b| b.cuboid(0, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5))),
                    vec![tinted],
                ),
                model(COPIED_CUBES, copied_cubes(), vec![diffuse([0.7, 0.4, 0.2])]),
                model(WIDE_SLAB, wide_slab(), vec![tinted]),
                model(
                    DEPTH_TEXTURED_SLAB,
                    mesh(|b| b.cuboid(0, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5))),
                    vec![depth_textured],
                ),
                model(
                    DEPTH_SPLIT_SLAB,
                    mesh(|b| b.cuboid(0, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5))),
                    vec![depth_split],
                ),
                model(
                    DEPTH_TEXTURED_SHEET,
                    mesh(|b| b.cuboid(0, Vec3::new(0.8, SHEET_THICKNESS * 0.5, 0.5))),
                    vec![depth_textured_sheet],
                ),
                model(
                    TWO_SIDED_SLAB,
                    mesh(|b| b.cuboid(0, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5))),
                    vec![two_sided],
                ),
                model(
                    MIXED_SLAB,
                    mesh(|b| {
                        b.quad(0, square(1.0, -0.5), y, 1);
                        b.cuboid(1, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5));
                    }),
                    vec![light_floor, tinted],
                ),
                model(
                    LIT_SLAB,
                    mesh(|b| {
                        b.quad(0, square(0.3, 0.0), y, 1);
                        b.cuboid(1, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5));
                    }),
                    vec![light_floor, tinted],
                ),
                model(
                    ROUGH_SLAB,
                    mesh(|b| b.cuboid(0, Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5))),
                    vec![rough],
                ),
                model(GLASS_SPHERE, mesh(|b| b.sphere(0, 32, 1.0)), vec![glass]),
                model(
                    FINE_GLASS_SPHERE,
                    mesh(|b| b.sphere(0, 128, 1.0)),
                    vec![glass],
                ),
                model(
                    ROUGH_GLASS_SPHERE,
                    mesh(|b| b.sphere(0, 32, 1.0)),
                    vec![Material {
                        specular_roughness: 0.3,
                        ..glass
                    }],
                ),
                model(
                    GLASS_PANE,
                    mesh(|b| b.quad(0, square(200.0, 0.0), Vec3::Y, 1)),
                    vec![Material {
                        specular_ior: PANE_IOR,
                        thin_walled: 1,
                        double_sided: 1,
                        ..glass
                    }],
                ),
                model(
                    DISPERSIVE_SPHERE,
                    mesh(|b| b.sphere(0, 32, 1.0)),
                    vec![dispersive],
                ),
                model(HALF_DISPERSIVE_SLAB, wide_slab(), vec![half_dispersive]),
                model(PRISM, prism(), vec![dispersive]),
                model(CLEAR_PRISM, prism(), vec![glass]),
                model(LINE, line, vec![light_floor]),
                model(
                    MILKY_SLAB,
                    mesh(|b| b.cuboid(0, Vec3::new(2.0, 0.5, 2.0))),
                    vec![milk],
                ),
                model(CLOUD_SPHERE, mesh(|b| b.sphere(0, 32, 1.0)), vec![cloud]),
                model(
                    MILK_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![MILK.material(glass)],
                ),
                model(
                    SILT_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![SILT.material(glass)],
                ),
                model(
                    BUMPY_SILT_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![bumpy_silt],
                ),
                model(
                    HAZY_SPHERE,
                    mesh(|b| b.sphere(0, 32, 1.0)),
                    vec![HAZY.material(glass)],
                ),
                model(RIPPLED_POOL, ripples, vec![RIPPLED_WATER.material(glass)]),
                model(
                    LINKED_POOL,
                    mesh(|b| b.cuboid(0, Vec3::new(3.0, 0.5 * RIPPLED_DEPTH, 3.0))),
                    vec![Material {
                        surface: 5,
                        ..RIPPLED_WATER.material(glass)
                    }],
                ),
                model(
                    BUMPY_HAZY_SPHERE,
                    mesh(|b| b.sphere(0, 32, 1.0)),
                    vec![bumpy_hazy],
                ),
                model(
                    JADE_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![JADE.material(glass)],
                ),
                model(
                    JADE_SLAB,
                    mesh(|b| {
                        b.cuboid(0, Vec3::new(10.0, 0.5 * JADE_SLAB_THICKNESS, 10.0));
                        for p in &mut b.positions {
                            p.y -= 0.5 * JADE_SLAB_THICKNESS;
                        }
                    }),
                    vec![JADE.material(glass)],
                ),
                model(
                    ROUGH_JADE_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![Material {
                        specular_roughness: ROUGH_JADE_ROUGHNESS,
                        ..JADE.material(glass)
                    }],
                ),
                model(
                    VERY_ROUGH_JADE_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![Material {
                        specular_roughness: VERY_ROUGH_JADE_ROUGHNESS,
                        ..JADE.material(glass)
                    }],
                ),
                model(
                    TEXTURED_JADE_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![textured_jade],
                ),
                model(
                    BUMPY_JADE_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![bumpy_jade],
                ),
                model(
                    COATED_JADE_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![Material {
                        coat_weight: 1.0,
                        coat_color: rec2020([1.0, 0.5, 0.3]),
                        ..JADE.material(glass)
                    }],
                ),
                model(
                    WATER_BOX,
                    mesh(|b| b.cuboid(0, Vec3::new(3.0, 2.0, 3.0))),
                    vec![water],
                ),
                model(
                    CLEAR_POOL,
                    mesh(|b| b.cuboid(0, Vec3::new(10.0, 0.5, 10.0))),
                    vec![Material {
                        transmission_color: [1.0; 3],
                        ..water
                    }],
                ),
                model(
                    ROUGH_POOL,
                    mesh(|b| b.cuboid(0, Vec3::new(10.0, 0.5, 10.0))),
                    vec![Material {
                        transmission_color: [1.0; 3],
                        specular_roughness: ROUGH_POOL_ROUGHNESS,
                        ..water
                    }],
                ),
                model(
                    FROSTED_POOL,
                    mesh(|b| b.cuboid(0, Vec3::new(10.0, 0.5, 10.0))),
                    vec![Material {
                        transmission_color: [1.0; 3],
                        specular_roughness: 0.3,
                        ..water
                    }],
                ),
                model(
                    TURBID_WATER,
                    mesh(|b| b.cuboid(0, Vec3::new(20.0, 4.0, 20.0))),
                    vec![turbid],
                ),
                model(
                    ROUGH_TURBID_WATER,
                    mesh(|b| b.cuboid(0, Vec3::new(20.0, 4.0, 20.0))),
                    vec![Material {
                        specular_roughness: ROUGH_WATER_ROUGHNESS,
                        ..turbid
                    }],
                ),
                model(
                    PRESENCE_VEIL,
                    mesh(|b| b.quad(0, square(1.0, 0.0), y, 1)),
                    vec![veil],
                ),
                model(CANOPY, canopy, vec![diffuse([0.1; 3])]),
                model(
                    WALK_SPHERE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![walk_material()],
                ),
                model(
                    WALK_FURNACE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![Material {
                        specular_weight: 0.0,
                        subsurface_radius_scale: [1.0; 3],
                        ..walk_material()
                    }],
                ),
                model(
                    WHITE_WALK_FURNACE,
                    mesh(|b| b.sphere(0, 48, 1.0)),
                    vec![Material {
                        subsurface_color: [1.0; 3],
                        subsurface_radius_scale: [1.0; 3],
                        ..walk_material()
                    }],
                ),
                AssetSpec {
                    name: TROUGH.into(),
                    source: Source::Mesh {
                        mesh: trough,
                        materials: vec![white],
                        settings: MeshSettings {
                            lod: LodMode::Discrete {
                                errors: vec![0.01, 0.03],
                            },
                            ..MeshSettings::default()
                        },
                    },
                },
            ]
            .into_iter()
            .chain(walk_slabs)
            .chain(walk_blocks)
            .chain([plume()])
            .collect(),
        )],
    };
    orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0)
}

/// The bed's pack, cooked once per process.
fn pack() -> &'static Arc<[u8]> {
    static PACK: OnceLock<Arc<[u8]>> = OnceLock::new();
    PACK.get_or_init(cook)
}

/// [`FLOOR`]'s square with a color at each vertex, red at -x to green at +x, that its material's
/// base color reads; a model of the feature pack ([`Bed::with_features`]).
pub const TINTED_FLOOR: &str = "tinted floor";

/// [`FLOOR`]'s square with a set of two tiles for its base color, which [`Bed::with_features`]
/// binds in place of its own material: a dark tile under the half at -x and a bright one under
/// the half at +x. A model of the feature pack.
pub const TILED_FLOOR: &str = "tiled floor";

/// [`FLOOR`]'s square with its base weight from a texture whose halves read 0.5 and 1: a slot
/// past the transmission slot, which a material binds only with more textures than the first
/// ones. A model of the feature pack.
pub const WEIGHTED_FLOOR: &str = "weighted floor";

/// [`FLOOR`]'s square with a normal map of mesh space directions, up on one half and leaning on the
/// other. A model of the feature pack.
pub const OBJECT_NORMAL_FLOOR: &str = "object normal floor";

/// The material of the feature pack that [`TILED_FLOOR`] shows.
const TILED: &str = "tiled";

/// [`TILED`]'s document beside its base color's two tiles, one file per unit square of uv.
fn tiled_mtlx() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr_lighting_bed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (tile, level) in [(1001, 32u8), (1002, 224)] {
        let path = dir.join(format!("tiled.{tile}.png"));
        let mut enc = png::Encoder::new(std::fs::File::create(&path).unwrap(), 4, 4);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let texels: Vec<u8> = (0..16u8).flat_map(|i| [level + 8 * (i % 2); 3]).collect();
        enc.write_header()
            .unwrap()
            .write_image_data(&texels)
            .unwrap();
    }
    let path = dir.join("tiled.mtlx");
    let doc = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <image name="i" type="color3">
    <input name="file" type="filename" value="tiled.&lt;UDIM&gt;.png" colorspace="srgb_texture"/>
  </image>
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="base_color" type="color3" nodename="i"/>
    <input name="specular_weight" type="float" value="0"/>
  </open_pbr_surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="S"/>
  </surfacematerial>
</materialx>
"#;
    std::fs::write(&path, doc).unwrap();
    path
}

/// A pack of what the bed's own leaves out, which [`Bed::with_features`] alone mounts beside
/// it: a scene may hold what any material of a mounted pack shows, so these stay out of every
/// other bed's scenes and their pipelines.
fn feature_pack() -> &'static Arc<[u8]> {
    static PACK: OnceLock<Arc<[u8]>> = OnceLock::new();
    PACK.get_or_init(|| {
        let mut tinted = mesh(|b| b.quad(0, square(5.0, 0.0), Vec3::Y, 8));
        let colors = tinted.positions.iter().map(|p| {
            let t = (p.x + 5.0) / 10.0;
            orr_math::Vec4::new(1.0 - t, t, 0.1, 1.0)
        });
        tinted.colors = Some(colors.collect());
        let mut material = diffuse([0.8; 3]);
        material.textures[slot::BASE_COLOR].vertex = 1;
        let mut weighted = diffuse([0.8; 3]);
        weighted.textures[slot::BASE_WEIGHT].texture = AssetId::from_name("halves");
        let mut object = diffuse([0.8; 3]);
        object.object_normals = Material::OBJECT_NORMAL;
        object.textures[slot::NORMAL].texture = AssetId::from_name("object normals");
        // Across x the tiled floor's uv runs over two unit squares, inside both.
        let mut tiled = mesh(|b| b.quad(0, square(5.0, 0.0), Vec3::Y, 8));
        for uv in tiled.uvs.iter_mut().flatten() {
            *uv = Vec2::new(0.05 + 1.9 * uv.x, 0.05 + 0.9 * uv.y);
        }
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![
                    AssetSpec {
                        name: TINTED_FLOOR.into(),
                        source: Source::Mesh {
                            mesh: tinted,
                            materials: vec![material],
                            settings: MeshSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: TILED_FLOOR.into(),
                        source: Source::Mesh {
                            mesh: tiled,
                            materials: vec![diffuse([0.8; 3])],
                            settings: MeshSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: WEIGHTED_FLOOR.into(),
                        source: Source::Mesh {
                            mesh: mesh(|b| b.quad(0, square(5.0, 0.0), Vec3::Y, 8)),
                            materials: vec![weighted],
                            settings: MeshSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: OBJECT_NORMAL_FLOOR.into(),
                        source: Source::Mesh {
                            mesh: mesh(|b| b.quad(0, square(5.0, 0.0), Vec3::Y, 8)),
                            materials: vec![object],
                            settings: MeshSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "object normals".into(),
                        source: Source::Texture {
                            path: halves_png("object normals", [128, 255, 128], [218, 218, 128]),
                            settings: TextureSettings {
                                usage: Usage::Linear4,
                                ..TextureSettings::default()
                            },
                        },
                    },
                    AssetSpec {
                        name: "halves".into(),
                        source: Source::Texture {
                            path: halves_png("halves", [128], [255]),
                            settings: TextureSettings {
                                usage: Usage::Data(orr_cook::DataFormat::R8),
                                ..TextureSettings::default()
                            },
                        },
                    },
                    AssetSpec {
                        name: TILED.into(),
                        source: Source::MaterialX {
                            path: tiled_mtlx(),
                            material: "M".into(),
                            textures: TextureRules::default(),
                        },
                    },
                ],
            )],
        };
        orr_cook::cook(&manifest, &Default::default())
            .unwrap()
            .memory
            .remove(0)
    })
}

/// A decal of a bed scene: the channels of model `material`'s material, projected down
/// onto the surfaces within `half_extent` of `center` that face up.
#[derive(Clone, Copy, Debug)]
pub struct FloorDecal {
    pub material: &'static str,
    pub channels: DecalChannels,
    pub center: Vec3,
    pub half_extent: Vec3,
}

fn time(frame: u64) -> FrameTime {
    FrameTime {
        absolute: frame as f64 / 60.0,
        delta: 1.0 / 60.0,
    }
}

/// World from view for a camera at `eye` looking at `target`, y up.
pub fn look(eye: Vec3, target: Vec3) -> Quat {
    orr_math::camera::rh::view::look_at_quat(eye, target, Vec3::Y).inverse()
}

/// The image point, in pixels from the top left, where `spec`'s camera sees `p`.
pub fn pixel_of(spec: &Spec, p: Vec3) -> Vec2 {
    let q = look(spec.eye, spec.target).inverse() * (p - spec.eye);
    let t = (0.5 * spec.fov_y).tan();
    let aspect = EXTENT[0] as f32 / EXTENT[1] as f32;
    let ndc = Vec2::new(q.x / (-q.z * t * aspect), q.y / (-q.z * t));
    Vec2::new(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * Vec2::new(EXTENT[0] as f32, EXTENT[1] as f32)
}

/// The unit ray `spec`'s camera sees through image point `p`, in pixels from the top left.
pub fn pixel_ray(spec: &Spec, p: Vec2) -> DVec3 {
    let t = (0.5 * spec.fov_y).tan();
    let aspect = EXTENT[0] as f32 / EXTENT[1] as f32;
    let ndc = Vec2::new(
        2.0 * p.x / EXTENT[0] as f32 - 1.0,
        1.0 - 2.0 * p.y / EXTENT[1] as f32,
    );
    (look(spec.eye, spec.target) * Vec3::new(ndc.x * t * aspect, ndc.y * t, -1.0))
        .normalize()
        .as_dvec3()
}

/// Scene compute work a bed runs every frame before its scene pass.
pub type SceneComputeHook = Box<dyn FnMut(&mut SceneCompute<'_, '_>)>;

/// Bytes of root memory each frame's kernels may put.
const ROOT_BYTES: u64 = 64 * 1024;

/// What a kernel recording into a bed frame reads and writes.
pub struct BedFrame<'a> {
    /// The frame's index in the accumulation.
    pub index: u32,
    pub seed: u32,
    /// The orr_scene frame id.
    pub frame: u64,
    pub view: &'a RasterView,
    /// The view as the frame rendered it.
    pub desc: ViewDesc,
    pub lighting: &'a SceneLighting,
    /// The radiance target the kernel writes, at [`EXTENT`].
    pub target: &'a mut LightingView,
    /// Holds `target`'s targets.
    arena: &'a mut ViewArena,
    /// The scene's hit table for the pipeline [`Bed::set_hit_pipeline`] names.
    pub hits: Option<HitTable>,
    /// What writes the scene's hit tables for the pipelines the frame's paths run through.
    pub scene_hits: &'a HitTableWriter<'a>,
    /// The bed draws particles after the kernel.
    particles: bool,
    roots: &'a mut Roots,
}

impl BedFrame<'_> {
    /// The frame as the view dispatch reads it.
    pub fn pass(&self) -> ViewPass {
        ViewPass {
            frame: self.frame,
            scene: self.view.scene,
            view: self.view.view,
            gbuffer: self.view.gbuffer,
            raster: self.view.raster,
            smoke_args: self.view.smoke_args,
            sample_index: self.index,
            seed: self.seed,
            dof_background: None,
            frosted_glass: false,
            glow: None,
            overlay_front: false,
            scene_features: self.view.features,
            particle_lighting: self.particles,
        }
    }

    /// `value` in root memory that lives until the frame completes.
    pub fn put<T: bytemuck::Pod>(&mut self, value: &T) -> GpuPtr<T> {
        self.roots.put(value)
    }

    /// Lays out [`Self::target`] for paths that are the reference where `reference`, before
    /// anything in `list` reads or writes its targets.
    pub fn lay_out(&mut self, list: &mut CommandList<'_>, reference: bool) {
        lay_out(self.arena, self.target, list, reference);
    }
}

/// The requests of a bed view's targets, for paths that are the reference where `reference`.
fn view_requests(reference: bool) -> Vec<orr_scene::ArenaRequest> {
    LightingView::requests(
        EXTENT,
        false,
        reference,
        ExtraGuides::default(),
        SceneFeatures::default(),
    )
}

/// Lays `arena` out anew where its radiance is not at the format `reference` takes, and binds
/// `view` to it; the textures it replaces are discarded into `list`.
fn lay_out(
    arena: &mut ViewArena,
    view: &mut LightingView,
    list: &mut CommandList<'_>,
    reference: bool,
) {
    arena
        .layout(&view_requests(reference), false, list)
        .unwrap();
    view.bind(arena).unwrap();
}

struct Roots {
    memory: Allocation<u8>,
    used: u64,
}

impl Roots {
    fn put<T: bytemuck::Pod>(&mut self, value: &T) -> GpuPtr<T> {
        let bytes = bytemuck::bytes_of(value);
        let at = self.used;
        self.used = (at + bytes.len() as u64).next_multiple_of(256);
        assert!(self.used <= ROOT_BYTES, "bed frame roots overflow");
        self.memory.as_mut_slice().unwrap()[at as usize..][..bytes.len()].copy_from_slice(bytes);
        self.memory.gpu().offset(at).cast()
    }
}

/// The mean of a bed's accumulated radiance: RGBA per pixel, rows of [`EXTENT`] top to
/// bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Accumulated {
    pub mean: Vec<[f32; 4]>,
}

impl Accumulated {
    /// Mean rgb of the `2 half` x `2 half` pixels around image point `at`.
    pub fn around(&self, at: Vec2, half: u32) -> [f64; 3] {
        let [w, h] = EXTENT;
        let (cx, cy) = (at.x.round() as u32, at.y.round() as u32);
        assert!(
            cx >= half && cy >= half && cx + half <= w && cy + half <= h,
            "{at} near the edge"
        );
        let mut sum = [0.0f64; 3];
        for y in cy - half..cy + half {
            for x in cx - half..cx + half {
                let p = self.mean[(y * w + x) as usize];
                for c in 0..3 {
                    sum[c] += f64::from(p[c]);
                }
            }
        }
        sum.map(|s| s / f64::from(4 * half * half))
    }

    /// The mean as a linear float image.
    pub fn image(&self) -> Image {
        Image {
            width: EXTENT[0],
            height: EXTENT[1],
            pixels: Pixels::Rgba32F(self.mean.iter().flatten().copied().collect()),
        }
    }

    /// The mean scaled by `exposure`, clamped and sRGB encoded, alpha opaque.
    pub fn display(&self, exposure: f32) -> Image {
        let encode = |v: f32| {
            let s = orr_color::srgb_encode(f64::from((v * exposure).clamp(0.0, 1.0)));
            (s * 255.0).round() as u8
        };
        Image {
            width: EXTENT[0],
            height: EXTENT[1],
            pixels: Pixels::Rgba8(
                self.mean
                    .iter()
                    .flat_map(|p| [encode(p[0]), encode(p[1]), encode(p[2]), 255])
                    .collect(),
            ),
        }
    }

    /// FLIP of `self` against `reference`, both displayed at `exposure`.
    pub fn flip(&self, reference: &Accumulated, exposure: f32) -> FlipError {
        flip(&reference.display(exposure), &self.display(exposure))
    }
}

/// A bed view's guide targets, RGBA per pixel in rows of [`EXTENT`] top to bottom; unused
/// channels 0.
#[derive(Clone, Debug)]
pub struct GuideImages {
    pub diffuse_albedo: Vec<[f32; 4]>,
    pub specular_albedo: Vec<[f32; 4]>,
    pub normal_roughness: Vec<[f32; 4]>,
    pub specular_motion: Vec<[f32; 4]>,
    pub depth: Vec<[f32; 4]>,
    pub motion: Vec<[f32; 4]>,
}

/// A bed view's radiance and guide targets read at one point of a frame's list.
pub struct Capture {
    /// Each recording's image slots and root, held until the capture drops.
    slots: Vec<u32>,
    roots: Vec<Allocation<guide_read::Root>>,
    read: ComputePipeline,
    guides: Allocation<[f32; 4]>,
    /// Room for an RGBA32F radiance; an RGBA16F one fills the first half.
    radiance: Allocation<[f32; 4]>,
    radiance_format: Format,
}

impl Default for Capture {
    fn default() -> Self {
        Self::new()
    }
}

impl Capture {
    pub fn new() -> Self {
        let guides = super::readback::<[f32; 4]>(PIXELS * 6, "guide readback");
        Self {
            slots: Vec::new(),
            roots: Vec::new(),
            read: pipeline(&guide_read::MODULE, "main"),
            guides,
            radiance: super::readback::<[f32; 4]>(PIXELS, "radiance readback"),
            radiance_format: Format::Rgba16Float,
        }
    }

    /// Copies `view`'s targets as the work before it in `list` leaves them; order that work
    /// before compute and transfer. The view is read as it is laid out when this records.
    pub fn record(&mut self, list: &mut CommandList<'_>, view: &LightingView) {
        let d = device();
        let textures = [
            view.diffuse_albedo(),
            view.specular_albedo(),
            view.normal_roughness(),
            view.specular_motion(),
            view.depth(),
            view.motion(),
        ];
        // A slot is written once while live: each recording takes new ones.
        let index: Vec<_> = textures
            .iter()
            .map(|t| {
                let slot = d.alloc_image_slot().unwrap();
                self.slots.push(slot);
                d.write_sampled(slot, t, &orr_gpu::ViewDesc::default())
            })
            .collect();
        let root = guide_read::Root {
            diffuse_albedo: index[0],
            specular_albedo: index[1],
            normal_roughness: index[2],
            specular_motion: index[3],
            depth: index[4],
            motion: index[5],
            out: self.guides.gpu(),
            width: EXTENT[0],
            count: PIXELS as u32,
            _pad0: 0,
        };
        let root = upload(&[root], "guide read root");
        list.dispatch(&self.read, root.gpu(), [PIXELS.div_ceil(64) as u32, 1, 1]);
        self.roots.push(root);
        let radiance = view.radiance();
        self.radiance_format = radiance.desc().format;
        list.copy_from_texture(
            self.radiance.gpu().cast(),
            radiance,
            &TextureRegion::whole_mip(radiance.desc(), 0),
        );
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::HOST,
            Hazards::empty(),
        );
    }

    /// The guides as the last completed recording read them.
    pub fn guides(&self) -> GuideImages {
        let v = self.guides.as_slice().unwrap();
        let plane = |k: usize| Vec::from_fn(PIXELS as usize, |i| v[i * 6 + k]);
        GuideImages {
            diffuse_albedo: plane(0),
            specular_albedo: plane(1),
            normal_roughness: plane(2),
            specular_motion: plane(3),
            depth: plane(4),
            motion: plane(5),
        }
    }

    /// The radiance as the last recording read it, once that recording has completed, as the
    /// bits of the halves nearest its values, in rows of [`EXTENT`]: an RGBA16F target's own
    /// bits.
    pub fn radiance(&self) -> Vec<[u16; 4]> {
        let v = self.radiance.as_slice().unwrap();
        if self.radiance_format == Format::Rgba32Float {
            v.iter()
                .map(|p| p.map(|c| half::f16::from_f32(c).to_bits()))
                .collect()
        } else {
            let bits: &[[u16; 4]] = bytemuck::cast_slice(v);
            bits[..PIXELS as usize].to_vec()
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        for &slot in &self.slots {
            device().free_image_slot_after_submitted(slot);
        }
    }
}

/// One analytic scene mounted, placed and viewed, ready to accumulate frames.
pub struct Bed {
    pub spec: Spec,
    pub lighting: SceneLighting,
    /// The frames' views trace their camera rays (`ViewLighting::traced_primary`).
    traced_primary: bool,
    /// The views' texture level-of-detail bias, as an upscaler's (`ViewDesc::mip_bias`).
    mip_bias: f32,
    scenes: Scenes,
    scene: SceneId,
    history: ViewHistoryId,
    mount: MountId,
    _environment: Option<(TestTexture, Allocation<DomeGpu>)>,
    target: LightingView,
    /// Holds `target`'s targets.
    arena: ViewArena,
    sum: Allocation<[f32; 4]>,
    out: Allocation<[f32; 4]>,
    roots: Roots,
    accumulate: ComputePipeline,
    exposure: ComputePipeline,
    pre_exposure: f32,
    delta: f32,
    frame: u64,
    last_id: u64,
    /// The scene root of the last frame run.
    last_root: GpuPtr<SceneRoot>,
    last_overlay: Option<TextureIndex>,
    /// The scene id of the light in each of the test's slots; `Spec::lights` fill them from 0.
    lights: Vec<Option<LightId>>,
    /// The slot, its light (none: removed) and, for one added past the lowest free id, its id.
    light_writes: Vec<(usize, Option<Light>, Option<LightId>)>,
    proxy_writes: Vec<(MediumProxyId, Option<MediumProxy>)>,
    scene_compute: Option<SceneComputeHook>,
    /// The pipeline whose hit table every frame's kernel takes in [`BedFrame::hits`].
    hit_pipeline: Option<(&'static RayPipeline, &'static HitGroups)>,
    /// Frames add the background layer instead of the radiance.
    background_layer: bool,
    kernels: &'static KernelSet,
    /// Those of `Spec::copies`, in their order.
    copies: Vec<InstanceRange>,
    particle_group: TransformGroupId,
    particles: Option<Particles>,
    _workers: Workers,
    _permit: ScenePermit,
}

impl Bed {
    pub fn new(analytic: Analytic) -> Self {
        Self::with(analytic.spec())
    }

    pub fn with(spec: Spec) -> Self {
        Self::with_renderer(spec, &renderer_desc())
    }

    /// The bed for `spec` on a renderer created with `renderer`; orr_lighting's modules are
    /// replaced from its kernels too.
    pub fn with_renderer(spec: Spec, renderer: &RendererDesc) -> Self {
        Self::with_linked(spec, renderer, RT_RANGE, |_| {})
    }

    /// As [`Self::with_renderer`], with the copies ray traced from up to `rt_range` m away and
    /// `linked` setting the scene's data for a linked environment and medium in its first
    /// frame.
    pub fn with_linked(
        spec: Spec,
        renderer: &RendererDesc,
        rt_range: f32,
        linked: impl FnOnce(&mut SceneWriter<'_>),
    ) -> Self {
        Self::build(spec, renderer, rt_range, None, linked)
    }

    /// As [`Self::with`], with the feature pack mounted beside the bed's, whose models `spec`
    /// may place too, and `decals` on the scene.
    pub fn with_features(spec: Spec, decals: &[FloorDecal]) -> Self {
        Self::with_linked_features(spec, &renderer_desc(), decals)
    }

    /// As [`Self::with_features`], on a renderer created with `renderer`.
    pub fn with_linked_features(
        spec: Spec,
        renderer: &RendererDesc,
        decals: &[FloorDecal],
    ) -> Self {
        Self::build(spec, renderer, RT_RANGE, Some(decals), |_| {})
    }

    /// The bed of [`Self::with_linked`]; with `features`, of [`Self::with_features`].
    fn build(
        spec: Spec,
        renderer: &RendererDesc,
        rt_range: f32,
        features: Option<&[FloorDecal]>,
        linked: impl FnOnce(&mut SceneWriter<'_>),
    ) -> Self {
        let kernels = renderer.kernels;
        let d = device();
        let permit = ScenePermit::take();
        let mut scenes = Scenes::new(d, renderer).unwrap();
        // Beds compare images bit for bit, so every frame runs the resolve made for its scene
        // rather than the one made for everything until that has compiled.
        scenes.wait_resolves();
        let workers = Workers::start(&scenes);
        let mut frame = 0;
        let mut mounted = |scenes: &mut Scenes, pack: &Arc<[u8]>| {
            let mount = scenes.mount(PackSource::Memory(Arc::clone(pack)));
            while mount_pending(scenes, mount) {
                frame += 1;
                let f = scenes
                    .begin_frame(&FrameDesc {
                        time: time(frame),
                        scenes: &[],
                        low_latency: None,
                    })
                    .unwrap();
                f.end(&[]).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            if let LoadState::Failed(e) = scenes.mount_state(mount) {
                panic!("mount failed: {e}");
            }
            mount
        };
        let mount = mounted(&mut scenes, pack());
        let feature_mount = features.map(|_| mounted(&mut scenes, feature_pack()));

        let desc = SceneDesc::default();
        let scene = scenes.create_scene(&desc).unwrap();
        let history = scenes.create_view_history().unwrap();
        let environment = spec.environment.map(|c| {
            let map = texture(2, 2, &[[c[0], c[1], c[2], 1.0]; 4], "bed environment");
            let data = upload(
                &[DomeGpu {
                    map: map.index,
                    sampler: linear_clamp(),
                    color: [1.0; 3],
                    primaries: orr_color::Primaries::Rec2020.id().into(),
                    from_world: AffineRows::from(Affine3::IDENTITY).rows,
                    ..Zeroable::zeroed()
                }],
                "bed environment data",
            );
            (map, data)
        });
        let models: Vec<_> = spec
            .copies
            .iter()
            .map(|c| {
                let id = AssetId::from_name(c.model);
                let found = scenes.model(mount, id);
                let found = match (found, feature_mount) {
                    (Err(_), Some(features)) => scenes.model(features, id),
                    (found, _) => found,
                };
                found.unwrap_or_else(|e| panic!("model {}: {e}", c.model))
            })
            .collect();
        let decals: Vec<Decal> = features
            .unwrap_or_default()
            .iter()
            .map(|decal| Decal {
                center: decal.center.as_dvec3(),
                // The box projects along its -z: down.
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                half_extent: decal.half_extent,
                material: scenes
                    .material(
                        mount,
                        AssetId::from_name(&MaterialName::index(0).entry(decal.material)),
                    )
                    .unwrap_or_else(|e| panic!("material {}: {e}", decal.material)),
                channels: decal.channels,
                opacity: 1.0,
                fade_angles: [1.0, 1.4],
                depth_fade: 0.0,
                order: 0,
            })
            .collect();
        // The tiled floor shows the feature pack's tiled material, as material set 0.
        let tiled = feature_mount
            .filter(|_| spec.copies.iter().any(|c| c.model == TILED_FLOOR))
            .map(|features| {
                scenes
                    .material(features, AssetId::from_name(TILED))
                    .unwrap_or_else(|e| panic!("material {TILED}: {e}"))
            });
        frame += 1;
        let list = [scene];
        let f = scenes
            .begin_frame(&FrameDesc {
                time: time(frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let mut w = f.scene(scene).unwrap();
        if let Some(material) = tiled {
            w.material_sets(0, 1).unwrap()[0] = material;
        }
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: spec.copies.len() as u32,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        let mut copies = Vec::new();
        for (i, (c, &model)) in spec.copies.iter().zip(&models).enumerate() {
            w.transforms(group, i as u32, 1).unwrap()[0] =
                Affine3::from_mat3_translation(c.linear, c.at).into();
            let range = w
                .add_instances(&InstancesDesc {
                    model,
                    copies: 1,
                    transforms: group,
                    first: i as u32,
                    pose: None,
                    material_set: (c.model == TILED_FLOOR && tiled.is_some()).then_some(0),
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range,
                    animation_range: 0.0,
                    user_tag: i as u32,
                })
                .unwrap();
            copies.push(range);
        }
        let particle_group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        w.transforms(particle_group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
        let lights = spec
            .lights
            .iter()
            .map(|l| Some(w.add_light(l).unwrap()))
            .collect();
        if let Some((_, data)) = &environment {
            w.set_environment(data.gpu());
        }
        linked(&mut w);
        for decal in &decals {
            w.add_decal(decal).unwrap();
        }
        if let Some((at, pixels_per_radian)) = spec.focus {
            f.add_focus(scene, FocusPoint::new(at.as_dvec3(), pixels_per_radian))
                .unwrap();
        }
        drop(w);
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();

        let lighting = SceneLighting::new(d, kernels, &SceneLightingSettings::default()).unwrap();
        let buffer = |kind, name| d.gpu_malloc::<[f32; 4]>(kind, PIXELS, name).unwrap();
        let mut arena = ViewArena::new(d, false);
        let mut list = render().command_list().unwrap();
        arena
            .layout(&view_requests(false), false, &mut list)
            .unwrap();
        let point = render().submit(vec![list], &[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        Self {
            spec,
            lighting,
            scenes,
            scene,
            history,
            mount,
            _environment: environment,
            target: LightingView::new(d, &arena).unwrap(),
            arena,
            sum: buffer(MemoryKind::DeviceLocal, "bed sum"),
            out: buffer(MemoryKind::Readback, "bed readback"),
            roots: Roots {
                memory: d
                    .gpu_malloc::<u8>(MemoryKind::Upload, ROOT_BYTES, "bed roots")
                    .unwrap(),
                used: 0,
            },
            accumulate: pipeline(&accumulate::MODULE, "main"),
            exposure: pipeline(&exposure::MODULE, "main"),
            pre_exposure: 1.0,
            delta: 0.0,
            frame,
            last_id: 0,
            last_root: GpuPtr::NULL,
            traced_primary: true,
            mip_bias: 0.0,
            last_overlay: None,
            lights,
            light_writes: Vec::new(),
            proxy_writes: Vec::new(),
            scene_compute: None,
            hit_pipeline: None,
            background_layer: false,
            kernels,
            copies,
            particle_group,
            particles: None,
            _workers: workers,
            _permit: permit,
        }
    }

    /// Lets copy `copy` of the bed's spec cast no shadow from the next frame on.
    pub fn drop_shadow(&mut self, copy: usize) {
        let range = self.copies[copy];
        let flags = InstanceFlags::RASTER | InstanceFlags::RAY | InstanceFlags::NO_SHADOW;
        self.write(|w| w.set_instance_flags(range, flags));
    }

    /// Adds a skinned copy of model `model` from the next frame on, placed by `place` and posed
    /// by the skinning matrices `palette`, one per joint of its skeleton.
    pub fn add_skinned(&mut self, model: &str, place: Affine3, palette: &[Affine3]) {
        let model = self
            .scenes
            .model(self.mount, AssetId::from_name(model))
            .unwrap_or_else(|e| panic!("model {model}: {e}"));
        self.frame += 1;
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        {
            let mut w = f.scene(self.scene).unwrap();
            let group = |w: &mut SceneWriter<'_>, transforms: &[Affine3], kind| {
                let g = w
                    .create_transform_group(&TransformGroupDesc {
                        count: transforms.len() as u32,
                        writer: GroupWriter::Cpu,
                        kind,
                        anchor: DVec3::ZERO,
                    })
                    .unwrap();
                let out = w.transforms(g, 0, transforms.len() as u32).unwrap();
                for (o, &t) in out.iter_mut().zip(transforms) {
                    *o = t.into();
                }
                g
            };
            let transforms = group(&mut w, &[place], GroupKind::Placements);
            let palette = group(&mut w, palette, GroupKind::Poses);
            w.add_skinned(&SkinnedDesc {
                model,
                copies: 1,
                transforms,
                first: 0,
                palette,
                palette_first: 0,
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: RT_RANGE,
                user_tag: 0,
            })
            .unwrap();
        }
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
    }

    /// The bed's model `name`.
    pub fn model(&self, name: &str) -> ModelId {
        self.scenes
            .model(self.mount, AssetId::from_name(name))
            .unwrap_or_else(|e| panic!("model {name}: {e}"))
    }

    /// Runs `change` in one frame of no view.
    fn change<T>(&mut self, change: impl FnOnce(&Frame<'_>) -> T) -> T {
        self.frame += 1;
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let changed = change(&f);
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        changed
    }

    /// Runs one frame of no view in which `write` changes the scene.
    pub fn write(&mut self, write: impl FnOnce(&mut SceneWriter<'_>)) {
        let scene = self.scene;
        self.change(|f| write(&mut f.scene(scene).unwrap()));
    }

    /// The root of the scene at the last frame run.
    pub fn scene_root(&self) -> SceneRoot {
        read(self.last_root, 1)[0]
    }

    /// The state the last frame left instance slot `slot` in.
    pub fn slot_state(&self, slot: u32) -> SlotStateGpu {
        read(self.scene_root().slot_state.offset(u64::from(slot)), 1)[0]
    }

    /// The state the last frame left skinned entry `entry` in, the bed's skinned copies taking
    /// entries in the order [`Self::add_skinned`] added them.
    pub fn skin_state(&self, entry: u32) -> SkinStateGpu {
        let root = read(self.last_root, 1)[0];
        read(root.skin_state.offset(u64::from(entry)), 1)[0]
    }

    /// Gives the bed's particle entry `particles` of `look` from the next frame on, traced
    /// and drawn as `opacity` says (`Opacity::Particle` for particles, `Opacity::Smoke` for
    /// smoke); each frame emits them and draws particle entries at the transparency point after
    /// the frame's kernel, lit by the lighting view's particle lighting of that frame, where it
    /// wrote one.
    pub fn set_particles(&mut self, particles: &[Particle], look: ParticleLook, opacity: Opacity) {
        self.set_looked_quads(Emit::Quads(particles), look, opacity, None);
    }

    /// As [`Self::set_particles`], but the squares of a [`CROWD`] share a cluster.
    pub fn set_crowds(
        &mut self,
        crowds: &[[Particle; CROWD]],
        look: ParticleLook,
        opacity: Opacity,
    ) {
        self.set_looked_quads(Emit::Crowds(crowds), look, opacity, None);
    }

    /// As [`Self::set_particles`], but each particle's vertices hold the vertex color `color`,
    /// which tints the material's albedo and emission by its first three channels in linear
    /// Rec.709 and fades its opacity by the fourth.
    pub fn set_faded_particles(
        &mut self,
        particles: &[Particle],
        look: ParticleLook,
        opacity: Opacity,
        color: [f32; 4],
    ) {
        self.set_looked_quads(Emit::Quads(particles), look, opacity, Some(color));
    }

    /// Gives the bed's particle entry points of `look` from the next frame on, as
    /// [`Self::set_particles`] gives it squares: a sphere of radius `size` m around each
    /// particle's center, which looks and lights the same from every side; of vertex color
    /// `color` where they have the stream.
    pub fn set_points(&mut self, points: &[Particle], look: ParticleLook, color: Option<[f32; 4]>) {
        self.set_looked_quads(Emit::Points(points), look, Opacity::Particle, color);
    }

    /// Quads of `look`, a presence layer for particles and smoke, and of vertex color `color`
    /// where they have the stream.
    fn set_looked_quads(
        &mut self,
        emit: Emit<'_>,
        look: ParticleLook,
        opacity: Opacity,
        color: Option<[f32; 4]>,
    ) {
        let mut m = particle_material(&look);
        if color.is_some() {
            m = streamed(m);
        }
        if matches!(opacity, Opacity::Particle | Opacity::Smoke) {
            m.flags |= material_flags::PRESENCE;
        }
        self.set_quads(
            emit,
            |w| w.create(&m).unwrap(),
            Affine3::IDENTITY,
            color,
            opacity,
        );
    }

    /// As [`Self::set_particles`], but opaque squares showing `front` on their front and `back`
    /// on a back of its own, placed by `transform`.
    pub fn set_sided_quads(
        &mut self,
        particles: &[Particle],
        front: ParticleLook,
        back: ParticleLook,
        transform: Affine3,
    ) {
        let (mut front, back) = (particle_material(&front), particle_material(&back));
        self.set_quads(
            Emit::Quads(particles),
            |w| {
                front.back = w.create(&back).unwrap().0;
                front.flags |= material_flags::HAS_BACK;
                w.create(&front).unwrap()
            },
            transform,
            None,
            Opacity::Opaque,
        );
    }

    /// As [`Self::set_sided_quads`], but squares of a smooth metal that reflects all it
    /// takes, so light leaves them as a caustic.
    pub fn set_mirror_quads(&mut self, particles: &[Particle], transform: Affine3) {
        let mut m = MaterialGpu::zeroed();
        m.base_color = [1.0; 3];
        m.base_weight = 1.0;
        m.specular_color = [1.0; 3];
        m.specular_weight = 1.0;
        m.specular_ior = 1.5;
        m.metalness = 1.0;
        m.geometry_opacity = 1.0;
        m.flags = material_flags::DOUBLE_SIDED | material_flags::CASTER;
        self.set_quads(
            Emit::Quads(particles),
            |w| w.create(&m).unwrap(),
            transform,
            None,
            Opacity::Opaque,
        );
    }

    /// Makes the bed's producer entry the field `field`, placed by `transform`, its white of
    /// `white_nits`, from the next frame on.
    pub fn set_splats(&mut self, field: &Splats, transform: Affine3, white_nits: f32) {
        let field = SplatField::new(device(), field).unwrap();
        let group = self.particle_group;
        self.write(|w| {
            w.transforms(group, 0, 1).unwrap()[0] = transform.into();
            w.set_splats(
                PARTICLES,
                Some(&SplatsDesc {
                    field: &field,
                    transform: (group, 0),
                    white_nits,
                }),
            )
            .unwrap();
        });
    }

    /// Runs one frame of no view in which `write` changes the materials.
    pub fn write_materials<T>(&mut self, write: impl FnOnce(&mut MaterialWriter<'_>) -> T) -> T {
        self.change(|f| write(&mut f.materials()))
    }

    /// Clears the bed's particle entry from the next frame on.
    pub fn clear_quads(&mut self) {
        self.write(|s| s.set_producer(PARTICLES, None).unwrap());
        self.particles = None;
    }

    /// Changes the scene's caustics as `change` does.
    pub fn set_caustics(&mut self, change: impl FnOnce(&mut CausticSettings)) {
        let mut settings = *self.lighting.settings();
        change(&mut settings.caustics);
        self.lighting.set_settings(&settings).unwrap();
    }

    /// Sets a producer beside the bed's own that emits nothing: it takes an entry of the
    /// producer table and of the emissive list all the same.
    pub fn set_idle_producer(&mut self) {
        let idle = ProducerDesc {
            flags: InstanceFlags::RASTER,
            ..ProducerDesc::default()
        };
        self.write(|s| s.set_producer(IDLE, Some(&idle)).unwrap());
    }

    /// Places `item` for rays alone: no raster draws it, so the G-buffer never holds it. Returns the
    /// group that places it.
    pub fn add_traced(&mut self, item: Item) -> TransformGroupId {
        self.frame += 1;
        let model = self
            .scenes
            .model(self.mount, AssetId::from_name(item.model))
            .unwrap_or_else(|e| panic!("model {}: {e}", item.model));
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let mut w = f.scene(self.scene).unwrap();
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        w.transforms(group, 0, 1).unwrap()[0] =
            Affine3::from_mat3_translation(item.linear, item.at).into();
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RAY,
            rt_range: RT_RANGE,
            animation_range: 0.0,
            user_tag: 0,
        })
        .unwrap();
        drop(w);
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        group
    }

    /// The entries of the scene's producer table and of its emissive list at the last frame
    /// run.
    pub fn table_entries(&self) -> (u32, u32) {
        let root = read(self.last_root, 1)[0];
        (root.producer_capacity, root.emissive_capacity)
    }

    pub fn set_quads(
        &mut self,
        emit: Emit<'_>,
        material: impl FnOnce(&mut MaterialWriter<'_>) -> MaterialId,
        transform: Affine3,
        color: Option<[f32; 4]>,
        opacity: Opacity,
    ) {
        self.frame += 1;
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let material = material(&mut f.materials());
        let (particles, per_cluster) = match emit {
            Emit::Quads(particles) | Emit::Points(particles) => (particles, 1),
            Emit::Crowds(crowds) => (crowds.as_flattened(), CROWD),
        };
        let count = (particles.len() / per_cluster) as u32;
        let triangles = square_triangles(per_cluster);
        let per_cluster = per_cluster as u32;
        let topology = [ClusterTopology {
            vertex_count: 4 * per_cluster,
            triangles: &triangles,
        }];
        let shape = if matches!(emit, Emit::Points(_)) {
            ProducerDesc {
                max_vertices: count.max(1),
                points: true,
                ..ProducerDesc::default()
            }
        } else {
            ProducerDesc {
                max_clusters: count.max(1),
                max_vertices: 4 * per_cluster * count.max(1),
                topologies: &topology,
                ..ProducerDesc::default()
            }
        };
        {
            let mut w = f.scene(self.scene).unwrap();
            w.transforms(self.particle_group, 0, 1).unwrap()[0] = transform.into();
            w.set_producer(
                PARTICLES,
                Some(&ProducerDesc {
                    update: ProducerUpdate::EveryFrame,
                    materials: &[material],
                    transform: (self.particle_group, 0),
                    opacity,
                    vertex_colors: color.is_some(),
                    ..shape
                }),
            )
            .unwrap();
        }
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        self.particles = Some(Particles {
            list: particle_list(particles),
            count,
            per_cluster,
            color,
            emit: pipeline(&particle_quads::MODULE, "main"),
            draw: ParticleDraw::new(device(), self.kernels).unwrap(),
        });
    }

    /// Makes the bed's producer entry `row`'s strands, opaque, which each frame's scene compute
    /// emits; in place of particles and of a hook of [`Self::set_scene_compute`].
    pub fn set_strands(&mut self, row: StrandRow) {
        let mut m = MaterialGpu::zeroed();
        m.base_color = row.albedo;
        m.base_weight = 1.0;
        self.show_strands(row, &m);
    }

    /// As [`Self::set_strands`], strands that scatter light as `hair` states.
    pub fn set_hair(&mut self, row: StrandRow, hair: Hair) {
        let m = Material {
            base_color: row.albedo,
            hair: 1,
            strands: hair,
            ..Material::default()
        };
        self.show_strands(
            row,
            &MaterialGpu::new(&m, &[BoundTexture::NONE; slot::COUNT]),
        );
    }

    fn show_strands(&mut self, row: StrandRow, material: &MaterialGpu) {
        self.frame += 1;
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let material = f.materials().create(material).unwrap();
        {
            let mut w = f.scene(self.scene).unwrap();
            w.transforms(self.particle_group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            w.set_producer(
                PARTICLES,
                Some(&ProducerDesc {
                    max_vertices: row.count * (STRAND_SEGMENTS + 1),
                    max_segments: row.count * STRAND_SEGMENTS,
                    update: ProducerUpdate::EveryFrame,
                    materials: &[material],
                    transform: (self.particle_group, 0),
                    ..ProducerDesc::default()
                }),
            )
            .unwrap();
        }
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        let emit = pipeline(&strands::MODULE, "main");
        self.scene_compute = Some(Box::new(move |c| {
            let root = c
                .put_root(&strands::Root {
                    scene: c.root,
                    producer: c.producer_entry(PARTICLES).unwrap(),
                    count: row.count,
                    first: [row.first.x, row.first.y, row.first.z, 0.0],
                    step: [row.step.x, row.step.y, row.step.z, row.radius],
                    along: [row.along.x, row.along.y, row.along.z, 0.0],
                    segments: STRAND_SEGMENTS,
                    base: 0,
                    _pad: 0,
                })
                .unwrap();
            c.cmd.dispatch(&emit, root, [row.count.div_ceil(64), 1, 1]);
        }));
    }

    /// Makes the bed's producer entry a box of `material` with half extents `half` around
    /// `center`, six flat faces traced as glass, which each frame's scene compute emits; in place
    /// of particles and of a hook of [`Self::set_scene_compute`].
    pub fn set_producer_slab(&mut self, center: Vec3, half: Vec3, material: MaterialId) {
        self.frame += 1;
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let triangles = square_triangles(6);
        let topology = [ClusterTopology {
            vertex_count: 24,
            triangles: &triangles,
        }];
        {
            let mut w = f.scene(self.scene).unwrap();
            w.transforms(self.particle_group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            w.set_producer(
                PARTICLES,
                Some(&ProducerDesc {
                    max_clusters: 1,
                    max_vertices: 24,
                    update: ProducerUpdate::EveryFrame,
                    topologies: &topology,
                    materials: &[material],
                    transform: (self.particle_group, 0),
                    opacity: Opacity::Dielectric,
                    ..ProducerDesc::default()
                }),
            )
            .unwrap();
        }
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        let emit = pipeline(&slab_producer::MODULE, "main");
        self.scene_compute = Some(Box::new(move |c| {
            let root = c
                .put_root(&slab_producer::Root {
                    scene: c.root,
                    producer: c.producer_entry(PARTICLES).unwrap(),
                    _pad0: 0,
                    center: [center.x, center.y, center.z, 0.0],
                    half: [half.x, half.y, half.z, 0.0],
                })
                .unwrap();
            c.cmd.dispatch(&emit, root, [1, 1, 1]);
        }));
    }

    /// Runs `frames` frames of the scene, each recording `kernel` after the scene pass and
    /// adding the radiance it wrote, and returns the mean. A frame's index and `seed`
    /// choose its samples, except the light tiles', which follow the scene's frame id. That
    /// starts wherever mounting left it and keeps counting across calls, so with an
    /// environment, local lights or emitters the same `frames` and `seed` can give different
    /// images.
    pub fn accumulate(
        &mut self,
        frames: u32,
        seed: u32,
        kernel: &mut dyn FnMut(&mut CommandList<'_>, &mut BedFrame<'_>),
    ) -> Accumulated {
        self.accumulate_from(0, frames, seed, kernel)
    }

    /// As [`Self::accumulate`], with frame indices from `first`.
    pub fn accumulate_from(
        &mut self,
        first: u32,
        frames: u32,
        seed: u32,
        kernel: &mut dyn FnMut(&mut CommandList<'_>, &mut BedFrame<'_>),
    ) -> Accumulated {
        assert!(frames > 0);
        for k in 0..frames {
            self.run_frame(first + k, seed, k == 0, k == 0, k + 1 == frames, kernel);
        }
        self.mean(frames)
    }

    /// As [`Self::accumulate_from`], with no camera cut: the view's history, light feedback and
    /// local light samplers carry on from the frames before.
    pub fn accumulate_on(
        &mut self,
        first: u32,
        frames: u32,
        seed: u32,
        kernel: &mut dyn FnMut(&mut CommandList<'_>, &mut BedFrame<'_>),
    ) -> Accumulated {
        assert!(frames > 0);
        for k in 0..frames {
            self.run_frame(first + k, seed, false, k == 0, k + 1 == frames, kernel);
        }
        self.mean(frames)
    }

    /// Moves the camera to `eye`, looking at `target`, and renders one frame as the view's
    /// next, with no camera cut; returns its radiance.
    pub fn follow(
        &mut self,
        eye: Vec3,
        target: Vec3,
        index: u32,
        kernel: &mut dyn FnMut(&mut CommandList<'_>, &mut BedFrame<'_>),
    ) -> Accumulated {
        self.spec.eye = eye;
        self.spec.target = target;
        self.run_frame(index, 0, false, true, true, kernel);
        self.mean(1)
    }

    fn mean(&self, frames: u32) -> Accumulated {
        let n = frames as f32;
        Accumulated {
            mean: self
                .out
                .as_slice()
                .unwrap()
                .iter()
                .map(|p| p.map(|v| v / n))
                .collect(),
        }
    }

    /// The first material of the bed's model `model`, a mesh source.
    pub fn material(&self, model: &str) -> MaterialId {
        self.scenes
            .material(
                self.mount,
                AssetId::from_name(&MaterialName::index(0).entry(model)),
            )
            .unwrap_or_else(|e| panic!("material of {model}: {e}"))
    }

    /// Empties the material record of every model of the bed's pack but `placed`, so the scene may
    /// hold only what those show. Layers and coverage stay, which meshes are built with.
    pub fn keep_materials_of(&mut self, placed: &[&str]) {
        let name = |model: &&str| AssetId::from_name(&MaterialName::index(0).entry(model));
        let placed: Vec<AssetId> = placed.iter().map(name).collect();
        let archive = orr_pack::Archive::from_memory(Arc::clone(pack())).unwrap();
        let emptied: Vec<MaterialId> = archive
            .entries()
            .iter()
            .filter(|e| e.class == orr_pack::Class::Material as u16 && !placed.contains(&e.id))
            .map(|e| self.scenes.material(self.mount, e.id).unwrap())
            .collect();
        self.frame += 1;
        let list = [self.scene];
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        for id in emptied {
            f.materials().update(id, &MaterialGpu::zeroed()).unwrap();
        }
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
    }

    /// The orr_scene frame id of the last frame run.
    pub fn last_frame(&self) -> u64 {
        self.last_id
    }

    /// Sets the light of the test's slot `slot` from the next frame on: adds it to an empty
    /// slot, changes the one there or, for `None`, removes it.
    pub fn set_light(&mut self, slot: usize, light: Option<Light>) {
        self.light_writes.push((slot, light, None));
    }

    /// Adds `light` to the empty slot `slot` from the next frame on, at `id` (see
    /// [`super::add_light_at`]).
    pub fn add_light_at(&mut self, slot: usize, id: LightId, light: Light) {
        self.light_writes.push((slot, Some(light), Some(id)));
    }

    /// The scene id of the light in slot `slot`.
    pub fn light_id(&self, slot: usize) -> LightId {
        self.lights[slot].expect("a light in the slot")
    }

    /// The froxel volume's depth from the next frame on, m (`SceneRoot::near_range`).
    pub fn set_near_range(&mut self, near_range: f32) {
        self.scenes.set_near_range(self.scene, near_range).unwrap();
    }

    /// Sets medium proxy `id` from the next frame on.
    pub fn set_medium_proxy(&mut self, id: MediumProxyId, proxy: Option<MediumProxy>) {
        self.proxy_writes.push((id, proxy));
    }

    /// The bed's cooked volume `name`.
    pub fn volume(&self, name: &str) -> VolumeRef {
        self.scenes
            .volume(self.mount, AssetId::from_name(name))
            .unwrap_or_else(|e| panic!("volume {name}: {e}"))
    }

    /// Gives every frame from the next on the scene's hit table for `pipeline`'s groups in
    /// [`BedFrame::hits`]; `None` gives none.
    pub fn set_hit_pipeline(
        &mut self,
        pipeline: Option<(&'static RayPipeline, &'static HitGroups)>,
    ) {
        self.hit_pipeline = pipeline;
    }

    /// Runs `hook` at the scene compute point of every frame from the next on.
    pub fn set_scene_compute(&mut self, hook: SceneComputeHook) {
        self.scene_compute = Some(hook);
    }

    /// The bed view's lighting targets as the last frame left them.
    pub fn view(&self) -> &LightingView {
        &self.target
    }

    /// Whether later frames add the view's background layer to the accumulation instead of
    /// its radiance.
    pub fn accumulate_background_layer(&mut self, on: bool) {
        self.background_layer = on;
    }

    /// Sets how many seconds after the last each later frame comes for the scene pass; 0 until set,
    /// at which every frame updates the world cache.
    pub fn set_delta(&mut self, delta: f32) {
        self.delta = delta;
    }

    /// Renders later frames at pre-exposure `p`, as the output's meter would set it.
    pub fn set_pre_exposure(&mut self, p: f32) {
        self.pre_exposure = p;
        self.run_frame(0, 0, true, true, false, &mut |_, _| {});
    }

    /// Renders later frames with the texture level-of-detail bias `bias`, as an upscaler sets it.
    pub fn set_mip_bias(&mut self, bias: f32) {
        self.mip_bias = bias;
    }

    /// Renders the frames after the next at pre-exposure `p`, with no frame of its own, as the
    /// output's adapt moves it.
    pub fn move_pre_exposure(&mut self, p: f32) {
        self.pre_exposure = p;
    }

    /// Reads the guide targets of the last frame.
    pub fn guides(&self) -> GuideImages {
        let mut capture = Capture::new();
        let mut list = render().command_list().unwrap();
        list.barrier(
            Stages::ALL,
            Stages::COMPUTE | Stages::TRANSFER,
            Hazards::empty(),
        );
        capture.record(&mut list, &self.target);
        super::finish(list);
        capture.guides()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_frame(
        &mut self,
        index: u32,
        seed: u32,
        cut: bool,
        first: bool,
        last: bool,
        kernel: &mut dyn FnMut(&mut CommandList<'_>, &mut BedFrame<'_>),
    ) {
        let eye = self.spec.eye;
        self.frame += 1;
        self.roots.used = 0;
        let list = [self.scene];
        let mut f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let desc = ViewDesc {
            scene: self.scene,
            history: self.history,
            position: eye.as_dvec3(),
            rotation: look(eye, self.spec.target),
            projection: Projection {
                fov_y: self.spec.fov_y,
                near: NEAR,
            },
            lens: Lens::default(),
            render_extent: UVec2::from(EXTENT),
            output_extent: UVec2::from(EXTENT),
            jitter: Vec2::ZERO,
            camera_cut: cut,
            mip_bias: self.mip_bias,
            texture_filter: TextureFilter::Hardware,
            sample_index: index,
            seed,
        };
        if !self.light_writes.is_empty() || !self.proxy_writes.is_empty() {
            let mut w = f.scene(self.scene).unwrap();
            for (slot, l, at) in self.light_writes.drain(..) {
                if slot >= self.lights.len() {
                    self.lights.resize(slot + 1, None);
                }
                let held = &mut self.lights[slot];
                match (*held, l, at) {
                    (_, None, _) => {
                        if let Some(id) = held.take() {
                            w.remove_light(id).unwrap();
                        }
                    }
                    (Some(id), Some(l), None) => w.set_light(id, &l).unwrap(),
                    (None, Some(l), None) => *held = Some(w.add_light(&l).unwrap()),
                    (None, Some(l), Some(id)) => {
                        super::add_light_at(&mut w, id, &l);
                        *held = Some(id);
                    }
                    (Some(_), Some(_), Some(_)) => panic!("slot {slot} holds a light"),
                }
            }
            for (id, p) in self.proxy_writes.drain(..) {
                w.set_medium_proxy(id, p.as_ref()).unwrap();
            }
        }
        if self.scene_compute.is_some() || self.particles.is_some() {
            let (hook, particles) = (&mut self.scene_compute, &self.particles);
            let eye = [eye.x, eye.y, eye.z, 0.0];
            f.update_scenes(&mut |c| {
                if let Some(hook) = hook {
                    hook(c);
                }
                let Some(p) = particles else {
                    return;
                };
                let root = c
                    .put_root(&particle_quads::Root {
                        scene: c.root,
                        particles: p.list.gpu(),
                        eye,
                        color: p.color.unwrap_or([1.0; 4]),
                        producer: c.producer_entry(PARTICLES).unwrap(),
                        count: p.count,
                        per_cluster: p.per_cluster,
                        _pad: 0,
                    })
                    .unwrap();
                c.cmd
                    .dispatch(&p.emit, root, [p.count.div_ceil(64).max(1), 1, 1]);
            })
            .unwrap();
        }
        let view = if self.traced_primary {
            f.traced_view(&desc, &[], None, false).unwrap()
        } else {
            f.raster_view(&desc).unwrap()
        };
        let id = f.id();
        self.last_id = id;
        self.last_root = view.scene;
        let (list, scene_hits) = f.list_and_hits(self.scene).unwrap();
        let hits = self
            .hit_pipeline
            .map(|(p, g)| scene_hits.table(list, p, g).unwrap());
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.lighting
            .record(
                list,
                &ScenePass {
                    frame: id,
                    delta: self.delta,
                    scene: view.scene,
                    focus: eye.to_array(),
                    tables: view.light_tables,
                    features: view.features,
                },
            )
            .unwrap();
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        kernel(
            list,
            &mut BedFrame {
                index,
                seed,
                frame: id,
                view: &view,
                desc,
                lighting: &self.lighting,
                target: &mut self.target,
                arena: &mut self.arena,
                hits,
                scene_hits: &scene_hits,
                particles: self.particles.is_some(),
                roots: &mut self.roots,
            },
        );
        if let Some(p) = &self.particles {
            let lighting = self.target.particle_lighting(id);
            let radiance = self.target.radiance_storage();
            self.last_overlay = f
                .transparency(&view, radiance, &mut |pass| {
                    p.draw.record(pass, lighting).unwrap();
                })
                .unwrap()
                .map(|(_, overlay)| overlay);
        }
        let list = f.list().unwrap();
        list.barrier(
            Stages::COMPUTE | Stages::RAY,
            Stages::COMPUTE,
            Hazards::empty(),
        );
        let root = self.roots.put(&accumulate::Root {
            sum: self.sum.gpu(),
            radiance: if self.background_layer {
                self.target
                    .dof_background_index()
                    .expect("the frame traced no background layer")
            } else {
                self.target.radiance_index()
            },
            width: EXTENT[0],
            count: PIXELS as u32,
            first: u32::from(first),
            _pad0: 0,
            _pad1: 0,
        });
        list.dispatch(&self.accumulate, root, [PIXELS.div_ceil(64) as u32, 1, 1]);
        let root = self.roots.put(&exposure::Root {
            view: view.view,
            pre_exposure: self.pre_exposure,
            _pad: 0,
        });
        list.dispatch(&self.exposure, root, [1, 1, 1]);
        if last {
            list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
            list.copy(
                self.out.gpu().cast(),
                self.sum.gpu().cast(),
                PIXELS * size_of::<[f32; 4]>() as u64,
            );
            list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        }
        let point = f.end(&[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        let stats = self.lighting.stats(id).unwrap();
        assert_eq!(
            stats.photon_overflows, 0,
            "the frame before {id} filled a reference photon map"
        );
    }
}

/// The flat-color stand-in for a lighting kernel (`flat_color.slang`): each pixel's base
/// color, or `sky` where nothing was drawn, times a uniform draw in [0, 2). Alpha is 1 where
/// a surface was drawn and 0 for sky.
pub struct FlatColor {
    pipeline: ComputePipeline,
    pub sky: [f32; 3],
}

impl FlatColor {
    pub fn new(sky: [f32; 3]) -> Self {
        Self {
            pipeline: pipeline(&flat_color::MODULE, "main"),
            sky,
        }
    }

    pub fn record(&self, list: &mut CommandList<'_>, f: &mut BedFrame<'_>) {
        let root = f.put(&flat_color::Root {
            view: f.view.view,
            gbuffer: f.view.gbuffer,
            radiance: f.target.radiance_storage(),
            sky: [self.sky[0], self.sky[1], self.sky[2], 0.0],
            frame: f.index,
            seed: f.seed,
            _pad0: 0,
        });
        list.dispatch(
            &self.pipeline,
            root,
            [EXTENT[0].div_ceil(8), EXTENT[1].div_ceil(8), 1],
        );
    }
}

/// Settings of the reference integrator with `max_bounces`.
pub fn reference(max_bounces: u32) -> ViewLighting {
    ViewLighting {
        max_bounces,
        reference: Some(ReferenceSettings::default()),
        ..ViewLighting::default()
    }
}

/// Luminance of a pixel of linear Rec.2020 radiance.
pub fn luminance(p: &[f32; 4]) -> f64 {
    orr_color::luminance(DVec3::new(p[0].into(), p[1].into(), p[2].into()))
}

/// Mean rgb over the pixels that pass `keep`.
pub fn mean_where(a: &Accumulated, keep: impl Fn(&[f32; 4]) -> bool) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    let mut n = 0.0;
    for p in a.mean.iter().filter(|p| keep(p)) {
        for c in 0..3 {
            sum[c] += f64::from(p[c]);
        }
        n += 1.0;
    }
    assert!(n > 0.0, "no pixels selected");
    sum.map(|s| s / n)
}

/// Mean rgb over the pixels a surface or layer was drawn on.
pub fn surface_mean(a: &Accumulated) -> [f64; 3] {
    mean_where(a, |p| p[3] > 0.5)
}

/// The mean of the image's bottom 16 rows: the floor in front of the eye.
pub fn floor_mean(a: &Accumulated) -> [f64; 3] {
    let [w, h] = EXTENT;
    let rows = &a.mean[((h - 16) * w) as usize..];
    let mut sum = [0.0f64; 3];
    for p in rows {
        for c in 0..3 {
            sum[c] += f64::from(p[c]);
        }
    }
    sum.map(|s| s / rows.len() as f64)
}

/// Mean rgb over the whole image.
pub fn image_mean(a: &Accumulated) -> [f64; 3] {
    mean_where(a, |_| true)
}

/// Asserts each channel of `a` is within `tolerance` of `b`'s, relative to `b`.
pub fn assert_close(what: &str, a: [f64; 3], b: [f64; 3], tolerance: f64) {
    for c in 0..3 {
        let e = (a[c] - b[c]).abs() / b[c].abs().max(1e-12);
        assert!(e <= tolerance, "{what}: channel {c} {a:?} against {b:?}");
    }
}

/// The alpha quad scene with `model` for its quad.
pub fn quad_scene(model: &'static str) -> Spec {
    let mut spec = Analytic::AlphaQuad.spec();
    spec.copies[1].model = model;
    spec
}

/// Pixels a side of the blocks [`assert_within_noise`] averages.
const NOISE_BLOCK: u32 = 8;

/// How far above the seed-to-seed difference [`assert_within_noise`] lets a block difference
/// sit. Over 48 seeds correct images reach 1.25 of it with linked coverage and 0.86 with
/// micromaps; coverage wrong only in the shadow it casts starts at 2.0.
const BLOCK_MARGIN: f64 = 1.6;

/// The difference in mean luminance of `a` and `b` over each [`NOISE_BLOCK`] pixel block.
fn block_differences(a: &Accumulated, b: &Accumulated) -> Vec<f64> {
    let half = NOISE_BLOCK / 2;
    let [columns, rows] = EXTENT.map(|e| e / NOISE_BLOCK);
    let block = |image: &Accumulated, at| orr_color::luminance(DVec3::from(image.around(at, half)));
    (0..columns * rows)
        .map(|i| {
            let at = (UVec2::new(i % columns, i / columns) * NOISE_BLOCK + half).as_vec2();
            block(a, at) - block(b, at)
        })
        .collect()
}

/// Rms over [`NOISE_BLOCK`] pixel blocks of the difference in mean luminance of `a` and `b`.
fn block_difference(a: &Accumulated, b: &Accumulated) -> f64 {
    let d = block_differences(a, b);
    (d.iter().map(|d| d * d).sum::<f64>() / d.len() as f64).sqrt()
}

/// The largest difference in mean luminance of `a` and `b` over a [`NOISE_BLOCK`] pixel block.
fn block_max_difference(a: &Accumulated, b: &Accumulated) -> f64 {
    block_differences(a, b)
        .iter()
        .fold(0.0, |m: f64, d| m.max(d.abs()))
}

/// Runs frames of no view until each of `beds` has begun as many as the others. A mount takes as
/// many frames as its loads need, which changes from run to run, and the light tiles follow the
/// scene's frame id: beds that go on from the same one draw the same tiles.
pub fn line_up(beds: &mut [Bed]) {
    let frames = beds.iter().map(|bed| bed.frame).max().unwrap();
    for bed in beds {
        while bed.frame < frames {
            bed.write(|_| {});
        }
    }
}

/// Asserts `a` shows what `b` shows up to sampling noise, where `a` has `b`'s seed and `noise`
/// is `b`'s scene at another seed. Images of separate beds whose light tiles draw an environment,
/// local lights or emitters need the beds lined up first ([`line_up`]). Block means catch a wrong
/// shadow, too small a share of the image to lift FLIP clear of the noise; FLIP, at up to
/// `flip_margin` times its value for `noise` and an exposure putting `b`'s mean at 0.18, catches
/// detail finer than a block.
pub fn assert_within_noise(
    what: &str,
    a: &Accumulated,
    b: &Accumulated,
    noise: &Accumulated,
    flip_margin: f32,
) {
    let mean = b.mean.iter().map(luminance).sum::<f64>() / b.mean.len() as f64;
    let exposure = (0.18 / mean) as f32;
    let (e, floor) = (a.flip(b, exposure).mean, noise.flip(b, exposure).mean);
    assert!(
        e <= flip_margin * floor,
        "{what}: FLIP {e}, {floor} between seeds"
    );
    assert_blocks_within_noise(what, a, b, noise);
}

/// What [`assert_within_noise`] asserts of the block means.
fn assert_blocks_within_noise(what: &str, a: &Accumulated, b: &Accumulated, noise: &Accumulated) {
    let (e, floor) = (block_difference(a, b), block_difference(noise, b));
    assert!(floor > 0.0, "{what}: no difference between seeds");
    assert!(
        e <= BLOCK_MARGIN * floor,
        "{what}: block difference {e}, {floor} between seeds"
    );
}

/// `frames` frames of `paths` on `bed` from seed `seed`.
pub fn render_paths(bed: &mut Bed, paths: &Paths, frames: u32, seed: u32) -> Accumulated {
    bed.traced_primary = paths.settings.traced_primary;
    bed.accumulate(frames, seed, &mut |list, f| paths.record(list, f))
}

/// A copy of `model` turned by `linear` at `at`.
fn item_at(model: &'static str, linear: Mat3, at: Vec3) -> Item {
    Item { model, linear, at }
}

/// The glass scene named `what`: `slabs`, `frosted`, `frosted edge`, `lens`, `pane`, `prism`,
/// `water` or `milk`.
pub fn glass_scene(what: &str) -> Spec {
    let lit = |copies: Vec<Item>, lights: Vec<Light>, eye: Vec3, target: Vec3| Spec {
        copies: [vec![item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)], copies].concat(),
        lights,
        environment: Some(SKY),
        eye,
        target,
        fov_y: 0.8,
        focus: None,
    };
    match what {
        "slabs" => lit(
            vec![
                item_at(GLASS_SLAB, Mat3::IDENTITY, Vec3::new(-0.5, 0.5, 0.0)),
                item_at(TINTED_SLAB, Mat3::IDENTITY, Vec3::new(0.9, 0.4, -0.6)),
            ],
            Vec::new(),
            Vec3::new(0.0, 2.0, 3.5),
            Vec3::new(0.0, 0.4, 0.0),
        ),
        "frosted" => lit(
            vec![item_at(
                ROUGH_SLAB,
                Mat3::IDENTITY,
                Vec3::new(0.0, 0.5, 0.0),
            )],
            Vec::new(),
            Vec3::new(0.0, 2.0, 3.5),
            Vec3::new(0.0, 0.4, 0.0),
        ),
        // The slab's edge up close, so it blurs what shows by many pixels. The floor lies inside the
        // slab, whose glass dims the light on it.
        "frosted edge" => Spec {
            fov_y: 0.04,
            ..lit(
                vec![item_at(
                    ROUGH_SLAB,
                    Mat3::IDENTITY,
                    Vec3::new(0.0, 0.1, 0.0),
                )],
                Vec::new(),
                Vec3::new(0.8, 2.0, 3.5),
                Vec3::new(0.8, 0.1 + 0.5 * SLAB_THICKNESS, 0.0),
            )
        },
        "lens" => lit(
            vec![item_at(
                GLASS_SPHERE,
                Mat3::IDENTITY,
                Vec3::new(0.0, 1.5, 0.0),
            )],
            vec![Light::Directional(SUN)],
            Vec3::new(0.0, 3.0, 4.5),
            Vec3::new(0.0, 0.5, 0.0),
        ),
        "pane" => lit(
            vec![
                item_at(MASKED_PANE, Mat3::IDENTITY, Vec3::new(0.0, 1.1, 0.0)),
                item_at(MASKED_PANE, Mat3::IDENTITY, Vec3::new(0.0, 1.1, 0.3)),
            ],
            vec![Light::Directional(SUN)],
            Vec3::new(0.5, 1.5, 3.5),
            Vec3::new(0.0, 0.9, 0.0),
        ),
        "prism" => lit(
            vec![item_at(
                DISPERSIVE_SPHERE,
                Mat3::IDENTITY,
                Vec3::new(0.0, 1.0, 0.0),
            )],
            Vec::new(),
            Vec3::new(0.0, 2.0, 4.0),
            Vec3::new(0.0, 0.8, 0.0),
        ),
        // The water box widened to 24 m, its top 4 m up.
        "water" => lit(
            vec![
                item_at(
                    WATER_BOX,
                    Mat3::from_diagonal(Vec3::new(4.0, 1.0, 4.0)),
                    Vec3::new(0.0, 1.99, 0.0),
                ),
                item_at(TINTED_SLAB, Mat3::IDENTITY, Vec3::new(0.0, 0.6, 0.0)),
            ],
            Vec::new(),
            Vec3::new(0.0, 1.5, 2.0),
            Vec3::ZERO,
        ),
        // Scattering interiors: scatters in them, and walks where they scatter densely.
        "milk" => lit(
            vec![
                item_at(MILKY_SLAB, Mat3::IDENTITY, Vec3::new(0.0, 0.5, 0.0)),
                item_at(CLOUD_SPHERE, Mat3::IDENTITY, Vec3::new(0.5, 2.3, -0.5)),
            ],
            Vec::new(),
            Vec3::new(0.0, 3.0, 6.0),
            Vec3::new(0.0, 1.0, 0.0),
        ),
        _ => panic!("no glass scene {what}"),
    }
}

/// A floor under six stacked emissive particles.
pub fn particle_bed() -> Bed {
    let mut bed = Bed::with(Spec {
        copies: vec![item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: Some(SKY.map(|c| c / 2000.0)),
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    });
    let stack: Vec<Particle> = (0..6)
        .map(|k| Particle {
            center: Vec3::new(0.1 * k as f32, 0.5 + 0.12 * k as f32, -1.0),
            size: 0.6,
        })
        .collect();
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [40.0, 30.0, 20.0],
        opacity: 0.4,
        anisotropy: 0.0,
    };
    bed.set_particles(&stack, look, Opacity::Particle);
    bed
}

/// A floor under three emissive points of a particle entry.
pub fn point_bed() -> Bed {
    let mut bed = Bed::with(Spec {
        copies: vec![item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: Some(SKY.map(|c| c / 2000.0)),
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    });
    let points: Vec<Particle> = (0..3)
        .map(|k| Particle {
            center: Vec3::new(0.5 * k as f32 - 0.5, 0.5, -1.0),
            size: 0.2,
        })
        .collect();
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [400.0, 300.0, 200.0],
        opacity: 0.4,
        anisotropy: 0.0,
    };
    bed.set_points(&points, look, None);
    bed
}

/// Solid splats over a floor of white, which they light.
pub fn splat_bed() -> Bed {
    let mut bed = Bed::with(Spec {
        copies: vec![item_at(WHITE_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: Some(SKY.map(|c| c / 2000.0)),
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    });
    let mut field = Splats::new(0, false);
    for x in [-0.5, 0.0, 0.5] {
        let splat = Splat {
            position: [x, 0.5, -1.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [0.15; 3],
            opacity: 0.9,
            color: [1.0, 0.8, 0.6],
        };
        field.push(&splat, &[]);
    }
    bed.set_splats(&field, Affine3::IDENTITY, 400.0);
    bed
}

/// A sphere and a rect light over a glossy floor.
pub fn light_bed() -> Bed {
    Bed::with(Spec {
        copies: vec![item_at(GLOSSY_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![
            Light::Sphere {
                position: DVec3::new(-0.6, 1.2, -0.5),
                radius: 0.15,
                intensity: Vec3::splat(40.0),
                shaping: None,
                shadows: true,
            },
            Light::Rect {
                center: DVec3::new(0.6, 1.2, -0.5),
                edge_x: Vec3::new(0.4, 0.0, 0.0),
                edge_y: Vec3::new(0.0, 0.0, 0.3),
                luminance: Vec3::splat(200.0),
                shaping: None,
                shadows: true,
            },
        ],
        environment: None,
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    })
}

/// A white floor lit by `light` 6 m above it, with `occluded` a sphere of 0.5 m 1.5 m below the
/// light in its way, which the view does not see.
pub fn occluded_light_spec(light: Light, occluded: bool) -> Spec {
    let mut copies = vec![item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)];
    if occluded {
        copies.push(item_at(
            WHITE_SPHERE,
            Mat3::from_diagonal(Vec3::splat(0.5)),
            Vec3::new(0.0, 4.5, 0.0),
        ));
    }
    Spec {
        copies,
        lights: vec![light],
        environment: None,
        ..Analytic::SunAndGround.spec()
    }
}

/// [`occluded_light_spec`]'s occluded floor under a sphere light that surfaces cast no shadow
/// from.
pub fn unshadowed_bed() -> Bed {
    Bed::with(occluded_light_spec(
        Light::Sphere {
            position: DVec3::new(0.0, 6.0, 0.0),
            radius: 0.05,
            intensity: Vec3::splat(400.0),
            shaping: None,
            shadows: false,
        },
        true,
    ))
}

/// [`occluded_light_spec`]'s open floor under a sphere light aimed straight down, its cone 30
/// degrees, half of it soft, with focus.
pub fn shaped_bed() -> Bed {
    Bed::with(occluded_light_spec(
        Light::Sphere {
            position: DVec3::new(0.0, 6.0, 0.0),
            radius: 0.05,
            intensity: Vec3::splat(400.0),
            shaping: Some(orr_scene::Shaping {
                axis: -Vec3::Y,
                cone_angle: 30f32.to_radians(),
                cone_softness: 0.5,
                focus: 2.0,
                focus_tint: Vec3::splat(0.25),
            }),
            shadows: true,
        },
        false,
    ))
}

/// The sun through a smoke plume's medium proxy.
pub fn plume_bed() -> Bed {
    let mut bed = Bed::new(Analytic::SunAndGround);
    let v = bed.volume(PLUME);
    bed.set_medium_proxy(
        MediumProxyId(0),
        Some(MediumProxy {
            position: DVec3::new(1.2, 0.0, -0.5),
            rotation: Quat::from_rotation_y(0.4),
            scale: 1.25,
            density: v.density(v.grid("density").unwrap()),
            extinction: Vec3::new(1.6, 1.2, 0.9),
            albedo: Vec3::splat(0.9),
            anisotropy: 0.5,
        }),
    );
    bed
}

/// [`COPIED_CUBES`] on the floor under the sun and a sky.
pub fn cubes_spec() -> Spec {
    Spec {
        copies: vec![
            item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            item_at(COPIED_CUBES, Mat3::from_rotation_y(0.4), Vec3::ZERO),
        ],
        lights: vec![Light::Directional(SUN)],
        environment: Some(SKY),
        eye: Vec3::new(0.0, 2.0, 3.0),
        target: Vec3::new(0.0, 0.1, 0.0),
        fov_y: 0.8,
        focus: None,
    }
}

/// A tinted slab over the floor under the sun, whose shadow the sun's light through both faces
/// fills; with `emitter`, under a sky too, beside an emitter with a coat and fuzz.
pub fn slab_spec(emitter: bool) -> Spec {
    let mut copies = vec![
        item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
        item_at(TINTED_SLAB, Mat3::IDENTITY, Vec3::new(0.0, 0.8, 0.0)),
    ];
    if emitter {
        copies.push(item_at(
            COATED_EMITTER,
            Mat3::from_rotation_x(-0.6),
            Vec3::new(-1.4, 0.9, -0.4),
        ));
    }
    Spec {
        copies,
        lights: vec![Light::Directional(SUN)],
        environment: emitter.then_some(SKY),
        eye: Vec3::new(0.0, 2.0, 3.5),
        target: Vec3::new(0.0, 0.4, 0.0),
        fov_y: 0.8,
        focus: None,
    }
}

/// [`slab_spec`] without its emitter, whose slab a producer entry shows: the same box of
/// the slab's material, at the same place.
pub fn producer_slab_bed() -> Bed {
    let mut spec = slab_spec(false);
    spec.copies.retain(|c| c.model != TINTED_SLAB);
    let mut bed = Bed::with(spec);
    let slab = bed.material(TINTED_SLAB);
    bed.set_producer_slab(
        Vec3::new(0.0, 0.8, 0.0),
        Vec3::new(0.8, SLAB_THICKNESS * 0.5, 0.5),
        slab,
    );
    bed
}

/// Code a path pipeline holds only behind bits of `specialize.slang`, and a scene whose paths run
/// it.
pub struct Gate<'a> {
    pub what: &'static str,
    /// Per source whose pipeline runs the code: the source's bit with the gate's bits
    /// (`path_may2`'s in the second word).
    pub held: &'a [u128],
    /// Bits no pipeline holds, as nothing in the scene needs them.
    pub ruled_out: u128,
    pub bed: &'a dyn Fn() -> Bed,
    /// What the scene and its paths take before its frames, and what those must outlive.
    pub setup: &'a dyn Fn(&mut Bed, &mut Paths) -> Box<dyn Any>,
    pub settings: ViewLighting,
}

/// `gate`'s scene renders through the pipelines of `kernels` made for exactly what it and its
/// settings may meet as through the ones that may meet everything, and every pipeline each of the
/// gate's sources ran holds the gate's bits, but for manifold walks, which one of them holds. The
/// two sets of shaders are compiled apart and need not round alike: a draw that falls near a
/// threshold can tip the other way and send its path elsewhere, so the two images at one seed agree
/// up to sampling noise, not pixel for pixel. A feature a mask left out changes every pixel it
/// lights, a bias that lifts the images' block means past the noise between two seeds of the
/// general pipeline. Paths with a frosted-glass guide agree in its term alike, which the image
/// holds none of.
pub fn assert_gate(kernels: &KernelSet, gate: &Gate<'_>) {
    let mut beds = [(gate.bed)(), (gate.bed)()];
    line_up(&mut beds);
    let (mut images, mut frost_terms) = (Vec::new(), Vec::new());
    for (bed, specialize) in beds.iter_mut().zip([false, true]) {
        let mut paths = Paths::new(kernels, gate.settings);
        paths.specialize = specialize;
        let _kept = (gate.setup)(bed, &mut paths);
        let seeds: &[u32] = if specialize { &[1] } else { &[1, 2] };
        for &seed in seeds {
            images.push(render_paths(bed, &paths, 4, seed));
            frost_terms.extend(frost_term(bed, &paths, 32, 100 * seed));
        }
    }
    let ran = beds[1].view().paths_ran().expect("the paths ran");
    assert!(
        ran.ran.iter().all(|may| may & gate.ruled_out == 0),
        "{}: the pipelines {:#x?} hold bits of {:#x}",
        gate.what,
        ran.ran,
        gate.ruled_out,
    );
    let manifolds = u128::from(orr_scene::path_may2::MAY2_MANIFOLDS) << 32;
    for &held in gate.held {
        let source = held & u128::from(MAY_VIEW | MAY_BACKGROUND | MAY_UPDATE | MAY_PHOTON);
        let of_source: Vec<u128> = ran
            .ran
            .iter()
            .copied()
            .filter(|m| m & source != 0)
            .collect();
        assert!(
            of_source.iter().any(|may| may & held == held)
                && of_source
                    .iter()
                    .all(|may| may & held | manifolds == held | manifolds),
            "{}: the pipelines {of_source:#x?} of source {source:#x} lack bits of {held:#x}",
            gate.what,
        );
    }
    let [general, noise, specialized] = &images[..] else {
        unreachable!("three images")
    };
    assert_within_noise(gate.what, specialized, general, noise, 1.25);
    // A feature that lights a few blocks, such as a shadow, moves the blocks' rms too little to
    // stand out: no block may lie farther from the general image than the farthest does between
    // its seeds.
    let (far, floor) = (
        block_max_difference(specialized, general),
        block_max_difference(noise, general),
    );
    assert!(
        far <= BLOCK_MARGIN * floor,
        "{}: a block {far} from the general pipeline's, {floor} at most between seeds",
        gate.what
    );
    if let [general, noise, specialized] = &frost_terms[..] {
        let what = format!("{}: frosted-glass term", gate.what);
        assert_blocks_within_noise(&what, specialized, general, noise);
    }
}

/// The mean over `frames` frames of `paths` on `bed` from seed `seed` of the depth-of-field guide
/// they add the frosted-glass term into, where they have one.
fn frost_term(bed: &mut Bed, paths: &Paths, frames: u32, seed: u32) -> Option<Accumulated> {
    let guide = paths.frost_guide.as_ref()?;
    let mut mean = vec![[0.0f32; 4]; PIXELS as usize];
    for frame in 0..frames {
        render_paths(bed, paths, 1, seed + frame);
        for (sum, v) in mean.iter_mut().zip(guide.read()) {
            *sum = sum.map(|s| s + v / frames as f32);
        }
    }
    Some(Accumulated { mean })
}

/// Real-time frames redraw the light tiles, so runs differ by their noise: `b`'s frames at `a`'s
/// seed sit as close to `a`'s as `a`'s frames at another seed do. The world cache settles over
/// `a`'s frames first.
pub fn assert_renders_within_noise(what: &str, bed: &mut Bed, a: &Paths, b: &Paths) {
    render_paths(bed, a, 32, 3);
    let of_b = render_paths(bed, b, 32, 1);
    let same_seed = render_paths(bed, a, 32, 1);
    let noise = render_paths(bed, a, 32, 2);
    assert_within_noise(what, &of_b, &same_seed, &noise, 1.25);
}

/// [`assert_renders_within_noise`], and the two means agree over frames that alternate, which
/// see the world cache alike. The cache carries light from frame to frame, so a frame's mean
/// leans on the last ones': the test takes the means of runs of frames, which lean on each
/// other little enough to count as independent.
pub fn assert_renders_alike(what: &str, bed: &mut Bed, a: &Paths, b: &Paths) {
    const RUN: usize = 8;
    const RUNS: usize = 12;
    assert_renders_within_noise(what, bed, a, b);
    let (mut of_a, mut of_b) = (Vec::new(), Vec::new());
    for k in 0..(RUN * RUNS) as u32 {
        of_a.push(image_mean(&render_paths(bed, a, 1, 4 + k))[1]);
        of_b.push(image_mean(&render_paths(bed, b, 1, 4 + k))[1]);
    }
    let runs = |frames: &[f64]| -> Vec<f64> {
        frames
            .chunks(RUN)
            .map(|run| run.iter().sum::<f64>() / RUN as f64)
            .collect()
    };
    super::welch::assert_same_mean(what, &runs(&of_b), &runs(&of_a));
}

/// A real-time view's frames against the converged reference of the same scene: the image's
/// mean luminance and each 16 px block's, past the blocks darker than `floor` of the image mean,
/// within relative `tolerance`.
#[derive(Clone, Copy, Debug)]
pub struct Converges {
    pub image: f64,
    pub block: f64,
    pub floor: f64,
}

/// How far a real-time view's frames lie from the reference's: the world cache that real-time
/// paths end in after a diffuse bounce holds each cell's mean light, which leans on the cell's
/// brighter or darker parts. Measured at most 0.6% of the image and 3.2% of a block, the
/// alpha-tested quad's, over the scenes that take it: this is about twice that.
pub const CONVERGES: Converges = Converges {
    image: 0.015,
    block: 0.065,
    floor: 0.1,
};

/// Pixels a side of the blocks [`assert_converges`] compares.
const CONVERGE_BLOCK: u32 = 16;

/// The mean luminance of each [`CONVERGE_BLOCK`] pixel block of `a`, by rows.
fn block_means(a: &Accumulated) -> Vec<f64> {
    let [columns, rows] = EXTENT.map(|e| e / CONVERGE_BLOCK);
    let half = CONVERGE_BLOCK / 2;
    (0..columns * rows)
        .map(|i| {
            let at = (UVec2::new(i % columns, i / columns) * CONVERGE_BLOCK + half).as_vec2();
            orr_color::luminance(DVec3::from(a.around(at, half)))
        })
        .collect()
}

/// `real_time`'s frames on `bed`, after `real_time` has run long enough for the world cache to
/// settle, against `truth`, the reference's converged render of the same scene: the two estimate
/// the same light, the real-time one up to the bias of the world cache it ends paths in, which
/// `tolerance` holds.
pub fn assert_converges(
    what: &str,
    bed: &mut Bed,
    real_time: &Paths,
    truth: &Accumulated,
    tolerance: Converges,
) {
    render_paths(bed, real_time, 64, 3);
    let got = render_paths(bed, real_time, 256, 5);
    assert_blocks_agree(what, &got, truth, tolerance);
}

/// Asserts the mean luminance of `got` and of each of its blocks lie within `tolerance` of
/// `want`'s.
pub fn assert_blocks_agree(
    what: &str,
    got: &Accumulated,
    want: &Accumulated,
    tolerance: Converges,
) {
    let mean = |a: &Accumulated| a.mean.iter().map(luminance).sum::<f64>() / a.mean.len() as f64;
    let (image, mean) = (mean(got), mean(want));
    let worst = block_means(got)
        .into_iter()
        .zip(block_means(want))
        .filter(|&(_, w)| w > tolerance.floor * mean)
        .map(|(g, w)| (g / w - 1.0).abs())
        .fold(0.0, f64::max);
    let report = format!("{what}: image {image} against {mean}, and at worst a block {worst} off");
    assert!(mean > 0.0, "{report}");
    assert!(
        (image / mean - 1.0).abs() <= tolerance.image && worst <= tolerance.block,
        "{report}, beyond {tolerance:?}"
    );
}

/// orr_lighting's view dispatch and guide resolve recording into bed frames with
/// `settings`.
pub struct Paths {
    kernels: &'static LightingKernels,
    /// Where the kernels compile the path pipelines a frame first asks for.
    loading: &'static orr_scene::Loading,
    pub settings: ViewLighting,
    /// Frames run the pipelines made for each scene, as a view's default is, in place of
    /// `settings.specialize`: set from `ORR_TEST_SPECIALIZED`. The beds' scenes are many and
    /// small, so one set of pipelines runs them all without it.
    pub specialize: bool,
    /// The background layer request of every frame.
    pub dof_background: Option<DofBackgroundPass>,
    /// The depth-of-field guide every frame adds the frosted-glass term into.
    pub frost_guide: Option<FrostGuide>,
    /// [`ViewPass::glow`] of every frame.
    pub glow: Option<GlowRange>,
    /// Every frame keeps the view's front layer, which [`Self::overlay_front`] reads.
    pub overlay_front: bool,
    /// The kernels read a G-buffer without layer tiles, so the layer guides trace
    /// every tile, as a full-screen dispatch does.
    pub every_tile: bool,
}

/// Threads that compile a bed's pipelines at once: half the machine's, as each holds a pipeline's
/// code and what the driver makes of it.
fn compile_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().div_ceil(2))
}

impl Paths {
    /// The paths of `kernels` with `settings`. The kernels of a set compile once per process, on
    /// threads of their own, and stay: under the validation layer each compile takes minutes. One
    /// set compiles at a time, as each takes gigabytes.
    pub fn new(kernels: &KernelSet, settings: ViewLighting) -> Self {
        type Key = Vec<usize>;
        type Compiled = (LightingKernels, Arc<orr_scene::Loading>);
        static COMPILED: Mutex<Vec<(Key, &'static OnceLock<Compiled>)>> = Mutex::new(Vec::new());
        static COMPILING: Mutex<()> = Mutex::new(());
        let key: Key = kernels
            .modules
            .iter()
            .map(|m| ptr::from_ref(*m).addr())
            .collect();
        let mut compiled = COMPILED.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = match compiled.iter().find(|(k, _)| *k == key) {
            Some((_, slot)) => *slot,
            None => {
                let slot: &'static OnceLock<_> = Box::leak(Box::default());
                compiled.push((key, slot));
                slot
            }
        };
        drop(compiled);
        let (kernels, loading) = slot.get_or_init(|| {
            let _compiling = COMPILING.lock().unwrap_or_else(PoisonError::into_inner);
            let tables = BsdfTables::new(device()).unwrap();
            let kernels: &'static KernelSet = Box::leak(Box::new(*kernels));
            let loading = Arc::new(orr_scene::testing::loading());
            let jobs = LightingKernels::spawn(device(), kernels, &tables, &loading);
            std::thread::scope(|threads| {
                for _ in 1..compile_threads() {
                    threads.spawn(|| while loading.run_one() {});
                }
                jobs.wait(&loading);
            });
            let kernels = jobs.finish().unwrap();
            // Every path pipeline compiles here, before any frame, so the beds' frames run
            // the stages and kernels a view runs once its compiles have finished.
            kernels.compile_rest();
            std::thread::scope(|threads| {
                for _ in 0..compile_threads() {
                    threads.spawn(|| while loading.run_one() {});
                }
            });
            (kernels, loading)
        });
        Self {
            kernels,
            loading,
            settings,
            specialize: std::env::var_os("ORR_TEST_SPECIALIZED").is_some(),
            dof_background: None,
            frost_guide: None,
            glow: None,
            overlay_front: false,
            every_tile: false,
        }
    }

    /// Starts the view's frame, then records the froxel passes, the view's paths, media apply,
    /// the guide resolve and, with a frost guide, the frosted-glass term.
    pub fn record(&self, list: &mut CommandList<'_>, f: &mut BedFrame<'_>) {
        let pass = self.view_pass(f);
        self.record_into(list, f, &pass, None);
    }

    /// As [`Self::record`], into `spare` instead of the frame's view.
    pub fn record_on(
        &self,
        list: &mut CommandList<'_>,
        f: &mut BedFrame<'_>,
        spare: &mut SpareView,
    ) {
        let pass = self.view_pass(f);
        self.record_into(list, f, &pass, Some(spare));
    }

    fn view_pass(&self, f: &mut BedFrame<'_>) -> ViewPass {
        let mut pass = ViewPass {
            dof_background: self.dof_background,
            frosted_glass: self.frost_guide.is_some(),
            glow: self.glow,
            overlay_front: self.overlay_front,
            ..f.pass()
        };
        if self.every_tile {
            let mut g = f.view.targets;
            g.layer_tiles = GpuPtr::NULL;
            pass.gbuffer = f.put(&g);
        }
        pass
    }

    fn record_into(
        &self,
        list: &mut CommandList<'_>,
        f: &mut BedFrame<'_>,
        pass: &ViewPass,
        spare: Option<&mut SpareView>,
    ) {
        let settings = &ViewLighting {
            specialize: self.specialize,
            ..self.settings
        };
        let reference = settings.reference.is_some();
        let target = match spare {
            Some(s) => {
                lay_out(&mut s.arena, &mut s.view, list, reference);
                &mut s.view
            }
            None => {
                f.lay_out(list, reference);
                &mut *f.target
            }
        };
        let lighting = f.lighting;
        target.begin(lighting, &f.desc);
        let needs = PathNeeds {
            features: pass.scene_features,
            frosted_glass: pass.frosted_glass,
            dof_background: pass.dof_background.is_some(),
            particle_lighting: pass.particle_lighting,
        };
        // A bed that runs specialized takes the pipelines made for exactly its scene.
        let waits = settings.specialize
            || !self
                .kernels
                .prepare_paths(lighting, needs, settings)
                .unwrap();
        // The pipelines these paths first ask for compile on threads of their own, which go on
        // with the compiles other beds wait for after this one's are ready: the frame records
        // once they return, with its own pipelines held for it until then.
        let _waited = waits.then(|| {
            std::thread::scope(|threads| {
                for _ in 1..compile_threads() {
                    threads.spawn(|| while self.loading.run_one_at(Urgency::Useful) {});
                }
                self.kernels.wait_paths(lighting, needs, settings).unwrap()
            })
        });
        self.kernels
            .record_media(list, lighting, target, pass, settings, f.scene_hits)
            .unwrap();
        self.kernels
            .record_paths(list, lighting, target, pass, settings, f.scene_hits)
            .unwrap();
        // A frame that waited for its pipelines runs the ones made for exactly what it asked.
        if let Some(ran) = target.paths_ran().filter(|_| settings.specialize) {
            assert!(ran.exact(), "paths ran pipelines that hold more: {ran:x?}");
        }
        let paths = Stages::COMPUTE | Stages::RAY;
        list.barrier(paths, Stages::COMPUTE, Hazards::empty());
        self.kernels
            .record_media_apply(list, lighting, target, pass, settings)
            .unwrap();
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        self.kernels
            .record_guides(list, target, pass, settings)
            .unwrap();
        if let Some(g) = &self.frost_guide {
            g.fill(list);
            self.kernels
                .record_frosted_glass(list, target, pass, g.store);
        }
    }

    /// Resolves the front layer of `bed`'s last frame and reads it: depth, motion and weight per
    /// pixel, in rows of [`EXTENT`] top to bottom.
    pub fn overlay_front(&self, bed: &mut Bed) -> OverlayFrontLayer {
        let overlay = bed.last_overlay;
        let mut list = render().command_list().unwrap();
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        self.kernels
            .record_overlay_front(&mut list, &mut bed.target, overlay, GpuPtr::NULL);
        let view = bed.view();
        let depth = view.overlay_depth().expect("the frame kept no front layer");
        let motion = view
            .overlay_motion()
            .expect("the frame kept no front layer");
        let weight = view
            .overlay_weight()
            .expect("the frame kept no front layer");
        let depth_out = super::readback::<f32>(PIXELS, "overlay depth readback");
        let motion_out = super::readback::<[u16; 2]>(PIXELS, "overlay motion readback");
        let weight_out = super::readback::<u16>(PIXELS, "overlay weight readback");
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        list.copy_from_texture(
            weight_out.gpu().cast(),
            weight,
            &TextureRegion::whole_mip(weight.desc(), 0),
        );
        list.copy_from_texture(
            depth_out.gpu().cast(),
            depth,
            &TextureRegion::whole_mip(depth.desc(), 0),
        );
        list.copy_from_texture(
            motion_out.gpu().cast(),
            motion,
            &TextureRegion::whole_mip(motion.desc(), 0),
        );
        super::finish(list);
        let half = |b: u16| half::f16::from_bits(b).to_f32();
        OverlayFrontLayer {
            depth: depth_out.as_slice().unwrap().to_vec(),
            motion: motion_out
                .as_slice()
                .unwrap()
                .iter()
                .map(|m| m.map(half))
                .collect(),
            weight: weight_out
                .as_slice()
                .unwrap()
                .iter()
                .map(|w| half(*w))
                .collect(),
        }
    }
}

/// A view's front layer per pixel.
pub struct OverlayFrontLayer {
    pub depth: Vec<f32>,
    pub motion: Vec<[f32; 2]>,
    pub weight: Vec<f32>,
}

/// A lighting view at [`EXTENT`] besides a bed's own, for kernels that record into a second
/// set of targets in the same frame.
pub struct SpareView {
    pub view: LightingView,
    arena: ViewArena,
}

impl SpareView {
    pub fn new() -> Self {
        let d = device();
        let mut arena = ViewArena::new(d, false);
        let mut list = render().command_list().unwrap();
        arena
            .layout(&view_requests(false), false, &mut list)
            .unwrap();
        let point = render().submit(vec![list], &[]).unwrap();
        render().wait_while_completing(point, patience()).unwrap();
        Self {
            view: LightingView::new(d, &arena).unwrap(),
            arena,
        }
    }
}

impl Default for SpareView {
    fn default() -> Self {
        Self::new()
    }
}

/// An R16F depth-of-field guide at [`EXTENT`] that each frame sets to one value, as output's
/// guide pass would write it, before the frosted-glass term.
pub struct FrostGuide {
    texture: Texture,
    region: TextureRegion,
    store: StorageImageIndex,
    fill: Allocation<u16>,
}

impl FrostGuide {
    pub fn new(value: f32) -> Self {
        let d = device();
        let desc = TextureDesc::d2(
            Format::R16Float,
            EXTENT[0],
            EXTENT[1],
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        );
        let texture = d
            .create_texture(&desc, TextureMemory::Dedicated, "frost guide")
            .unwrap();
        let store = d.write_storage(
            d.alloc_image_slot().unwrap(),
            &texture,
            &orr_gpu::ViewDesc::default(),
        );
        let bits = half::f16::from_f32(value).to_bits();
        Self {
            texture,
            region: TextureRegion::whole_mip(&desc, 0),
            store,
            fill: upload(&vec![bits; PIXELS as usize], "frost guide fill"),
        }
    }

    fn fill(&self, list: &mut CommandList<'_>) {
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        list.discard(&self.texture);
        list.copy_to_texture(&self.texture, &self.region, self.fill.gpu().cast());
        list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    }

    /// The guide as the last frame left it, in rows of [`EXTENT`] top to bottom.
    pub fn read(&self) -> Vec<f32> {
        let out = super::readback::<u16>(PIXELS, "frost guide readback");
        let mut list = render().command_list().unwrap();
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        list.copy_from_texture(out.gpu().cast(), &self.texture, &self.region);
        super::finish(list);
        let bits = out.as_slice().unwrap();
        bits.iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect()
    }
}

impl Drop for FrostGuide {
    fn drop(&mut self) {
        device().free_image_slot_after_submitted(self.store.0);
    }
}
