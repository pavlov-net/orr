//! Per-view participating media: the froxel volume to the scene's `near_range`, the
//! aerial-perspective LUT past it, and media apply.

use std::mem::offset_of;
use std::sync::Arc;

use orr_gpu::{
    self, AddressMode, Allocation, CommandList, ComputePipeline, DEFAULT_MEDIUM, Device, Filter,
    Format, GpuPtr, Hazards, HitTable, ImageSlots, MemoryKind, SamplerDesc, SamplerIndex, Stages,
    StorageImageIndex, Texture, TextureDesc, TextureIndex, TextureKind, TextureMemory,
    TextureUsage,
};
use orr_scene::{MaterialId, SceneFeatures};

use crate::launch::{ListedLaunches, PathPipeline};
use crate::scene::{FRAME_SLOTS, Ring};
use crate::scratch::{Range, Scratch, Tenant};
use crate::shaders::froxels::FROXEL_BATCHES;
use crate::shaders::media::{FAR_SHELLS, MAX_FAR_LIGHTS, aerial, froxel};
use crate::shaders::rays::JOB_USER_BITS;
use crate::shaders::types::{
    EyeColumn, EyeInterior, FroxelBatch, FroxelLights, FroxelQueue, FroxelRays, FroxelRoot,
    FroxelVolume, FroxelWalkList, LaunchHeader, LayerGuide, MediaApplyRoot, ParticleLighting,
    PathRoot, RayJob, RayList, ShadowFull, ShadowResult, ShadowTraceRoot,
};
use crate::specialize::{MAY_INTERIORS, MAY_LAYERS, MAY_PROXIES, scene_bit};
use crate::support::{FROXEL_LIGHT, Masked, MaskedFrame};
use crate::view::{LightingDebugView, LightingView, NO_MATERIAL, ViewLighting, ViewPass};
use crate::{CompilePipeline, Error, KernelSet, SceneLighting, pipeline};

/// Pixels per side of a froxel column's tile (`media`'s `FROXEL_TILE`).
const FROXEL_TILE: u32 = 8;

/// Columns, rows and shells of the aerial-perspective LUT (`media`'s `AERIAL_SIZE`).
pub const AERIAL_SIZE: u32 = 32;

/// Most directional lights the froxels trace shadow rays toward (`media`'s
/// `MAX_FROXEL_SHADOWED_LIGHTS`).
pub const MAX_FROXEL_SHADOWED_LIGHTS: u32 = 4;

/// Most shadow rays per light a camera ray traces over a stretch of medium proxies
/// (`camera_media`'s `MAX_PROXY_RAYS`).
pub const MAX_PROXY_RAYS: u32 = 8;

/// `froxels`' `SMOKE_WORDS`.
const SMOKE_WORDS: u32 = 8;

/// `froxels`' `EYE_CROSSING_SLOTS`.
const EYE_CROSSING_SLOTS: u32 = 9;

/// Batches of the light pass, one after the other.
const BATCHES: usize = FROXEL_BATCHES as usize;

/// `camera_media`'s `MEDIA_*`.
const MEDIA_COMPOSE: u32 = 0;
const MEDIA_INSCATTER: u32 = 1;
const MEDIA_FROXELS: u32 = 2;
const MEDIA_OFF: u32 = 3;

/// How a view's media are integrated: the froxel volume over the scene's
/// [`near_range`](crate::SceneLightingSettings::near_range), the aerial-perspective LUT past it,
/// and the in-scatter marches.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MediaSettings {
    /// Froxel slices from the eye to the scene's
    /// [`near_range`](crate::SceneLightingSettings::near_range), at least 1.
    pub slices: u32,
    /// Far end of the aerial-perspective LUT, in m from the eye; surfaces past the scene's
    /// [`near_range`](crate::SceneLightingSettings::near_range) take their camera segment's medium
    /// from the LUT up to it and from a march past it. At most
    /// `near_range` turns the LUT off.
    pub ap_range: f32,
    /// How far from the eye, in m, the scene's geometry shades the linked medium past the scene's
    /// [`near_range`](crate::SceneLightingSettings::near_range), both the directional light that
    /// reaches it and what it scatters again of it: on surfaces' camera segments and in the sky of
    /// an environment that holds the medium (`IEnvironment::medium_end`), there up to 32 km. Each
    /// froxel column traces shadow rays along it toward the first 2 of the
    /// [`froxel_shadowed_lights`](Self::froxel_shadowed_lights). At most `near_range` turns them
    /// off, which lights the medium past it as if nothing blocked the light.
    pub shadow_range: f32,
    /// Steps of the in-scatter march on path segments of 500 m or more and on any past glass or a
    /// scatter or seen in a mirror, on camera segments past [`ap_range`](Self::ap_range), and of the
    /// reference's camera segment. Also the most steps a camera ray takes over a stretch through
    /// medium proxies, which it otherwise marches at their voxel spacing.
    pub segment_steps: u32,
    /// The froxels' transmittance per channel instead of its luminance.
    pub chromatic_transmittance: bool,
    /// Directional lights, the brightest by selection weight, toward which each froxel
    /// traces a shadow ray, at most [`MAX_FROXEL_SHADOWED_LIGHTS`]; the others light the
    /// froxels unshadowed and isotropically.
    pub froxel_shadowed_lights: u32,
    /// Shadow rays per shadowed light a camera ray traces over each stretch through medium
    /// proxies, at most [`MAX_PROXY_RAYS`]; its steps take visibility between the two nearest,
    /// so a proxy smaller than a froxel keeps its self-shadowing. 0 takes the froxels'
    /// visibility inside them, and one ray per stretch past them.
    pub proxy_shadow_rays: u32,
}

impl Default for MediaSettings {
    fn default() -> Self {
        Self {
            slices: 64,
            ap_range: 128_000.0,
            shadow_range: 128_000.0,
            segment_steps: 16,
            chromatic_transmittance: false,
            froxel_shadowed_lights: 1,
            proxy_shadow_rays: 8,
        }
    }
}

/// One frame's froxel counts, read back after it completes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MediaStats {
    /// The frame the counts are of.
    pub frame: u64,
    /// Froxels the light pass lit, of those in front of the surfaces of their tiles and the tiles
    /// around them: 0 in a frame where nothing reads the froxels' light.
    pub active_froxels: u32,
    /// Rays the froxels traced.
    pub froxel_rays: u32,
    /// Of those, the rays the thin tracer left to the full handling, which traced them again.
    pub froxel_flagged_rays: u32,
    /// Of the rays, those whose light a manifold walk through the surfaces of solid glass took.
    pub froxel_walks: u32,
    /// Of the walks, those that start along a chain their froxel took of late, where their ray
    /// met no solid glass.
    pub froxel_recalled_walks: u32,
    /// Of the walks, those that run only for their seeds.
    pub froxel_seed_only_walks: u32,
    /// Of the walks, those whose froxel's seeded walks run this frame.
    pub froxel_seeding_walks: u32,
    /// Of those, the walks whose froxel's seeds run at full chance.
    pub froxel_certain_seeding_walks: u32,
    /// Medium proxies in the view's frustum.
    pub visible_proxies: u32,
    /// Froxel columns whose near-plane point lies in a dielectric's interior.
    pub eye_columns: u32,
}

/// One 3D target with its storage and sampled views.
struct Volume {
    _texture: Texture,
    store: StorageImageIndex,
    sampled: TextureIndex,
}

/// What a view's froxel targets were made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Shape {
    grid: [u32; 3],
    /// Shadowed lights past the first, which take `visibility` channels.
    lights: u32,
    /// Shadow rays per froxel at most: the local winner's and the shadowed lights'.
    rays: u32,
    chromatic: bool,
    /// The scene holds a smoke entry.
    smoke: bool,
    /// A column of this view has lain in a dielectric's interior, which takes rgb transmittance
    /// and each shadowed light's arrival in that interior.
    eye: bool,
    /// The light pass walks the jobs whose light comes through the surfaces of solid glass, which
    /// takes the seeded walks' yield.
    walks: bool,
    /// Lights of the far shadows; 0 for none.
    far: u32,
}

/// A view's froxel targets: `froxel_material`, `froxel_incident` and `froxel_visibility`
/// with their histories, `froxel_integrated`; the shadowed lights' `arrival` with its history; its
/// `aerial` LUT; and the list of froxels the light pass lights, with its records and shadow
/// rays.
struct Volumes {
    shape: Shape,
    _slots: ImageSlots,
    sigma: Volume,
    words: Volume,
    incident: [Volume; 2],
    visibility: [Volume; 2],
    integrated: Volume,
    integrated_rgb: Option<Volume>,
    aerial: Volume,
    aerial_rgb: Option<Volume>,
    /// `froxels`' `SMOKE_WORDS` per froxel.
    smoke: Option<Allocation<u32>>,
    eye: Allocation<EyeColumn>,
    /// `FroxelRoot.arrival`: each shadowed light's slices after the one's before.
    arrival: Option<[Volume; 2]>,
    /// `FroxelRoot.seed_yield`.
    seed_yield: Option<[Volume; 2]>,
    /// `FroxelRoot.chain`: each shadowed light's slices after the one's before.
    chain: Option<[Volume; 2]>,
    /// The far shadows, where the view has any.
    far: Option<FarShadows>,
}

/// A view's far shadows: `FroxelRoot.far_light`, `FroxelRoot.far_visibility` with its history, and
/// `FroxelVolume.blocked`.
struct FarShadows {
    light: Volume,
    visibility: [Volume; 2],
    blocked: Volume,
}

/// What a frame's froxel light pass needs of [`LightRecords`] beyond what every one does.
#[derive(Clone, Copy)]
struct LightNeeds {
    /// A froxel's sample point may lie in an interior.
    interiors: bool,
    /// The thin tracer may leave a ray to the full handling, or a job may walk.
    retraces: bool,
    /// A local winner's emitter may pass its light through a coat or fuzz.
    view_layers: bool,
    /// Its jobs whose light comes through the surfaces of solid glass walk, this many to a launch.
    walk_slots: Option<u32>,
}

/// A view's froxel light pass's list, records and shadow rays in the view's [`Scratch`], which its
/// batches take one after the other.
struct LightRecords {
    ranges: Arc<[Range]>,
    at: LightRanges,
    walks: Option<WalkRecords>,
}

/// Where [`LightRecords`] lie, null for those the frame does not need. All but `lit` have room for
/// [`batch_froxels`].
struct LightRanges {
    /// The froxels the light pass lights, as `froxels`' `froxel_index`, and per listed froxel of a
    /// batch the light pass's record.
    lit: GpuPtr<u32>,
    rays: GpuPtr<FroxelRays>,
    /// Per shadow ray, with room for `Shape::rays` per froxel: its job and its result.
    jobs: GpuPtr<RayJob>,
    results: GpuPtr<ShadowResult>,
    /// Per listed froxel, what its local winner's coat and fuzz pass.
    view_layers: GpuPtr<[f32; 3]>,
    /// Per listed froxel, the interiors around its sample point.
    around: GpuPtr<EyeInterior>,
    /// Per column, the surfaces of interiors its ray crosses and the end of their list,
    /// `EYE_CROSSING_SLOTS` entries of two words.
    crossings: GpuPtr<u32>,
    /// Per shadow ray, its full handling's result, the list of those the thin tracer flagged and
    /// that of the jobs that walk.
    full: GpuPtr<ShadowFull>,
    flagged: GpuPtr<u32>,
    walks: GpuPtr<u32>,
}

/// Per batch the extent of the launch of the jobs that walk and what names them to the light pass,
/// `slots` walks at most.
struct WalkRecords {
    slices: Allocation<RayList>,
    list: Allocation<FroxelWalkList>,
    slots: u32,
}

/// The launches of the jobs that walk: one, of [`WalkRecords::slots`] walks at most.
const WALK_LAUNCHES: u32 = 1;

/// The most froxels a batch of the light pass of `grid` lights (`froxels`' `batch_froxels`).
fn batch_froxels(grid: [u32; 3]) -> u64 {
    let froxels: u64 = grid.map(u64::from).iter().product();
    froxels.div_ceil(BATCHES as u64)
}

impl LightRecords {
    /// The records in `scratch` of a light pass of `shape` whose frame `needs` them, over what
    /// `held` keeps of them where they have not moved; each batch's walks count in `walks`.
    fn new(
        device: &Device,
        scratch: &mut Scratch,
        held: Option<Self>,
        shape: Shape,
        needs: LightNeeds,
        walks: [GpuPtr<RayList>; BATCHES],
    ) -> Result<Self, Error> {
        let [columns, rows, _] = shape.grid;
        let froxels = batch_froxels(shape.grid);
        if froxels > 1 << JOB_USER_BITS {
            return Err(Error::Settings(
                "the view's extent and media.slices give too many froxels",
            ));
        }
        let rays = froxels * u64::from(shape.rays);
        let crossings = u64::from(columns) * u64::from(rows) * u64::from(EYE_CROSSING_SLOTS) * 2;
        let only = |needed: bool, bytes: u64| if needed { bytes } else { 0 };
        let word = size_of::<u32>() as u64;
        let bytes = [
            froxels * BATCHES as u64 * word,
            froxels * size_of::<FroxelRays>() as u64,
            rays * size_of::<RayJob>() as u64,
            rays * size_of::<ShadowResult>() as u64,
            only(needs.view_layers, froxels * size_of::<[f32; 3]>() as u64),
            only(needs.interiors, froxels * size_of::<EyeInterior>() as u64),
            only(needs.interiors, crossings * word),
            only(needs.retraces, rays * size_of::<ShadowFull>() as u64),
            only(needs.retraces, rays * word),
            only(needs.walk_slots.is_some(), rays * word),
        ];
        let ranges = scratch.place(device, Tenant::FroxelLight, &bytes)?;
        let at = LightRanges::of(&ranges);
        let held = held
            .filter(|h| Arc::ptr_eq(&h.ranges, &ranges))
            .and_then(|h| h.walks);
        let walks = match (needs.walk_slots, held) {
            (None, _) => None,
            (Some(slots), Some(held)) if held.slots == slots => Some(held),
            (Some(slots), _) => Some(WalkRecords::new(device, slots, walks, at.walks)?),
        };
        Ok(Self { ranges, at, walks })
    }
}

impl WalkRecords {
    /// Those of walks whose jobs lie in `jobs` and count in `lists`.
    fn new(
        device: &Device,
        slots: u32,
        lists: [GpuPtr<RayList>; BATCHES],
        jobs: GpuPtr<u32>,
    ) -> Result<Self, Error> {
        let count = BATCHES as u64;
        let slices = device.gpu_malloc(MemoryKind::DeviceLocal, count, "froxel walk launch")?;
        let mut list = device.gpu_malloc(MemoryKind::Upload, count, "froxel walk list")?;
        for (b, batch) in list.as_mut_slice().expect("mapped").iter_mut().enumerate() {
            *batch = FroxelWalkList {
                list: lists[b],
                jobs,
                slices: slices.gpu().offset(b as u64),
                slots,
                launches: WALK_LAUNCHES,
            };
        }
        Ok(Self {
            slices,
            list,
            slots,
        })
    }
}

impl LightRanges {
    /// The records in the ranges [`LightRecords::new`] placed.
    fn of(ranges: &[Range]) -> Self {
        let [
            lit,
            rays,
            jobs,
            results,
            view_layers,
            around,
            crossings,
            full,
            flagged,
            walks,
        ] = ranges
        else {
            unreachable!("a range per record");
        };
        Self {
            lit: lit.gpu(),
            rays: rays.gpu(),
            jobs: jobs.gpu(),
            results: results.gpu(),
            view_layers: view_layers.gpu(),
            around: around.gpu(),
            crossings: crossings.gpu(),
            full: full.gpu(),
            flagged: flagged.gpu(),
            walks: walks.gpu(),
        }
    }
}

impl Volumes {
    fn new(device: &Device, list: &mut CommandList<'_>, shape: Shape) -> Result<Self, Error> {
        let mut slots = ImageSlots::new(device);
        let mut sized = |extent, format, name: &str| -> Result<Volume, Error> {
            let desc = TextureDesc {
                kind: TextureKind::D3,
                format,
                extent,
                mips: 1,
                layers: 1,
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
            };
            let texture = device.create_texture(&desc, TextureMemory::Dedicated, name)?;
            list.discard(&texture);
            let view = orr_gpu::ViewDesc::default();
            Ok(Volume {
                store: slots.storage(&texture, &view)?,
                sampled: slots.sampled(&texture, &view)?,
                _texture: texture,
            })
        };
        let lut = [AERIAL_SIZE; 3];
        let aerial = sized(lut, Format::Rgba16Float, "aerial perspective")?;
        let aerial_rgb = if shape.chromatic {
            Some(sized(lut, Format::Rgba16Float, "aerial perspective rgb")?)
        } else {
            None
        };
        let far = if shape.far > 0 {
            let [columns, rows, _] = shape.grid;
            let extent = [columns, rows, FAR_SHELLS];
            let light = [AERIAL_SIZE, AERIAL_SIZE, FAR_SHELLS * (shape.far + 1)];
            Some(FarShadows {
                light: sized(light, Format::Rgba16Float, "far light")?,
                visibility: [
                    sized(extent, Format::Rgba8Unorm, "far visibility")?,
                    sized(extent, Format::Rgba8Unorm, "far visibility")?,
                ],
                blocked: sized(extent, Format::Rgba16Float, "far blocked light")?,
            })
        } else {
            None
        };
        let arrival = if shape.eye {
            let [columns, rows, slices] = shape.grid;
            let extent = [columns, rows, slices * shape.lights];
            Some([
                sized(extent, Format::Rgba16Float, "froxel arrival")?,
                sized(extent, Format::Rgba16Float, "froxel arrival")?,
            ])
        } else {
            None
        };
        let chain = if shape.walks {
            let [columns, rows, slices] = shape.grid;
            let extent = [columns, rows, slices * shape.lights];
            Some([
                sized(extent, Format::Rgba16Float, "froxel chain")?,
                sized(extent, Format::Rgba16Float, "froxel chain")?,
            ])
        } else {
            None
        };
        let seed_yield = if shape.walks {
            Some([
                sized(shape.grid, Format::R16Float, "froxel seed yield")?,
                sized(shape.grid, Format::R16Float, "froxel seed yield")?,
            ])
        } else {
            None
        };
        let mut volume = |format, name: &str| sized(shape.grid, format, name);
        // A walked job's visibility holds its chain's density, which a chain that gathers light
        // takes past 1.
        let visibility_format = match (shape.lights, shape.walks) {
            (1, false) => Format::R8Unorm,
            (2, false) => Format::Rg8Unorm,
            (_, false) => Format::Rgba8Unorm,
            (1, true) => Format::R16Float,
            (2, true) => Format::Rg16Float,
            (_, true) => Format::Rgba16Float,
        };
        // 8 bits run out of transmittance within meters of water.
        let integrated_rgb_format = if shape.eye {
            Format::Rgba16Float
        } else {
            Format::Rgba8Unorm
        };
        Ok(Self {
            sigma: volume(Format::Rgba16Float, "froxel material")?,
            words: volume(Format::Rgba32Uint, "froxel material words")?,
            incident: [
                volume(Format::Rgba16Float, "froxel incident")?,
                volume(Format::Rgba16Float, "froxel incident")?,
            ],
            visibility: [
                volume(visibility_format, "froxel visibility")?,
                volume(visibility_format, "froxel visibility")?,
            ],
            integrated: volume(Format::Rgba16Float, "froxel integrated")?,
            integrated_rgb: if shape.chromatic || shape.eye {
                Some(volume(integrated_rgb_format, "froxel integrated rgb")?)
            } else {
                None
            },
            arrival,
            seed_yield,
            chain,
            aerial,
            aerial_rgb,
            smoke: if shape.smoke {
                let [columns, rows, slices] = shape.grid;
                let words = u64::from(SMOKE_WORDS) * u64::from(columns * rows * slices);
                Some(device.gpu_malloc(MemoryKind::DeviceLocal, words, "froxel smoke")?)
            } else {
                None
            },
            eye: device.gpu_malloc(
                MemoryKind::DeviceLocal,
                u64::from(shape.grid[0] * shape.grid[1]),
                "froxel eye columns",
            )?,
            far,
            shape,
            _slots: slots,
        })
    }
}

/// What reads a frame's froxels, from what the kernels, the scene and the view hold. Each
/// names a reader exactly or errs toward one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Readers {
    /// A camera segment can hold a medium: the linked one, a proxy, smoke or an interior. Then
    /// the froxels' medium and integration, the aerial-perspective LUT and media apply are
    /// read, and paths read the volume; otherwise they would hold no medium and leave every
    /// radiance as it is.
    pub(crate) fogged: bool,
    /// The froxels' light is read: by a medium that scatters, which the linked one, a proxy,
    /// smoke and an interior with scatter can be, or by particle lighting.
    pub(crate) lit: bool,
}

impl Readers {
    const NONE: Self = Self {
        fogged: false,
        lit: false,
    };

    fn any(self) -> bool {
        self.fogged || self.lit
    }
}

/// What [`MediaKernels::record`] recorded in a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Recorded {
    frame: u64,
    readers: Readers,
}

/// A view's media state: its froxel targets, made at the first [`MediaKernels::record`] whose
/// froxels have a reader, remade when the grid or the settings that shape it change and freed
/// when no reader is left, and their light's history.
pub(crate) struct MediaView {
    volumes: Option<Volumes>,
    /// The last frame's light pass's, where it ran one.
    light: Option<LightRecords>,
    /// The `incident` and `visibility` this frame writes; the other holds the last frame's.
    current: usize,
    /// The froxels' histories hold the last frame's.
    held: bool,
    /// The far shadows' history holds the last frame's.
    far_held: bool,
    near_range: f32,
    shadow_range: f32,
    camera_medium: Option<MaterialId>,
    /// A column of this view has lain in a dielectric's interior.
    eye: bool,
    /// The froxel passes write it every frame and later kernels read it, so it lives in device
    /// memory.
    lights: Allocation<FroxelLights>,
    /// What `lights` starts over from.
    lights_start: Allocation<FroxelLights>,
    /// This frame's light pass dispatches, lists and counts, which the passes add to; a shader's
    /// atomics on `stats`, in host memory, would each cross the bus.
    queue: Allocation<FroxelQueue>,
    /// Each slot's frame's `queue`, copied from it.
    stats: Allocation<FroxelQueue>,
    recorded: [Option<Recorded>; FRAME_SLOTS],
    /// Each batch's of the light pass; the other passes take the first.
    roots: [Ring<FroxelRoot>; BATCHES],
    trace_roots: [Ring<ShadowTraceRoot>; BATCHES],
    apply_roots: Ring<MediaApplyRoot>,
    volume_roots: Ring<FroxelVolume>,
    particles: Ring<ParticleLighting>,
    particle_frames: [Option<u64>; FRAME_SLOTS],
    /// The frame media apply last ran in.
    applied: Option<u64>,
}

impl MediaView {
    pub(crate) fn new(device: &Device) -> Result<Self, Error> {
        let mut start = device.gpu_malloc::<FroxelLights>(
            MemoryKind::Upload,
            1,
            "froxel shadowed lights start",
        )?;
        start.as_mut_slice().unwrap()[0] = FroxelLights {
            ids: [u32::MAX; 4],
            count: 0,
            changed: 0,
            proxies: 0,
            far_smoke: 0,
            eye: 0,
        };
        Ok(Self {
            volumes: None,
            light: None,
            current: 0,
            held: false,
            far_held: false,
            near_range: 0.0,
            shadow_range: 0.0,
            camera_medium: None,
            eye: false,
            lights: device.gpu_malloc(MemoryKind::DeviceLocal, 1, "froxel shadowed lights")?,
            lights_start: start,
            queue: device.gpu_malloc(MemoryKind::DeviceLocal, 1, "froxel queue")?,
            stats: device.gpu_malloc(MemoryKind::Readback, FRAME_SLOTS as u64, "media stats")?,
            recorded: [None; FRAME_SLOTS],
            roots: [
                Ring::new(device, "froxel roots")?,
                Ring::new(device, "froxel roots")?,
            ],
            trace_roots: [
                Ring::new(device, "froxel trace roots")?,
                Ring::new(device, "froxel trace roots")?,
            ],
            apply_roots: Ring::new(device, "media apply roots")?,
            volume_roots: Ring::new(device, "froxel volumes")?,
            particles: Ring::new(device, "particle lighting")?,
            particle_frames: [None; FRAME_SLOTS],
            applied: None,
        })
    }

    /// What `frame` recorded, while its slot holds it.
    fn recorded(&self, frame: u64) -> Option<Recorded> {
        self.recorded[(frame % FRAME_SLOTS as u64) as usize].filter(|r| r.frame == frame)
    }

    /// Forgets what `frame` recorded, which was never submitted.
    pub(crate) fn lost(&mut self, frame: u64) {
        self.recorded[(frame % FRAME_SLOTS as u64) as usize].take_if(|r| r.frame == frame);
    }

    /// Batch `b` of the light pass in `queue`.
    fn batch(&self, b: usize) -> GpuPtr<FroxelBatch> {
        let batches = self.queue.gpu().cast::<u8>();
        let batches = batches.offset(offset_of!(FroxelQueue, batches) as u64);
        batches.cast::<FroxelBatch>().offset(b as u64)
    }

    /// The list at byte `offset` of batch `b`.
    fn list(&self, b: usize, offset: usize) -> GpuPtr<RayList> {
        self.batch(b).cast::<u8>().offset(offset as u64).cast()
    }

    /// Froxel counts of `frame`, once its submit has completed.
    pub(crate) fn stats(&self, frame: u64) -> Option<MediaStats> {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        self.recorded(frame).map(|_| {
            let q = self.stats.as_slice().unwrap()[slot];
            let sum = |list: fn(&FroxelBatch) -> RayList| {
                q.batches.iter().map(|b| list(b).count).sum::<u32>()
            };
            MediaStats {
                frame,
                active_froxels: sum(|b| b.froxels),
                froxel_rays: sum(|b| b.jobs),
                froxel_flagged_rays: sum(|b| b.flagged),
                froxel_walks: sum(|b| b.walks),
                froxel_recalled_walks: q.counts.recalled_walks,
                froxel_seed_only_walks: q.counts.seed_only_walks,
                froxel_seeding_walks: q.counts.seeding_walks,
                froxel_certain_seeding_walks: q.counts.certain_seeding_walks,
                visible_proxies: q.counts.proxies,
                eye_columns: q.counts.eye_columns,
            }
        })
    }

    /// The froxel volume `frame` recorded, for kernels after its passes; null when it recorded
    /// none, or when no camera segment can hold a medium: a path's segments then read the linked
    /// medium, which is none, and no path starts in an interior.
    pub(crate) fn volume(&self, frame: u64) -> GpuPtr<FroxelVolume> {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        if self.recorded(frame).is_some_and(|r| r.readers.fogged) {
            self.volume_roots.at(slot)
        } else {
            GpuPtr::NULL
        }
    }

    /// Whether media apply ran in `frame`.
    pub(crate) fn applied(&self, frame: u64) -> bool {
        self.applied == Some(frame)
    }

    /// The particle lighting media apply of `frame` wrote; null when it recorded none.
    pub(crate) fn particle_lighting(&self, frame: u64) -> GpuPtr<ParticleLighting> {
        let slot = (frame % FRAME_SLOTS as u64) as usize;
        if self.particle_frames[slot] == Some(frame) {
            self.particles.at(slot)
        } else {
            GpuPtr::NULL
        }
    }
}

/// Whether `kernels` link a medium.
pub(crate) fn links_medium(kernels: &KernelSet) -> bool {
    kernels.medium != DEFAULT_MEDIUM
}

/// What reads a frame's froxels in a scene that may hold `features`, under kernels that link a
/// medium where `linked` and with [`ViewPass::particle_lighting`] as `particle_lighting`. A debug
/// view of them reads all of them, and the interior a view names counts as one that scatters.
pub(crate) fn readers(
    linked: bool,
    features: SceneFeatures,
    particle_lighting: bool,
    lighting: &ViewLighting,
) -> Readers {
    let scatters = scatters(linked, features, lighting);
    Readers {
        fogged: fogged(linked, features, lighting),
        lit: scatters
            || features.contains(SceneFeatures::SCATTERING_INTERIORS)
            || particle_lighting,
    }
}

/// What media apply writes under `lighting`'s debug view: `MediaApplyRoot.mode`.
fn apply_mode(lighting: &ViewLighting, features: SceneFeatures) -> u32 {
    match lighting.debug_view {
        LightingDebugView::Guide(_) if features.contains(SceneFeatures::MEDIUM_LAYER) => {
            MEDIA_COMPOSE
        }
        LightingDebugView::Media => MEDIA_INSCATTER,
        LightingDebugView::Froxels => MEDIA_FROXELS,
        LightingDebugView::RaysPerPixel
        | LightingDebugView::RayOriginBias
        | LightingDebugView::WorldCache
        | LightingDebugView::WorldCacheLod
        | LightingDebugView::Guide(_)
        | LightingDebugView::DielectricLayer
        | LightingDebugView::Subsurface => MEDIA_OFF,
        _ => MEDIA_COMPOSE,
    }
}

/// Whether `lighting`'s debug view shows media apply, where a camera segment can hold a medium.
pub(crate) fn shows_media(lighting: &ViewLighting, features: SceneFeatures) -> bool {
    apply_mode(lighting, features) != MEDIA_OFF
}

/// Whether a medium that scatters may lie on a camera segment of a scene that may hold
/// `features`, under kernels that link a medium where `linked`.
fn scatters(linked: bool, features: SceneFeatures, lighting: &ViewLighting) -> bool {
    linked
        || features.contains(SceneFeatures::MEDIUM_PROXIES)
        || features.contains(SceneFeatures::SMOKE)
        || lighting.camera_medium.is_some()
        || matches!(
            lighting.debug_view,
            LightingDebugView::Media | LightingDebugView::Froxels
        )
}

/// Whether a camera segment of a scene that may hold `features` can hold a medium, under
/// kernels that link one where `linked`: then a frame's froxels hold it, and its paths read
/// them.
pub(crate) fn fogged(linked: bool, features: SceneFeatures, lighting: &ViewLighting) -> bool {
    scatters(linked, features, lighting) || features.contains(SceneFeatures::INTERIORS)
}

/// What walks the light pass's jobs whose light comes through the surfaces of solid glass: the
/// view's path pipeline, which runs their source, its hit table, the root that source runs with
/// and the slots of a launch of it, `slots` of them.
pub(crate) struct FroxelWalks<'a> {
    pub(crate) pipeline: &'a PathPipeline,
    pub(crate) table: HitTable,
    pub(crate) root: PathRoot,
    pub(crate) header: GpuPtr<LaunchHeader>,
    pub(crate) slots: u32,
}

/// The media kernels of one device.
pub(crate) struct MediaKernels {
    order: ComputePipeline,
    eye_column: ComputePipeline,
    eye_reach: ComputePipeline,
    inject: ComputePipeline,
    list: ComputePipeline,
    integrate: ComputePipeline,
    aerial: ComputePipeline,
    far_light: ComputePipeline,
    far_integrate: ComputePipeline,
    walk_append: ComputePipeline,
    walk_slices: ComputePipeline,
    sampler: SamplerIndex,
    /// The kernels link a medium.
    linked_medium: bool,
}

impl MediaKernels {
    /// Its pipelines, in the order [`Self::new`] takes them.
    pub(crate) const PIPELINES: [CompilePipeline; 11] = [
        |d, k| pipeline(d, k, &froxel::MODULE, "order"),
        |d, k| pipeline(d, k, &froxel::MODULE, "eye_column"),
        |d, k| pipeline(d, k, &froxel::MODULE, "eye_reach"),
        |d, k| pipeline(d, k, &froxel::MODULE, "inject"),
        |d, k| pipeline(d, k, &froxel::MODULE, "list"),
        |d, k| pipeline(d, k, &froxel::MODULE, "integrate"),
        |d, k| pipeline(d, k, &aerial::MODULE, "main"),
        |d, k| pipeline(d, k, &aerial::MODULE, "far_light_main"),
        |d, k| pipeline(d, k, &aerial::MODULE, "far_integrate_main"),
        |d, k| pipeline(d, k, &froxel::MODULE, "walk_append"),
        |d, k| pipeline(d, k, &froxel::MODULE, "walk_slices"),
    ];

    /// The kernels over the next of `pipelines`, which [`Self::PIPELINES`] compiled from
    /// `kernels`.
    pub(crate) fn new(
        device: &Device,
        kernels: &KernelSet,
        pipelines: &mut impl Iterator<Item = ComputePipeline>,
    ) -> Result<Self, Error> {
        let mut next = || pipelines.next().expect("a pipeline per entry");
        Ok(Self {
            order: next(),
            eye_column: next(),
            eye_reach: next(),
            inject: next(),
            list: next(),
            integrate: next(),
            aerial: next(),
            far_light: next(),
            far_integrate: next(),
            walk_append: next(),
            walk_slices: next(),
            sampler: device.sampler(&SamplerDesc {
                mag: Filter::Linear,
                min: Filter::Linear,
                mip: Filter::Nearest,
                address: [AddressMode::ClampToEdge; 3],
                ..SamplerDesc::default()
            })?,
            linked_medium: links_medium(kernels),
        })
    }

    /// What reads the froxels of `pass`.
    fn readers(&self, pass: &ViewPass, lighting: &ViewLighting) -> Readers {
        readers(
            self.linked_medium,
            pass.scene_features,
            pass.particle_lighting,
            lighting,
        )
    }

    /// The froxel passes' root of `pass` for batch `b` of the light pass, with no targets while
    /// `media` holds none: what the order pass alone reads.
    fn root(
        &self,
        media: &MediaView,
        b: usize,
        scene: &SceneLighting,
        pass: &ViewPass,
        lighting: &ViewLighting,
    ) -> FroxelRoot {
        let settings = &lighting.media;
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let v = media.volumes.as_ref();
        let light = media.light.as_ref();
        let grid = v.map_or_default(|v| v.shape.grid);
        let (cur, prev) = (media.current, 1 - media.current);
        let store = |t: Option<&Volume>| t.map_or(StorageImageIndex::NONE, |t| t.store);
        // This frame's storage view and the last frame's sampled view.
        let history = |p: Option<&[Volume; 2]>| {
            p.map_or((StorageImageIndex::NONE, TextureIndex::NONE), |p| {
                (p[cur].store, p[prev].sampled)
            })
        };
        let (incident, incident_history) = history(v.map(|v| &v.incident));
        let (visibility, visibility_history) = history(v.map(|v| &v.visibility));
        let (arrival, arrival_history) = history(v.and_then(|v| v.arrival.as_ref()));
        let (seed_yield, seed_yield_history) = history(v.and_then(|v| v.seed_yield.as_ref()));
        let (chain, chain_history) = history(v.and_then(|v| v.chain.as_ref()));
        let far = v.and_then(|v| v.far.as_ref());
        let (far_visibility, far_visibility_history) = history(far.map(|f| &f.visibility));
        FroxelRoot {
            scene: pass.scene,
            view: pass.view,
            gbuffer: pass.gbuffer,
            set: scene.light_set(),
            raster: pass.raster,
            smoke: v
                .and_then(|v| v.smoke.as_ref())
                .map_or(GpuPtr::NULL, Allocation::gpu),
            volume: media.volume_roots.at(slot),
            sigma: store(v.map(|v| &v.sigma)),
            words: store(v.map(|v| &v.words)),
            incident,
            incident_history,
            visibility,
            visibility_history,
            integrated: store(v.map(|v| &v.integrated)),
            integrated_rgb: store(v.and_then(|v| v.integrated_rgb.as_ref())),
            sampler: self.sampler,
            shadowed: settings
                .froxel_shadowed_lights
                .min(MAX_FROXEL_SHADOWED_LIGHTS),
            frame: pass.sample_index,
            seed: pass.seed,
            held: u32::from(media.held),
            aerial: store(v.map(|v| &v.aerial)),
            aerial_rgb: store(v.and_then(|v| v.aerial_rgb.as_ref())),
            ap_range: settings.ap_range,
            camera_medium: lighting.camera_medium.map_or(NO_MATERIAL, |m| m.0),
            cache: if lighting.max_bounces > 0 {
                scene.world_cache(pass.frame)
            } else {
                GpuPtr::NULL
            },
            far_held: u32::from(media.far_held),
            far_light: store(far.map(|f| &f.light)),
            far_light_read: far.map_or(TextureIndex::NONE, |f| f.light.sampled),
            far_visibility,
            far_visibility_read: far.map_or(TextureIndex::NONE, |f| f.visibility[cur].sampled),
            far_visibility_history,
            blocked: store(far.map(|f| &f.blocked)),
            arrival,
            arrival_history,
            seed_yield,
            seed_yield_history,
            chain,
            chain_history,
            queue: media.queue.gpu(),
            batch: media.batch(b),
            lit: light.map_or(GpuPtr::NULL, |l| {
                l.at.lit.offset(b as u64 * batch_froxels(grid))
            }),
            around: light.map_or(GpuPtr::NULL, |l| l.at.around),
            rays: light.map_or(GpuPtr::NULL, |l| l.at.rays),
            view_layers: light.map_or(GpuPtr::NULL, |l| l.at.view_layers),
            trace: media.trace_roots[b].at(slot),
            walks: light
                .and_then(|l| l.walks.as_ref())
                .map_or(GpuPtr::NULL, |w| w.list.gpu().offset(b as u64)),
            crossings: light.map_or(GpuPtr::NULL, |l| l.at.crossings),
        }
    }

    /// `media`'s froxels as this frame's passes read them.
    fn volume(media: &MediaView, pass: &ViewPass) -> FroxelVolume {
        let v = media.volumes.as_ref();
        let sampled = |t: Option<&Volume>| t.map_or(TextureIndex::NONE, |t| t.sampled);
        let current = |p: Option<&[Volume; 2]>| sampled(p.map(|p| &p[media.current]));
        FroxelVolume {
            lights: media.lights.gpu(),
            eye: v.map_or(GpuPtr::NULL, |v| v.eye.gpu()),
            sigma: sampled(v.map(|v| &v.sigma)),
            words: sampled(v.map(|v| &v.words)),
            incident: current(v.map(|v| &v.incident)),
            visibility: current(v.map(|v| &v.visibility)),
            arrival: current(v.and_then(|v| v.arrival.as_ref())),
            integrated: sampled(v.map(|v| &v.integrated)),
            integrated_rgb: sampled(v.and_then(|v| v.integrated_rgb.as_ref())),
            aerial: sampled(v.map(|v| &v.aerial)),
            aerial_rgb: sampled(v.and_then(|v| v.aerial_rgb.as_ref())),
            blocked: sampled(v.and_then(|v| v.far.as_ref()).map(|f| &f.blocked)),
            shadow_range: media.shadow_range,
            grid: v.map_or_default(|v| v.shape.grid),
            layered: u32::from(pass.dof_background.is_some()),
            _pad0: 0,
        }
    }

    /// The thin shadow tracer's root over the shadow rays of batch `b` of `media`'s light pass.
    fn trace_root(
        media: &MediaView,
        b: usize,
        scene: &SceneLighting,
        pass: &ViewPass,
    ) -> ShadowTraceRoot {
        let light = media.light.as_ref();
        ShadowTraceRoot {
            scene: pass.scene,
            view: pass.view,
            overflows: scene.shadow_overflows(),
            jobs: light.map_or(GpuPtr::NULL, |l| l.at.jobs),
            results: light.map_or(GpuPtr::NULL, |l| l.at.results),
            full: light.map_or(GpuPtr::NULL, |l| l.at.full),
            flagged: light.map_or(GpuPtr::NULL, |l| l.at.flagged),
            lists: media.list(b, offset_of!(FroxelBatch, jobs)),
        }
    }

    /// What transparency hooks light and fog particles with after media apply of `pass`: the
    /// frame's froxels where its light pass ran (`readers.lit`), and their fog and the
    /// aerial-perspective LUT where a camera segment can hold a medium (`readers.fogged`).
    /// Without those the fog is none.
    fn particle_lighting(
        &self,
        media: &MediaView,
        readers: Readers,
        scene: &SceneLighting,
        pass: &ViewPass,
        lighting: &ViewLighting,
        guides: (GpuPtr<LayerGuide>, GpuPtr<u64>),
    ) -> ParticleLighting {
        let (layers, overlay_front) = guides;
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        ParticleLighting {
            scene: pass.scene,
            view: pass.view,
            set: scene.light_set(),
            cache: scene.world_cache(pass.frame),
            volume: media.volume_roots.at(slot),
            layers,
            overlay_front,
            lit: u32::from(readers.lit),
            fogged: u32::from(readers.fogged),
            sampler: self.sampler,
            frame: pass.sample_index,
            seed: pass.seed,
            ap_range: lighting.media.ap_range,
            shadowed: lighting
                .media
                .froxel_shadowed_lights
                .min(MAX_FROXEL_SHADOWED_LIGHTS),
            _pad0: 0,
        }
    }

    /// Records the froxel passes and the aerial-perspective LUT of `pass` after the scene's
    /// [`SceneLighting::record`] and the view's raster half; their outputs are visible to
    /// later compute and ray stages. Each pass runs where something reads what it writes
    /// ([`Readers`]); the order pass always does, since the shadowed lights it picks depend on
    /// the frames before. The light's history starts over after a frame without its pass. With
    /// `walks` the light pass walks the jobs whose light comes through the surfaces of solid
    /// glass; without it they pass such glass unbent.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
        masked: MaskedFrame<'_>,
        walks: Option<FroxelWalks<'_>>,
    ) -> Result<(), Error> {
        let extent = view.extent();
        let reset = view.history_reset();
        let (media, scratch) = (&mut view.media, &mut view.scratch);
        let settings = &lighting.media;
        let readers = self.readers(pass, lighting);
        if pass.particle_lighting {
            masked.kernels.declare_particle_lighting();
        }
        // The light pass's pipeline is made for what the scene may hold; a view that did not ask
        // for it ahead waits for it here.
        let light = if masked.runs.froxel_light {
            Some(masked.take_all(&FROXEL_LIGHT)?)
        } else {
            None
        };
        let shadowed = settings
            .froxel_shadowed_lights
            .min(MAX_FROXEL_SHADOWED_LIGHTS);
        // This slot's last frame has completed; its stats say whether a near plane reached an
        // interior the view does not name.
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        media.eye = media.eye
            || lighting.camera_medium.is_some()
            || (media.recorded[slot].is_some()
                && media.stats.as_slice().unwrap()[slot].counts.eye_columns > 0);
        let near_range = scene.settings().near_range;
        let far = if masked.runs.far_shadow && settings.shadow_range > near_range {
            shadowed.min(MAX_FAR_LIGHTS)
        } else {
            0
        };
        let mut grid = [0; 3];
        let may = |bits| masked.may & bits != 0;
        let needs = LightNeeds {
            interiors: may(MAY_INTERIORS),
            retraces: may(MAY_LAYERS | MAY_PROXIES) || walks.is_some(),
            view_layers: may(scene_bit(SceneFeatures::COATED_EMITTERS)),
            walk_slots: walks.as_ref().map(|w| w.slots),
        };
        if readers.any() {
            let shape = Shape {
                grid: [
                    extent[0].div_ceil(FROXEL_TILE),
                    extent[1].div_ceil(FROXEL_TILE),
                    settings.slices.max(1),
                ],
                lights: shadowed.max(1),
                rays: 1 + shadowed,
                chromatic: settings.chromatic_transmittance,
                smoke: pass.smoke_args.is_some(),
                eye: media.eye,
                walks: walks.is_some(),
                far,
            };
            let mut fresh = false;
            if media.volumes.as_ref().is_none_or(|v| v.shape != shape) {
                media.volumes = None;
                media.volumes = Some(Volumes::new(scene.device(), list, shape)?);
                fresh = true;
            }
            let held = media.light.take();
            if light.is_some() {
                let walks = std::array::from_fn(|b| media.list(b, offset_of!(FroxelBatch, walks)));
                let device = scene.device();
                let records = LightRecords::new(device, scratch, held, shape, needs, walks)?;
                media.light = Some(records);
            }
            if fresh
                || reset
                || media.near_range != near_range
                || media.camera_medium != lighting.camera_medium
            {
                media.held = false;
                media.far_held = false;
            }
            if media.shadow_range != settings.shadow_range {
                media.far_held = false;
            }
            media.current = 1 - media.current;
            grid = shape.grid;
        } else {
            media.volumes = None;
            media.light = None;
        }
        if media.light.is_none() {
            scratch.place(scene.device(), Tenant::FroxelLight, &[])?;
        }
        media.near_range = near_range;
        media.shadow_range = settings.shadow_range;
        media.camera_medium = lighting.camera_medium;
        media.recorded[slot] = Some(Recorded {
            frame: pass.frame,
            readers,
        });
        media.volume_roots.write(slot, Self::volume(media, pass));
        let roots: [_; BATCHES] = std::array::from_fn(|b| {
            let trace = Self::trace_root(media, b, scene, pass);
            let trace = media.trace_roots[b].write(slot, trace);
            let root = self.root(media, b, scene, pass, lighting);
            (media.roots[b].write(slot, root), trace)
        });
        let (root, _) = roots[0];
        let walk_slices = media
            .light
            .as_ref()
            .and_then(|l| l.walks.as_ref())
            .map_or(GpuPtr::NULL, |w| w.slices.gpu());
        let [columns, rows, slices] = grid;
        let step = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let stage = |list: &mut CommandList<'_>, name| {
            if lighting.stage_passes {
                list.end_pass();
                list.begin_pass(name, false);
            }
        };
        list.begin_pass("froxels", false);
        if reset {
            let start = &media.lights_start;
            list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
            list.copy(media.lights.gpu().cast(), start.gpu().cast(), start.size());
        }
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        stage(list, "froxel order");
        list.dispatch(&self.order, root, [1, 1, 1]);
        step(list);
        if readers.any() {
            // With no reader at all no column can lie in an interior, and nothing reads the
            // columns.
            let column_groups = [columns.div_ceil(8), rows.div_ceil(8), 1];
            stage(list, "froxel eye column");
            list.dispatch(&self.eye_column, root, column_groups);
            step(list);
            stage(list, "froxel eye reach");
            list.dispatch(&self.eye_reach, root, column_groups);
            step(list);
        }
        if readers.fogged {
            stage(list, "froxel inject");
            list.dispatch(
                &self.inject,
                root,
                [columns.div_ceil(4), rows.div_ceil(4), slices.div_ceil(4)],
            );
            step(list);
            if let Some(args) = pass.smoke_args {
                let set = masked.take(Masked::FroxelSmoke)?;
                let smoke = set.get(Masked::FroxelSmoke).expect("taken above");
                stage(list, "froxel smoke");
                list.dispatch_indirect(smoke, root, args);
                step(list);
            }
        }
        if let Some(set) = &light {
            let kernel = |k| set.get(k).expect("taken above");
            let lists = |list: &mut CommandList<'_>| {
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
            };
            stage(list, "froxel list");
            list.dispatch(
                &self.list,
                root,
                [columns.div_ceil(8), rows.div_ceil(4), slices],
            );
            lists(list);
            // Every batch writes the records of the one before again.
            for (b, &(root, trace)) in roots.iter().enumerate() {
                let args = |offset| media.list(b, offset).cast();
                let froxels = args(offset_of!(FroxelBatch, froxels));
                if needs.interiors {
                    stage(list, "froxel walk");
                    list.dispatch_indirect(kernel(Masked::FroxelWalk), root, froxels);
                    step(list);
                }
                stage(list, "froxel sample");
                list.dispatch_indirect(kernel(Masked::FroxelSample), root, froxels);
                lists(list);
                // A winner's emitter may pass its light through a coat or fuzz, which its own
                // kernel weighs.
                if needs.view_layers {
                    stage(list, "froxel view");
                    list.dispatch_indirect(kernel(Masked::FroxelView), root, froxels);
                    step(list);
                }
                stage(list, "froxel trace");
                let jobs = args(offset_of!(FroxelBatch, jobs));
                list.dispatch_indirect(kernel(Masked::ShadowTrace), trace, jobs);
                lists(list);
                if needs.retraces {
                    stage(list, "froxel retrace");
                    let flagged = args(offset_of!(FroxelBatch, flagged));
                    list.dispatch_indirect(kernel(Masked::FroxelRetrace), root, flagged);
                    step(list);
                }
                if let Some(w) = &walks {
                    stage(list, "froxel walks");
                    list.dispatch_indirect(&self.walk_append, root, jobs);
                    step(list);
                    list.dispatch(&self.walk_slices, root, [1, 1, 1]);
                    list.barrier(
                        Stages::COMPUTE | Stages::RAY,
                        Stages::RAY,
                        Hazards::DRAW_ARGUMENTS,
                    );
                    let walk_root = PathRoot {
                        source_data: root.cast(),
                        ..w.root
                    };
                    w.pipeline.record_indirect(
                        list,
                        &w.table,
                        &walk_root,
                        &ListedLaunches {
                            header: w.header,
                            slots: w.slots,
                            extents: walk_slices.offset(b as u64),
                            launches: WALK_LAUNCHES,
                        },
                    );
                    list.barrier(Stages::RAY, Stages::COMPUTE, Hazards::empty());
                }
                stage(list, "froxel accumulate");
                list.dispatch_indirect(kernel(Masked::FroxelAccumulate), root, froxels);
                step(list);
            }
        }
        media.held = light.is_some();
        if readers.fogged {
            stage(list, "froxel integrate");
            list.dispatch(
                &self.integrate,
                root,
                [columns.div_ceil(8), rows.div_ceil(8), 1],
            );
        }
        stage(list, "froxels");
        list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        list.copy(
            media.stats.gpu().offset(slot as u64).cast(),
            media.queue.gpu().cast(),
            size_of::<FroxelQueue>() as u64,
        );
        list.end_pass();
        list.begin_pass("aerial perspective", false);
        if readers.fogged && lighting.media.ap_range > near_range {
            let groups = AERIAL_SIZE.div_ceil(8);
            list.dispatch(&self.aerial, root, [groups, groups, 1]);
        }
        if far > 0 && media.volumes.is_some() {
            let set = masked.take(Masked::FarShadow)?;
            let trace = set.get(Masked::FarShadow).expect("taken above");
            let groups = AERIAL_SIZE.div_ceil(8);
            stage(list, "far light");
            list.dispatch(&self.far_light, root, [groups, groups, 1]);
            stage(list, "far shadow trace");
            list.dispatch(
                trace,
                root,
                [columns.div_ceil(8), rows.div_ceil(4), FAR_SHELLS],
            );
            step(list);
            stage(list, "far integrate");
            list.dispatch(
                &self.far_integrate,
                root,
                [columns.div_ceil(8), rows.div_ceil(8), 1],
            );
        }
        media.far_held = far > 0 && media.volumes.is_some();
        list.barrier(
            Stages::COMPUTE | Stages::TRANSFER,
            Stages::COMPUTE | Stages::RAY | Stages::HOST,
            Hazards::empty(),
        );
        list.end_pass();
        Ok(())
    }

    /// Records media apply of `pass` into the view's radiance after the froxel passes and
    /// the paths that wrote it, where a camera segment can hold a medium and the debug view
    /// shows media apply; orders nothing after it.
    pub(crate) fn record_apply(
        &self,
        list: &mut CommandList<'_>,
        scene: &SceneLighting,
        view: &mut LightingView,
        pass: &ViewPass,
        lighting: &ViewLighting,
        masked: MaskedFrame<'_>,
    ) -> Result<(), Error> {
        let extent = view.extent();
        let radiance = view.radiance_storage();
        let layers = view.layer_guides(pass.frame);
        let dof_background = view.dof_background_store(pass.frame);
        let overlay_front = view.overlay_front_words(pass.frame);
        let medium_guide = view.medium_guide_storage();
        let media = &mut view.media;
        let slot = (pass.frame % FRAME_SLOTS as u64) as usize;
        let readers = media
            .recorded(pass.frame)
            .map_or(Readers::NONE, |r| r.readers);
        media.particle_frames[slot] = pass.particle_lighting.then_some(pass.frame);
        let guides = (layers, overlay_front);
        let particles = self.particle_lighting(media, readers, scene, pass, lighting, guides);
        let particles = media.particles.write(slot, particles);
        let mode = apply_mode(lighting, pass.scene_features);
        // Where the frame's froxel passes ran for a reader of the fog and the view shows it.
        let kernel = if masked.runs.media_apply {
            Masked::MediaApply
        } else if masked.runs.media_reference {
            Masked::MediaReference
        } else {
            return Ok(());
        };
        if !readers.fogged {
            return Ok(());
        }
        let set = masked.take(kernel)?;
        let apply = set.get(kernel).expect("taken above");
        let root = media.apply_roots.write(
            slot,
            MediaApplyRoot {
                froxels: media.roots[0].at(slot),
                lighting: particles,
                layers,
                radiance,
                dof_background,
                medium_guide: medium_guide.unwrap_or(StorageImageIndex::NONE),
                mode,
                segment_steps: lighting.media.segment_steps,
                proxy_rays: lighting.media.proxy_shadow_rays.min(MAX_PROXY_RAYS),
            },
        );
        let [w, h] = extent;
        media.applied = Some(pass.frame);
        list.begin_pass("media apply", false);
        list.dispatch(apply, root, [w.div_ceil(8), h.div_ceil(8), 1]);
        list.end_pass();
        Ok(())
    }
}
