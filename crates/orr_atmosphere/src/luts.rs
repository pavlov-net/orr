//! One atmosphere's GPU state and the LUT passes recorded at the scene compute point.

use orr::Result;
use orr::gpu::{
    AddressMode, Allocation, ComputePipeline, Device, Filter, Format, GpuPtr, Hazards, ImageSlots,
    MemoryKind, PipelineJobs, SamplerDesc, SpecData, Stages, StorageImageIndex, Texture,
    TextureDesc, TextureIndex, TextureKind, TextureMemory, TextureUsage, ViewDesc,
};
use orr::math::{DVec3, Vec3};
use orr::scene::{LightId, SceneCompute};
use orr_shaders::bytemuck::Zeroable;

use crate::block::{self, PASSES};
use crate::shaders::luts::{MODULE, Root};
use crate::shaders::types::{AtmosphereGpu, AtmosphereGroups, FoldGpu};
use crate::shaders::{
    atmosphere::{
        MS_ALTITUDES, MS_AZIMUTHS, MS_LIGHT_ZENITHS, MS_RAY_ZENITHS, MS_VIEW_ZENITHS,
        SKY_VIEW_GROUND_SCALE,
    },
    luts::{MS_FIRST_AZIMUTHS, MS_MODES},
};
use crate::{Atmosphere, MAX_EXTRA_VIEWS, MAX_FOLDED_LIGHTS, MAX_SKY_LIGHTS};

/// Transmittance LUT texels: zenith cosine (Bruneton's distance mapping) by altitude.
pub const TRANSMITTANCE_SIZE: [u32; 2] = [256, 128];
/// Multiple-scattering table texels, as `atmosphere.slang` has them: altitude, the light's zenith
/// cosine, the view's zenith cosine and the azimuth between the view and the light.
pub const MULTIPLE_SCATTERING_SIZE: [u32; 4] =
    [MS_ALTITUDES, MS_LIGHT_ZENITHS, MS_VIEW_ZENITHS, MS_AZIMUTHS];
/// Azimuth texels of the radiance of the orders past the first.
const MS_LATER_AZIMUTHS: u32 = 8;
/// The last scattering order the table sums; a tail stands for the rest.
const MS_LAST_ORDER: u32 = 6;
/// The extent of one layer of the in-scatter tables.
const MS_SIZE: [u32; 3] = [
    MS_VIEW_ZENITHS * MS_AZIMUTHS,
    MS_LIGHT_ZENITHS,
    MS_ALTITUDES,
];
/// Entries of the build's radiance table, its phase operator and what else it keeps
/// (`luts.slang`'s `MS_AUX_*`).
const MS_RADIANCE_ENTRIES: u64 =
    (MS_ALTITUDES * MS_LIGHT_ZENITHS * MS_RAY_ZENITHS * MS_AZIMUTHS) as u64 * PASSES as u64;
const MS_KERNEL_ENTRIES: u64 = (MS_ALTITUDES * MS_VIEW_ZENITHS * MS_MODES * MS_RAY_ZENITHS) as u64;
const MS_AUX_ENTRIES: u64 = MS_RAY_ZENITHS as u64
    + (MS_ALTITUDES * MS_LIGHT_ZENITHS) as u64 * PASSES as u64
    + MS_LIGHT_ZENITHS as u64 * PASSES as u64;
/// Sky-view LUT texels: longitude by warped latitude.
pub const SKY_VIEW_SIZE: [u32; 2] = [400, 200];
/// Entries of the ground irradiance table, over the light's zenith cosine.
const GROUND_SIZE: u32 = 64;

/// Sky-view LUTs: the focus view's and up to [`MAX_EXTRA_VIEWS`] more.
const SKY_VIEWS: usize = 1 + MAX_EXTRA_VIEWS as usize;

/// An eye this far from the focus gets a sky-view LUT of its own, by [`Eye::separation`], m.
const VIEW_ENTER: f32 = 25.0;
/// An extra LUT this far from the focus is read alone; nearer, it is blended with the focus LUT,
/// rising from nothing at [`VIEW_ENTER`], m.
const VIEW_FULL: f32 = 50.0;
/// Eyes this close to an extra LUT's eye share it, m.
const VIEW_SHARE: f32 = 25.0;

/// The focus altitudes over which lighting's bake turns from the sky at the focus to the sky at
/// the ground beneath it, m.
const GROUND_FADE: [f32; 2] = [5_000.0, 30_000.0];

/// Where a sky-view LUT is marched from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Eye {
    zenith: Vec3,
    altitude: f32,
}

impl Eye {
    fn new(d: &Atmosphere, p: DVec3) -> Self {
        let up = d.up.as_dvec3().normalize();
        let radius = f64::from(d.planet_radius);
        let from_top = p - d.planet_top;
        let from_center = from_top + up * radius;
        let r = from_center.length();
        // `r - radius`, without subtracting two lengths of the planet's size.
        let altitude = (from_top.length_squared() + 2.0 * radius * from_top.dot(up)) / (r + radius);
        Self {
            zenith: (from_center / r).as_vec3(),
            altitude: altitude.max(0.0) as f32,
        }
    }

    /// How far apart the skies of two eyes are, as a difference of altitude, m: the distance along
    /// the ground, which turns the zenith and the light with it, counts for its
    /// [`SKY_VIEW_GROUND_SCALE`]th part. `atmosphere_sky_view_index` measures the same.
    fn separation(self, other: Self, radius: f32) -> f32 {
        let ground = radius / SKY_VIEW_GROUND_SCALE as f32 * (self.zenith - other.zenith).length();
        (self.altitude - other.altitude).hypot(ground)
    }

    fn pack(self) -> [f32; 4] {
        self.zenith.extend(self.altitude).to_array()
    }
}

/// The eyes of the extra sky-view LUTs for views from `eyes`, given the focus; returns how many of
/// `out` it filled. Eyes more than [`VIEW_ENTER`] from the focus are placed farthest first; an eye
/// within [`VIEW_SHARE`] of a LUT already placed shares it.
fn assign_views(
    radius: f32,
    focus: Eye,
    eyes: impl Iterator<Item = Eye> + Clone,
    out: &mut [Eye],
) -> usize {
    let mut count = 0;
    while count < out.len() {
        let placed = &out[..count];
        let Some(eye) = eyes
            .clone()
            .filter(|e| {
                e.separation(focus, radius) > VIEW_ENTER
                    && placed.iter().all(|p| p.separation(*e, radius) > VIEW_SHARE)
            })
            .min_by(|a, b| {
                b.separation(focus, radius)
                    .total_cmp(&a.separation(focus, radius))
            })
        else {
            break;
        };
        out[count] = eye;
        count += 1;
    }
    count
}

/// How much of an extra LUT `separation` from the focus a view reads, the rest coming from the
/// focus LUT: 0 at [`VIEW_ENTER`], rising linearly to 1 at [`VIEW_FULL`], so the sky changes
/// smoothly as an eye moves through the threshold.
fn view_weight(separation: f32) -> f32 {
    ((separation - VIEW_ENTER) / (VIEW_FULL - VIEW_ENTER)).clamp(0.0, 1.0)
}

/// The share of lighting's bake that is the sky at the ground beneath a focus at `altitude`.
fn ground_weight(altitude: f32) -> f32 {
    let [from, to] = GROUND_FADE;
    let x = ((altitude - from) / (to - from)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// A LUT texture with its sampled and storage views.
struct Lut {
    texture: Texture,
    sampled: TextureIndex,
    storage: StorageImageIndex,
    _slots: ImageSlots,
}

impl Lut {
    fn new(device: &Device, size: [u32; 2], layers: u32, name: &str) -> Result<Self> {
        let desc = TextureDesc {
            layers,
            ..TextureDesc::d2(
                Format::Rgba32Float,
                size[0],
                size[1],
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            )
        };
        Self::with(device, &desc, name)
    }

    /// A 3D texture of `extent` of encoded logs (`atmosphere_ms_encode`).
    fn volume(device: &Device, extent: [u32; 3], name: &str) -> Result<Self> {
        let desc = TextureDesc {
            kind: TextureKind::D3,
            format: Format::Rgba16Unorm,
            extent,
            mips: 1,
            layers: 1,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
        };
        Self::with(device, &desc, name)
    }

    fn with(device: &Device, desc: &TextureDesc, name: &str) -> Result<Self> {
        let texture = device.create_texture(desc, TextureMemory::Dedicated, name)?;
        let mut slots = ImageSlots::new(device);
        Ok(Self {
            sampled: slots.sampled(&texture, &ViewDesc::default())?,
            storage: slots.storage(&texture, &ViewDesc::default())?,
            texture,
            _slots: slots,
        })
    }
}

struct Pipelines {
    transmittance: ComputePipeline,
    ms_kernel: ComputePipeline,
    ms_single: ComputePipeline,
    ms_scatter: ComputePipeline,
    ms_gather: ComputePipeline,
    ms_fog: ComputePipeline,
    ground_irradiance: ComputePipeline,
    fold: ComputePipeline,
    sky_view: ComputePipeline,
    sky_view_fog: ComputePipeline,
}

/// Workgroups of $8 \times 8$ threads over a LUT.
fn tiles(size: [u32; 2]) -> [u32; 3] {
    [size[0].div_ceil(8), size[1].div_ceil(8), 1]
}

/// Workgroups of 8x8x1 threads over a volume.
fn volume_tiles(size: [u32; 3]) -> [u32; 3] {
    [size[0].div_ceil(8), size[1].div_ceil(8), size[2]]
}

/// One atmosphere's GPU state: its LUTs, the fold of candidate lights and the
/// [`AtmosphereGpu`] block that [`AtmosphereState::data`] points at.
///
/// After a [`set`](Self::set), the next [`record`](Self::record) rebuilds the transmittance,
/// multiple-scattering and ground irradiance tables, which depend only on the medium. The
/// multiple-scattering table sums the second to the sixth scattering order and a geometric tail for
/// the rest, each order's in-scatter computed from the last one's radiance with the medium's phase
/// functions, so the light the aerosol and fog scatter forward stays toward the light. The phase
/// functions' operator is rebuilt only when the aerosol's asymmetry, the fog's droplet diameter or
/// falloff height, or the radii change. Every `record` refolds the candidate lights
/// and rebuilds the sky-view LUTs, each from
/// [`near_range`](orr::lighting::SceneLightingSettings::near_range) on and from its eye, in
/// [`SPECTRAL_GROUPS`](crate::spectrum::SPECTRAL_GROUPS) wavelength groups summed to Rec.2020: one
/// at the scene focus, one for each other view far enough from it, and one at the ground beneath a
/// focus high above it (see `record`). An eye may be anywhere outside the planet, above the top of
/// the atmosphere too.
pub struct AtmosphereState {
    desc: Atmosphere,
    bake_at_ground: bool,
    medium_changed: bool,
    discarded: bool,
    pipelines: Pipelines,
    /// The block as the next `record` writes it.
    record: AtmosphereGpu,
    block: Allocation<AtmosphereGpu>,
    groups: Allocation<[AtmosphereGroups; PASSES]>,
    _fold: Allocation<FoldGpu>,
    _ground: Allocation<[f32; 4]>,
    transmittance: Lut,
    multiple_scattering: Lut,
    /// The build's tables: one order's in-scatter as the next march reads it, one order's
    /// radiance, the phase operator, what else the build keeps, the running sum of the orders and
    /// the order's sky irradiance on the ground.
    ms_march: Lut,
    ms_radiance: Allocation<[f32; 4]>,
    ms_kernel: Allocation<[f32; 4]>,
    ms_aux: Allocation<[f32; 4]>,
    ms_sum: Allocation<[f32; 4]>,
    ms_ground: Allocation<[f32; 4]>,
    /// The planet and top radii, aerosol asymmetry, droplet diameter and, with height fog, the
    /// fog's falloff height, which places the table's altitude rows, the phase operator was built
    /// for.
    ms_kernel_for: Option<[f32; 5]>,
    sky_views: Vec<Lut>,
    /// The sky at the ground beneath the focus.
    ground_view: Lut,
}

fn check(desc: &Atmosphere) {
    assert!(
        (1..=MAX_FOLDED_LIGHTS).contains(&desc.sky_lights),
        "sky_lights is 1..={MAX_FOLDED_LIGHTS}"
    );
    assert!(
        desc.planet_radius > 0.0 && desc.top_radius > desc.planet_radius,
        "the top of the atmosphere is above the planet"
    );
    assert!(desc.up.length() > 0.0, "up is a direction");
    assert!(
        desc.rayleigh.scale_height > 0.0
            && desc.aerosol.scale_height > 0.0
            && desc.ozone.half_width > 0.0,
        "scale heights and the ozone half width are positive"
    );
    if let Some(f) = desc.height_fog {
        assert!(
            f.falloff_height > 0.0,
            "height fog falls off over a positive height"
        );
    }
}

impl AtmosphereState {
    /// Allocates the LUTs, their heap slots and the block on the device of `jobs`, which makes
    /// the pipelines: [`orr::Renderer::pipeline_jobs`]. Nothing is allocated after this.
    /// `extra_views`, at most
    /// [`MAX_EXTRA_VIEWS`], is how many sky-view LUTs it holds for views other than the focus
    /// view.
    pub fn new(jobs: &PipelineJobs, desc: &Atmosphere, extra_views: u32) -> Result<Self> {
        check(desc);
        let device = jobs.device();
        let pipeline = |entry| jobs.compute(&MODULE, entry, SpecData::default(), entry);
        assert!(
            extra_views <= MAX_EXTRA_VIEWS,
            "at most {MAX_EXTRA_VIEWS} extra views"
        );
        let sampler = device.sampler(&SamplerDesc {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Nearest,
            address: [AddressMode::Repeat; 3],
            ..SamplerDesc::default()
        })?;
        let layers = PASSES as u32 + 1;
        let transmittance = Lut::new(
            device,
            TRANSMITTANCE_SIZE,
            layers,
            "atmosphere transmittance",
        )?;
        let [w, h, d] = MS_SIZE;
        let multiple_scattering =
            Lut::volume(device, [w, h, d * layers], "atmosphere multiple scattering")?;
        let ms_march = Lut::volume(
            device,
            [w, h, d * PASSES as u32],
            "atmosphere scattering order in-scatter",
        )?;
        let buffer =
            |entries: u64, name: &str| device.gpu_malloc(MemoryKind::DeviceLocal, entries, name);
        let ms_radiance = buffer(MS_RADIANCE_ENTRIES, "atmosphere scattering order radiance")?;
        let ms_kernel = buffer(MS_KERNEL_ENTRIES, "atmosphere phase operator")?;
        let ms_aux = buffer(MS_AUX_ENTRIES, "atmosphere scattering build")?;
        let ms_sum = buffer(
            u64::from(w * h * d) * PASSES as u64,
            "atmosphere scattering order sum",
        )?;
        let ms_ground = buffer(
            u64::from(MS_LIGHT_ZENITHS) * PASSES as u64,
            "atmosphere scattering order ground irradiance",
        )?;
        let sky_views = (0..=extra_views)
            .map(|_| Lut::new(device, SKY_VIEW_SIZE, 3, "atmosphere sky view"))
            .collect::<Result<Vec<_>>>()?;
        let ground_view = Lut::new(
            device,
            SKY_VIEW_SIZE,
            3,
            "atmosphere sky view at the ground",
        )?;
        let block = device.gpu_malloc(MemoryKind::DeviceLocal, 1, "atmosphere")?;
        let groups = device.gpu_malloc(MemoryKind::DeviceLocal, 1, "atmosphere groups")?;
        let fold = device.gpu_malloc(MemoryKind::DeviceLocal, 1, "atmosphere fold")?;
        let ground = device.gpu_malloc(
            MemoryKind::DeviceLocal,
            u64::from(GROUND_SIZE) * PASSES as u64,
            "atmosphere ground irradiance",
        )?;
        let mut record = AtmosphereGpu::zeroed();
        record.groups = groups.gpu().cast();
        record.fold = fold.gpu();
        record.ground_irradiance = ground.gpu();
        record.transmittance = transmittance.sampled;
        record.multiple_scattering = multiple_scattering.sampled;
        record.sampler = sampler;
        record.sky_view = [TextureIndex::NONE; SKY_VIEWS + 1];
        for (i, lut) in sky_views.iter().enumerate() {
            record.sky_view[i] = lut.sampled;
        }
        record.sky_view[SKY_VIEWS] = ground_view.sampled;
        record.sky_view_count = 1;
        record.sky_view_weight[0] = 1.0;
        record.multiple_scattering_scale = 1.0;
        record.fold_reset = 1;
        block::medium(desc, &mut record);
        Ok(Self {
            desc: *desc,
            bake_at_ground: false,
            medium_changed: true,
            discarded: false,
            pipelines: Pipelines {
                transmittance: pipeline("transmittance")?,
                ms_kernel: pipeline("ms_kernel")?,
                ms_single: pipeline("ms_single")?,
                ms_scatter: pipeline("ms_scatter")?,
                ms_gather: pipeline("ms_gather")?,
                ms_fog: pipeline("ms_fog")?,
                ground_irradiance: pipeline("ground_irradiance")?,
                fold: pipeline("fold")?,
                sky_view: pipeline("sky_view")?,
                sky_view_fog: pipeline("sky_view_fog")?,
            },
            record,
            block,
            groups,
            _fold: fold,
            _ground: ground,
            transmittance,
            multiple_scattering,
            ms_march,
            ms_radiance,
            ms_kernel,
            ms_aux,
            ms_sum,
            ms_ground,
            ms_kernel_for: None,
            sky_views,
            ground_view,
        })
    }

    /// Changes the medium; the next [`record`](Self::record) rebuilds every LUT.
    pub fn set(&mut self, desc: &Atmosphere) {
        check(desc);
        self.desc = *desc;
        block::medium(desc, &mut self.record);
        self.medium_changed = true;
    }

    /// The candidate lights, at most [`MAX_SKY_LIGHTS`]: ids in the scene's light table. The sky
    /// folds in the [`sky_lights`](Atmosphere::sky_lights) brightest by top-of-atmosphere
    /// luminance among those that are directional and no more than 18 deg below the horizon of
    /// the ground the focus sees;
    /// ties go to the earlier candidate. A [`Textured`](orr::scene::DiscProfile::Textured) light
    /// with zero illuminance counts with its disc integral.
    ///
    /// A folded light ranks as if up to 2% brighter (2% times its fold weight), so two nearly
    /// equal candidates do not trade places every frame.
    ///
    /// A light that joins or leaves that set fades in or out over 0.5 s of frame time, so
    /// up to [`MAX_FOLDED_LIGHTS`] lights are folded while ranks change; when more are
    /// fading, the faintest fading ones are dropped. A light keeps its fade when the list is
    /// reordered; one removed from the list leaves the sky at once.
    pub fn set_lights(&mut self, lights: &[LightId]) {
        assert!(
            lights.len() <= MAX_SKY_LIGHTS,
            "at most {MAX_SKY_LIGHTS} candidate lights"
        );
        let r = &mut self.record;
        r.candidate_count = lights.len() as u32;
        for (slot, id) in r.candidates.iter_mut().zip(lights) {
            *slot = id.0;
        }
    }

    /// For surfaces at sea level, bake their incident sky at the ground directly below the focus.
    /// This leaves the view's own altitude and aerial perspective unchanged.
    pub fn set_bake_at_ground(&mut self, on: bool) {
        self.bake_at_ground = on;
    }

    /// With the atmosphere linked as both sky and medium, let clear reference paths scatter
    /// back to the scene's ground mesh all the way to space. The default continues beyond
    /// the near range in the spectral sky with its diffuse virtual ground.
    pub fn set_trace_ground(&mut self, on: bool) {
        self.record.trace_ground = u32::from(on);
    }

    /// Whether the sky-view LUTs add multiple scattering (on by default). Off, they hold single
    /// scattering only and the ground below the horizon gets only the direct light: a view
    /// for debugging and for comparison with single-scattering references.
    pub fn set_multiple_scattering(&mut self, on: bool) {
        self.record.multiple_scattering_scale = if on { 1.0 } else { 0.0 };
    }

    /// Makes the next [`record`](Self::record) set every fold weight to its target instead of
    /// fading: for a cut or a jump in the time of day, where a fade would show the old lights.
    pub fn skip_fades(&mut self) {
        self.record.fold_reset = 1;
    }

    /// The block, for [`SceneWriter::set_environment`](orr::scene::SceneWriter::set_environment)
    /// and [`set_medium`](orr::scene::SceneWriter::set_medium), with [`record`](Self::record)
    /// running every frame before the kernels that read it.
    pub fn data(&self) -> GpuPtr<AtmosphereGpu> {
        self.block.gpu()
    }

    /// Records [`Self::record`] followed by the clouds' weather, airflow and shadow passes.
    /// Give the scene [`crate::CloudState::data`] for both the environment and the medium.
    pub fn record_with_clouds(
        &mut self,
        cx: &mut SceneCompute<'_, '_>,
        eyes: &[DVec3],
        clouds: &mut crate::CloudState,
    ) -> Result<()> {
        self.record(cx, eyes)?;
        clouds.record(cx, self.data(), &self.desc, self.record.sky_view_eye[0])
    }

    /// Records the atmosphere's passes for the scene `cx` hands over: the medium's tables
    /// after a [`set`](Self::set), then the fold, which steps the fades by the scene's
    /// `delta_time`, and the sky-view LUTs. Its writes are visible to every later stage of the
    /// list.
    ///
    /// `eyes` are the world positions of the scene's other views this frame. The focus LUT is
    /// marched from the scene focus ([`planet_top`](Atmosphere::planet_top) without one). An eye
    /// more than 25 m above or below it, or 2.5 km along the ground, gets an extra LUT of its own,
    /// farthest eyes first; eyes as near to an extra LUT's eye share it. Every view reads the
    /// nearest LUT, so eyes left over once the extra LUTs run out read that one. An extra LUT less
    /// than twice as far from the focus is read blended with the focus LUT, from none of it at 25 m
    /// to all of it at 50 m, so an eye crossing 25 m sees no step.
    ///
    /// Sky light on surfaces comes from one environment for the whole scene. Unless
    /// [`set_bake_at_ground`](Self::set_bake_at_ground) is on, it turns from the sky at the
    /// focus to the sky at the ground beneath it as the focus rises from 5 to 30 km.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>, eyes: &[DVec3]) -> Result<()> {
        let d = &self.desc;
        let radius = d.planet_radius;
        let position = cx.foci.first().map_or(d.planet_top, |f| f.position);
        let focus = Eye::new(d, position);
        let mut placed = [focus; SKY_VIEWS];
        let views = 1 + assign_views(
            radius,
            focus,
            eyes.iter().map(|&e| Eye::new(d, e)),
            &mut placed[1..self.sky_views.len()],
        );
        let r = &mut self.record;
        block::anchor(d, position, r);
        r.scene = cx.root.address().0;
        r.sky_view_count = views as u32;
        r.sky_view_weight[0] = 1.0;
        for (i, eye) in placed[..views].iter().enumerate() {
            r.sky_view_eye[i] = eye.pack();
            if i > 0 {
                r.sky_view_weight[i] = view_weight(eye.separation(focus, radius));
            }
        }
        let ground = Eye {
            altitude: 0.0,
            ..focus
        };
        r.sky_view_eye[SKY_VIEWS] = ground.pack();
        r.ground_weight = if self.bake_at_ground {
            1.0
        } else {
            ground_weight(focus.altitude)
        };

        let block = cx.put(&self.record)?;
        self.record.fold_reset = 0;
        cx.cmd.copy(
            self.block.gpu().cast(),
            block.cast(),
            size_of::<AtmosphereGpu>() as u64,
        );
        if self.medium_changed {
            let groups = cx.put(&block::groups(&self.desc))?;
            cx.cmd.copy(
                self.groups.gpu().cast(),
                groups.cast(),
                size_of::<[AtmosphereGroups; PASSES]>() as u64,
            );
        }
        if !self.discarded {
            cx.cmd.discard(&self.transmittance.texture);
            cx.cmd.discard(&self.multiple_scattering.texture);
            cx.cmd.discard(&self.ms_march.texture);
            for lut in self.sky_views.iter().chain([&self.ground_view]) {
                cx.cmd.discard(&lut.texture);
            }
            self.discarded = true;
        }
        cx.cmd
            .barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());

        let base = Root {
            atmosphere: self.block.gpu(),
            ground: self.ms_ground.gpu(),
            radiance: self.ms_radiance.gpu(),
            kernel: self.ms_kernel.gpu(),
            aux: self.ms_aux.gpu(),
            sum: self.ms_sum.gpu(),
            output: StorageImageIndex::NONE,
            view: 0,
            input: TextureIndex::NONE,
            table: StorageImageIndex::NONE,
            order: 0,
            azimuths: 0,
            last: 0,
            march: StorageImageIndex::NONE,
        };
        if self.medium_changed {
            cx.cmd.begin_pass("atmosphere medium", false);
            let t = cx.put_root(&Root {
                output: self.transmittance.storage,
                ..base
            })?;
            cx.cmd
                .dispatch(&self.pipelines.transmittance, t, tiles(TRANSMITTANCE_SIZE));
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let compute = |cx: &mut SceneCompute<'_, '_>| {
                cx.cmd
                    .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            };
            let r = &self.record;
            let kernel_for = [
                r.planet_radius,
                r.top_radius,
                r.aerosol_asymmetry,
                r.fog_diameter,
                if r.fog_density > 0.0 {
                    r.fog_falloff
                } else {
                    0.0
                },
            ];
            if self.ms_kernel_for != Some(kernel_for) {
                let k = cx.put_root(&base)?;
                cx.cmd.dispatch(
                    &self.pipelines.ms_kernel,
                    k,
                    [MS_VIEW_ZENITHS, MS_ALTITUDES, 1],
                );
                self.ms_kernel_for = Some(kernel_for);
            }
            let fog = self.record.fog_density > 0.0;
            let s = cx.put_root(&base)?;
            cx.cmd.dispatch(
                &self.pipelines.ms_single,
                s,
                volume_tiles([
                    MS_RAY_ZENITHS * MS_FIRST_AZIMUTHS,
                    MS_LIGHT_ZENITHS,
                    MS_ALTITUDES,
                ]),
            );
            compute(cx);
            for order in 2..=MS_LAST_ORDER {
                let d = cx.put_root(&Root {
                    table: self.multiple_scattering.storage,
                    order,
                    last: MS_LAST_ORDER,
                    azimuths: if order == 2 {
                        MS_FIRST_AZIMUTHS
                    } else {
                        MS_LATER_AZIMUTHS
                    },
                    march: self.ms_march.storage,
                    ..base
                })?;
                cx.cmd.dispatch(
                    &self.pipelines.ms_scatter,
                    d,
                    [MS_LIGHT_ZENITHS, MS_ALTITUDES, 1],
                );
                compute(cx);
                if order < MS_LAST_ORDER {
                    let r = cx.put_root(&Root {
                        input: self.ms_march.sampled,
                        azimuths: MS_LATER_AZIMUTHS,
                        ..base
                    })?;
                    cx.cmd.dispatch(
                        &self.pipelines.ms_gather,
                        r,
                        volume_tiles([
                            MS_RAY_ZENITHS * MS_LATER_AZIMUTHS,
                            MS_LIGHT_ZENITHS,
                            MS_ALTITUDES,
                        ]),
                    );
                    compute(cx);
                }
            }
            if fog {
                let f = cx.put_root(&Root {
                    input: self.ms_march.sampled,
                    table: self.multiple_scattering.storage,
                    ..base
                })?;
                cx.cmd
                    .dispatch(&self.pipelines.ms_fog, f, volume_tiles(MS_SIZE));
                compute(cx);
            }
            let g = cx.put_root(&base)?;
            cx.cmd.dispatch(
                &self.pipelines.ground_irradiance,
                g,
                [GROUND_SIZE, PASSES as u32, 1],
            );
            cx.cmd.end_pass();
            self.medium_changed = false;
        }

        cx.cmd.begin_pass("atmosphere sky view", false);
        let f = cx.put_root(&base)?;
        cx.cmd.dispatch(&self.pipelines.fold, f, [1, 1, 1]);
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        let ground = (self.record.ground_weight > 0.0).then_some((SKY_VIEWS, &self.ground_view));
        for (i, lut) in self.sky_views[..views].iter().enumerate().chain(ground) {
            let s = cx.put_root(&Root {
                output: lut.storage,
                view: i as u32,
                ..base
            })?;
            let pipeline = if self.record.fog_density > 0.0 {
                &self.pipelines.sky_view_fog
            } else {
                &self.pipelines.sky_view
            };
            cx.cmd.dispatch(pipeline, s, tiles(SKY_VIEW_SIZE));
        }
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        cx.cmd.end_pass();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RADIUS: f32 = 6_360_000.0;

    fn above(altitude: f32) -> Eye {
        Eye {
            zenith: Vec3::Y,
            altitude,
        }
    }

    fn assign(focus: f32, eyes: &[f32], capacity: usize) -> Vec<f32> {
        let mut out = vec![Eye::default(); capacity];
        let eyes = eyes.iter().map(|&h| above(h));
        let n = assign_views(RADIUS, above(focus), eyes, &mut out);
        out[..n].iter().map(|e| e.altitude).collect()
    }

    #[test]
    fn eyes_around_the_planet() {
        let d = Atmosphere::earth(DVec3::new(10.0, -3.0, 5.0), Vec3::Y);
        let center = d.planet_top - DVec3::Y * f64::from(RADIUS);
        for (dir, altitude) in [(DVec3::X, 400_000.0), (DVec3::NEG_Y, 2.0), (DVec3::Y, 0.25)] {
            let eye = Eye::new(&d, center + dir * (f64::from(RADIUS) + altitude));
            assert_eq!(eye.zenith, dir.as_vec3());
            assert!((f64::from(eye.altitude) - altitude).abs() < 1e-6 * altitude.max(1.0));
        }
        // Two eyes 4 km apart along the ground are as far apart as 40 m of altitude.
        let a = Eye::new(&d, d.planet_top);
        let b = Eye::new(&d, d.planet_top + DVec3::new(4000.0, -1.258, 0.0));
        assert!((a.separation(b, RADIUS) - 40.0).abs() < 0.1);
    }

    #[test]
    fn thresholds() {
        assert!(assign(100.0, &[124.0, 76.0, 100.0], 4).is_empty());
        assert_eq!(assign(100.0, &[126.0], 4), [126.0]);
        assert_eq!(assign(100.0, &[74.0], 4), [74.0]);
    }

    #[test]
    fn sharing_and_overflow() {
        // Within 25 m of a placed LUT shares it; the farthest eye places it.
        assert_eq!(assign(0.0, &[60.0, 80.0, 100.0], 4), [100.0, 60.0]);
        assert_eq!(assign(0.0, &[-60.0, 60.0], 4), [-60.0, 60.0]);
        // More eyes than LUTs: the farthest get them, the rest read the nearest.
        assert_eq!(
            assign(0.0, &[100.0, 1000.0, 400.0, 10_000.0], 2),
            [10_000.0, 1000.0]
        );
        assert!(assign(0.0, &[500.0], 0).is_empty());
    }
}
