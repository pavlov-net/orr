//! The clouds' GPU state and the passes recorded at the scene compute point.

use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::time::Duration;

use orr::Result;
use orr::gpu::{
    AddressMode, Allocation, CommandList, ComputePipeline, Device, Filter, Format, GpuPtr, Hazards,
    ImageSlots, MemoryKind, QueueKind, SamplerDesc, ShaderStage, SpecData, Stages,
    StorageImageIndex, Texture, TextureDesc, TextureIndex, TextureKind, TextureMemory,
    TextureRegion, TextureUsage, ViewDesc,
};
use orr::math::{DMat3, DVec3, Vec3};
use orr::scene::SceneCompute;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_shaders::bytemuck::Zeroable;

use crate::flow::{Flow, Planet, STATE_BYTES, ground_axes};
use crate::noise::{CELLS, Noise, hash};
use crate::shaders::clouds::{
    NOISE_MIPS, NOISE_SCALES, NOISE_SIZE, SHADOW_LAYERS, SHADOW_LEVELS, SHADOW_SIZE, WEATHER_BLOCK,
    WEATHER_HEIGHT, WEATHER_WIDTH,
};
use crate::shaders::{shadow, weather};
use crate::store;
use crate::{
    ClearGpu, Clouds, CloudsGpu, Droplets, Ground, MODES, SUN_SIZE, ShadowFrame, Slab, Wind,
};

/// The size the noise repeats at in its coarsest scale, m, whose features span a few texels of
/// the weather map, and how many times smaller each next scale's is: not a whole number, so the tiles never line
/// up.
const COARSEST: f64 = 97_000.0;
const FINER: f64 = 7.1;
/// The noise's standard deviation at the coarsest scale over the weather map's.
const COARSEST_DEVIATION: f64 = 0.7;
/// The turn between two scales of the noise.
fn noise_turn() -> DMat3 {
    DMat3::from_axis_angle(DVec3::new(0.51, 0.67, 0.54).normalize(), 1.13)
}

/// Rows of the rotation that undoes `seconds` of the wind `turn` ([`Wind`]) on a planet of `radius` m.
pub(crate) fn carried_back(turn: Vec3, seconds: f64, radius: f64) -> [[f32; 4]; 3] {
    let speed = turn.as_dvec3().length();
    let back = if speed > 0.0 {
        let angle = (speed / radius * seconds).rem_euclid(TAU);
        DMat3::from_axis_angle(turn.as_dvec3() / speed, -angle)
    } else {
        DMat3::IDENTITY
    };
    [0, 1, 2].map(|i| back.row(i).as_vec3().extend(0.0).to_array())
}

/// How fast turbulence in small cumulus loses its energy, m^2/s^3 (Siebert et al. 2006, J. Atmos.
/// Sci. 63). Air in features of size l turns over at $(\epsilon l)^{1/3}$ (Kolmogorov 1941).
const DISSIPATION: f64 = 1e-3;
/// How fast ice falls, m/s (Hogan and Kew 2005, Q. J. R. Meteorol. Soc. 131).
const ICE_FALL: f64 = 0.8;
/// The share of the planet's radius the noise climbs in one generation, which draws its features
/// together by as much.
const CLIMB: f64 = 0.04;

/// How the noise of one scale stands at a time.
struct Risen {
    now: [f32; 4],
    next: [f32; 4],
    change: f32,
}

/// Clouds condense at their base, climb and dissolve as the noise rises through the height profile
/// that shapes them, each size at the speed of air in eddies of that size, so small ones live for
/// minutes and large ones for hours. The noise climbs away from the planet's center, so before it
/// has gone far another generation takes over, in the time its features turn over.
fn risen(speed: f64, feature: f64, seconds: f64, radius: f64, salt: u32) -> Risen {
    let period = CLIMB * radius / speed.abs();
    let generation = (seconds / period).floor();
    let into = seconds - generation * period;
    let offset = |generation: f64| {
        // The first is the noise as it is.
        let n = generation as i64 as u32;
        [0, 1, 2].map(|axis| {
            if n == 0 {
                return 0.0;
            }
            let h = hash(n, salt, axis, 0);
            (h[0] >> 8) as f32 / 16_777_216.0
        })
    };
    let at = |generation: f64, into: f64| {
        let [x, y, z] = offset(generation);
        [x, y, z, (speed * into / radius) as f32]
    };
    let change = feature / speed.abs();
    Risen {
        now: at(generation, into),
        next: at(generation + 1.0, into - period),
        change: ((into - period) / change + 1.0).max(0.0) as f32,
    }
}

/// Width of the nearest shadow map, m.
const NEAREST_SHADOW: f32 = 12_000.0;
/// The fewest steps of a shadow map's lines.
const SHADOW_STEPS: u32 = 64;

pub(crate) struct Image {
    pub(crate) texture: Texture,
    pub(crate) sampled: TextureIndex,
    pub(crate) storage: StorageImageIndex,
    _slots: ImageSlots,
}

impl Image {
    pub(crate) fn new(device: &Device, desc: &TextureDesc, name: &str) -> Result<Self> {
        let texture = device.create_texture(desc, TextureMemory::Dedicated, name)?;
        let mut slots = ImageSlots::new(device);
        let sampled = slots.sampled(&texture, &ViewDesc::default())?;
        let storage = if desc.usage.contains(TextureUsage::STORAGE) {
            slots.storage(&texture, &ViewDesc::default())?
        } else {
            StorageImageIndex::NONE
        };
        Ok(Self {
            texture,
            sampled,
            storage,
            _slots: slots,
        })
    }
}

/// How long a few of the airflow's steps may take before the GPU counts as lost.
const WAIT: Duration = Duration::from_secs(60);

/// The altitude of the airflow's top over that of the clouds' shell: room above the clouds in which
/// waves are damped before they would come back down.
const FLOW_TOP: f32 = 1.5;

/// The relief under the clouds: its heights, waiting to be copied until `uploaded`, and the air's flow
/// over them.
struct Relief {
    heights: Image,
    texels: Allocation<f32>,
    uploaded: bool,
    axes: [Vec3; 3],
    width: f64,
    flow: Flow,
}

/// Texels waiting to be copied into a texture's mip.
struct Staged {
    image: usize,
    mip: u32,
    texels: Allocation<u8>,
}

const COPIED: TextureUsage = TextureUsage::SAMPLED;

fn volume(format: Format, extent: [u32; 3], mips: u32) -> TextureDesc {
    TextureDesc {
        kind: TextureKind::D3,
        format,
        extent,
        mips,
        layers: 1,
        usage: COPIED,
    }
}

/// One planet's clouds on the GPU: the weather map, the noise, the slab tables, the sun shadow maps
/// and the [`CloudsGpu`] block that [`data`](Self::data) points at.
///
/// Give the scene [`data`](Self::data) for both its environment and its medium, in kernels that
/// link `CloudySky` and `CloudyAir`. A scene of the same kernels without clouds takes [`ClearAir`]'s.
pub struct CloudState {
    desc: Clouds,
    weather_changed: bool,
    uploaded: bool,
    weather: ComputePipeline,
    bounds: ComputePipeline,
    frame: ComputePipeline,
    map: ComputePipeline,
    record: CloudsGpu,
    clock: f64,
    /// The clock of the last frame recorded.
    shown: Option<f64>,
    block: Allocation<CloudsGpu>,
    frame_block: Allocation<ShadowFrame>,
    /// The noise, then the slab tables, as `staged` indexes them.
    images: Vec<Image>,
    staged: Vec<Staged>,
    weather_map: Image,
    weather_blocks: Image,
    weather_bounds: Image,
    shadow_map: Image,
    ground_map: Image,
    relief: Option<Relief>,
    air_store: Option<PathBuf>,
    device: Device,
}

pub(crate) fn pipeline(
    device: &Device,
    module: &'static orr_shaders::ShaderModule,
    entry: &str,
) -> Result<ComputePipeline> {
    let stage = ShaderStage::new(device, module, entry, SpecData::default())?;
    Ok(device.create_compute_pipeline(&stage, entry)?)
}

fn halves<const N: usize>(texels: impl Iterator<Item = [f32; N]>) -> Vec<u8> {
    texels
        .flat_map(|t| t.map(half::f16::from_f32))
        .flat_map(half::f16::to_le_bytes)
        .collect()
}

impl CloudState {
    /// Solves the slab tables, builds the noise, allocates everything and creates the pipelines, on
    /// every core.
    pub fn new(device: &Device, sky: &AtmosphereState, desc: &Clouds) -> Result<Self> {
        desc.check();
        let droplets = Droplets::new(f64::from(desc.droplet_diameter), 1.0);
        let slab = Slab::new(droplets);
        let noise = Noise::new();
        let sampler = |address| {
            device.sampler(&SamplerDesc {
                mag: Filter::Linear,
                min: Filter::Linear,
                mip: Filter::Linear,
                address: [address; 3],
                ..SamplerDesc::default()
            })
        };
        let [totals, depths, suns, views] = SUN_SIZE.map(|n| n as u32);
        let n = NOISE_SIZE;
        // The tables vary slowest along the first axis; textures take depth along x, the slab's
        // total along y and the rest along z.
        let place = |rest: usize, texel: &dyn Fn(usize) -> [f32; 4]| -> Vec<u8> {
            let (totals, depths) = (totals as usize, depths as usize);
            halves(
                (0..rest)
                    .flat_map(|r| (0..totals).map(move |t| (r, t)))
                    .flat_map(|(r, t)| (0..depths).map(move |d| (t * depths + d) * rest + r))
                    .map(texel),
            )
        };
        const _: () = assert!(MODES == 8);
        let modes = |from: usize| {
            place(SUN_SIZE[2] * SUN_SIZE[3], &|i| {
                let t = slab.sun_texels()[i];
                [t[from], t[from + 1], t[from + 2], t[from + 3]]
            })
        };
        let sun = volume(Format::Rgba16Float, [depths, totals, suns * views], 1);
        let mut images = vec![
            Image::new(
                device,
                &volume(Format::Rg16Float, [n; 3], NOISE_MIPS),
                "cloud noise",
            )?,
            Image::new(device, &sun, "cloud slab sunlight")?,
            Image::new(device, &sun, "cloud slab sunlight")?,
            Image::new(
                device,
                &volume(Format::Rgba16Float, [depths, totals, views], 1),
                "cloud slab sky light",
            )?,
        ];
        images.push(Image::new(
            device,
            &TextureDesc::d2(Format::Rgba16Float, suns, totals, COPIED),
            "cloud slab flux",
        )?);
        let mut texels: Vec<(usize, u32, Vec<u8>)> = noise
            .mips
            .iter()
            .enumerate()
            .map(|(m, mip)| (0, m as u32, halves(mip.iter().copied())))
            .collect();
        texels.push((1, 0, modes(0)));
        texels.push((2, 0, modes(4)));
        texels.push((
            3,
            0,
            place(SUN_SIZE[3], &|i| [slab.sky_texels()[i], 0.0, 0.0, 0.0]),
        ));
        texels.push((
            4,
            0,
            halves(slab.flux_texels().iter().map(|&[r, t]| [r, t, 0.0, 0.0])),
        ));
        let staged = texels
            .into_iter()
            .map(|(image, mip, bytes)| {
                let mut texels = device.gpu_malloc::<u8>(
                    MemoryKind::Upload,
                    bytes.len() as u64,
                    "cloud tables",
                )?;
                texels
                    .as_mut_slice()
                    .expect("upload memory")
                    .copy_from_slice(&bytes);
                Ok(Staged { image, mip, texels })
            })
            .collect::<Result<Vec<_>>>()?;
        let written = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let weather_map = Image::new(
            device,
            &TextureDesc::d2(Format::Rgba16Unorm, WEATHER_WIDTH, WEATHER_HEIGHT, written),
            "cloud weather",
        )?;
        let blocks = |name| {
            let desc = TextureDesc::d2(
                Format::Rgba16Unorm,
                WEATHER_WIDTH / WEATHER_BLOCK,
                WEATHER_HEIGHT / WEATHER_BLOCK,
                written,
            );
            Image::new(device, &desc, name)
        };
        let weather_blocks = blocks("cloud weather blocks")?;
        let weather_bounds = blocks("cloud weather bounds")?;
        let shadow_map = Image::new(
            device,
            &TextureDesc {
                layers: SHADOW_LEVELS * SHADOW_LAYERS,
                ..TextureDesc::d2(Format::Rgba16Float, SHADOW_SIZE, SHADOW_SIZE, written)
            },
            "cloud shadows",
        )?;
        let ground_map = Image::new(
            device,
            &TextureDesc {
                layers: SHADOW_LEVELS,
                ..TextureDesc::d2(Format::R16Float, SHADOW_SIZE, SHADOW_SIZE, written)
            },
            "ground shadows",
        )?;
        let block = device.gpu_malloc(MemoryKind::DeviceLocal, 1, "clouds")?;
        let frame_block = device.gpu_malloc(MemoryKind::DeviceLocal, 1, "cloud shadow frame")?;
        let mut record = CloudsGpu::zeroed();
        record.atmosphere = sky.data();
        record.broad_share = droplets.broad_share as f32;
        record.broad_albedo = droplets.broad_albedo as f32;
        record.isotropic = droplets.isotropic as f32;
        record.draine_g = droplets.g as f32;
        record.draine_alpha = droplets.alpha as f32;
        for (k, s) in record.scales.iter_mut().enumerate() {
            let finer = FINER.powi(k as i32);
            // The spectrum of turbulence: variance over an octave falls as size to the 2/3.
            *s = [
                (finer / COARSEST) as f32,
                (COARSEST_DEVIATION * finer.powf(-1.0 / 3.0)) as f32,
                0.0,
                0.0,
            ];
        }
        let turn = noise_turn();
        record.noise_turn = [0, 1, 2].map(|i| turn.row(i).as_vec3().extend(0.0).to_array());
        for (m, v) in noise.kept.iter().enumerate() {
            record.kept[m / 4][m % 4] = *v;
        }
        record.noise = images[0].sampled;
        record.slab_sun = [images[1].sampled, images[2].sampled];
        record.slab_sky = images[3].sampled;
        record.slab_flux = images[4].sampled;
        record.weather = weather_map.sampled;
        record.weather_bounds = weather_bounds.sampled;
        record.shadow = shadow_map.sampled;
        record.ground_shadow = ground_map.sampled;
        record.wrap = sampler(AddressMode::Repeat)?;
        record.clamped = sampler(AddressMode::ClampToEdge)?;
        record.frame = frame_block.gpu();
        let mut state = Self {
            desc: *desc,
            weather_changed: true,
            uploaded: false,
            weather: pipeline(device, &weather::MODULE, "main")?,
            bounds: pipeline(device, &weather::MODULE, "bounds")?,
            frame: pipeline(device, &shadow::MODULE, "frame")?,
            map: pipeline(device, &shadow::MODULE, "map")?,
            record,
            clock: 0.0,
            shown: None,
            block,
            frame_block,
            images,
            staged,
            weather_map,
            weather_blocks,
            weather_bounds,
            shadow_map,
            ground_map,
            relief: None,
            air_store: None,
            device: device.clone(),
        };
        state.describe();
        Ok(state)
    }

    /// Changes the clouds. A new droplet diameter needs a new state.
    pub fn set(&mut self, desc: &Clouds) {
        desc.check();
        assert_eq!(
            desc.droplet_diameter, self.desc.droplet_diameter,
            "the slab tables hold one droplet diameter"
        );
        self.weather_changed |= desc.seed != self.desc.seed;
        if *desc != self.desc
            && let Some(r) = &mut self.relief
        {
            r.flow.restart();
        }
        self.desc = *desc;
        self.describe();
    }

    /// Puts relief under the clouds, once. It throws its shadow on them, and the air that carries
    /// them flows over it. The first [`record`](Self::record) after this, and one whose clock is far
    /// from the last one's or before it, runs the air for hours until it has settled and waits for
    /// that on the GPU.
    pub fn set_ground(&mut self, ground: &Ground<'_>) -> Result<()> {
        assert!(self.relief.is_none(), "the clouds already have a ground");
        assert!(ground.width > 0.0, "the ground needs a width");
        assert!(
            ground.roughness > 0.0 && ground.roughness < 10.0,
            "a roughness length is under the lowest wind's height"
        );
        assert_eq!(
            ground.heights.len(),
            (ground.size as usize).pow(2),
            "the ground is a square of texels"
        );
        let device = &self.device;
        let heights = Image::new(
            device,
            &TextureDesc::d2(Format::R32Float, ground.size, ground.size, COPIED),
            "cloud ground",
        )?;
        let mut texels = device.gpu_malloc::<f32>(
            MemoryKind::Upload,
            ground.heights.len() as u64,
            "cloud ground",
        )?;
        texels
            .as_mut_slice()
            .expect("upload memory")
            .copy_from_slice(ground.heights);
        let flow = Flow::new(device, ground)?;
        self.record.ground = heights.sampled;
        self.record.highest = ground.heights.iter().fold(0.0, |m, h| m.max(*h));
        self.record.flow = flow.shown.sampled;
        self.record.flow_most = flow.most();
        self.relief = Some(Relief {
            heights,
            texels,
            uploaded: false,
            axes: ground.axes(),
            width: ground.width.into(),
            flow,
        });
        Ok(())
    }

    /// Keeps air that has settled over a [`Ground`] in the directory `dir`, made if missing, for later
    /// runs over the same ground in the same wind and weather to start from. They come to the same air
    /// as without it. A file takes about 200 MB and stays until the caller removes it, as
    /// [`trim_air_store`](crate::trim_air_store) does.
    pub fn set_air_store(&mut self, dir: &Path) {
        self.air_store = Some(dir.to_path_buf());
    }

    /// Whether the kernels march the clouds themselves wherever they otherwise read the shadow maps
    /// and the slab tables, for the accumulation reference.
    pub fn set_exact(&mut self, on: bool) {
        self.record.exact = u32::from(on);
    }

    /// Sets the clouds' clock, s from the moment [`Clouds`] describes, before or after it. It stands
    /// still until set again. The clouds depend on its value alone, not on the frames before, but
    /// over a [`Ground`] their air's eddies also depend on when it started to move: for clocks within
    /// four hours after 0, at the same moment, unless the air already ran before 0.
    pub fn set_clock(&mut self, seconds: f64) {
        assert!(seconds.is_finite(), "the clouds' clock needs a time");
        self.clock = seconds;
    }

    fn describe(&mut self) {
        let d = &self.desc;
        let r = &mut self.record;
        r.bottom = d.bottom;
        r.top = d.top;
        r.flow_top = FLOW_TOP * d.top;
        r.density = d.density;
        r.cover = d.cover;
        r.ice = d.ice;
        r.convection = d.convection;
        r.steps = d.steps;
        let pole = d.pole.normalize();
        let prime = (d.prime - pole * d.prime.dot(pole)).normalize();
        let axis = |v: Vec3| v.extend(0.0).to_array();
        r.weather_axes = [axis(prime), axis(pole.cross(prime)), axis(pole)];
    }

    /// The block, for [`SceneWriter::set_environment`](orr::scene::SceneWriter::set_environment)
    /// and [`set_medium`](orr::scene::SceneWriter::set_medium), with [`record`](Self::record)
    /// running every frame before the kernels that read it.
    pub fn data(&self) -> GpuPtr<CloudsGpu> {
        self.block.gpu()
    }

    fn weather_root(&self) -> weather::Root {
        weather::Root {
            weather: self.weather_map.storage,
            blocks_store: self.weather_blocks.storage,
            blocks: self.weather_blocks.sampled,
            bounds: self.weather_bounds.storage,
            seed: self.desc.seed,
            ..Zeroable::zeroed()
        }
    }

    /// Records the copies of the textures' first contents and of the record at `block`, and the
    /// weather map after a new seed.
    fn prepare(
        &mut self,
        cmd: &mut CommandList<'_>,
        block: GpuPtr<CloudsGpu>,
        weather: GpuPtr<weather::Root>,
    ) {
        if !self.uploaded {
            let written = [
                &self.weather_map,
                &self.weather_blocks,
                &self.weather_bounds,
                &self.shadow_map,
                &self.ground_map,
            ];
            for i in self.images.iter().chain(written) {
                cmd.discard(&i.texture);
            }
            for s in &self.staged {
                let texture = &self.images[s.image].texture;
                cmd.copy_to_texture(
                    texture,
                    &TextureRegion::whole_mip(texture.desc(), s.mip),
                    s.texels.gpu().cast(),
                );
            }
            self.uploaded = true;
        }
        if let Some(r) = self.relief.as_mut().filter(|r| !r.uploaded) {
            let texture = &r.heights.texture;
            cmd.discard(texture);
            let whole = TextureRegion::whole_mip(texture.desc(), 0);
            cmd.copy_to_texture(texture, &whole, r.texels.gpu().cast());
            r.uploaded = true;
        }
        let bytes = size_of::<CloudsGpu>() as u64;
        cmd.copy(self.block.gpu().cast(), block.cast(), bytes);
        cmd.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        if self.weather_changed {
            cmd.dispatch(
                &self.weather,
                weather,
                [
                    WEATHER_WIDTH / WEATHER_BLOCK,
                    WEATHER_HEIGHT / WEATHER_BLOCK,
                    1,
                ],
            );
            cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let across = 8 * WEATHER_BLOCK;
            cmd.dispatch(
                &self.bounds,
                weather,
                [WEATHER_WIDTH / across, WEATHER_HEIGHT / across, 1],
            );
            cmd.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
            self.weather_changed = false;
        }
    }

    /// Runs the airflow to within a frame's steps of the clock, in lists of its own, and waits for
    /// them.
    fn catch_up(&mut self, planet: &Planet) -> Result<()> {
        let device = self.device.clone();
        let queue = device.queue(QueueKind::Render).expect("a render queue");
        let mut block =
            device.gpu_malloc::<CloudsGpu>(MemoryKind::Upload, 1, "clouds before a frame")?;
        block.as_mut_slice().expect("upload memory")[0] = self.record;
        let mut weather =
            device.gpu_malloc::<weather::Root>(MemoryKind::Upload, 1, "cloud weather root")?;
        weather.as_mut_slice().expect("upload memory")[0] = self.weather_root();
        let mut list = queue.command_list()?;
        list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        self.prepare(&mut list, block.gpu(), weather.gpu());
        let point = queue.submit(vec![list], &[])?;
        queue.wait(point, WAIT)?;
        let (clouds, clock) = (self.block.gpu(), self.clock);
        let flow = &mut self.relief.as_mut().expect("a ground").flow;
        let kept = self.air_store.as_deref().and_then(|dir| {
            let (start, steps) = flow.start(clock)?;
            let key = flow.key(&self.record, self.desc.seed, planet, start, &device)?;
            Some((dir, key, steps))
        });
        if let Some((dir, key, steps)) = &kept
            && let Some(step) = store::latest(dir, key, steps.clone())
        {
            let mut state =
                device.gpu_malloc::<u8>(MemoryKind::Staging, STATE_BYTES, "settled airflow")?;
            if store::load(
                dir,
                key,
                step,
                state.as_mut_slice().expect("staging memory"),
            ) {
                let mut root = device.gpu_malloc(MemoryKind::Upload, 1, "airflow root")?;
                root.as_mut_slice().expect("upload memory")[0] =
                    flow.roots(clouds, planet, clock)[0];
                let mut list = queue.command_list()?;
                list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
                flow.restore(&mut list, step, root.gpu(), state.gpu());
                let point = queue.submit(vec![list], &[])?;
                queue.wait(point, WAIT)?;
            }
        }
        let loaded = flow.step();
        while flow.behind(clock) {
            let roots = flow.roots(clouds, planet, clock);
            let count = roots.len() as u64;
            let mut upload = device.gpu_malloc(MemoryKind::Upload, count, "airflow roots")?;
            upload
                .as_mut_slice()
                .expect("upload memory")
                .copy_from_slice(&roots);
            let places: Vec<_> = (0..count).map(|i| upload.gpu().offset(i)).collect();
            let mut list = queue.command_list()?;
            list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
            flow.record(&mut list, clock, &places);
            list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
            let point = queue.submit(vec![list], &[])?;
            queue.wait(point, WAIT)?;
        }
        if let Some((dir, key, _)) = kept
            && let Some(step) = flow.step()
            && loaded != Some(step)
        {
            let state =
                device.gpu_malloc::<u8>(MemoryKind::Readback, STATE_BYTES, "settled airflow")?;
            let mut list = queue.command_list()?;
            list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
            flow.save(&mut list, state.gpu());
            let point = queue.submit(vec![list], &[])?;
            queue.wait(point, WAIT)?;
            let state = state.as_slice().expect("readback memory");
            // The air is as good without its file.
            if let Err(e) = store::save(dir, &key, step, state) {
                log::warn!("airflow store {}: {e}", dir.display());
            }
        }
        Ok(())
    }

    /// Records the clouds' passes for the scene `cx` hands over, after `sky`'s
    /// ([`AtmosphereState::record`]) in the same frame: the weather map after a new seed, and the
    /// sun shadow maps about the scene focus. `atmosphere` is the sky's. Its writes are visible to
    /// every later stage of the list.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>, atmosphere: &Atmosphere) -> Result<()> {
        let radius = f64::from(atmosphere.planet_radius);
        let center = atmosphere.planet_top - atmosphere.up.as_dvec3().normalize() * radius;
        let focus = cx
            .foci
            .first()
            .map_or(atmosphere.planet_top, |f| f.position);
        let zenith = (focus - center).normalize_or(DVec3::Y).as_vec3();
        // The shell's nearest point to the focus: toward a low sun, clouds lie on the maps far from
        // the ground under them.
        let nearest_cloud = ((focus - center).length() - radius)
            .clamp(self.desc.bottom.into(), self.desc.top.into())
            as f32;
        self.record.ground_albedo = atmosphere.ground_albedo.extend(0.0).to_array();
        let Wind { low, high } = self.desc.wind;
        self.record.carried = carried_back(low, self.clock, radius);
        self.record.ice_carried = carried_back(high, self.clock, radius);
        let since = self.clock - self.shown.replace(self.clock).unwrap_or(self.clock);
        let turned = |wind: Vec3| {
            (wind.as_dvec3() * (since / radius))
                .as_vec3()
                .extend(0.0)
                .to_array()
        };
        self.record.turned = turned(low);
        self.record.ice_turned = turned(high);
        self.record.shear = ((high - low) / (self.desc.top - self.desc.bottom))
            .extend(f32::from(high != low || self.clock != 0.0))
            .to_array();
        let scales = NOISE_SCALES as usize;
        for k in 0..scales {
            let feature = COARSEST / FINER.powi(k as i32) / f64::from(CELLS);
            let turnover = (DISSIPATION * feature).cbrt();
            for (kind, speed) in [turnover, -ICE_FALL].into_iter().enumerate() {
                let i = kind * scales + k;
                let r = risen(speed, feature, self.clock, radius, i as u32);
                self.record.risen[i] = r.now;
                self.record.rising[i] = r.next;
                self.record.change[k][kind] = r.change;
            }
        }
        let planet = Planet {
            wind: self.desc.wind,
            pole: self.desc.pole,
            radius,
        };
        if let Some(r) = &self.relief {
            self.record.ground_axes = ground_axes(r.axes, r.width, radius);
            if r.flow.behind(self.clock) {
                self.catch_up(&planet)?;
            }
        }
        let block = cx.put(&self.record)?;
        let weather = cx.put_root(&self.weather_root())?;
        self.prepare(cx.cmd, block, weather);
        if let Some(r) = &mut self.relief {
            let roots = r
                .flow
                .roots(self.block.gpu(), &planet, self.clock)
                .iter()
                .map(|root| cx.put_root(root))
                .collect::<Result<Vec<_>, _>>()?;
            cx.cmd.begin_pass("airflow", false);
            r.flow.record(cx.cmd, self.clock, &roots);
            cx.cmd.end_pass();
        }
        cx.cmd.begin_pass("cloud shadows", false);
        let root = cx.put_root(&shadow::Root {
            clouds: self.block.gpu(),
            frame: self.frame_block.gpu(),
            shadow: self.shadow_map.storage,
            ground: self.ground_map.storage,
            nearest: NEAREST_SHADOW,
            steps: SHADOW_STEPS,
            focus: zenith.extend(nearest_cloud).to_array(),
        })?;
        cx.cmd.dispatch(&self.frame, root, [1, 1, 1]);
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        cx.cmd.dispatch(
            &self.map,
            root,
            [SHADOW_SIZE / 8, SHADOW_SIZE / 8, SHADOW_LEVELS],
        );
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        cx.cmd.end_pass();
        Ok(())
    }
}

/// An atmosphere alone for kernels that link `CloudySky` and `CloudyAir`: scenes with its
/// [`data`](Self::data) compile none of the clouds' code.
pub struct ClearAir {
    block: Allocation<ClearGpu>,
}

impl ClearAir {
    /// A block that points at `sky`'s.
    pub fn new(device: &Device, sky: &AtmosphereState) -> Result<Self> {
        let mut block =
            device.gpu_malloc::<ClearGpu>(MemoryKind::Upload, 1, "atmosphere without clouds")?;
        let mut record = CloudsGpu::zeroed();
        record.atmosphere = sky.data();
        block.as_mut_slice().expect("upload memory")[0] = ClearGpu(record);
        Ok(Self { block })
    }

    /// The block, for the scene's environment and medium.
    pub fn data(&self) -> GpuPtr<ClearGpu> {
        self.block.gpu()
    }
}
