//! The clouds' GPU state and the passes recorded at the scene compute point.

use std::f64::consts::TAU;

use orr::Result;
use orr::gpu::{
    AddressMode, Allocation, ComputePipeline, Device, Filter, Format, GpuPtr, Hazards, MemoryKind,
    SamplerDesc, ShaderStage, SpecData, Stages, StorageImageIndex, Texture, TextureDesc,
    TextureIndex, TextureKind, TextureMemory, TextureRegion, TextureUsage, TimelinePoint, ViewDesc,
};
use orr::math::{DMat3, DVec3, Vec3};
use orr::scene::SceneCompute;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_shaders::bytemuck::Zeroable;

use crate::noise::{CELLS, Noise, hash};
use crate::shaders::clouds::{
    NOISE_MIPS, NOISE_SCALES, NOISE_SIZE, SHADOW_LAYERS, SHADOW_LEVELS, SHADOW_SIZE, WEATHER_BLOCK,
    WEATHER_HEIGHT, WEATHER_WIDTH,
};
use crate::shaders::{shadow, weather};
use crate::{ClearGpu, Clouds, CloudsGpu, Droplets, MODES, SUN_SIZE, ShadowFrame, Slab, Wind};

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
fn carried_back(turn: Vec3, seconds: f64, radius: f64) -> [[f32; 4]; 3] {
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
/// Steps of a shadow map's lines.
const SHADOW_STEPS: u32 = 64;

struct Image {
    texture: Texture,
    sampled: TextureIndex,
    storage: StorageImageIndex,
    slots: Vec<u32>,
}

impl Image {
    fn new(device: &Device, desc: &TextureDesc, name: &str) -> Result<Self> {
        let texture = device.create_texture(desc, TextureMemory::Dedicated, name)?;
        let mut slots = vec![device.alloc_image_slot()?];
        let sampled = device.write_sampled(slots[0], &texture, &ViewDesc::default());
        let storage = if desc.usage.contains(TextureUsage::STORAGE) {
            slots.push(device.alloc_image_slot()?);
            device.write_storage(slots[1], &texture, &ViewDesc::default())
        } else {
            StorageImageIndex::NONE
        };
        Ok(Self {
            texture,
            sampled,
            storage,
            slots,
        })
    }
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
    block: Allocation<CloudsGpu>,
    frame_block: Allocation<ShadowFrame>,
    /// The noise, then the slab tables, as `staged` indexes them.
    images: Vec<Image>,
    staged: Vec<Staged>,
    weather_map: Image,
    weather_blocks: Image,
    weather_bounds: Image,
    shadow_map: Image,
}

fn pipeline(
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
            block,
            frame_block,
            images,
            staged,
            weather_map,
            weather_blocks,
            weather_bounds,
            shadow_map,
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
        self.desc = *desc;
        self.describe();
    }

    /// Whether the kernels march the clouds themselves wherever they otherwise read the shadow maps
    /// and the slab tables, for the accumulation reference.
    pub fn set_exact(&mut self, on: bool) {
        self.record.exact = u32::from(on);
    }

    /// Sets the clouds' clock, s from the moment [`Clouds`] describes, before or after it. It stands
    /// still until set again. The clouds depend on its value alone, not on the frames before.
    pub fn set_clock(&mut self, seconds: f64) {
        assert!(seconds.is_finite(), "the clouds' clock needs a time");
        self.clock = seconds;
    }

    fn describe(&mut self) {
        let d = &self.desc;
        let r = &mut self.record;
        r.bottom = d.bottom;
        r.top = d.top;
        r.density = d.density;
        r.cover = d.cover;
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
        if !self.uploaded {
            for i in &self.images {
                cx.cmd.discard(&i.texture);
            }
            cx.cmd.discard(&self.weather_map.texture);
            cx.cmd.discard(&self.weather_blocks.texture);
            cx.cmd.discard(&self.weather_bounds.texture);
            cx.cmd.discard(&self.shadow_map.texture);
            for s in &self.staged {
                let texture = &self.images[s.image].texture;
                cx.cmd.copy_to_texture(
                    texture,
                    &TextureRegion::whole_mip(texture.desc(), s.mip),
                    s.texels.gpu().cast(),
                );
            }
            self.uploaded = true;
        }
        let block = cx.put(&self.record)?;
        cx.cmd.copy(
            self.block.gpu().cast(),
            block.cast(),
            size_of::<CloudsGpu>() as u64,
        );
        cx.cmd
            .barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        cx.cmd.begin_pass("cloud shadows", false);
        if self.weather_changed {
            let root = cx.put_root(&weather::Root {
                weather: self.weather_map.storage,
                blocks_store: self.weather_blocks.storage,
                blocks: self.weather_blocks.sampled,
                bounds: self.weather_bounds.storage,
                seed: self.desc.seed,
                ..Zeroable::zeroed()
            })?;
            cx.cmd.dispatch(
                &self.weather,
                root,
                [
                    WEATHER_WIDTH / WEATHER_BLOCK,
                    WEATHER_HEIGHT / WEATHER_BLOCK,
                    1,
                ],
            );
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
            let across = 8 * WEATHER_BLOCK;
            cx.cmd.dispatch(
                &self.bounds,
                root,
                [WEATHER_WIDTH / across, WEATHER_HEIGHT / across, 1],
            );
            self.weather_changed = false;
        }
        let root = cx.put_root(&shadow::Root {
            clouds: self.block.gpu(),
            frame: self.frame_block.gpu(),
            shadow: self.shadow_map.storage,
            nearest: NEAREST_SHADOW,
            steps: SHADOW_STEPS,
            focus: zenith.extend(nearest_cloud).to_array(),
            ..Zeroable::zeroed()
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

    /// Frees the textures' heap slots once `after` has completed; the rest is freed when dropped.
    pub fn free(self, device: &Device, after: TimelinePoint) {
        for i in self.images.into_iter().chain([
            self.weather_map,
            self.weather_blocks,
            self.weather_bounds,
            self.shadow_map,
        ]) {
            for slot in i.slots {
                device.free_image_slot(slot, after);
            }
        }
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
