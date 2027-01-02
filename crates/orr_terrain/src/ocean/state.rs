//! One ocean's GPU state and the cascade passes recorded at the scene compute point.

use orr::Renderer;
use orr::gpu::{
    AddressMode, Allocation, Device, Filter, Format, GpuAddress, GpuPtr, Hazards, ImageSlots,
    LinkPoint, MemoryKind, Recorded, SamplerDesc, SamplerIndex, SpecData, Stages,
    StorageImageIndex, Texture, TextureDesc, TextureIndex, TextureMemory, TextureUsage, ViewDesc,
    check_data,
};
use orr::scene::{PipelineId, SceneCompute, WorldPos};
use orr_math::{DVec2, DVec3, Vec2, Vec3};
use orr_shaders::bytemuck::Zeroable;

use super::chart::{Chart, Here, Placement};
use super::shore::{Land, Maps, Shore};
use super::spectrum::{Density, Spectrum, gaussian_pair, pcg};
use crate::gpu::{CascadeGpu, OceanGpu};
use crate::ground::LandData;
use crate::shaders::ocean::waves::{
    OCEAN_MAX_CASCADES, OCEAN_MAX_LEVELS, OCEAN_MAX_SIZE, OCEAN_STRAYS,
};
use crate::shaders::ocean::{cascade, mips, patches, query, shore};
use crate::{Error, Result};

/// Levels one dispatch of the mip kernel writes, `STEPS` in `mips.slang`.
const MIP_STEPS: usize = 5;
/// Threads across a group of the mip kernel, `SIDE` in `mips.slang`.
const MIP_SIDE: u32 = 16;
/// Wavelengths of a cascade's longest wave across its tile in [`Ocean::with_tiles`].
const HANDOFF_WAVES: f32 = 6.0;

/// One cascade: the waves of one band of wavenumbers on a periodic tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cascade {
    /// Texels across the tile: a power of two from 32 to [`OCEAN_MAX_SIZE`]. The tile holds
    /// waves down to two texels long.
    pub size: u32,
    /// m across the tile, the cascade's longest wave.
    pub tile: f32,
    /// The wavenumbers, rad/m, the cascade keeps: from the first up to, not including, the
    /// second, which may be infinite. Cascades whose bands touch but don't overlap count each
    /// wave once.
    pub band: [f32; 2],
}

impl Cascade {
    /// The wavenumbers the cascade holds: its band within what its grid resolves, from one
    /// wave across the tile to its Nyquist limit.
    fn held(&self) -> [f64; 2] {
        let dk = std::f64::consts::TAU / f64::from(self.tile);
        [
            f64::from(self.band[0]).max(dk),
            f64::from(self.band[1]).min(0.5 * dk * f64::from(self.size)),
        ]
    }

    fn levels(&self) -> u32 {
        self.size.trailing_zeros() + 1
    }

    /// The wavenumber, rad/m, at transform indices `i` along x and `j` along z, where the cascade
    /// holds it. The mean and the grid's Nyquist limit, which has no mirror, hold nothing.
    fn wave(&self, i: u32, j: u32) -> Option<DVec2> {
        let n = self.size;
        if (i == 0 && j == 0) || i == n / 2 || j == n / 2 {
            return None;
        }
        let signed = |i: u32| f64::from(i) - if i < n / 2 { 0.0 } else { f64::from(n) };
        let k = DVec2::new(signed(i), signed(j)) * (std::f64::consts::TAU / f64::from(self.tile));
        let len = k.length();
        (len >= f64::from(self.band[0]) && len < f64::from(self.band[1])).then_some(k)
    }
}

/// How much of the sea breaks into whitecaps, and how they look.
///
/// Waves break where the determinant of the horizontal displacement's Jacobian is least, where
/// the surface is squeezed toward folding. The cutoff is the determinant that
/// [`Ocean::whitecap_coverage`] of the sea falls below, so the share of foam is that at every
/// distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foam {
    /// Scales the coverage the wind raises; 0 for no foam.
    pub coverage: f32,
    /// How gradually breaking sets in, in standard deviations of the determinant, above 0.
    pub softness: f32,
    /// Cascades that hold waves longer than this, m, decide where the sea breaks: whitecaps ride
    /// the longer waves.
    pub breaking_wavelength: f32,
    /// How far the other cascades tear the foam's outline, as the standard deviation they add to
    /// the determinant over that of the cascades that decide where the sea breaks; 0 for smooth
    /// patches.
    pub breakup: f32,
    /// The foam's base color, linear Rec.2020.
    pub color: Vec3,
    /// The foam's specular roughness.
    pub roughness: f32,
}

impl Default for Foam {
    fn default() -> Self {
        Self {
            coverage: 1.0,
            softness: 0.15,
            breaking_wavelength: 2.0,
            breakup: 0.4,
            color: Vec3::splat(0.9),
            roughness: 0.6,
        }
    }
}

/// An ocean: a sea state, the cascades that hold its waves and how they shape the surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Ocean {
    /// The sea state.
    pub spectrum: Spectrum,
    /// The cascades, at most [`OCEAN_MAX_CASCADES`], at least one.
    pub cascades: Vec<Cascade>,
    /// Scales the horizontal displacement, which sharpens crests: 1 moves every point on the
    /// orbit linear waves give it, and past it crests fold over themselves sooner.
    pub choppiness: f32,
    /// Whitecaps.
    pub foam: Foam,
    /// Where the water rests.
    pub chart: Chart,
    /// How it sees the land under it; `None` for water as deep as the spectrum's everywhere.
    pub shore: Option<Shore>,
}

impl Ocean {
    /// An ocean of [`Spectrum::default`] whose cascades have `size` texels across tiles of
    /// `tiles` m, largest first. Each cascade hands its waves to the next where six of them
    /// span the next one's tile, so no cascade leans on the few coarse bins around its
    /// longest wave.
    pub fn with_tiles(tiles: &[f32], size: u32) -> Self {
        let handoff = |i: usize| HANDOFF_WAVES * std::f32::consts::TAU / tiles[i];
        let cascades = (0..tiles.len())
            .map(|i| Cascade {
                size,
                tile: tiles[i],
                band: [
                    if i == 0 { 0.0 } else { handoff(i) },
                    if i + 1 < tiles.len() {
                        handoff(i + 1)
                    } else {
                        f32::INFINITY
                    },
                ],
            })
            .collect();
        Self {
            spectrum: Spectrum::default(),
            cascades,
            choppiness: 0.35,
            foam: Foam::default(),
            chart: Chart::default(),
            shore: None,
        }
    }

    fn check(&self) -> Result<()> {
        self.spectrum.check()?;
        self.chart.check()?;
        self.shore.map_or(Ok(()), Shore::check)?;
        if !(1..=OCEAN_MAX_CASCADES as usize).contains(&self.cascades.len()) {
            return Err(Error::Input("an ocean has 1 to 4 cascades"));
        }
        for c in &self.cascades {
            if !(c.size.is_power_of_two() && (32..=OCEAN_MAX_SIZE).contains(&c.size)) {
                return Err(Error::Input(
                    "a cascade's size is a power of two from 32 to 1024",
                ));
            }
            if !(c.tile.is_finite() && c.tile > 0.0) {
                return Err(Error::Input("a cascade's tile is above 0 m"));
            }
        }
        if !(self.foam.softness > 0.0 && self.foam.coverage >= 0.0) {
            return Err(Error::Input(
                "foam's softness is above 0 and its coverage at least 0",
            ));
        }
        if self.shore.is_some() && (self.chart.radius.is_finite() || self.chart.up != DVec3::Y) {
            return Err(Error::Input(
                "an ocean with a shore is level, as the land is",
            ));
        }
        Ok(())
    }

    /// The amplitudes cascade `cascade` holds `time` seconds in: per wavenumber, row by row
    /// in transform order (index `i` of `size` is wavenumber `i`, or `i - size` from
    /// `size / 2` on, times $2\pi/\mathit{tile}$), the complex
    /// $a(\mathbf{k}) = h_0(\mathbf{k}) e^{-i \omega t}$, $\omega$ in rad/s, and
    /// $\coth(k h)$, how far the wave moves the surface sideways over how far it lifts it. The
    /// height's spectrum is $a(\mathbf{k}) + \overline{a(-\mathbf{k})}$ and the surface its
    /// sum over the wavenumbers times $e^{i \mathbf{k} \cdot \mathbf{x}}$, so each wave runs
    /// along its wavenumber. $h_0$ is a complex normal draw of variance
    /// $\Phi(\mathbf{k})\,\Delta k^2 / 2$, so the height's variance is the spectrum's
    /// integral over the band. The wavenumbers at the grid's Nyquist limit, which have no
    /// mirror, hold nothing.
    pub fn amplitudes(&self, cascade: usize, time: f64) -> Vec<[f32; 4]> {
        amplitudes(&self.spectrum.density(), &self.cascades[cascade], time)
    }

    /// The variances of the sea's slopes along the wind and across it, of all its waves, down to
    /// the ripples no cascade holds: what sets the size of the sun's glitter from afar.
    pub fn slope_variances(&self) -> Vec2 {
        let d = self.spectrum.density();
        d.slope_variances(d.whole()).as_vec2()
    }

    /// The share of the sea whitecaps cover: [`Foam::coverage`] times Monahan and
    /// O'Muircheartaigh's $3.84 \times 10^{-6}\,U^{3.41}$ (1980), up to all of it.
    pub fn whitecap_coverage(&self) -> f32 {
        (self.foam.coverage * 3.84e-6 * self.spectrum.wind_speed.powf(3.41)).min(1.0)
    }

    /// The variance of the surface height, m², of the waves the cascades hold; four times
    /// its root is the significant wave height.
    pub fn height_variance(&self) -> f32 {
        let d = self.spectrum.density();
        self.cascades
            .iter()
            .map(|c| d.height_variance(c.held()))
            .sum::<f64>() as f32
    }

    /// The surface Stokes drift of the waves the cascades hold, m/s along x and z: the slow
    /// mean velocity of what floats on them, beside the orbits the displacement holds.
    pub fn stokes_drift(&self) -> Vec2 {
        let d = self.spectrum.density();
        self.cascades
            .iter()
            .map(|c| d.stokes_drift(c.held()))
            .sum::<DVec2>()
            .as_vec2()
    }
}

impl Default for Ocean {
    /// Four cascades of 256 texels across 1100 m, 120 m, 13 m and 1.4 m, which hold waves down to
    /// a centimeter.
    fn default() -> Self {
        Self::with_tiles(&[1100.0, 120.0, 13.0, 1.4], 256)
    }
}

/// What a cascade's grid holds of its waves, expected over the draws.
struct Held {
    /// Per level, the slope variances along the wind and across it that a read of the level does
    /// not show, then the cascade's own.
    unresolved: [[f32; 2]; OCEAN_MAX_LEVELS as usize + 1],
    /// The cascade's own slope variances.
    slopes: DVec2,
    /// The variance of $\partial D_x/\partial x + \partial D_z/\partial z$ before choppiness.
    squeeze: f64,
    /// The mean wavenumber, rad/m, weighed by the height's variance.
    wavenumber: f64,
}

/// Sums what cascade `c` holds and what the reads of each of its levels show: a level's texel is
/// the mean of the level 0 texels under it, and a read between texels mixes them linearly.
fn held(density: &Density, c: &Cascade, wind: f64) -> Held {
    let n = c.size;
    let dk = std::f64::consts::TAU / f64::from(c.tile);
    let levels = c.levels() as usize;
    let index = |i: u32| f64::from(i) - if i < n / 2 { 0.0 } else { f64::from(n) };
    // Per level and wavenumber along an axis, the share of a wave's variance reads show.
    let shown: Vec<Vec<f64>> = (0..levels)
        .map(|level| {
            let texels = f64::from(1u32 << level);
            (0..n)
                .map(|i| {
                    let x = std::f64::consts::PI * index(i) / f64::from(n);
                    if x == 0.0 {
                        return 1.0;
                    }
                    let mean = (texels * x).sin() / (texels * x.sin());
                    mean * mean * (2.0 + (2.0 * texels * x).cos()) / 3.0
                })
                .collect()
        })
        .collect();
    let along = DVec2::new(wind.cos(), wind.sin());
    let mut show = vec![DVec2::ZERO; levels];
    let mut slopes = DVec2::ZERO;
    let (mut squeeze, mut height, mut mean) = (0.0, 0.0, 0.0);
    for j in 0..n {
        for i in 0..n {
            let Some(k) = c.wave(i, j) else { continue };
            let len = k.length();
            let variance = density.at(k) * dk * dk;
            let down = k.dot(along).powi(2);
            let slope = DVec2::new(down, len * len - down) * variance;
            slopes += slope;
            squeeze += (len * density.orbit(len)).powi(2) * variance;
            height += variance;
            mean += len * variance;
            // The last level is the tile's mean.
            for (s, t) in show.iter_mut().zip(&shown).take(levels - 1) {
                *s += slope * (t[i as usize] * t[j as usize]);
            }
        }
    }
    let mut unresolved = [slopes.as_vec2().to_array(); OCEAN_MAX_LEVELS as usize + 1];
    for (u, s) in unresolved.iter_mut().zip(&show) {
        *u = (slopes - *s).as_vec2().to_array();
    }
    Held {
        unresolved,
        slopes,
        squeeze,
        wavenumber: if height > 0.0 { mean / height } else { 0.0 },
    }
}

/// The standard normal deviate that a share `p` in (0, 1) lies below, by bisection.
fn normal_quantile(p: f64) -> f64 {
    let density = |x: f64| (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
    let below = |x: f64| {
        let n = 400;
        let h = x / f64::from(n);
        let sum: f64 = (0..n)
            .map(|i| {
                let a = f64::from(i) * h;
                (density(a) + 4.0 * density(a + 0.5 * h) + density(a + h)) * h / 6.0
            })
            .sum();
        0.5 + sum
    };
    let (mut lo, mut hi) = (-8.0, 8.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if below(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Seeds what is random of cascade `c`: its tile in it keeps cascades of one sea independent.
fn cascade_seed(density: &Density, c: &Cascade) -> u32 {
    pcg(density.seed() ^ pcg(c.tile.to_bits()))
}

fn amplitudes(density: &Density, c: &Cascade, time: f64) -> Vec<[f32; 4]> {
    let n = c.size;
    let dk = std::f64::consts::TAU / f64::from(c.tile);
    let seed = cascade_seed(density, c);
    let mut out = vec![[0.0; 4]; (n * n) as usize];
    for j in 0..n {
        for i in 0..n {
            let Some(k) = c.wave(i, j) else { continue };
            let len = k.length();
            let omega = density.omega(len);
            let h0 = gaussian_pair(seed, j * n + i) * (0.5 * (density.at(k) * dk * dk).sqrt());
            let (sin, cos) = (-omega * time).sin_cos();
            out[(j * n + i) as usize] = [
                (h0.x * cos - h0.y * sin) as f32,
                (h0.x * sin + h0.y * cos) as f32,
                omega as f32,
                density.orbit(len) as f32,
            ];
        }
    }
    out
}

fn all_held(desc: &Ocean, density: &Density) -> Vec<Held> {
    let wind = f64::from(desc.spectrum.wind_direction);
    desc.cascades
        .iter()
        .map(|c| held(density, c, wind))
        .collect()
}

/// m: the finest texel of the cascades of `desc`.
fn shortest(desc: &Ocean) -> f32 {
    let texels = desc.cascades.iter().map(|c| c.tile / c.size as f32);
    texels.fold(f32::INFINITY, f32::min)
}

/// Per length of segment, from [`shortest`] and each twice the one before, two standard deviations of
/// how far the water of `desc` is off what segments that long draw of it, m.
fn strays(desc: &Ocean, density: &Density) -> [f32; OCEAN_STRAYS as usize] {
    let choppiness = f64::from(desc.choppiness);
    std::array::from_fn(|k| {
        let length = f64::from(shortest(desc)) * (k as f64).exp2();
        let bands = desc.cascades.iter().map(Cascade::held);
        let variance: f64 = bands
            .map(|band| density.stray_variance(band, length, choppiness))
            .sum();
        2.0 * variance.sqrt() as f32
    })
}

/// A texture with its sampled view and a storage view of each level.
struct Mipped {
    texture: Texture,
    sampled: TextureIndex,
    levels: Vec<StorageImageIndex>,
    _slots: ImageSlots,
}

impl Mipped {
    fn new(device: &Device, format: Format, c: &Cascade, name: &str) -> Result<Self> {
        let desc = TextureDesc {
            mips: c.levels(),
            ..TextureDesc::d2(
                format,
                c.size,
                c.size,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            )
        };
        let texture = device.create_texture(&desc, TextureMemory::Dedicated, name)?;
        let mut slots = ImageSlots::new(device);
        let sampled = slots.sampled(&texture, &ViewDesc::default())?;
        let mut levels = Vec::new();
        for level in 0..c.levels() {
            let view = ViewDesc {
                base_mip: level,
                mips: 1,
                ..ViewDesc::default()
            };
            levels.push(slots.storage(&texture, &view)?);
        }
        Ok(Self {
            texture,
            sampled,
            levels,
            _slots: slots,
        })
    }
}

struct CascadeState {
    /// The amplitudes, as the last frame left them and as the next one does.
    amplitudes: [Allocation<[f32; 4]>; 2],
    /// What `amplitudes` is seeded from.
    staging: Allocation<[f32; 4]>,
    plane: Allocation<[f32; 4]>,
    /// This frame's and last frame's.
    displacement: [Mipped; 2],
    gradient: Mipped,
    moments: Mipped,
}

/// The pipelines of the ocean's kernels. A renderer keeps every pipeline it makes, so an
/// application makes these once and gives them to every ocean it makes.
#[derive(Clone, Copy, Debug)]
pub struct Pipelines {
    rows: PipelineId,
    columns: PipelineId,
    mips: PipelineId,
    pub(super) patches: PipelineId,
    pub(super) query: PipelineId,
    pub(super) shore: PipelineId,
    /// The land they are linked with.
    land: &'static str,
}

impl Pipelines {
    /// The pipelines on `renderer`, over the land that its kernels
    /// ([`RendererDesc::kernels`](orr::scene::RendererDesc::kernels)) have linked.
    pub fn new(renderer: &mut Renderer) -> Result<Self> {
        let land = renderer.kernels().land;
        let mut pipeline =
            |module, entry| renderer.compute_pipeline(module, entry, SpecData::default());
        Ok(Self {
            rows: pipeline(&cascade::MODULE, "rows")?,
            columns: pipeline(&cascade::MODULE, "columns")?,
            mips: pipeline(&mips::MODULE, "main")?,
            patches: pipeline(&patches::MODULE, "main")?,
            query: pipeline(&query::MODULE, "main")?,
            shore: pipeline(&shore::MODULE, "main")?,
            land,
        })
    }
}

/// One ocean's GPU state: its cascades' amplitudes and textures and the [`OceanGpu`] block
/// that [`OceanState::data`] points at.
///
/// The amplitudes are seeded on the CPU in f64 from the sea state and the time, and each
/// [`record`](Self::record) turns them by the frame's time on the GPU, so the waves stay
/// exact however long the clock has run and no kernel holds the spectrum.
pub struct OceanState {
    desc: Ocean,
    density: Density,
    /// What each cascade of `desc` holds.
    held: Vec<Held>,
    /// The viewer's point as the next `record` shows the water.
    here: Here,
    pipelines: Pipelines,
    cascades: Vec<CascadeState>,
    block: Allocation<OceanGpu>,
    sampler: SamplerIndex,
    shore_sampler: SamplerIndex,
    /// The maps of the land under the water, where it has a shore.
    maps: Option<Maps>,
    /// The land the next `record` reads.
    land: Option<Land>,
    /// m: per length of segment, how far the water may be off what they draw (`OceanGpu.strays`).
    strays: [f32; OCEAN_STRAYS as usize],
    /// Seconds the sea has run.
    time: f64,
    water: Recorded<Water>,
}

/// The sea that the cascades' memory holds, and what it lacks.
#[derive(Clone, Copy)]
struct Water {
    /// Where the viewer was.
    before: Option<Here>,
    /// The amplitudes are to be seeded from `desc` at `time`.
    seed: bool,
    /// Which of each cascade's amplitudes and displacements were written last.
    current: usize,
    /// Frames since the textures were created, up to 2.
    recorded: u32,
    /// Seconds it lies behind `time`.
    behind: f64,
}

impl OceanState {
    /// Allocates the cascades' buffers, textures and heap slots and the block. Nothing is allocated
    /// after this.
    pub fn new(device: &Device, pipelines: Pipelines, desc: &Ocean) -> Result<Self> {
        desc.check()?;
        let sampler = device.sampler(&SamplerDesc {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Linear,
            address: [AddressMode::Repeat; 3],
            ..SamplerDesc::default()
        })?;
        let shore_sampler = device.sampler(&SamplerDesc {
            mag: Filter::Linear,
            min: Filter::Linear,
            address: [AddressMode::ClampToEdge; 3],
            ..SamplerDesc::default()
        })?;
        let mut cascades = Vec::new();
        for c in &desc.cascades {
            let texels = u64::from(c.size) * u64::from(c.size);
            let buffer = |kind, entries, name: &str| device.gpu_malloc(kind, entries, name);
            cascades.push(CascadeState {
                amplitudes: [
                    buffer(MemoryKind::DeviceLocal, texels, "ocean amplitudes")?,
                    buffer(MemoryKind::DeviceLocal, texels, "ocean amplitudes")?,
                ],
                staging: buffer(MemoryKind::Upload, texels, "ocean amplitude seed")?,
                plane: buffer(MemoryKind::DeviceLocal, 2 * texels, "ocean row transforms")?,
                displacement: [
                    Mipped::new(device, Format::Rgba32Float, c, "ocean displacement")?,
                    Mipped::new(device, Format::Rgba32Float, c, "ocean displacement")?,
                ],
                gradient: Mipped::new(device, Format::Rgba16Float, c, "ocean gradient")?,
                moments: Mipped::new(device, Format::Rg16Float, c, "ocean moments")?,
            });
        }
        let block = device.gpu_malloc(MemoryKind::DeviceLocal, 1, "ocean")?;
        let density = desc.spectrum.density();
        Ok(Self {
            desc: desc.clone(),
            held: all_held(desc, &density),
            strays: strays(desc, &density),
            density,
            here: Here::new(&desc.chart, DVec2::ZERO),
            pipelines,
            cascades,
            block,
            sampler,
            shore_sampler,
            maps: desc.shore.map(|s| Maps::new(device, s)).transpose()?,
            land: None,
            time: 0.0,
            water: Recorded::new(Water {
                before: None,
                seed: true,
                current: 0,
                recorded: 0,
                behind: 0.0,
            }),
        })
    }

    /// The sea as the next [`record`](Self::record) shows it. Its cascades have the sizes the state
    /// was created with, and its shore is the same. A change to the spectrum or to a cascade's tile or band
    /// seeds the amplitudes again, at the time the sea has run for.
    pub fn set(&mut self, desc: &Ocean) -> Result<()> {
        desc.check()?;
        let sizes = |o: &Ocean| o.cascades.iter().map(|c| c.size).collect::<Vec<_>>();
        if sizes(desc) != sizes(&self.desc) || desc.shore != self.maps.as_ref().map(Maps::shore) {
            return Err(Error::Input(
                "an ocean keeps its cascades' sizes and its shore",
            ));
        }
        if desc.spectrum != self.desc.spectrum || desc.cascades != self.desc.cascades {
            self.water.set(|w| w.seed = true);
            self.density = desc.spectrum.density();
            self.held = all_held(desc, &self.density);
        }
        self.strays = strays(desc, &self.density);
        if desc.chart != self.desc.chart {
            self.here = Here::new(&desc.chart, DVec2::ZERO);
            self.water.set(|w| w.before = None);
            self.maps.iter_mut().for_each(Maps::forget);
        }
        self.desc = desc.clone();
        Ok(())
    }

    /// The land the next [`record`](Self::record) reads for a sea with a [`shore`](Ocean::shore): the
    /// record that the linked land takes for the world point `origin`, as
    /// [`FrameInput::land`](crate::ground::FrameInput::land) has it for the ground's. Give it each
    /// frame: the maps follow the viewer, and a land that changes shows in them within as many frames
    /// as there are.
    ///
    /// Panics unless the kernels link the land that reads `L`, and on a null `land` unless `L` is
    /// [`NULL_SAFE`](LandData::NULL_SAFE).
    pub fn land<L: LandData>(&mut self, origin: DVec3, land: GpuPtr<L>) {
        let linked = self.pipelines.land;
        check_data(LinkPoint::Land, linked, L::TYPE, L::NULL_SAFE, land);
        self.land = Some(Land {
            data: land.address(),
            origin,
        });
    }

    /// The sea [`set`](Self::set) last.
    pub fn ocean(&self) -> &Ocean {
        &self.desc
    }

    /// Puts the viewer's point under world point `eye` from the next [`record`](Self::record):
    /// each frame, for water that has no [`OceanPatches`](super::OceanPatches), whose
    /// [`follow`](super::OceanPatches::follow) does it.
    pub fn follow(&mut self, eye: DVec3) {
        self.center(self.desc.chart.locate(eye).0);
    }

    /// Puts the viewer's point at `at` of the chart, m, from the next [`record`](Self::record).
    pub(super) fn center(&mut self, at: DVec2) -> Placement {
        self.here = Here::new(&self.desc.chart, at);
        self.here.placement()
    }

    /// The viewer's point of the chart, m.
    pub(super) fn here(&self) -> DVec2 {
        self.here.at
    }

    /// Seconds the sea has run for.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Moves the sea to `time` seconds; the next [`record`](Self::record) adds its own.
    pub fn seek(&mut self, time: f64) {
        self.time = time;
        self.water.set(|w| (w.seed, w.behind) = (true, 0.0));
    }

    /// The [`OceanGpu`] block's address: the consumer data of the water's material, which the
    /// linked displacement and surface read.
    pub fn data(&self) -> GpuAddress {
        self.block.gpu().address()
    }

    pub(super) fn block(&self) -> GpuPtr<OceanGpu> {
        self.block.gpu()
    }

    /// A producer entry's displacement reach for this sea, m: six standard deviations of how
    /// far its waves move a point.
    pub fn reach(&self) -> f32 {
        let d = &self.density;
        let variance: f64 = self
            .desc
            .cascades
            .iter()
            .map(|c| {
                d.height_variance(c.held())
                    + f64::from(self.desc.choppiness).powi(2) * d.horizontal_variance(c.held())
            })
            .sum();
        6.0 * variance.sqrt() as f32
    }

    /// Cascade `cascade`'s displacement, gradient and moments textures as the last
    /// [`record`](Self::record) wrote them (`CascadeGpu` has their layouts).
    pub fn textures(&self, cascade: usize) -> [&Texture; 3] {
        let c = &self.cascades[cascade];
        [
            &c.displacement[self.water.get().current].texture,
            &c.gradient.texture,
            &c.moments.texture,
        ]
    }

    /// Advances the sea by `dt` seconds and writes every cascade's textures and the block.
    /// Call it once per frame during scene compute.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>, dt: f32) -> Result<()> {
        self.time += f64::from(dt);
        self.water.set(|w| w.behind += f64::from(dt));
        let water = self.water.record(cx.cmd);
        let dt = water.behind as f32;
        let (from, to) = (water.current, 1 - water.current);
        let density = &self.density;
        let seeded = water.seed;
        if seeded {
            for (c, s) in self.desc.cascades.iter().zip(&mut self.cascades) {
                s.staging
                    .as_mut_slice()
                    .expect("upload memory")
                    .copy_from_slice(&amplitudes(density, c, self.time));
                cx.cmd.copy(
                    s.amplitudes[from].gpu().cast(),
                    s.staging.gpu().cast(),
                    s.staging.size(),
                );
            }
        }
        // A seeded frame's amplitudes are already at its time.
        let turn = if seeded { 0.0 } else { dt };

        let foam = &self.desc.foam;
        let mut block = OceanGpu::zeroed();
        block.cascade_count = self.cascades.len() as u32;
        block.sampler = self.sampler;
        block.choppiness = self.desc.choppiness;
        block.inverse_dt = if water.recorded == 0 || dt == 0.0 {
            0.0
        } else {
            1.0 / dt
        };
        let at = self.here.at;
        let curvature = self.desc.chart.curvature();
        block.before = self.here.into(water.before.as_ref().unwrap_or(&self.here));
        let [along_x, up, along_z] = self.here.axes.map(|a| a.as_vec3().to_array());
        (block.along_x, block.up, block.along_z) = (along_x, up, along_z);
        let origin = WorldPos::new(self.here.origin, 0);
        block.cell = origin.cell.to_array();
        block.offset = origin.offset.to_array();
        block.curvature = curvature as f32;
        block.center = (at * curvature).as_vec2().to_array();
        let wind = f64::from(self.desc.spectrum.wind_direction);
        block.wind = [wind.cos() as f32, wind.sin() as f32];
        let slopes: DVec2 = self.held.iter().map(|h| h.slopes).sum();
        // The grids sum the spectrum in steps, so where they hold all of it their sum can pass
        // the integral.
        block.unheld = (density.slope_variances(density.whole()) - slopes)
            .max(DVec2::ZERO)
            .as_vec2()
            .to_array();
        block.shore_sampler = self.shore_sampler;
        if let Some(maps) = &mut self.maps {
            let land = self.land.take();
            maps.record(cx, self.pipelines, &self.desc.chart, at, land, &mut block)?;
        }
        block.shortest = shortest(&self.desc);
        block.strays = self.strays;
        let breaking =
            |c: &Cascade| std::f64::consts::TAU / c.held()[0] > f64::from(foam.breaking_wavelength);
        let split = |long: bool| -> f64 {
            self.desc
                .cascades
                .iter()
                .zip(&self.held)
                .filter(|(c, _)| breaking(c) == long)
                .map(|(_, h)| h.squeeze)
                .sum()
        };
        let (long, short) = (split(true), split(false));
        let share = if short > 0.0 {
            f64::from(foam.breakup) * (long / short).sqrt()
        } else {
            0.0
        };
        let squeeze = long + share * share * short;
        let deviation = f64::from(self.desc.choppiness) * squeeze.sqrt();
        let soft = f64::from(foam.softness);
        let coverage = f64::from(self.desc.whitecap_coverage());
        block.foam_cutoff =
            (deviation * (1.0 + soft * soft).sqrt() * normal_quantile(coverage)) as f32;
        block.foam_softness = ((deviation * soft).powi(2)) as f32;
        block.foam_color = foam.color.to_array();
        block.foam_roughness = foam.roughness;
        for (((c, s), h), g) in self
            .desc
            .cascades
            .iter()
            .zip(&self.cascades)
            .zip(&self.held)
            .zip(&mut block.cascades)
        {
            let tile = f64::from(c.tile);
            // The lattice's axes run along x and 60 degrees from it.
            let skew = 1.0 / 3f64.sqrt();
            let lattice = DVec2::new(at.x - skew * at.y, 2.0 * skew * at.y) / tile;
            let cell = lattice.floor();
            let phase = at / tile;
            *g = CascadeGpu {
                displacement: s.displacement[to].sampled,
                // Nothing has moved yet on the first frame.
                previous: s.displacement[if water.recorded == 0 { to } else { from }].sampled,
                gradient: s.gradient.sampled,
                moments: s.moments.sampled,
                tile: c.tile,
                texel: c.tile / c.size as f32,
                levels: c.levels(),
                breaking: if breaking(c) { 1.0 } else { share as f32 },
                phase: (phase - phase.floor()).as_vec2().to_array(),
                // Cells past an i32 wrap, as their hash allows.
                cell: [cell.x as i64 as i32, cell.y as i64 as i32],
                corner: (lattice - cell).as_vec2().to_array(),
                wavenumber: h.wavenumber as f32,
                seed: cascade_seed(density, c),
                settled: self.desc.spectrum.depth_factor(h.wavenumber).sqrt() as f32,
                unresolved: h.unresolved,
            };
        }
        let put = cx.put(&block)?;
        cx.cmd.copy(
            self.block.gpu().cast(),
            put.cast(),
            size_of::<OceanGpu>() as u64,
        );
        for s in &self.cascades {
            if water.recorded < 2 {
                cx.cmd.discard(&s.displacement[to].texture);
            }
            if water.recorded == 0 {
                cx.cmd.discard(&s.gradient.texture);
                cx.cmd.discard(&s.moments.texture);
            }
        }
        cx.cmd
            .barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());

        cx.cmd.begin_pass("ocean cascades", false);
        let mut roots = Vec::new();
        for (c, s) in self.desc.cascades.iter().zip(&self.cascades) {
            roots.push(cx.put_root(&cascade::Root {
                state: s.amplitudes[from].gpu(),
                next: s.amplitudes[to].gpu(),
                plane: s.plane.gpu(),
                displacement: s.displacement[to].levels[0],
                gradient: s.gradient.levels[0],
                moments: s.moments.levels[0],
                log2_size: c.size.trailing_zeros(),
                tile: c.tile,
                dt: turn,
                choppiness: self.desc.choppiness,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            })?);
        }
        for kernel in [self.pipelines.rows, self.pipelines.columns] {
            for (c, &root) in self.desc.cascades.iter().zip(&roots) {
                cx.cmd.dispatch(cx.pipeline(kernel), root, [c.size, 1, 1]);
            }
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        for source in [0, MIP_STEPS] {
            for (c, s) in self.desc.cascades.iter().zip(&self.cascades) {
                let levels = c.levels() as usize;
                if source + 1 >= levels {
                    continue;
                }
                let count = (levels - 1 - source).min(MIP_STEPS);
                let outputs: Vec<mips::MipLevel> = (source + 1..=source + count)
                    .map(|l| mips::MipLevel {
                        displacement: s.displacement[to].levels[l],
                        gradient: s.gradient.levels[l],
                        moments: s.moments.levels[l],
                    })
                    .collect();
                let size = c.size >> (source + 1);
                let root = cx.put_root(&mips::Root {
                    displacement: s.displacement[to].sampled,
                    gradient: s.gradient.sampled,
                    moments: s.moments.sampled,
                    source: source as u32,
                    outputs: cx.put_slice(&outputs)?,
                    count: count as u32,
                    size,
                })?;
                let groups = size.div_ceil(MIP_SIDE);
                cx.cmd
                    .dispatch(cx.pipeline(self.pipelines.mips), root, [groups, groups, 1]);
            }
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        cx.cmd.end_pass();
        *water = Water {
            before: Some(self.here),
            seed: false,
            current: to,
            recorded: (water.recorded + 1).min(2),
            behind: 0.0,
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_amplitudes_carry_the_spectrums_variance() {
        // The height's variance is the sum of |a(k)|^2 + |a(-k)|^2 over the wavenumbers, and
        // the draws' is the density's integral over the band the grid holds. The draws are
        // random, and most of the variance sits in the few hundred modes around the peak.
        let ocean = Ocean {
            cascades: vec![Cascade {
                size: 256,
                tile: 400.0,
                band: [0.0, f32::INFINITY],
            }],
            ..Ocean::default()
        };
        let drawn: f64 = ocean
            .amplitudes(0, 3.0)
            .iter()
            .map(|a| 2.0 * (f64::from(a[0]).powi(2) + f64::from(a[1]).powi(2)))
            .sum();
        let want = f64::from(ocean.height_variance());
        assert!((drawn / want - 1.0).abs() < 0.15, "{drawn} {want}");
    }

    #[test]
    fn touching_bands_count_each_wave_once() {
        let ocean = Ocean::default();
        let whole = Ocean {
            cascades: vec![Cascade {
                size: 256,
                tile: 256.0,
                band: [0.0, f32::INFINITY],
            }],
            ..Ocean::default()
        };
        // The last cascade reaches shorter waves than the whole sea on the first one's grid
        // does, so compare the slopes up to that grid's limit.
        let d = ocean.spectrum.density();
        let limit = whole.cascades[0].held()[1];
        let split: f64 = ocean
            .cascades
            .iter()
            .map(|c| {
                let held = c.held();
                d.slope_variances([held[0], held[1].min(limit)])
                    .element_sum()
            })
            .sum();
        let want = d.slope_variances(whole.cascades[0].held()).element_sum();
        assert!((split / want - 1.0).abs() < 1e-3, "{split} {want}");
    }

    #[test]
    fn the_foam_cutoff_leaves_its_coverage_below() {
        // Standard normal deviates from tables.
        for (p, want) in [
            (0.5, 0.0),
            (0.01, -2.326_348),
            (1e-4, -3.719_016),
            (0.975, 1.959_964),
        ] {
            assert!((normal_quantile(p) - want).abs() < 1e-5, "{p}");
        }
    }
}
