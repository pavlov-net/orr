//! One ocean's GPU state and the cascade passes recorded at the scene compute point.

use orr::Result;
use orr::gpu::{
    AddressMode, Allocation, ComputePipeline, Device, Filter, Format, GpuAddress, GpuPtr, Hazards,
    MemoryKind, SamplerDesc, SamplerIndex, ShaderStage, SpecData, Stages, StorageImageIndex,
    Texture, TextureDesc, TextureIndex, TextureMemory, TextureUsage, TimelinePoint, ViewDesc,
};
use orr::math::{DVec2, Vec2, Vec3};
use orr::scene::SceneCompute;
use orr_shaders::ShaderModule;
use orr_shaders::bytemuck::Zeroable;

use crate::shaders::ocean::{OCEAN_MAX_CASCADES, OCEAN_MAX_LEVELS, OCEAN_MAX_SIZE};
use crate::shaders::types::{CascadeGpu, OceanGpu};
use crate::shaders::{cascade, mips};
use crate::spectrum::{Density, Spectrum, gaussian_pair, pcg};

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
}

/// Where the sea breaks into whitecaps, and how they look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foam {
    /// Waves break where the determinant of the horizontal displacement's Jacobian falls
    /// below this: where the surface is squeezed toward folding. Coverage is steep in it.
    pub cutoff: f32,
    /// The determinant's range, above 0, over which breaking sets in.
    pub falloff: f32,
    /// Only cascades that hold waves longer than this, m, count toward breaking: the short
    /// waves' Jacobian hardly changes with the wind.
    pub breaking_wavelength: f32,
    /// [`cutoff`](Self::cutoff) where a footprint wider than [`far_texel`](Self::far_texel)
    /// reads the determinant's mean and variance instead of its value.
    pub far_cutoff: f32,
    /// Footprints from this width, m, to twice it pass from the determinant's value to its
    /// statistics.
    pub far_texel: f32,
    /// The foam's base color, linear Rec.2020.
    pub color: Vec3,
    /// The foam's specular roughness.
    pub roughness: f32,
}

impl Default for Foam {
    fn default() -> Self {
        Self {
            cutoff: 0.903,
            falloff: 0.02,
            breaking_wavelength: 2.0,
            far_cutoff: 0.89,
            far_texel: 0.5,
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
    /// Breaking.
    pub foam: Foam,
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
        }
    }

    fn check(&self) {
        self.spectrum.check();
        assert!(
            (1..=OCEAN_MAX_CASCADES as usize).contains(&self.cascades.len()),
            "an ocean has 1..={OCEAN_MAX_CASCADES} cascades"
        );
        for c in &self.cascades {
            assert!(
                c.size.is_power_of_two() && (32..=OCEAN_MAX_SIZE).contains(&c.size),
                "a cascade's size is a power of two in 32..={OCEAN_MAX_SIZE}"
            );
            assert!(c.tile > 0.0, "a cascade's tile is above 0 m");
        }
        assert!(self.foam.falloff > 0.0, "the foam's falloff is above 0");
        assert!(self.foam.far_texel > 0.0, "the foam's far texel is above 0");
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
        self.check();
        amplitudes(&self.spectrum.density(), &self.cascades[cascade], time)
    }

    /// The mean square slope of the waves the cascades hold, along x and z together.
    pub fn slope_variance(&self) -> f32 {
        let d = self.spectrum.density();
        self.cascades
            .iter()
            .map(|c| d.slope_variance(c.held()))
            .sum::<f64>() as f32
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
    /// Three cascades of 256 texels across 256 m, 48 m and 9 m.
    fn default() -> Self {
        Self::with_tiles(&[256.0, 48.0, 9.0], 256)
    }
}

fn amplitudes(density: &Density, c: &Cascade, time: f64) -> Vec<[f32; 4]> {
    let n = c.size;
    let dk = std::f64::consts::TAU / f64::from(c.tile);
    // The tile in the seed keeps cascades of one sea independent.
    let seed = pcg(density.seed() ^ pcg(c.tile.to_bits()));
    let signed = |i: u32| f64::from(i) - if i < n / 2 { 0.0 } else { f64::from(n) };
    let mut out = vec![[0.0; 4]; (n * n) as usize];
    for j in 0..n {
        for i in 0..n {
            if (i == 0 && j == 0) || i == n / 2 || j == n / 2 {
                continue;
            }
            let k = DVec2::new(signed(i), signed(j)) * dk;
            let len = k.length();
            if len < f64::from(c.band[0]) || len >= f64::from(c.band[1]) {
                continue;
            }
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

/// A texture with its sampled view and a storage view of each level.
struct Mipped {
    texture: Texture,
    sampled: TextureIndex,
    levels: Vec<StorageImageIndex>,
    slots: Vec<u32>,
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
        let mut slots = vec![device.alloc_image_slot()?];
        let sampled = device.write_sampled(slots[0], &texture, &ViewDesc::default());
        let mut levels = Vec::new();
        for level in 0..c.levels() {
            let slot = device.alloc_image_slot()?;
            slots.push(slot);
            let view = ViewDesc {
                base_mip: level,
                mips: 1,
                ..ViewDesc::default()
            };
            levels.push(device.write_storage(slot, &texture, &view));
        }
        Ok(Self {
            texture,
            sampled,
            levels,
            slots,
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

struct Pipelines {
    rows: ComputePipeline,
    columns: ComputePipeline,
    mips: ComputePipeline,
}

fn pipeline(
    device: &Device,
    module: &'static ShaderModule,
    entry: &str,
) -> Result<ComputePipeline> {
    let stage = ShaderStage::new(device, module, entry, SpecData::default())?;
    Ok(device.create_compute_pipeline(&stage, entry)?)
}

/// One ocean's GPU state: its cascades' amplitudes and textures and the [`OceanGpu`] block
/// that [`OceanState::data`] points at.
///
/// The amplitudes are seeded on the CPU in f64 from the sea state and the time, and each
/// [`record`](Self::record) turns them by the frame's time on the GPU, so the waves stay
/// exact however long the clock has run and no kernel holds the spectrum.
pub struct OceanState {
    desc: Ocean,
    pipelines: Pipelines,
    cascades: Vec<CascadeState>,
    block: Allocation<OceanGpu>,
    sampler: SamplerIndex,
    /// Seconds the sea has run.
    time: f64,
    /// The amplitudes are seeded from `desc` at `time` by the next `record`.
    seed: bool,
    /// Which of each cascade's amplitudes and displacements the last `record` wrote.
    current: usize,
    /// Frames recorded since the textures were created, up to 2.
    recorded: u32,
}

impl OceanState {
    /// Allocates the cascades' buffers, textures and heap slots and the block, and creates
    /// the pipelines on the calling thread. Nothing is allocated after this.
    pub fn new(device: &Device, desc: &Ocean) -> Result<Self> {
        desc.check();
        let sampler = device.sampler(&SamplerDesc {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Linear,
            address: [AddressMode::Repeat; 3],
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
        Ok(Self {
            desc: desc.clone(),
            pipelines: Pipelines {
                rows: pipeline(device, &cascade::MODULE, "rows")?,
                columns: pipeline(device, &cascade::MODULE, "columns")?,
                mips: pipeline(device, &mips::MODULE, "main")?,
            },
            cascades,
            block,
            sampler,
            time: 0.0,
            seed: true,
            current: 0,
            recorded: 0,
        })
    }

    /// The sea as the next [`record`](Self::record) shows it. Its cascades have the sizes
    /// the state was created with. A change to the spectrum or to a cascade's tile or band
    /// seeds the amplitudes again, at the time the sea has run for.
    pub fn set(&mut self, desc: &Ocean) {
        desc.check();
        assert!(
            desc.cascades.len() == self.desc.cascades.len()
                && desc
                    .cascades
                    .iter()
                    .zip(&self.desc.cascades)
                    .all(|(a, b)| a.size == b.size),
            "the cascades keep their sizes"
        );
        self.seed |= desc.spectrum != self.desc.spectrum || desc.cascades != self.desc.cascades;
        self.desc = desc.clone();
    }

    /// The sea [`set`](Self::set) last.
    pub fn ocean(&self) -> &Ocean {
        &self.desc
    }

    /// Seconds the sea has run for.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Moves the sea to `time` seconds; the next [`record`](Self::record) adds its own.
    pub fn seek(&mut self, time: f64) {
        self.time = time;
        self.seed = true;
    }

    /// The [`OceanGpu`] block's address: the consumer data of the water's material, which the
    /// linked displacement and surface read.
    pub fn data(&self) -> GpuAddress {
        self.block.gpu().address()
    }

    pub(crate) fn block(&self) -> GpuPtr<OceanGpu> {
        self.block.gpu()
    }

    /// A producer entry's displacement reach for this sea, m: six standard deviations of how
    /// far its waves move a point.
    pub fn reach(&self) -> f32 {
        let d = self.desc.spectrum.density();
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
            &c.displacement[self.current].texture,
            &c.gradient.texture,
            &c.moments.texture,
        ]
    }

    /// Advances the sea by `dt` seconds and writes every cascade's textures and the block.
    /// Call it once per frame during scene compute.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>, dt: f32) -> Result<()> {
        self.time += f64::from(dt);
        let (from, to) = (self.current, 1 - self.current);
        let density = self.desc.spectrum.density();
        let seeded = self.seed;
        if seeded {
            for (c, s) in self.desc.cascades.iter().zip(&mut self.cascades) {
                s.staging
                    .as_mut_slice()
                    .expect("upload memory")
                    .copy_from_slice(&amplitudes(&density, c, self.time));
                cx.cmd.copy(
                    s.amplitudes[from].gpu().cast(),
                    s.staging.gpu().cast(),
                    s.staging.size(),
                );
            }
            self.seed = false;
        }
        // A seeded frame's amplitudes are already at its time.
        let turn = if seeded { 0.0 } else { dt };

        let foam = &self.desc.foam;
        let mut block = OceanGpu::zeroed();
        block.cascade_count = self.cascades.len() as u32;
        block.sampler = self.sampler;
        block.choppiness = self.desc.choppiness;
        block.inverse_dt = if self.recorded == 0 || dt == 0.0 {
            0.0
        } else {
            1.0 / dt
        };
        block.foam_cutoff = foam.cutoff;
        block.foam_falloff = foam.falloff;
        block.far_foam_cutoff = foam.far_cutoff;
        block.far_foam_texel = foam.far_texel;
        block.foam_color = foam.color.to_array();
        block.foam_roughness = foam.roughness;
        for ((c, s), g) in self
            .desc
            .cascades
            .iter()
            .zip(&self.cascades)
            .zip(&mut block.cascades)
        {
            let held = c.held();
            let texel = c.tile / c.size as f32;
            let total = density.slope_variance(held) as f32;
            let mut unresolved = [total; OCEAN_MAX_LEVELS as usize + 1];
            for (level, u) in unresolved.iter_mut().enumerate().take(c.levels() as usize) {
                // The level's own Nyquist limit.
                let limit = std::f64::consts::PI / (f64::from(texel) * f64::from(1u32 << level));
                *u = density.slope_variance([held[0].max(limit), held[1]]) as f32;
            }
            *g = CascadeGpu {
                displacement: s.displacement[to].sampled,
                // Nothing has moved yet on the first frame.
                previous: s.displacement[if self.recorded == 0 { to } else { from }].sampled,
                gradient: s.gradient.sampled,
                moments: s.moments.sampled,
                tile: c.tile,
                texel,
                levels: c.levels(),
                breaking: f32::from(
                    std::f64::consts::TAU / held[0] > f64::from(foam.breaking_wavelength),
                ),
                unresolved,
            };
        }
        let put = cx.put(&block)?;
        cx.cmd.copy(
            self.block.gpu().cast(),
            put.cast(),
            size_of::<OceanGpu>() as u64,
        );
        for s in &self.cascades {
            if self.recorded < 2 {
                cx.cmd.discard(&s.displacement[to].texture);
            }
            if self.recorded == 0 {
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
        for kernel in [&self.pipelines.rows, &self.pipelines.columns] {
            for (c, &root) in self.desc.cascades.iter().zip(&roots) {
                cx.cmd.dispatch(kernel, root, [c.size, 1, 1]);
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
                let outputs: Vec<StorageImageIndex> = (source + 1..=source + count)
                    .flat_map(|l| {
                        [
                            s.displacement[to].levels[l],
                            s.gradient.levels[l],
                            s.moments.levels[l],
                        ]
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
                    .dispatch(&self.pipelines.mips, root, [groups, groups, 1]);
            }
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        cx.cmd.end_pass();
        self.current = to;
        self.recorded = (self.recorded + 1).min(2);
        Ok(())
    }

    /// Frees the textures' heap slots once `after` has completed; the rest is freed when
    /// dropped.
    pub fn free(self, device: &Device, after: TimelinePoint) {
        for c in self.cascades {
            let [a, b] = c.displacement;
            for m in [a, b, c.gradient, c.moments] {
                for slot in m.slots {
                    device.free_image_slot(slot, after);
                }
            }
        }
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
                d.slope_variance([held[0], held[1].min(limit)])
            })
            .sum();
        let want = f64::from(whole.slope_variance());
        assert!((split / want - 1.0).abs() < 1e-3, "{split} {want}");
    }
}
