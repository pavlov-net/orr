//! Experiment: the reuse of a view's bounced light across pixels and frames (`bounce_reuse.slang`).

use orr_gpu::{Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, Stages};

use crate::Error;
use crate::scene::device_local;
use crate::shaders::bounce_reuse::{
    BOUNCE_HISTORY, BOUNCE_PAIR_SIZE_0, BOUNCE_PAIR_SIZE_1, BOUNCE_PAIR_SIZE_2, BOUNCE_PAIRS,
};
use crate::shaders::types::{
    BounceRecord, BounceReservoir, BounceReuseRoot, FroxelRoot, PathRoot, SurfaceRecord,
};
use crate::support::{Masked, MaskedFrame};

/// Experiment: how a real-time view shares its bounced light: the point each path's first bounce
/// reaches, with the light that comes back from there, resampled across frames and paired pixels
/// (the bounce step of ReSTIR PT Enhanced, Lin, Kettunen and Wyman 2026).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BounceReuse {
    /// Whether a pixel resamples with the reservoir its surface held last frame.
    pub temporal: bool,
    /// Pixels each is paired with, at most 3; with 0 the temporal pass is the only one.
    pub neighbors: u32,
    /// Whether kept samples go when lamps that matter to the view switch, dim or fade
    /// ([`orr_scene::LightTables::brightness_changes`]).
    pub anew: bool,
    /// Most samples' worth of confidence a reservoir carries into the next frame.
    pub confidence_cap: f32,
    /// Whether that falls where many pixels nearby hold one sample.
    pub duplicates: bool,
    /// Chance that a pixel shows its own path's light in place of the reused, where pixels are
    /// paired.
    pub fresh: f32,
    /// Chance that a ray from last frame's surface says if it could have found the fresh sample;
    /// each such ray speaks for the pixels that trace none.
    pub back_rays: f32,
}

impl Default for BounceReuse {
    fn default() -> Self {
        Self {
            temporal: true,
            neighbors: 2,
            anew: true,
            confidence_cap: 20.0,
            duplicates: true,
            fresh: 0.0,
            back_rays: 1.0,
        }
    }
}

/// What it keeps per pixel.
pub(crate) struct BounceMemory {
    records: Allocation<BounceRecord>,
    surfaces: [Allocation<SurfaceRecord>; 2],
    temporal: Allocation<BounceReservoir>,
    history: Allocation<BounceReservoir>,
    shifts: Allocation<[u32; 2]>,
    seeds: Allocation<u32>,
    pairs: Allocation<u32>,
    /// Holds the pairing tables until the copy ran.
    _upload: Allocation<u32>,
    /// The surfaces this frame writes.
    current: usize,
    /// No frame has written the history yet.
    fresh: bool,
    /// [`orr_scene::LightTables::brightness_changes`] at the last frame.
    brightness_changes: u32,
}

impl BounceMemory {
    pub(crate) fn new(
        device: &Device,
        list: &mut CommandList<'_>,
        pixels: u64,
    ) -> Result<Self, Error> {
        let tables: Vec<u32> = [BOUNCE_PAIR_SIZE_0, BOUNCE_PAIR_SIZE_1, BOUNCE_PAIR_SIZE_2]
            .into_iter()
            .enumerate()
            .flat_map(|(k, size)| pair_table(size as usize, 16.0, k as u64 + 1))
            .collect();
        let count = tables.len() as u64;
        let mut upload =
            device.gpu_malloc::<u32>(MemoryKind::Upload, count, "bounce pairs upload")?;
        upload
            .as_mut_slice()
            .expect("upload memory is mapped")
            .copy_from_slice(&tables);
        let pairs = device_local::<u32>(device, count, "bounce pairs")?;
        list.copy(
            pairs.gpu().cast::<u8>(),
            upload.gpu().cast::<u8>(),
            4 * count,
        );
        list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        Ok(Self {
            records: device_local(device, pixels, "bounce records")?,
            surfaces: [
                device_local(device, pixels, "bounce surfaces")?,
                device_local(device, pixels, "bounce surfaces")?,
            ],
            temporal: device_local(device, pixels, "bounce reservoirs")?,
            history: device_local(device, pixels, "bounce history")?,
            shifts: device_local(device, pixels * u64::from(BOUNCE_PAIRS), "bounce shifts")?,
            seeds: device_local(device, pixels, "bounce seeds")?,
            pairs,
            _upload: upload,
            current: 0,
            fresh: true,
            brightness_changes: 0,
        })
    }

    /// Records the passes that add the light the view's paths left in [`Self::records`] to its
    /// image, after those paths, of root `path`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList<'_>,
        masked: MaskedFrame<'_>,
        settings: BounceReuse,
        path: &PathRoot,
        extent: [u32; 2],
        reset: bool,
        brightness_changes: u32,
        apart: bool,
    ) -> Result<(), Error> {
        self.current = 1 - self.current;
        let mut flags = 0;
        // Kept samples hold the light of the frame that drew them, and would show a lamp for long after
        // it went out.
        let changed = settings.anew && brightness_changes != self.brightness_changes;
        self.brightness_changes = brightness_changes;
        if settings.temporal && !reset && !changed && !self.fresh {
            flags |= BOUNCE_HISTORY;
        }
        self.fresh = false;
        let root = BounceReuseRoot {
            scene: path.scene,
            view: path.view,
            gbuffer: path.gbuffer,
            records: self.records.gpu(),
            surfaces: self.surfaces[self.current].gpu(),
            previous_surfaces: self.surfaces[1 - self.current].gpu(),
            temporal: self.temporal.gpu(),
            history: self.history.gpu(),
            shifts: self.shifts.gpu(),
            seeds: self.seeds.gpu(),
            pairs: self.pairs.gpu(),
            subsurface_table: path.subsurface_table,
            radiance: path.radiance,
            dielectric_flags: path.dielectric_flags,
            sss_flags: path.sss_flags,
            width: extent[0],
            frame: path.frame,
            seed: path.seed,
            neighbors: settings.neighbors.min(BOUNCE_PAIRS),
            confidence_cap: settings.confidence_cap,
            fresh: settings.fresh,
            flags,
            back_rays: settings.back_rays,
            _pad: 0,
        };
        let passes = [
            (Masked::BounceTemporal, "bounce reuse temporal", true),
            (
                Masked::BounceShift,
                "bounce reuse shift",
                settings.neighbors > 0,
            ),
            (
                Masked::BounceSpatial,
                "bounce reuse spatial",
                settings.neighbors > 0,
            ),
            (
                Masked::BounceDuplicates,
                "bounce reuse duplicates",
                settings.neighbors > 0 && settings.duplicates && settings.temporal,
            ),
        ];
        let set = masked.take_all(&passes.map(|(kernel, ..)| kernel))?;
        let groups = [extent[0].div_ceil(8), extent[1].div_ceil(8), 1];
        if !apart {
            list.begin_pass("bounce reuse", false);
        }
        list.barrier(
            Stages::RAY | Stages::COMPUTE,
            Stages::COMPUTE,
            Hazards::empty(),
        );
        for (kernel, name, _) in passes.into_iter().filter(|p| p.2) {
            if apart {
                list.begin_pass(name, false);
            }
            list.dispatch_inline(set.get(kernel).expect("taken above"), &root, groups);
            if apart {
                list.end_pass();
            }
            list.barrier(
                Stages::COMPUTE,
                Stages::COMPUTE | Stages::RAY,
                Hazards::empty(),
            );
        }
        if !apart {
            list.end_pass();
        }
        if settings.neighbors == 0 {
            std::mem::swap(&mut self.temporal, &mut self.history);
        }
        Ok(())
    }

    /// The records the paths write, as their root holds them.
    pub(crate) fn gpu(&self) -> GpuPtr<FroxelRoot> {
        self.records.gpu().cast()
    }
}

/// A square table of `size` pixels a side, even, that links its pixels in pairs whose distance
/// along each axis is normal with standard deviation `sigma`: each pixel holds the way to its
/// partner in two 16-bit halves, x in the low one, over the table's edges where that is shorter.
/// Links start side by side and wander by random shuffles of 2 x 2 blocks, every other shuffle's
/// blocks set off by a pixel (section 3.1 of the paper).
fn pair_table(size: usize, sigma: f64, seed: u64) -> Vec<u32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    // SplitMix64.
    let mut next = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut links: Vec<u32> = (0..(size * size) as u32).map(|i| i / 2).collect();
    let shuffles = (sigma * sigma / 2.0
        + 1.46 / sigma
        + 1.76 / (sigma * sigma)
        + 0.656 / (sigma * sigma * sigma)
        + 0.5)
        .floor() as usize;
    for s in 0..shuffles {
        let off = s % 2;
        for y in (off..size + off).step_by(2) {
            for x in (off..size + off).step_by(2) {
                let at = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .map(|(dx, dy)| ((y + dy) % size) * size + (x + dx) % size);
                let bits = next();
                for i in (1..4).rev() {
                    let j = (((bits >> (16 * i)) & 0xffff) as usize * (i + 1)) >> 16;
                    links.swap(at[i], at[j]);
                }
            }
        }
    }
    let mut ends = vec![[u32::MAX; 2]; size * size / 2];
    for (i, &link) in links.iter().enumerate() {
        let end = &mut ends[link as usize];
        end[usize::from(end[0] != u32::MAX)] = i as u32;
    }
    let size = size as i32;
    let wrap = |d: i32| {
        if d > size / 2 {
            d - size
        } else if d < -size / 2 {
            d + size
        } else {
            d
        }
    };
    links
        .iter()
        .enumerate()
        .map(|(i, &link)| {
            let [a, b] = ends[link as usize].map(|e| e as i32);
            let i = i as i32;
            let to = if a == i { b } else { a };
            let dx = wrap(to % size - i % size);
            let dy = wrap(to / size - i / size);
            (dx as u32 & 0xffff) | (dy as u32) << 16
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::pair_table;

    #[test]
    fn a_pair_table_links_every_pixel_back() {
        let size = 210;
        let table = pair_table(size, 16.0, 7);
        let delta = |i: usize| (i32::from(table[i] as i16), table[i] as i32 >> 16);
        let n = size as i32;
        let mut squares = 0.0;
        for i in 0..size * size {
            let (dx, dy) = delta(i);
            assert_ne!((dx, dy), (0, 0));
            let x = (i as i32 % n + dx).rem_euclid(n);
            let y = (i as i32 / n + dy).rem_euclid(n);
            let (bx, by) = delta((y * n + x) as usize);
            assert_eq!((x + bx).rem_euclid(n), i as i32 % n);
            assert_eq!((y + by).rem_euclid(n), i as i32 / n);
            squares += f64::from(dx * dx + dy * dy);
        }
        let sigma = (squares / (2 * size * size) as f64).sqrt();
        assert!((sigma - 16.0).abs() < 1.0, "{sigma}");
    }
}
