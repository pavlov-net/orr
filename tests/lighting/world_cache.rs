//! The world cache: keys across render origins, probing and eviction against a CPU model,
//! the sample guards, the reset, how often it resolves, the global light rescale and the
//! responsive class, then cache-terminated paths on the bed against the reference where rays are
//! short, and through a fall of the light.

use bytemuck::Zeroable;
use orr_color::luminance;
use orr_gpu::{ComputePipeline, GpuPtr, Hazards, KernelSet, Stages};
use orr_lighting::{
    LightingDebugView, LightingStats, SceneLighting, SceneLightingSettings, ScenePass,
    ViewLighting, WorldCacheSettings,
};
use orr_math::{DVec3, Mat3, Vec3};
use orr_scene::{DirectionalLight, DiscProfile, Light};
use orr_scene::{SceneDesc, SceneWriter};
use tests::lighting::bed::{
    Accumulated, Analytic, Bed, CLEAR_POOL, CLOUD_SPHERE, CONVERGES, CORNELL, Converges, EMITTER,
    FLOOR, GRASS, GROOVES, Item, Paths, SKIN_SLAB, SKY, Spec, WHITE_SPHERE, assert_blocks_agree,
    assert_converges, reference, surface_mean,
};
use tests::lighting::shaders::cache_probe;
use tests::lighting::{TestScene, assert_clean, finish, pipeline, readback, render, upload};

/// `world_cache`'s `CACHE_PROBE` and `CACHE_STORE_SCALE`.
const PROBE: usize = 8;
/// `world_cache`'s `CACHE_TOMBSTONE`.
const TOMBSTONE: u32 = !0;
const STORE_SCALE: f32 = 1.0 / 256.0;

fn rgb9e5(p: u32) -> [f32; 3] {
    let scale = 2f32.powi((p >> 27) as i32 - 24);
    [p, p >> 9, p >> 18].map(|c| (c & 0x1FF) as f32 * scale / STORE_SCALE)
}

/// A slot as the resolve left it.
#[derive(Clone, Copy, Debug)]
struct Cell {
    check: u32,
    radiance: [f32; 3],
    life: u32,
    history: f32,
    settled: bool,
}

impl Cell {
    fn new(c: [u32; 4]) -> Self {
        Self {
            check: c[0],
            radiance: rgb9e5(c[1]),
            life: c[2] & 0xFF,
            history: ((c[2] >> 8) & 0xFFFF) as f32 / 256.0,
            settled: c[3] != 0,
        }
    }
}

/// The key of render-space `p` under the render origin at `origin` (cells of 2^`cell_log2`
/// m), from the world position in f64: `world_cache`'s packing.
fn expected_key(world: [f64; 3], k: i32, level: u32, bucket: u64) -> u64 {
    // Cells deep in hair, of bucket 0, keep a bit of their octant above each coordinate.
    let (bucket, octant) = (bucket & 7, bucket >> 3);
    let bits = if bucket == 0 { 18 } else { 19 };
    let c = [0, 1, 2].map(|a| {
        let voxel = (world[a] / 2f64.powi(k)).floor() as i64 as u64;
        (voxel & ((1 << bits) - 1)) | (((octant >> a) & 1) << bits)
    });
    c[0] | (c[1] << 19) | (c[2] << 38) | (u64::from(level) << 57) | (bucket << 61)
}

/// One scene with lighting whose cache is driven sample by sample.
struct Cache {
    scene: TestScene,
    lighting: SceneLighting,
    keys: ComputePipeline,
    add: ComputePipeline,
    cells: ComputePipeline,
    capacity: u32,
    /// Seconds from one frame to the next.
    delta: f32,
}

impl Cache {
    fn new(world_cache: WorldCacheSettings) -> Self {
        let mut scene = TestScene::new(SceneDesc::default());
        scene.write(|_, _| {});
        let mut lighting = scene.lighting();
        lighting
            .set_settings(&SceneLightingSettings {
                world_cache,
                ..SceneLightingSettings::default()
            })
            .unwrap();
        Self {
            scene,
            lighting,
            keys: pipeline(&cache_probe::MODULE, "keys"),
            add: pipeline(&cache_probe::MODULE, "add"),
            cells: pipeline(&cache_probe::MODULE, "cells"),
            capacity: 1 << world_cache.capacity_log2,
            delta: 0.0,
        }
    }

    fn root(&self, cache: GpuPtr<orr_lighting::WorldCacheGpu>) -> cache_probe::Root {
        cache_probe::Root {
            cache,
            cases: GpuPtr::NULL,
            keys: GpuPtr::NULL,
            samples: GpuPtr::NULL,
            cells: GpuPtr::NULL,
            count: 0,
            capacity: self.capacity,
        }
    }

    fn keys(&self, cases: &[cache_probe::KeyCase]) -> Vec<cache_probe::KeyOut> {
        let input = upload(cases, "key cases");
        let out = readback::<cache_probe::KeyOut>(cases.len() as u64, "keys");
        let root = upload(
            &[cache_probe::Root {
                cases: input.gpu(),
                keys: out.gpu(),
                count: cases.len() as u32,
                ..self.root(GpuPtr::NULL)
            }],
            "key root",
        );
        let mut list = render().command_list().unwrap();
        list.dispatch(
            &self.keys,
            root.gpu(),
            [cases.len().div_ceil(64) as u32, 1, 1],
        );
        finish(list);
        out.as_slice().unwrap().to_vec()
    }

    /// Runs one frame: `write` changes the scene, the scene pass resolves the samples of the
    /// frame before, then `samples` are added in order. Returns the cells after the resolve.
    fn frame(
        &mut self,
        write: impl FnOnce(&mut SceneWriter<'_>),
        samples: &[(u64, [f32; 3])],
    ) -> Vec<Cell> {
        self.frame_seen(write, samples, &[])
    }

    /// [`Self::frame`], with the samples `seen` of paths' first vertices added after `samples`.
    fn frame_seen(
        &mut self,
        write: impl FnOnce(&mut SceneWriter<'_>),
        samples: &[(u64, [f32; 3])],
        seen: &[(u64, [f32; 3])],
    ) -> Vec<Cell> {
        self.scene.write(|w, _| write(w));
        let bounces = samples.iter().map(|&s| (s, 0));
        let samples: Vec<_> = bounces
            .chain(seen.iter().map(|&s| (s, 1)))
            .map(|((key, v), fills)| cache_probe::CacheSample {
                key: [key as u32, (key >> 32) as u32],
                fills,
                _pad0: 0,
                value: [v[0], v[1], v[2], 0.0],
            })
            .collect();
        let zero = [cache_probe::CacheSample::zeroed()];
        let input = upload(
            if samples.is_empty() {
                &zero
            } else {
                &samples[..]
            },
            "cache samples",
        );
        let cells = readback::<[u32; 4]>(u64::from(self.capacity), "cells");
        let frame = self.scene.frame;
        let mut list = render().command_list().unwrap();
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        let pass = ScenePass {
            delta: self.delta,
            ..self.scene.pass([0.0; 3])
        };
        self.lighting.record(&mut list, &pass).unwrap();
        // The scene's first pass makes the cache.
        let root = upload(
            &[cache_probe::Root {
                samples: input.gpu(),
                cells: cells.gpu(),
                count: samples.len() as u32,
                ..self.root(self.lighting.world_cache(frame))
            }],
            "cache root",
        );
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&self.cells, root.gpu(), [self.capacity.div_ceil(64), 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        if !samples.is_empty() {
            list.dispatch(&self.add, root.gpu(), [1, 1, 1]);
        }
        finish(list);
        cells
            .as_slice()
            .unwrap()
            .iter()
            .map(|&c| Cell::new(c))
            .collect()
    }

    fn stats(&self) -> LightingStats {
        self.lighting.stats(self.scene.frame).unwrap()
    }
}

fn settings(capacity_log2: u32, cell_lifetime: u32) -> WorldCacheSettings {
    WorldCacheSettings {
        capacity_log2,
        cell_lifetime,
        ..WorldCacheSettings::default()
    }
}

/// A cell's key at a distinct point per index, base level, facing up.
fn spread_keys(cache: &Cache, count: u32) -> Vec<cache_probe::KeyOut> {
    let cases: Vec<_> = (0..count)
        .map(|i| cache_probe::KeyCase {
            origin_cell: [0, 0, 0, 8],
            position: [i as f32 * 0.5 + 0.1, 0.1, (i % 7) as f32 * 0.5 + 0.1],
            k: -3,
            normal: [0.0, 1.0, 0.0],
            level: 0,
        })
        .collect();
    cache.keys(&cases)
}

/// The one occupied cell of `cells`.
fn only_cell(cells: Vec<Cell>) -> Cell {
    cells.into_iter().find(|c| c.check != 0).unwrap()
}

fn key64(k: &cache_probe::KeyOut) -> u64 {
    u64::from(k.key[0]) | (u64::from(k.key[1]) << 32)
}

#[test]
fn keys_hold_across_render_origins() {
    let cache = Cache::new(settings(4, 10));
    let origins = [[0, 0, 0], [2, -4, 6], [-118, 40, 2], [64, 116, -90]];
    let mut seed = 0x2545_f491u32;
    let mut next = |range: i64| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        i64::from(seed) % (2 * range) - range
    };
    let normals = [
        ([0.0f32, 1.0, 0.0], 3u64),
        ([0.0, -1.0, 0.0], 4),
        ([1.0, 0.0, 0.0], 1),
        ([0.0, 0.3, -0.9], 6),
        ([0.0, 0.0, 0.0], 7),
        // `cache_deep_normal`
        ([2.0, 2.0, 2.0], 0),
        ([2.0, -2.0, 2.0], 2 << 3),
        ([-2.0, 2.0, -2.0], 5 << 3),
    ];
    let mut cases = Vec::new();
    let mut expected = Vec::new();
    for k in -3..=8 {
        let edge = 2f64.powi(k);
        for i in 0..96 {
            // Dyadic world points within 200 km, past where keys wrap: on a voxel boundary, a
            // 64th of a meter below one, and anywhere.
            let base =
                [next(200_000), next(500), next(200_000)].map(|v| (v as f64 / edge).floor() * edge);
            let world = match i % 3 {
                0 => base,
                1 => base.map(|v| v - 1.0 / 64.0),
                _ => base.map(|v| v + (next(1 << 20).unsigned_abs() as f64 / 64.0) % edge),
            };
            let (normal, bucket) = normals[i % normals.len()];
            for o in origins {
                let p = [0, 1, 2].map(|a| world[a] - f64::from(o[a]) * 256.0);
                if p.iter().any(|v| f64::from(*v as f32) != *v) {
                    continue;
                }
                cases.push(cache_probe::KeyCase {
                    origin_cell: [o[0], o[1], o[2], 8],
                    position: p.map(|v| v as f32),
                    k,
                    normal,
                    level: (k + 3) as u32,
                });
                let level = (k + 3) as u32;
                expected.push(Expected {
                    key: expected_key(world, k, level, bucket),
                    up1: expected_key(world, k + 1, level + 1, bucket),
                    up2: expected_key(world, k + 2, level + 2, bucket),
                });
            }
        }
    }
    assert!(cases.len() > 3000, "{} cases", cases.len());
    for ((c, k), e) in cases.iter().zip(cache.keys(&cases)).zip(expected) {
        assert_eq!(key64(&k), e.key, "{c:?}");
        // The cells above, which sparse paths feed from the key and the bits it leaves out, are
        // those a point keys at their levels, on either side of the world origin and past where
        // keys wrap.
        assert_eq!(
            u64::from(k.up1[0]) | (u64::from(k.up1[1]) << 32),
            e.up1,
            "{c:?} one up"
        );
        assert_eq!(
            u64::from(k.up2[0]) | (u64::from(k.up2[1]) << 32),
            e.up2,
            "{c:?} two up"
        );
        // A path that feeds these cells ends in none of them, and in others it may.
        assert_eq!(k.over, 0b0_0111, "{c:?} cells fed");
    }
    assert_clean();
}

/// A point's expected key at its level and the two above.
struct Expected {
    key: u64,
    up1: u64,
    up2: u64,
}

/// A slot of [`Model`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slot {
    Empty,
    /// An evicted cell's.
    Tombstone,
    /// Key `keys[.0]`'s, `.1` frames since its last sample.
    Key(usize, u32),
}

/// The cache's slots as the CPU expects them: keys by index into `keys`.
struct Model {
    slots: Vec<Slot>,
    lifetime: u32,
}

impl Model {
    /// Adds one sample of key `i` the way `cache_insert` claims slots: its slot where the probe
    /// meets it before an empty slot, else the probe's first empty or tombstone slot; false on
    /// overflow.
    fn add(&mut self, keys: &[cache_probe::KeyOut], i: usize, seen: &mut Vec<usize>) -> bool {
        let n = self.slots.len();
        let home = keys[i].hash as usize & (n - 1);
        let window = (0..PROBE).map(|j| (home + j) & (n - 1));
        let held = window
            .clone()
            .take_while(|&s| self.slots[s] != Slot::Empty)
            .find(|&s| matches!(self.slots[s], Slot::Key(k, _) if keys[k].check == keys[i].check));
        let slot = held.or_else(|| {
            window
                .clone()
                .find(|&s| matches!(self.slots[s], Slot::Empty | Slot::Tombstone))
        });
        if let Some(s) = slot {
            if held.is_none() {
                self.slots[s] = Slot::Key(i, 0);
            }
            seen.push(s);
        }
        slot.is_some()
    }

    /// The resolve, which leaves a tombstone where it evicts, then its sweep, which empties
    /// every tombstone with no key past it within a probe before an empty slot.
    fn resolve(&mut self, seen: &[usize]) {
        for (s, slot) in self.slots.iter_mut().enumerate() {
            if let Slot::Key(k, life) = *slot {
                let life = if seen.contains(&s) { 0 } else { life + 1 };
                *slot = if life <= self.lifetime {
                    Slot::Key(k, life)
                } else {
                    Slot::Tombstone
                };
            }
        }
        let n = self.slots.len();
        let swept: Vec<bool> = (0..n)
            .map(|s| {
                self.slots[s] == Slot::Tombstone
                    && (1..PROBE)
                        .map(|j| self.slots[(s + j) & (n - 1)])
                        .take_while(|&t| t != Slot::Empty)
                        .all(|t| t == Slot::Tombstone)
            })
            .collect();
        for (slot, swept) in self.slots.iter_mut().zip(swept) {
            if swept {
                *slot = Slot::Empty;
            }
        }
    }
}

#[test]
fn probing_and_eviction_match_a_cpu_model() {
    let lifetime = 2;
    let mut cache = Cache::new(settings(4, lifetime));
    let keys = spread_keys(&cache, 40);
    let mut checks: Vec<_> = keys.iter().map(|k| k.check).collect();
    checks.sort_unstable();
    checks.dedup();
    assert_eq!(checks.len(), keys.len(), "check collision in the test keys");
    let value = |i: usize| [1.0 + i as f32, 2.0, 0.5];
    let mut model = Model {
        slots: vec![Slot::Empty; 16],
        lifetime,
    };
    let mut seen = Vec::new();
    let mut overflows = 0;
    let mut added = 0;
    let (mut overflowed, mut evicted) = (0, 0);
    for frame in 0..10 {
        let batch: Vec<usize> = match frame {
            0 => Vec::new(),
            1 => (0..25).collect(),
            5 => (0..5).chain(25..40).collect(),
            _ => (0..5).collect(),
        };
        let cells = cache.frame(
            |_| {},
            &batch
                .iter()
                .map(|&i| (key64(&keys[i]), value(i)))
                .collect::<Vec<_>>(),
        );
        model.resolve(&seen);
        if frame > 0 {
            let s = cache.stats().world_cache;
            assert_eq!(
                (s.updates, s.overflows),
                (added, overflows),
                "frame {frame}"
            );
            let occupied = model
                .slots
                .iter()
                .filter(|s| matches!(s, Slot::Key(..)))
                .count() as u32;
            assert_eq!(s.occupied, occupied, "frame {frame}");
            overflowed += s.overflows;
            evicted += s.evicted;
        }
        for (s, (cell, want)) in cells.iter().zip(&model.slots).enumerate() {
            match want {
                Slot::Empty => assert_eq!(cell.check, 0, "frame {frame} slot {s}: {cell:?}"),
                Slot::Tombstone => {
                    assert_eq!(cell.check, TOMBSTONE, "frame {frame} slot {s}: {cell:?}");
                }
                Slot::Key(k, life) => {
                    assert_eq!(cell.check, keys[*k].check, "frame {frame} slot {s}");
                    assert_eq!(cell.life, *life, "frame {frame} slot {s}");
                    for c in 0..3 {
                        let v = value(*k)[c];
                        assert!(
                            (cell.radiance[c] - v).abs() <= v * 2e-3 + 0.01,
                            "frame {frame} slot {s}: {cell:?}, want {:?}",
                            value(*k)
                        );
                    }
                }
            }
        }
        seen.clear();
        overflows = 0;
        added = batch.len() as u32;
        for &i in &batch {
            if !model.add(&keys, i, &mut seen) {
                overflows += 1;
            }
        }
    }
    assert!(
        overflowed > 0 && evicted > 0,
        "{overflowed} overflows, {evicted} evictions"
    );
    assert_clean();
}

#[test]
fn samples_that_are_not_finite_are_dropped() {
    let mut cache = Cache::new(settings(6, 10));
    let key = key64(&spread_keys(&cache, 1)[0]);
    let samples = [
        (key, [f32::NAN, 1.0, 1.0]),
        (key, [f32::INFINITY, 1.0, 1.0]),
        (key, [-1.0, 2.0, 3.0]),
        (key, [1.0, 2.0, 3.0]),
    ];
    cache.frame(|_| {}, &samples);
    let cells = cache.frame(|_| {}, &[]);
    let cell = cells.iter().find(|c| c.check != 0).unwrap();
    assert_eq!(cell.history, 2.0, "{cell:?}");
    for (got, want) in cell.radiance.iter().zip([0.5, 2.0, 3.0]) {
        assert!((got - want).abs() < 0.01, "{cell:?}");
    }
    assert_eq!(cache.stats().world_cache.updates, 2);
    assert_clean();
}

#[test]
fn a_lighting_reset_clears_the_cache() {
    let mut cache = Cache::new(settings(6, 10));
    let keys = spread_keys(&cache, 20);
    let samples: Vec<_> = keys.iter().map(|k| (key64(k), [1.0; 3])).collect();
    cache.frame(|_| {}, &samples);
    let cells = cache.frame(|_| {}, &[]);
    assert!(cells.iter().filter(|c| c.check != 0).count() >= 19);
    cache.lighting.reset_history();
    let cells = cache.frame(|_| {}, &[]);
    assert!(cells.iter().all(|c| c.check == 0 && c.history == 0.0));
    assert_eq!(cache.stats().world_cache.occupied, 0);
    assert_clean();
}

#[test]
fn the_cache_resolves_60_times_a_second_and_in_every_frame_after_lamps_change() {
    // The frames of the 24 before and the 8 after the lamp changes that resolve the cache.
    let resolves = |rate: f32| -> Vec<u32> {
        let mut cache = Cache::new(settings(6, 10));
        let key = key64(&spread_keys(&cache, 1)[0]);
        let mut id = None;
        cache.frame(|w| id = Some(w.add_light(&lamp(100.0)).unwrap()), &[]);
        cache.delta = rate.recip();
        let mut last = [0; 3];
        (0..32)
            .filter(|&f| {
                let write = |w: &mut SceneWriter<'_>| {
                    if f == 24 {
                        w.set_light(id.unwrap(), &lamp(1.0)).unwrap();
                    }
                };
                // No two frames add the same light.
                let cells = cache.frame(write, &[(key, [1.0 + f as f32; 3])]);
                let cell = cells.iter().find(|c| c.check != 0);
                let now = cell.map_or([0; 3], |c| c.radiance.map(f32::to_bits));
                std::mem::replace(&mut last, now) != now
            })
            .collect()
    };
    let after = 24..32;
    let every = |frames: u32| (0..24).filter(move |f| f % frames == frames - 1);
    assert_eq!(
        resolves(240.0),
        every(4).chain(after.clone()).collect::<Vec<_>>()
    );
    assert_eq!(resolves(120.0), every(2).chain(after).collect::<Vec<_>>());
    // Nothing had been added before the first of these.
    assert_eq!(resolves(60.0), (1..32).collect::<Vec<_>>());
    assert_clean();
}

fn sun(illuminance: f32) -> Light {
    Light::Directional(DirectionalLight {
        direction_to_light: Vec3::Y,
        illuminance: Vec3::splat(illuminance),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    })
}

#[test]
fn cells_scale_down_with_the_global_light_and_not_up() {
    let mut cache = Cache::new(settings(6, 30));
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut id = None;
    cache.frame(
        |w| id = Some(w.add_light(&sun(100_000.0)).unwrap()),
        &[(key, [8.0, 4.0, 2.0])],
    );
    let id = id.unwrap();
    let set = |l: f32| move |w: &mut SceneWriter<'_>| w.set_light(id, &sun(l)).unwrap();
    let radiance = |cells: &[Cell]| cells.iter().find(|c| c.check != 0).unwrap().radiance;
    let before = radiance(&cache.frame(set(100_000.0), &[]));
    assert_eq!(cache.stats().world_cache.rescale, 1.0);
    let fallen = radiance(&cache.frame(set(50_000.0), &[]));
    let s = cache.stats().world_cache;
    assert!((s.rescale - 0.5).abs() < 1e-6, "{s:?}");
    assert!((s.light_estimate - 50_000.0).abs() < 1.0, "{s:?}");
    let risen = radiance(&cache.frame(set(100_000.0), &[]));
    assert_eq!(cache.stats().world_cache.rescale, 1.0);
    for c in 0..3 {
        assert!(
            (fallen[c] - before[c] * 0.5).abs() <= before[c] * 4e-3,
            "{before:?} {fallen:?}"
        );
        assert_eq!(risen[c], fallen[c]);
    }
    assert_clean();
}

#[test]
fn a_cell_whose_light_doubles_catches_up_within_a_second() {
    let max_temporal_samples = 32.0;
    let mut cache = Cache::new(WorldCacheSettings {
        max_temporal_samples,
        ..settings(6, 10)
    });
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut cell = None;
    for _ in 0..40 {
        cell = cache
            .frame(|_| {}, &[(key, [1.0; 3])])
            .into_iter()
            .find(|c| c.check != 0);
    }
    let steady = cell.unwrap();
    assert_eq!(steady.history, max_temporal_samples, "{steady:?}");
    for _ in 0..60 {
        cell = cache
            .frame(|_| {}, &[(key, [2.0; 3])])
            .into_iter()
            .find(|c| c.check != 0);
    }
    let r = cell.unwrap().radiance;
    assert!(r[1] > 1.9, "{r:?} after 60 frames of twice the light");
    assert_clean();
}

fn lamp(intensity: f32) -> Light {
    Light::Point {
        position: DVec3::ZERO,
        intensity: Vec3::splat(intensity),
        shaping: None,
        shadows: true,
    }
}

#[test]
fn cells_forget_as_a_lamp_dims_and_keep_their_history_while_it_holds() {
    let mut cache = Cache::new(WorldCacheSettings {
        max_temporal_samples: 32.0,
        ..settings(6, 10)
    });
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut id = None;
    cache.frame(|w| id = Some(w.add_light(&lamp(100.0)).unwrap()), &[]);
    let id = id.unwrap();
    let set = |i: f32| move |w: &mut SceneWriter<'_>| w.set_light(id, &lamp(i)).unwrap();
    // Noise that hides the change from the cell for a while.
    let mut frame = 0;
    let mut noisy = |mean: f32| {
        frame += 1;
        [(key, [if frame % 4 == 0 { 4.0 * mean } else { 0.0 }; 3])]
    };
    // Set every frame to what it is, or nearly.
    for k in 0..120 {
        let cell = cache.frame(set(100.0 + (k % 2) as f32), &noisy(1.0));
        // The first frame's samples count from the next on.
        assert_eq!(k > 0 && only_cell(cell).settled, k >= 8, "frame {k}");
    }
    let steady = only_cell(cache.frame(set(100.0), &noisy(1.0)));
    assert_eq!(steady.history, 32.0, "{steady:?}");
    // The last frame's samples hold the old light, so they go too.
    let forgot = only_cell(cache.frame(set(25.0), &noisy(0.25)));
    assert_eq!(forgot.history, 1.0 / 32.0, "{forgot:?}");
    assert!(!forgot.settled);
    for k in 1..13 {
        let cell = only_cell(cache.frame(set(25.0), &noisy(0.25)));
        assert_eq!(cell.settled, k >= 2, "{k} frames on: {cell:?}");
    }
    let dimmed = only_cell(cache.frame(set(25.0), &noisy(0.25)));
    assert!(dimmed.radiance[1] < 0.45, "{dimmed:?}");
    for _ in 0..100 {
        cache.frame(set(25.0), &noisy(0.25));
    }
    let settled = only_cell(cache.frame(set(25.0), &noisy(0.25)));
    assert_eq!(settled.history, 32.0, "{settled:?}");
    assert_clean();
}

/// Two samples settle a cell after a lamp dims, and hold next to nothing of what it was.
#[test]
fn a_cell_settles_free_of_a_far_brighter_lamps_light() {
    let mut cache = Cache::new(settings(6, 10));
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut id = None;
    cache.frame(|w| id = Some(w.add_light(&lamp(100.0)).unwrap()), &[]);
    let id = id.unwrap();
    for _ in 0..70 {
        cache.frame(|_| {}, &[(key, [1.0; 3])]);
    }
    let dim = |w: &mut SceneWriter<'_>| w.set_light(id, &lamp(5.0)).unwrap();
    cache.frame(dim, &[(key, [0.05; 3])]);
    let mut cell = only_cell(cache.frame(|_| {}, &[(key, [0.05; 3])]));
    while !cell.settled {
        cell = only_cell(cache.frame(|_| {}, &[(key, [0.05; 3])]));
    }
    assert!(cell.radiance[1] < 0.07, "{cell:?}");
    assert_clean();
}

/// An emptied cache holds no old light, so its cells settle as they do without a change.
#[test]
fn a_cache_emptied_as_a_lamp_dims_settles_as_a_new_one_does() {
    let mut cache = Cache::new(settings(6, 10));
    let sample = [(key64(&spread_keys(&cache, 1)[0]), [1.0; 3])];
    let mut id = None;
    cache.frame(|w| id = Some(w.add_light(&lamp(100.0)).unwrap()), &[]);
    let id = id.unwrap();
    for _ in 0..70 {
        cache.frame(|_| {}, &sample);
    }
    cache.lighting.reset_history();
    cache.frame(|w| w.set_light(id, &lamp(25.0)).unwrap(), &sample);
    for k in 1..12 {
        let cell = only_cell(cache.frame(|_| {}, &sample));
        assert_eq!(cell.settled, k >= 8, "{k} samples: {cell:?}");
    }
    assert_clean();
}

/// A fall of the sun dims every cell, so for a while none settles, though few samples do that
/// after a lamp's switch.
#[test]
fn a_sunset_after_a_lamps_switch_leaves_cells_unsettled() {
    let mut cache = Cache::new(settings(6, 10));
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut ids = None;
    let samples = [(key, [1.0; 3])];
    cache.frame(
        |w| {
            let lamp = w.add_light(&lamp(100.0)).unwrap();
            ids = Some((lamp, w.add_light(&sun(100_000.0)).unwrap()));
        },
        &samples,
    );
    let (id, sun_id) = ids.unwrap();
    for _ in 0..70 {
        cache.frame(|_| {}, &samples);
    }
    cache.frame(|w| w.set_light(id, &lamp(25.0)).unwrap(), &samples);
    for _ in 0..8 {
        cache.frame(|_| {}, &samples);
    }
    assert!(only_cell(cache.frame(|_| {}, &samples)).settled);
    cache.frame(|w| w.set_light(sun_id, &sun(50_000.0)).unwrap(), &samples);
    for k in 1..8 {
        let cell = only_cell(cache.frame(|_| {}, &samples));
        assert!(!cell.settled, "{k} frames after the sun fell: {cell:?}");
    }
    assert_clean();
}

/// All samples arriving in one frame must be summed without dropping late arrivals, since
/// arrival order correlates with path length and dropping late samples biases cells dark.
#[test]
fn samples_past_64_in_one_frame_are_all_accumulated() {
    let mut cache = Cache::new(settings(6, 10));
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut samples = Vec::with_capacity(128);
    samples.extend(std::iter::repeat_n((key, [0.0; 3]), 64));
    samples.extend(std::iter::repeat_n((key, [2.0; 3]), 64));
    cache.frame(|_| {}, &samples);
    let cells = cache.frame(|_| {}, &[]);
    let cell = cells.iter().find(|c| c.check != 0).unwrap();
    assert!(
        (cell.radiance[1] - 1.0).abs() < 0.02,
        "128 samples (64 x 0, 64 x 2) resolved to {:?}, expected ~1.0",
        cell.radiance
    );
    assert_clean();
}

/// When a global light drop scales a cell's history below one sample, it stays readable as a
/// guess (no black flash) and the next arriving sample replaces it instead of blending 50/50.
#[test]
fn a_heavily_rescaled_cell_stays_readable_and_replaces_on_the_next_sample() {
    let mut cache = Cache::new(WorldCacheSettings {
        max_temporal_samples: 32.0,
        ..settings(6, 30)
    });
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut id = None;
    cache.frame(
        |w| id = Some(w.add_light(&sun(100_000.0)).unwrap()),
        &[(key, [10.0; 3])],
    );
    let id = id.unwrap();
    let set = |l: f32| move |w: &mut SceneWriter<'_>| w.set_light(id, &sun(l)).unwrap();
    for _ in 0..32 {
        cache.frame(set(100_000.0), &[(key, [10.0; 3])]);
    }
    let settled = only_cell(cache.frame(set(100_000.0), &[]));
    assert_eq!(settled.history, 32.0, "{settled:?}");
    // Drop global light by 1e-4 so kept history falls below 1 sample, with no new sample yet.
    let rescaled = only_cell(cache.frame(set(10.0), &[]));
    assert!(
        rescaled.history > 0.0 && rescaled.history < 1.0,
        "{rescaled:?}"
    );
    assert!(
        rescaled.radiance[1] > 5e-4 && rescaled.radiance[1] < 2e-3,
        "rescaled guess should stay readable near 0.001, got {rescaled:?}"
    );
    // One sample from an unaffected local light must replace the stale rescaled guess cleanly.
    cache.frame(set(10.0), &[(key, [10.0; 3])]);
    let replaced = only_cell(cache.frame(set(10.0), &[]));
    assert!(
        (replaced.radiance[1] - 10.0).abs() < 0.2,
        "first sample after heavy rescale should replace guess (~10.0), got {replaced:?}"
    );
    assert_clean();
}

/// Static right-skewed Monte Carlo noise (moderate 80/20, heavy 95/5, and rare outliers 200 times
/// the mean among more samples a frame than a cell keeps history) neither biases resolved radiance
/// nor holds cells short of history, where a rule on each frame's change relative to the mean held
/// most of them short.
#[test]
fn a_cell_under_skewed_static_noise_stays_unbiased() {
    let max_temporal_samples = 32.0;
    for (label, mod_n, hi, lo, per_frame) in [
        ("80/20", 5u32, 4.0f32, 0.25f32, 2usize),
        ("95/5", 20u32, 19.05f32, 0.05f32, 1usize),
        (
            "1 in 1000 at 200x, 64 a frame",
            1000u32,
            200.0f32,
            0.8008f32,
            64usize,
        ),
    ] {
        let mut cache = Cache::new(WorldCacheSettings {
            max_temporal_samples,
            ..settings(11, 10)
        });
        let keys = spread_keys(&cache, 512);
        let mut seed = 0x1357_9bdfu32;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut resolved_sum = 0.0f64;
        let mut sample_sum = 0.0f64;
        let mut count = 0u64;
        let mut low_history = 0u64;
        let burn = 80;
        let frames = 400;
        for frame in 0..frames {
            let mut batch = Vec::with_capacity(keys.len() * per_frame);
            let mut frame_sum = 0.0f64;
            for k in &keys {
                for _ in 0..per_frame {
                    let v = if next_u32() % mod_n == 0 { hi } else { lo };
                    frame_sum += f64::from(v);
                    batch.push((key64(k), [v; 3]));
                }
            }
            let cells = cache.frame(|_| {}, &batch);
            if frame >= burn {
                for c in cells.iter().filter(|c| c.check != 0) {
                    resolved_sum += f64::from(c.radiance[1]);
                    count += 1;
                    if c.history < max_temporal_samples {
                        low_history += 1;
                    }
                }
            }
            if frame + 1 >= burn && frame + 1 < frames {
                sample_sum += frame_sum / per_frame as f64;
            }
        }
        let resolved_mean = resolved_sum / count as f64;
        let sample_mean = sample_sum / count as f64;
        assert!(
            (resolved_mean / sample_mean - 1.0).abs() < 0.015,
            "{label}: resolved mean {resolved_mean:.4} drifted from sample mean {sample_mean:.4}"
        );
        assert!(
            low_history * 20 < count,
            "{label}: {low_history} of {count} cell-frames dropped below {max_temporal_samples}"
        );
    }
    assert_clean();
}

/// A cell that both bounces and the camera see holds the bounces' light, and one that only the
/// camera sees stays in the cache and follows its light.
#[test]
fn the_camera_feeds_the_cells_no_bounce_reaches() {
    let mut cache = Cache::new(settings(6, 10));
    let keys: Vec<_> = spread_keys(&cache, 2)
        .iter()
        .map(|k| (key64(k), k.check))
        .collect();
    let run = |cache: &mut Cache, frames: u32, light: f32| {
        let mut held = [0.0; 2];
        for frame in 0..frames {
            let camera: Vec<_> = (0..8).map(|i| (keys[i % 2].0, [3.0 * light; 3])).collect();
            let cells = cache.frame_seen(|_| {}, &[(keys[0].0, [light; 3])], &camera);
            if light > 1.0 || frame > 0 {
                held = [0, 1].map(|i| {
                    let cell = cells.iter().find(|c| c.check == keys[i].1);
                    cell.unwrap_or_else(|| panic!("cell {i} is gone in frame {frame}"))
                        .radiance[1]
                });
            }
        }
        held
    };
    let [both, camera] = run(&mut cache, 200, 1.0);
    assert!((both - 1.0).abs() < 0.05, "holds {both} of the bounces' 1");
    assert!((camera - 3.0).abs() < 0.05, "holds {camera} of 3");
    let [both, camera] = run(&mut cache, 150, 2.0);
    assert!((both - 2.0).abs() < 0.1, "reached {both} of 2");
    assert!((camera - 6.0).abs() < 0.3, "reached {camera} of 6");
    assert_clean();
}

/// Real steps (`0 -> 1`, `1 -> 1000`, post-spike `1 -> 2` / `1 -> 0`, and moderate `1 -> 1.35`) all
/// trigger responsive history within 30 frames, while a single 10x firefly spike does not.
#[test]
fn a_dim_or_spiked_cell_stays_responsive_to_lighting_changes() {
    let mut cache = Cache::new(WorldCacheSettings {
        max_temporal_samples: 32.0,
        ..settings(6, 10)
    });
    let keys = spread_keys(&cache, 5);
    let batch = |v: [f32; 5]| -> Vec<(u64, [f32; 3])> {
        keys.iter()
            .zip(v)
            .map(|(k, v)| (key64(k), [v; 3]))
            .collect()
    };
    let find = |cells: &[Cell], i: usize| {
        *cells
            .iter()
            .find(|c| c.check == keys[i].check)
            .expect("cell present")
    };
    // Settle all 5 cells: cell 0 dark (0), cells 1..4 at 1.0.
    let settled = batch([0.0, 1.0, 1.0, 1.0, 1.0]);
    for _ in 0..40 {
        cache.frame(|_| {}, &settled);
    }
    // Single 10x firefly spike on cells 2 and 3, then quiet frames at 1.0.
    cache.frame(|_| {}, &batch([0.0, 1.0, 10.0, 10.0, 1.0]));
    for frame in 0..100 {
        let cells = cache.frame(|_| {}, &settled);
        if frame < 10 {
            assert_eq!(
                find(&cells, 2).history,
                32.0,
                "single 10x spike triggered responsive mode on frame {frame}"
            );
        }
    }
    // Step all 5 cells for 31 frames. Each bound fails where the cell keeps its full history.
    let step = batch([1.0, 1000.0, 2.0, 0.0, 1.35]);
    let mut cells = Vec::new();
    for _ in 0..31 {
        cells = cache.frame(|_| {}, &step);
    }
    let v = |i: usize| find(&cells, i).radiance[1];
    assert!(v(0) > 0.80, "0 -> 1 reached {} in 30 frames", v(0));
    assert!(v(1) > 800.0, "1 -> 1000 reached {} in 30 frames", v(1));
    assert!(
        v(2) > 1.80,
        "post-spike 1 -> 2 reached {} in 30 frames",
        v(2)
    );
    assert!(
        v(3) < 0.15,
        "post-spike 1 -> 0 reached {} in 30 frames",
        v(3)
    );
    assert!(v(4) > 1.25, "1 -> 1.35 reached {} in 30 frames", v(4));
    assert_clean();
}

fn realtime() -> ViewLighting {
    ViewLighting::default()
}

fn paths(settings: ViewLighting) -> Paths {
    Paths::new(&KernelSet::default(), settings)
}

fn render_paths(bed: &mut Bed, paths: &Paths, first: u32, frames: u32) -> Accumulated {
    bed.accumulate_from(first, frames, 1, &mut |list, f| paths.record(list, f))
}

/// The cache's radiance at every first vertex, one frame.
fn cache_view(bed: &mut Bed, view: &Paths, index: u32) -> [f64; 3] {
    surface_mean(&render_paths(bed, view, index, 1))
}

fn directional(direction: Vec3, illuminance: f32) -> Light {
    Light::Directional(DirectionalLight {
        direction_to_light: direction.normalize(),
        illuminance: Vec3::splat(illuminance),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    })
}

const SUN_DIRECTION: Vec3 = Vec3::new(0.3, 0.8, -0.5);
const MOON_DIRECTION: Vec3 = Vec3::new(-0.6, 0.5, 0.4);
const MOON: f32 = 0.3;

/// A sun of 100 klx setting over one second at 60 frames a second, to 0.1 lx and then out,
/// while a 0.3 lx moon rises; `each` sees every frame's index after the light changed.
fn sunset(bed: &mut Bed, run: &Paths, start: u32, each: &mut dyn FnMut(&mut Bed, u32)) -> u32 {
    let steps = 60;
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let sun = 100_000.0 * 1e-6f32.powf(t);
        bed.set_light(0, (i < steps).then(|| directional(SUN_DIRECTION, sun)));
        bed.set_light(1, Some(directional(MOON_DIRECTION, MOON * t)));
        render_paths(bed, run, start + i, 1);
        each(bed, start + i);
    }
    start + steps
}

fn day_spec(copies: Vec<Item>, eye: Vec3, target: Vec3) -> Spec {
    Spec {
        copies,
        lights: vec![
            directional(SUN_DIRECTION, 100_000.0),
            directional(MOON_DIRECTION, 0.0),
        ],
        environment: None,
        eye,
        target,
        fov_y: 0.8,
        focus: None,
    }
}

fn at(model: &'static str, p: Vec3) -> Item {
    Item {
        model,
        linear: Mat3::IDENTITY,
        at: p,
    }
}

/// Two seconds after a sunset, the cache holds the moonlit scene, not daylight.
#[test]
fn a_sunset_leaves_no_daylight_in_the_cache() {
    let copies = vec![
        at(FLOOR, Vec3::ZERO),
        at(WHITE_SPHERE, Vec3::new(0.0, 1.0, 0.0)),
    ];
    let eye = Vec3::new(0.0, 2.0, 5.0);
    let target = Vec3::new(0.0, 0.7, 0.0);
    let run = paths(realtime());
    let view = paths(ViewLighting {
        debug_view: LightingDebugView::WorldCache,
        ..realtime()
    });

    let mut night = Bed::with(Spec {
        lights: vec![directional(MOON_DIRECTION, MOON)],
        ..day_spec(copies.clone(), eye, target)
    });
    render_paths(&mut night, &run, 0, 180);
    let moonlit = luminance(cache_view(&mut night, &view, 180));

    let mut bed = Bed::with(day_spec(copies, eye, target));
    render_paths(&mut bed, &run, 0, 120);
    let daylit = luminance(cache_view(&mut bed, &view, 120));
    let end = sunset(&mut bed, &run, 120, &mut |_, _| {});
    render_paths(&mut bed, &run, end + 1, 120);
    let after = luminance(cache_view(&mut bed, &view, end + 121));
    assert!(daylit > 1e4 * moonlit, "day {daylit}, night {moonlit}");
    assert!(
        (after / moonlit - 1.0).abs() < 0.1,
        "two seconds after sunset {after}, moonlit {moonlit}, daylit {daylit}"
    );
    assert_clean();
}

/// The cache holds absolute radiance: a pre-exposure that moves every frame leaves what it
/// gives the view, over that pre-exposure, where a fixed one leaves it.
#[test]
fn a_moving_pre_exposure_leaves_the_cache_where_a_fixed_one_does() {
    let run = paths(realtime());
    let view = paths(ViewLighting {
        debug_view: LightingDebugView::WorldCache,
        ..realtime()
    });
    let room = |stops_per_frame: f32| {
        let copies = vec![
            at(CORNELL, Vec3::ZERO),
            at(EMITTER, Vec3::new(0.0, 1.98, 0.0)),
        ];
        let mut bed = Bed::with(day_spec(
            copies,
            Vec3::new(0.0, 1.0, 0.9),
            Vec3::new(0.0, 1.0, -1.0),
        ));
        render_paths(&mut bed, &run, 0, 120);
        let pre_exposure = |i: u32| (stops_per_frame * i as f32).exp2();
        // No frame is a camera cut, which would drop the view's history.
        for i in 1..=30 {
            bed.move_pre_exposure(pre_exposure(i));
            bed.accumulate_on(120 + i, 1, 1, &mut |list, f| run.record(list, f));
        }
        luminance(cache_view(&mut bed, &view, 151)) / f64::from(pre_exposure(30))
    };
    let (fixed, moving) = (room(0.0), room(-0.15));
    assert!(
        (moving / fixed - 1.0).abs() < 0.01,
        "{moving} with pre-exposure moving, {fixed} with it fixed"
    );
    assert_clean();
}

/// A closed room lit only by its emitter, its opening turned away from the sun: the sunset
/// dims its cells, which return within 5% of a room whose sun stayed up within one second.
#[test]
fn a_room_lit_by_its_own_light_recovers_after_a_sunset() {
    let run = paths(realtime());
    let view = paths(ViewLighting {
        debug_view: LightingDebugView::WorldCache,
        ..realtime()
    });
    let room = |set: bool| {
        let copies = vec![
            at(CORNELL, Vec3::ZERO),
            at(EMITTER, Vec3::new(0.0, 1.98, 0.0)),
        ];
        let mut bed = Bed::with(day_spec(
            copies,
            Vec3::new(0.0, 1.0, 0.9),
            Vec3::new(0.0, 1.0, -1.0),
        ));
        render_paths(&mut bed, &run, 0, 240);
        let mut lowest = f64::INFINITY;
        let mut each = |bed: &mut Bed, i| lowest = lowest.min(luminance(cache_view(bed, &view, i)));
        let end = if set {
            sunset(&mut bed, &run, 240, &mut each)
        } else {
            for i in 1..=60 {
                render_paths(&mut bed, &run, 240 + i, 1);
                each(&mut bed, 240 + i);
            }
            300
        };
        render_paths(&mut bed, &run, end + 1, 60);
        (lowest, luminance(cache_view(&mut bed, &view, end + 61)))
    };
    let (_, held) = room(false);
    let (lowest, after) = room(true);
    assert!(
        lowest < 0.9 * held,
        "the sunset never dimmed the room: {lowest} against {held}"
    );
    assert!(
        (after / held - 1.0).abs() < 0.05,
        "one second after sunset {after}, with the sun held {held}"
    );
    assert_clean();
}

/// A cloudy glass sphere sunk into the floor, under the sky.
fn sunken_cloud_sphere() -> Spec {
    Spec {
        copies: vec![
            at(FLOOR, Vec3::ZERO),
            at(CLOUD_SPHERE, Vec3::new(0.0, 0.4, 0.0)),
        ],
        lights: Vec::new(),
        environment: Some(SKY),
        eye: Vec3::new(0.0, 3.0, 3.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    }
}

/// A sun that flickers without dimming leaves cells settled: only a net fall of the global light,
/// which leaves cells lit by other light too dark, makes them forget faster.
#[test]
fn a_flickering_sun_leaves_cells_settled() {
    let mut cache = Cache::new(settings(6, 30));
    let key = key64(&spread_keys(&cache, 1)[0]);
    let mut id = None;
    cache.frame(
        |w| id = Some(w.add_light(&sun(100_000.0)).unwrap()),
        &[(key, [10.0; 3])],
    );
    let id = id.unwrap();
    let mut lowest = f32::INFINITY;
    for i in 0..120 {
        let lux = if i % 2 == 0 { 97_000.0 } else { 100_000.0 };
        let cells = cache.frame(|w| w.set_light(id, &sun(lux)).unwrap(), &[(key, [10.0; 3])]);
        if i >= 20 {
            lowest = lowest.min(only_cell(cells).history);
        }
    }
    // As many as a path may end in.
    assert!(lowest >= 8.0, "{lowest} samples of history");
    assert_clean();
}

/// How far real-time frames of [`sunken_cloud_sphere`] lie from the reference's. Measured 1.7% off
/// on the image and 12% on a block, where the floor in the sphere's medium reads cells whose light
/// the medium's scatters lean on: this is about twice that.
const CLOUDY: Converges = Converges {
    image: 0.035,
    block: 0.25,
    ..CONVERGES
};

/// The update paths fill the cache where they start inside the interiors around their surface:
/// under the sky, the floor inside a glass sphere sunk into it holds the light that crossed the
/// sphere's medium, which real-time view paths that end there read, so they converge to the
/// reference as on open ground.
#[test]
fn update_paths_fill_the_cache_inside_an_interior() {
    let mut bed = Bed::with(sunken_cloud_sphere());
    bed.set_pre_exposure(1.0 / 64.0);
    let truth = render_paths(&mut bed, &paths(reference(12)), 0, 1024);
    assert_converges(
        "a sunken cloud sphere",
        &mut bed,
        &paths(realtime()),
        &truth,
        CLOUDY,
    );
    assert_clean();
}

/// Real-time paths under sparse paths, which split none by wavelength: the bed's materials may, and
/// update paths would then run beside the full ones.
fn sparse() -> ViewLighting {
    ViewLighting {
        sparse_paths: true,
        dispersion: false,
        ..realtime()
    }
}

/// The cache's light where the camera sees it as `run` leaves it once it has settled, over
/// `rounds` looks at it.
fn settled_cache(bed: &mut Bed, run: &Paths, view: &Paths, rounds: u32) -> Accumulated {
    const SETTLE: u32 = 128;
    // Frames between two looks, past which most of a cell's samples are new.
    const ROUND: u32 = 32;
    render_paths(bed, run, 0, SETTLE);
    let looks: Vec<_> = (0..rounds)
        .map(|k| {
            let first = SETTLE + k * (ROUND + 1);
            render_paths(bed, run, first, ROUND);
            render_paths(bed, view, first + ROUND, 1)
        })
        .collect();
    let mean = |i: usize| {
        let sum = looks.iter().fold([0.0; 4], |sum: [f32; 4], look| {
            std::array::from_fn(|c| sum[c] + look.mean[i][c])
        });
        sum.map(|v| v / rounds as f32)
    };
    Accumulated {
        mean: (0..looks[0].mean.len()).map(mean).collect(),
    }
}

/// Under sparse paths each block's full path fills the cache in place of the update paths, with
/// the light they do: on the walls and boxes of a closed room, and on a slab in it that light walks
/// below the surface of. The slab's limits are wider: update paths take that light as if it left
/// where it entered.
#[test]
fn full_paths_fill_the_cache_as_update_paths_do() {
    let update_paths = paths(ViewLighting {
        dispersion: false,
        ..realtime()
    });
    let full_paths = paths(sparse());
    let view = paths(ViewLighting {
        debug_view: LightingDebugView::WorldCache,
        ..update_paths.settings
    });
    let room = Analytic::CornellBox.spec();
    let skin = Spec {
        copies: vec![
            at(CORNELL, Vec3::ZERO),
            at(EMITTER, Vec3::new(0.0, 1.98, 0.0)),
            Item {
                linear: Mat3::from_diagonal(Vec3::splat(0.4)),
                ..at(SKIN_SLAB, Vec3::new(0.0, 0.5, 0.2))
            },
        ],
        ..room.clone()
    };
    for (what, spec, [image, block]) in [
        ("a closed room", room, [0.015, 0.1]),
        ("skin in a closed room", skin, [0.03, 0.25]),
    ] {
        let filled = |run: &Paths| {
            let mut bed = Bed::with(spec.clone());
            bed.set_pre_exposure(1.0 / 64.0);
            settled_cache(&mut bed, run, &view, 24)
        };
        let (want, got) = (filled(&update_paths), filled(&full_paths));
        assert_blocks_agree(
            what,
            &got,
            &want,
            Converges {
                image,
                block,
                floor: 0.1,
            },
        );
    }
    assert_clean();
}

/// How far frames under sparse paths may lie from the reference's: an early end takes its cell's
/// mean light however short its ray, where other paths go on, so blocks beside corners lean
/// further.
const SPARSE: Converges = Converges {
    block: 0.1,
    ..CONVERGES
};

/// The early ends of sparse paths read light premultiplied by albedo from cells the full paths
/// fill, so the image converges to the reference's as it does without them: on open ground and in a
/// closed room. No path ends early inside a clear pool, but those that end on its floor later read
/// what full paths brought there through its surface.
#[test]
fn sparse_paths_converge_to_the_reference() {
    let ground = Analytic::SunAndGround.spec();
    let pool = Spec {
        copies: vec![
            at(FLOOR, Vec3::ZERO),
            at(CLEAR_POOL, Vec3::new(0.0, 0.4, 0.0)),
        ],
        ..ground.clone()
    };
    for (what, spec, early) in [
        ("a sphere in the sun", ground, true),
        ("a closed room", Analytic::CornellBox.spec(), true),
        ("a clear pool", pool, false),
    ] {
        let mut bed = Bed::with(spec);
        bed.set_pre_exposure(1.0 / 64.0);
        let truth = render_paths(&mut bed, &paths(reference(12)), 0, 1024);
        assert_converges(what, &mut bed, &paths(sparse()), &truth, SPARSE);
        let ended = bed.lighting.stats(bed.last_frame()).unwrap().world_cache;
        assert_eq!(ended.sparse_ends > 0, early, "{what}: {ended:?}");
    }
    assert_clean();
}

/// The realtime path against the reference where many rays are short: in grass, whose rays
/// between blades are, and in V-grooves, whose faces share a normal bucket. The whole image
/// within 1% once the cache is warm.
#[test]
fn cache_terminated_paths_match_the_reference_where_rays_are_short() {
    for (copies, grass) in [
        (vec![at(FLOOR, Vec3::ZERO), at(GRASS, Vec3::ZERO)], true),
        (vec![at(GROOVES, Vec3::ZERO)], false),
    ] {
        let mut bed = Bed::with(Spec {
            environment: Some(SKY),
            ..day_spec(copies, Vec3::new(0.0, 1.0, 1.6), Vec3::ZERO)
        });
        bed.set_pre_exposure(1.0 / 64.0);
        let warm = 256;
        let frames = 1024;
        let realtime_paths = paths(realtime());
        render_paths(&mut bed, &realtime_paths, 0, warm);
        let cached = render_paths(&mut bed, &realtime_paths, warm, frames);
        let s = bed.lighting.stats(bed.last_frame()).unwrap().world_cache;
        // In grass the comparison is of the cache's light.
        assert!(!grass || s.hits > 0, "grass: {s:?}");
        let truth = render_paths(&mut bed, &paths(reference(32)), 0, frames);
        let (a, b) = (
            luminance(surface_mean(&cached)),
            luminance(surface_mean(&truth)),
        );
        assert!(
            (a / b - 1.0).abs() < 0.01,
            "grass {grass}: image {a} against {b}, {s:?}"
        );
    }
    assert_clean();
}
