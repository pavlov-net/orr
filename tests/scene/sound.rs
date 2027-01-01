//! What a listener hears through `orr::Renderer`: the echoes of a closed room against the
//! statistics of room acoustics, sound through walls against the mass law, and sound around them
//! against the shortest way.

use std::f32::consts::{PI, TAU};

use orr::scene::{Heard, InstanceFlags, ListenerDesc, ListenerId, SceneDesc, SceneId, SoundSource};
use orr::{FrameDesc, Renderer};
use orr_cook::MeshInput;
use orr_math::{DVec3, Vec3, Vec3Swizzles};
use orr_pack::AssetId;
use orr_pack::material::Material;
use orr_pack::sound::{BANDS, SoundMaterial};
use tests::gpu::{assert_clean, device, wait};
use tests::renderer::{Workers, renderer_desc, time};
use tests::scene::{focus, mount_pack, place_copies_as};

use super::renderer::{block, pack_of, quad};

/// A renderer with one copy of each of `models` around `at`, and a listener.
struct Stage {
    renderer: Renderer,
    scene: SceneId,
    listener: ListenerId,
    at: DVec3,
    frame: u32,
    _workers: Workers,
}

impl Stage {
    fn new<const N: usize>(at: DVec3, models: [(&str, MeshInput, SoundMaterial); N]) -> Self {
        let mut renderer = Renderer::new(device(), renderer_desc()).unwrap();
        let workers = Workers::with_loading(renderer.loading(), 2);
        let names = models.each_ref().map(|(name, ..)| AssetId::from_name(name));
        let pack = pack_of(models.map(|(name, mesh, sound)| {
            let material = Material {
                sound: sound.into(),
                ..Material::default()
            };
            (name, mesh, material)
        }));
        let mut frame = 0;
        let mount = mount_pack(&mut renderer, &pack, &mut frame);
        let models = names.map(|name| renderer.model(mount, name).unwrap());
        let scene = renderer
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        let listener = renderer.create_listener().unwrap();
        let mut stage = Self {
            renderer,
            scene,
            listener,
            at,
            frame,
            _workers: workers,
        };
        stage.run(0.0, |f, scene| {
            let flags = InstanceFlags::RASTER | InstanceFlags::RAY;
            place_copies_as(&mut f.scene(scene).unwrap(), at, &models, flags);
        });
        stage
    }

    /// Runs a frame `seconds` after the last with `work`.
    fn run(&mut self, seconds: f32, work: impl FnOnce(&mut orr::Frame<'_>, SceneId)) {
        self.frame += 1;
        let mut t = time(self.frame);
        t.delta = seconds;
        let scenes = [self.scene];
        let mut f = self
            .renderer
            .begin_frame(FrameDesc {
                time: t,
                scenes: &scenes,
                display: None,
            })
            .unwrap();
        f.add_focus(self.scene, focus(self.at)).unwrap();
        work(&mut f, self.scene);
        wait(f.end().unwrap());
    }

    /// What is heard at `ear` of sources at `sources`, by their index, around [`Self::at`]: the mean
    /// of `frames` frames.
    fn hear(&mut self, ear: Vec3, sources: &[Vec3], frames: u32) -> Heard<'_> {
        self.listen_for(ear, sources, frames);
        self.heard()
    }

    fn heard(&mut self) -> Heard<'_> {
        self.run(0.0, |_, _| {});
        self.renderer.heard(self.listener).unwrap()
    }

    fn listen_for(&mut self, ear: Vec3, sources: &[Vec3], frames: u32) {
        // Every path has set out after 32 frames, where sources new to the listener start over.
        for (first, frames) in [(1000, 32), (0, frames)] {
            for _ in 0..frames {
                // A frame that takes no time weighs as much as each before it.
                self.listen(0.0, ear, sources, first);
            }
        }
    }

    /// A frame `seconds` after the last that listens at `ear` to `sources`, which count from `first` on.
    fn listen(&mut self, seconds: f32, ear: Vec3, sources: &[Vec3], first: u64) {
        let (at, listener) = (self.at, self.listener);
        let sources: Vec<SoundSource> = (first..)
            .zip(sources)
            .map(|(id, p)| SoundSource {
                id,
                position: at + p.as_dvec3(),
                radius: 0.1,
            })
            .collect();
        self.run(seconds, |f, scene| {
            let desc = ListenerDesc {
                scene,
                position: at + ear.as_dvec3(),
                radius: 0.1,
                sources: &sources,
            };
            f.listen(listener, &desc).unwrap();
        });
    }
}

/// The time the energy of `echoes` takes to fall by 60 dB, from its fall from -5 to -25 dB.
fn decay_seconds(echoes: &[f32]) -> f32 {
    let total: f32 = echoes.iter().sum();
    let mut left = total;
    let mut points = Vec::new();
    for (i, e) in echoes.iter().enumerate() {
        let db = 10.0 * (left / total).log10();
        if (-25.0..=-5.0).contains(&db) {
            points.push((i as f32 * Heard::ECHO_SECONDS, db));
        }
        left -= e;
    }
    let n = points.len() as f32;
    let mean = |v: fn(&(f32, f32)) -> f32| points.iter().map(v).sum::<f32>() / n;
    let (x, y) = (mean(|p| p.0), mean(|p| p.1));
    let slope = points.iter().map(|p| (p.0 - x) * (p.1 - y)).sum::<f32>()
        / points.iter().map(|p| (p.0 - x).powi(2)).sum::<f32>();
    -60.0 / slope
}

/// The mean over sources of the echoes of a room whose walls take the share `a` of what meets them
/// carries $16\pi (1 - a) / (a S)$ of the energy 1 m from a source, and falls by 60 dB in
/// $0.161 V / (-S \ln(1 - a))$ seconds (Eyring). An independent simulation of this room gives 0.93
/// to 0.96 of that energy and 1.006 to 1.03 of that time in these bands.
#[test]
fn a_room_echoes_as_long_and_as_loud_as_its_walls_make_it() {
    let (size, wall) = (Vec3::new(6.0, 5.0, 4.0), SoundMaterial::Grass);
    let room = block(Vec3::ZERO, size, true);
    let mut stage = Stage::new(DVec3::new(3000.0, 20.0, -700.0), [("room", room, wall)]);
    // More than a bounce connects to, so they are drawn from too.
    let sources = [
        [4.5, 3.5, 2.5],
        [1.0, 1.0, 3.0],
        [5.0, 1.0, 1.0],
        [3.0, 4.0, 2.0],
        [5.0, 4.2, 3.2],
        [0.8, 4.0, 1.0],
        [3.0, 1.0, 2.0],
        [4.0, 2.5, 1.0],
        [2.0, 3.0, 3.4],
        [5.2, 2.4, 2.0],
    ]
    .map(Vec3::from);
    let heard = stage.hear(Vec3::new(1.5, 2.0, 1.7), &sources, 96);
    let (volume, surface) = (120.0, 148.0);
    // The lowest band dies away so slowly that its time is left to few long paths, and to chance.
    for band in 1..3 {
        let mut mean = vec![0.0; heard.source(0).unwrap().echoes().len()];
        for id in 0..sources.len() as u64 {
            for (m, e) in mean.iter_mut().zip(heard.source(id).unwrap().echoes()) {
                *m += e.energy[band] / sources.len() as f32;
            }
        }
        let a = wall.values().absorption[band];
        let energy = 16.0 * PI * (1.0 - a) / (a * surface);
        let energy = mean.iter().sum::<f32>() / energy;
        let seconds = 0.1611 * volume / (-surface * (1.0 - a).ln());
        let seconds = decay_seconds(&mean) / seconds;
        let hz = BANDS[band];
        assert!((energy - 0.95).abs() < 0.05, "{hz} Hz: {energy}");
        // Chance moves it by 1.6 % at 125 Hz.
        assert!((seconds - 1.015).abs() < 0.07, "{hz} Hz: {seconds}");
    }
    drop(stage);
    assert_clean();
}

/// Enough paths stay in a room that echoes for long to tell how loud each moment of it is, and what
/// they have told stays when the listener gets more sources. A fast picture traces no more often.
#[test]
fn a_bare_room_echoes_evenly() {
    let room = block(Vec3::ZERO, Vec3::new(12.0, 4.0, 8.0), true);
    let models = [("room", room, SoundMaterial::Concrete)];
    let mut stage = Stage::new(DVec3::new(-900.0, 3.0, 400.0), models);
    let (ear, source) = (Vec3::new(3.0, 1.5, 2.0), Vec3::new(10.0, 1.5, 2.5));
    let echoes = |heard: Heard<'_>| -> Vec<f32> {
        let echoes = heard.source(0).unwrap().echoes();
        echoes.map(|e| e.energy[0]).collect()
    };
    stage.listen_for(ear, &[source], 12);
    let before = echoes(stage.renderer.heard(stage.listener).unwrap());
    stage.listen(0.0, ear, &[source; 40], 0);
    let after = echoes(stage.heard());
    let late = &after[100..180];
    let most = late.iter().copied().fold(0.0, f32::max);
    let mean = late.iter().sum::<f32>() / late.len() as f32;
    assert!(most < 8.0 * mean, "{most} beside {mean}");
    let [before, after] = [before, after].map(|e| e.iter().sum::<f32>());
    assert!((after / before - 1.0).abs() < 0.1, "{after} after {before}");
    stage.listen(0.0, ear, &[source], 0);
    let traced = [0.008, 0.008, 0.0].map(|seconds| {
        stage.listen(seconds, ear, &[source], 0);
        stage.renderer.heard(stage.listener).unwrap().frame
    });
    assert_eq!(traced.map(|frame| frame - traced[0]), [0, 0, 2]);
    drop(stage);
    assert_clean();
}

/// A closed wall holds sound back by its own thickness and by that of a beam inside it, a sheet by
/// its type's, and leaves not at all.
#[test]
fn walls_hold_sound_back_by_their_mass() {
    let sheets = |depths: &[f32]| {
        let mut m = MeshInput::default();
        for &z in depths {
            let corners = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)];
            quad(&mut m, corners.map(|(x, y)| Vec3::new(x, y, z)), Vec3::Z);
        }
        m
    };
    // In front of the glass and behind it.
    let leaves: Vec<f32> = (0..40).map(|i| -1.0 - 0.05 * i as f32).collect();
    let wall = block(Vec3::new(2.0, -0.5, -0.5), Vec3::new(2.25, 0.5, 0.5), false);
    let beam = block(Vec3::new(2.1, -0.5, -0.2), Vec3::new(2.2, 0.5, 0.2), false);
    let models = [
        ("wall", wall, SoundMaterial::Concrete),
        ("beam", beam, SoundMaterial::Wood),
        ("front", sheets(&[-2.5]), SoundMaterial::Glass),
        ("back", sheets(&[3.0]), SoundMaterial::Wood),
        ("leaves", sheets(&leaves), SoundMaterial::Foliage),
    ];
    let mut stage = Stage::new(DVec3::ZERO, models);
    let sources = [
        Vec3::new(5.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -5.0),
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::new(-5.0, 0.0, 0.0),
    ];
    let heard = stage.hear(Vec3::ZERO, &sources, 64);
    let layer = |m: SoundMaterial, thickness: f32| m.values().density * thickness;
    let sheet = |m: SoundMaterial| layer(m, m.values().thickness);
    let (concrete, wood) = (SoundMaterial::Concrete, SoundMaterial::Wood);
    let masses: [&[f32]; 4] = [
        &[layer(concrete, 0.25), layer(wood, 0.1)],
        &[sheet(SoundMaterial::Glass)],
        &[sheet(wood)],
        &[],
    ];
    let passed = |id: u64, band: usize| {
        let loss = masses[id as usize]
            .iter()
            .map(|m| (20.0 * (BANDS[band] * m).log10() - 47.0).max(0.0));
        10f32.powf(-loss.sum::<f32>() / 10.0)
    };
    for id in 0..4 {
        let direct = heard.source(id).unwrap().direct;
        // Air takes more than 1 % of the higher bands over these 5 m.
        for (band, d) in direct.into_iter().enumerate().take(5) {
            let passed = passed(id, band);
            assert!(
                (d / passed - 1.0).abs() < 0.01,
                "source {id}, band {band}: {d} of {passed}"
            );
        }
    }
    // Nothing goes around what sound passes.
    let around = heard.source(3).unwrap().around.share;
    assert!(around.iter().all(|s| *s < 1e-3), "{around:?}");
    // What comes straight through the glass, heard 5 m away, is not among the echoes.
    let echoes = heard.source(1).unwrap().echoes();
    let early: f32 = echoes.take(2).map(|e| e.energy[0]).sum();
    let straight = passed(1, 0) / 25.0;
    assert!(early < 0.3 * straight, "{early} of {straight}");
    drop(stage);
    assert_clean();
}

/// The share of the energy that an edge between two flat surfaces, which leave `open` rad around it,
/// passes on at `wavelength`: Kouyoumjian and Pathak's for hard surfaces, 1974. `from` and `to` are the
/// angles to the first surface that the sound comes and goes at, and `reach` is the product of the
/// distances to the edge, at right angles to it, over the way's length.
fn bent(open: f32, from: f32, to: f32, reach: f32, wavelength: f32) -> f32 {
    let n = open / PI;
    let mut sum = [0.0; 2];
    for angle in [to - from, to + from] {
        for side in [PI, -PI] {
            let turns = ((angle + side) / (TAU * n)).round();
            let off = ((TAU * n * turns - angle) / 2.0).cos().abs();
            let x = (8.0 * reach / wavelength).sqrt() * off;
            let by = off / ((PI + side.signum() * angle) / (2.0 * n)).tan();
            // Fresnel's integrals: Abramowitz and Stegun, 7.3.32 and 7.3.33.
            sum[0] += by * (1.0 + 0.926 * x) / (2.0 + 1.792 * x + 3.104 * x * x);
            sum[1] += by / (2.0 + 4.142 * x + 3.492 * x * x + 6.67 * x * x * x);
        }
    }
    (sum[0] * sum[0] + sum[1] * sum[1]) / (2.0 * n * n)
}

/// Sound behind a wall comes over its top, from where a string from the source would: in one bend or in
/// two over a wall 2 m thick, each slid along its edge, as nothing stands straight across, and in one
/// over a sheet of many triangles. Waves as long as the wall is thick take it for a sheet. Under a beam it
/// comes around that as well.
#[test]
fn sound_goes_the_shortest_way_around_a_wall() {
    // All is worked out with y up, and built with z up.
    let block = |lo: [f32; 3], hi: [f32; 3], inward| {
        block(Vec3::from(lo).zxy(), Vec3::from(hi).zxy(), inward)
    };
    let hall = || block([0.0; 3], [12.0, 6.0, 12.0], true);
    let wall = block([5.0, -0.1, -0.1], [7.0, 4.0, 12.1], false);
    let mut sheet = MeshInput::default();
    for i in 0..5 {
        let p = |y: f32, z: f32| Vec3::new(6.0, 0.8 * y, 0.8 * z - 0.1).zxy();
        for j in 0..16 {
            let (y, z) = (i as f32, j as f32);
            let corners = [p(y, z), p(y, z + 1.0), p(y + 1.0, z + 1.0), p(y + 1.0, z)];
            quad(&mut sheet, corners, Vec3::X.zxy());
        }
    }
    let concrete = SoundMaterial::Concrete;
    let beam = block([5.0, 5.0, -0.1], [7.0, 6.1, 12.1], false);
    let away = || block([20.0; 3], [21.0; 3], false);
    let mut stages = [(wall.clone(), away()), (sheet, away()), (wall, beam)].map(|(wall, beam)| {
        let models = [
            ("hall", hall(), concrete),
            ("wall", wall, concrete),
            ("beam", beam, concrete),
        ];
        Stage::new(DVec3::new(-900.0, 3.0, 400.0), models)
    });
    let [near, top, far] = [5.0, 6.0, 7.0].map(|x| Vec3::new(x, 4.0, 0.0));
    for (stage, ear, source, edges) in [
        (0, [7.5, 0.5, 8.0], [2.0, 5.0, 3.0], &[far][..]),
        (0, [2.0, 1.5, 3.0], [10.0, 1.5, 8.0], &[near, far]),
        (1, [2.0, 1.5, 3.0], [9.0, 0.5, 8.0], &[top]),
        (2, [2.0, 3.4, 3.0], [10.0, 3.6, 8.0], &[near, far]),
    ] {
        let (ear, source) = (Vec3::from(ear), Vec3::from(source));
        // Unfolded at the edges, the way is straight.
        let across = |a: Vec3, b: Vec3| (a - b).truncate().length();
        let last = edges[edges.len() - 1];
        let first = across(ear, edges[0]);
        let between = across(edges[0], last);
        let after = across(last, source);
        let wide = first + between + after;
        let along = source.z - ear.z;
        let slant = wide.hypot(along) / wide;
        let bend = edges[0].with_z(ear.z + along * first / wide);
        let spread = (ear.distance(source) / (wide * slant)).powi(2);
        // From straight down at each edge.
        let down = |p: Vec3, edge: Vec3| {
            let to = p - edge;
            to.x.abs().atan2(-to.y)
        };
        let [from, to] = [down(ear, edges[0]), down(source, last)];

        let heard = stages[stage].hear(ear.zxy(), &[source.zxy()], 32);
        let around = heard.source(0).unwrap().around;
        let arrival = around.arrival.yzx();
        let off = arrival.angle_between(bend - ear);
        if stage == 2 {
            let (up, edge) = (arrival.normalize().y, (bend - ear).normalize().y);
            assert!(up > edge + 0.02, "{up} up, and the edge {edge}");
        } else {
            assert!(off < 0.02, "{off} rad off");
        }
        // Air takes more than 1 % of the higher bands over these 10 m.
        for (band, share) in around.share.into_iter().enumerate().take(4) {
            let wave = Heard::SPEED / BANDS[band];
            let long = wide * slant;
            // A sheet halfway through the wall, which the sound comes to straight from the ear.
            let middle = top.with_z(ear.z + along * (first + between / 2.0) / wide);
            let aslant = across(ear, middle) / ear.distance(middle);
            let (before, beyond) = (first + between / 2.0, between / 2.0 + after);
            let reach = before * beyond * slant / wide * aslant * aslant;
            let sheet = bent(
                TAU,
                down(ear, middle),
                TAU - down(source, middle),
                reach,
                wave,
            );
            let waves = 2.0 / wave;
            let passed = match edges.len() {
                1 if stage == 1 => bent(TAU, from, TAU - to, first * after / long, wave),
                1 => {
                    let edge = bent(1.5 * PI, from, TAU - to, first * after / long, wave);
                    sheet + (edge - sheet) * (waves / 2.0).min(1.0)
                }
                // Along the top, once for both. The edge that takes less is as far from the other as the
                // top is wide.
                _ => {
                    let edge = |angle: f32, reach: f32| {
                        bent(1.5 * PI, angle, 1.5 * PI, reach / slant, wave)
                    };
                    let whole = [first * (between + after), after * (first + between)];
                    let [a, b] = [from, to].map(|angle| PI / 2.0 - angle);
                    let wall = if whole[0].sqrt() * a >= whole[1].sqrt() * b {
                        let next = between * after / (between + after);
                        0.25 * edge(from, whole[0] / wide) * edge(to, next)
                    } else {
                        let next = between * first / (between + first);
                        0.25 * edge(from, next) * edge(to, whole[1] / wide)
                    };
                    // And the louder of the beam's edges, which both ends see.
                    let under = [5.0, 7.0].map(|x| {
                        let edge = Vec3::new(x, 5.0, 0.0);
                        let [a, b] = [ear, source].map(|p| {
                            let to = p - edge;
                            (to.x * (x - 6.0)).atan2(to.y).rem_euclid(TAU)
                        });
                        let [first, after] = [ear, source].map(|p| across(p, edge));
                        let past = (first + after).hypot(along);
                        let more = bent(1.5 * PI, a.min(b), a.max(b), first * after / past, wave);
                        more * (long / past).powi(2)
                    });
                    let share = (1.25 * waves - 0.25).clamp(0.0, 1.0);
                    let under = if stage == 2 {
                        share * under[0].max(under[1])
                    } else {
                        0.0
                    };
                    wall * sheet / wall.hypot(sheet) + under
                }
            };
            let left = spread * passed;
            assert!(
                (share / left - 1.0).abs() < 0.03,
                "band {band}: {share} of {left}"
            );
        }
    }
    drop(stages);
    assert_clean();
}
