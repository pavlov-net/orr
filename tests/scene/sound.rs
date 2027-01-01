//! What a listener hears through `orr::Renderer`: the echoes of a closed room against the
//! statistics of room acoustics, and sound through walls against the mass law.

use orr::scene::{Heard, InstanceFlags, ListenerDesc, ListenerId, SceneDesc, SceneId, SoundSource};
use orr::{FrameDesc, Renderer};
use orr_cook::MeshInput;
use orr_math::{DVec3, Vec3};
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
        let energy = 16.0 * std::f32::consts::PI * (1.0 - a) / (a * surface);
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
    // What comes straight through the glass, heard 5 m away, is not among the echoes.
    let echoes = heard.source(1).unwrap().echoes();
    let early: f32 = echoes.take(3).map(|e| e.energy[0]).sum();
    let straight = passed(1, 0) / 25.0;
    assert!(early < 0.3 * straight, "{early} of {straight}");
    drop(stage);
    assert_clean();
}
