//! orr_terrain's field of grass on the GPU: which patches its kernels stand over level ground, hills
//! and a path, and how they keep their slots as the eye moves.

mod ground;
mod height_map;

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::sync::Arc;

use orr::scene::{SceneDesc, SceneId, SceneRoot};
use orr::{FrameDesc, Renderer};
use orr_cook::{ArchiveSpec, Manifest};
use orr_gpu::{GpuAddress, GpuPtr};
use orr_math::{Affine3, DVec3, IVec2, Vec2, Vec3, Vec3Swizzles};
use orr_pack::{AffineRows, Target};
use orr_scene::testing::{assert_clean, device, read_buffer, renderer_desc, wait};
use orr_terrain::gpu::{Field, Level, Patch};
use orr_terrain::grass::{
    self, FrameInput, Grass, GrassDesc, GrassSettings, Kernels, Pipelines, Wind,
};
use tests::scene::{mount_pack, time};
use tests::terrain;

/// Few and wide blades, which cook in no time.
const SETTINGS: GrassSettings = GrassSettings {
    density: [40.0; 2],
    range: 240.0,
    near: 16.0,
    patches: 8000,
    height: [0.2, 0.3],
    width: [0.02, 0.03],
    tuft_size: 0.2,
    tuftedness: 0.0,
};
/// m to each side of z = 0 that the ground's path takes (`site.slang`).
const PATH: f32 = 1.5;

/// The ground's height (`site.slang`).
fn height(p: Vec2) -> f32 {
    if p.x < 0.0 {
        0.0
    } else {
        1.5 * (1.0 - (p.x / 6.0).cos()) * (p.y / 9.0).cos()
    }
}

/// A patch as the scene shows it.
struct Shown {
    slot: usize,
    /// How many times larger it stands than it is cooked.
    size: f32,
    /// The share of its blades that stands.
    share: f32,
    now: AffineRows,
    before: AffineRows,
}

impl Shown {
    fn middle(&self) -> Vec3 {
        Affine3::from(self.now).translation
    }

    /// Points on its plane, spread as its blades are.
    fn blades(&self) -> impl Iterator<Item = Vec3> {
        const STEP: [f32; 4] = [0.856_674_9, 0.733_891_9, 0.628_706_7, 0.538_597_3];
        let disc = |a: f32, r: f32| Vec2::from_angle(TAU * a) * r.sqrt();
        let place = Affine3::from(self.now);
        (0..BLADES).map(move |i| {
            let [a, b, c, d] = STEP.map(|s| (0.5 + s * i as f32).fract());
            let at = 1.05 * disc(a, b) + 0.6 * disc(c, d);
            place.transform_point3(Vec3::new(at.x, 0.0, at.y))
        })
    }

    /// m^2 of full cover each of its points stands for.
    fn weight(&self) -> f32 {
        3.5 * self.size * self.size * self.share / BLADES as f32
    }
}

const BLADES: usize = 1024;

/// The patches a field shows, by level and place, and the strain it chose them under.
struct Stands {
    patches: HashMap<(u32, IVec2), Shown>,
    strain: f32,
}

/// What of `field` the scene `root` shows.
fn shown(root: GpuPtr<SceneRoot>, field: GpuPtr<Field>) -> Stands {
    let root: SceneRoot = read_buffer(root, 1)[0];
    let field: Field = read_buffer(field, 1)[0];
    let slots = u64::from(field.slots);
    let group = read_buffer(root.groups.offset(u64::from(field.group)), 1)[0];
    let now: Vec<AffineRows> = read_buffer(group.current.cast(), slots);
    let before: Vec<AffineRows> = read_buffer(group.previous.cast(), slots);
    let patches: Vec<Patch> = read_buffer(field.patches, slots);
    let copies = read_buffer(root.instances.offset(u64::from(field.copies)), slots);
    // The level and the share of the blades of each model.
    let of = |l: &Level| l.variants * (l.steps + 1);
    let pieces: Vec<(u32, f32)> = (0u32..)
        .zip(&field.levels)
        .flat_map(|(level, l)| {
            (0..of(l)).map(move |i| {
                let k = (i % (l.steps + 1) + 1).min(l.steps);
                (level, k as f32 / l.steps as f32)
            })
        })
        .collect();
    let models: Vec<u32> = read_buffer(field.models, pieces.len() as u64);
    let mut out = HashMap::new();
    for (slot, p) in patches.iter().enumerate() {
        if p.seen != field.frame {
            assert_eq!(now[slot].rows, [[0.0; 4]; 3], "slot {slot} is empty");
            continue;
        }
        let piece = models.iter().position(|&m| m == copies[slot].model);
        let (level, share) = pieces[piece.expect("a patch's model")];
        assert_eq!(level, p.level, "slot {slot}");
        let patch = Shown {
            slot,
            size: 0.5 * (1 << level) as f32,
            share,
            now: now[slot],
            before: before[slot],
        };
        let place = (level, IVec2::new(p.x, p.z));
        assert!(out.insert(place, patch).is_none(), "{place:?} stands twice");
    }
    Stands {
        patches: out,
        strain: read_buffer(field.selection, 1)[0].strain,
    }
}

/// Patches of all sizes together cover the ground once, whatever the distance and however it
/// bends, but for a path; they lie on it; and as the eye moves, each keeps its slot and stands
/// still. Rays find them by place, wherever their slots lie. A field with room for few patches
/// covers the ground as well, with bigger ones.
#[test]
fn patches_cover_the_ground_once_and_keep_their_slots() {
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let assets = grass::patches(&SETTINGS, 0).unwrap();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let kernels = Kernels {
        placement: &terrain::grass::placement::MODULE,
    };
    let pipelines = Pipelines::new(&mut r, kernels).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();

    let mut stood = Vec::new();
    for patches in [SETTINGS.patches, 1] {
        let desc = GrassDesc {
            scene,
            mount,
            pipelines,
            settings: GrassSettings {
                patches,
                ..SETTINGS
            },
            frames_in_flight: renderer_desc().frames_in_flight,
            profile_capacity: 0,
        };
        let mut field = Grass::new(&mut r, &desc).unwrap();
        let mut step = |r: &mut Renderer, eye| step(r, scene, &mut field, &mut frame, eye);
        // Few patches grow until they suffice.
        let settled = if patches == 1 { 60 } else { 2 };
        let eye = DVec3::new(0.3, 1.7, 4.1);
        for _ in 0..settled {
            step(&mut r, eye);
        }
        let Stands {
            patches: near,
            strain,
        } = step(&mut r, eye);
        let moved = eye + DVec3::new(0.7, 0.0, 0.4);
        let next = step(&mut r, moved).patches;
        stood.push(near.len());
        let rt = r.stats().rt;
        assert_eq!((rt.partitions, rt.zone_spilled), (0, 0), "{rt:?}");
        assert!(rt.zone_partitions > 0, "{rt:?}");

        // m^2 of cover on squares of ground, those the path crosses aside, and on the path.
        const SQUARE: f32 = 20.0;
        let mut squares: HashMap<IVec2, f32> = HashMap::new();
        let mut path = 0.0;
        for p in near.values() {
            let mut off = 0.0;
            for b in p.blades() {
                off += (b.y - height(b.xz())).powi(2) / BLADES as f32;
                let b = b.xz();
                *squares.entry((b / SQUARE).round().as_ivec2()).or_default() += p.weight();
                if b.y.abs() < PATH && b.x.abs() < 40.0 {
                    path += p.weight();
                }
            }
            // m a patch of its size may stand off the ground there: the smallest stand anywhere.
            let away = strain * p.middle().distance(eye.as_vec3()) / SETTINGS.near;
            let most = (0.05 * away).max(0.03);
            assert!(
                off.sqrt() < most || p.size == 0.5,
                "a patch of size {} {away} off lies {} m off the ground",
                p.size,
                off.sqrt()
            );
        }
        // The biggest patches stand with quarters of their blades, rounded up or down by chance: one
        // square holds about two of them.
        let most_off = if patches == 1 { 0.3 } else { 0.15 };
        let mut shares = Vec::new();
        for z in (-7..=7_i32).filter(|&z| z != 0) {
            for x in -7..=7_i32 {
                let covered = squares.get(&IVec2::new(x, z)).copied().unwrap_or(0.0);
                let share = covered / (SQUARE * SQUARE);
                assert!(
                    (share - 1.0).abs() < most_off,
                    "square {x} {z}: {share} of its cover, of {patches} patches"
                );
                shares.push(share);
            }
        }
        let mean = shares.iter().sum::<f32>() / shares.len() as f32;
        assert!((mean - 1.0).abs() < 0.02, "{mean} of the cover");
        let share = path / (2.0 * PATH * 80.0);
        assert!(share < 0.4 || patches == 1, "{share} of the path is grown");

        let mut kept = 0;
        for (place, p) in &next {
            let Some(was) = near.get(place) else {
                continue;
            };
            kept += 1;
            assert_eq!(p.slot, was.slot, "{place:?} moved to another slot");
            assert_eq!(p.now.rows, was.now.rows, "{place:?} moved");
            assert_eq!(p.before.rows, was.now.rows, "{place:?} shows motion");
        }
        assert!(kept * 10 > next.len() * 9, "{kept} of {}", next.len());

        frame += 1;
        let list = [scene];
        let mut f = r.begin_frame(frame_desc(frame, &list)).unwrap();
        field.remove(&mut f.scene(scene).unwrap());
        f.update_scenes(&mut |_| {}).unwrap();
        wait(f.end().unwrap());
    }
    assert!(stood[1] < stood[0], "{stood:?}");
    loading.stop_workers();
    worker.join().unwrap();
    drop(r);
    assert_clean();
}

/// Runs a frame of `field` for an eye at `eye`, in still air, and returns what it shows.
fn step(
    r: &mut Renderer,
    scene: SceneId,
    field: &mut Grass,
    frame: &mut u32,
    eye: DVec3,
) -> Stands {
    *frame += 1;
    let list = [scene];
    let mut f = r.begin_frame(frame_desc(*frame, &list)).unwrap();
    assert_eq!(field.origin(eye), DVec3::ZERO, "the site's own origin");
    let input = FrameInput {
        frame: f.id(),
        eye,
        time: f64::from(*frame) / 60.0,
        wind: Wind {
            speed: 0.0,
            ..Wind::default()
        },
        site: GpuAddress(0),
    };
    let written = field.write(&mut f.scene(scene).unwrap(), &input).unwrap();
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| {
        root = c.root;
        field.record(c).unwrap();
    })
    .unwrap();
    wait(f.end().unwrap());
    shown(root, written)
}

fn frame_desc(frame: u32, scenes: &[SceneId]) -> FrameDesc<'_> {
    FrameDesc {
        time: time(frame),
        scenes,
        display: None,
    }
}
