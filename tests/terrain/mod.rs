//! orr_terrain's field of grass on the GPU: which patches its kernels stand over level ground, hills
//! and a path, and how they keep their slots as the eye moves.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::ops::Range;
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
    self, Clearing, FrameInput, Grass, GrassDesc, GrassSettings, Kernels, Look, Pipelines, Wind,
};
use tests::scene::{mount_pack, time};
use tests::terrain;

/// Few and wide blades, which cook in no time, and room for no more patches than stand about the
/// test's first eye.
const SETTINGS: GrassSettings = GrassSettings {
    density: [40.0; 2],
    range: 240.0,
    near: 16.0,
    patches: 7100,
    height: [0.2, 0.3],
    width: [0.02, 0.03],
    tuft_size: 0.2,
    tuftedness: 0.0,
};
/// m to each side of z = 0 that the ground's path takes (`site.slang`).
const PATH: f32 = 1.5;
/// m along x where the ledge starts to rise (`site.slang`).
const LEDGE: f32 = 100.0;

/// The ground's height (`site.slang`).
fn height(p: Vec2) -> f32 {
    let hills = if p.x < 0.0 {
        0.0
    } else {
        1.5 * (1.0 - (p.x / 6.0).cos()) * (p.y / 9.0).cos()
    };
    hills + 6.0 * ((p.x - LEDGE) / 4.0).clamp(0.0, 1.0)
}

/// A patch as the scene shows it.
struct Shown {
    slot: usize,
    /// How many times larger it stands than it is cooked.
    size: f32,
    /// The share of its blades that stands.
    share: f32,
    /// Whether rays test its blades against the cover one by one.
    tested: bool,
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

/// The patches a field shows, by level and place, its copies, how many it chose and the strain it chose them
/// under.
struct Stands {
    patches: HashMap<(u32, IVec2), Shown>,
    /// The scene's slots of the field's copies.
    copies: Range<u32>,
    chosen: u32,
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
    // The level, the share of the blades of each model and whether rays test them.
    let of = |l: &Level| l.variants * l.pieces;
    let pieces: Vec<(u32, f32, bool)> = (0u32..)
        .zip(&field.levels)
        .flat_map(|(level, l)| {
            (0..of(l)).map(move |i| {
                let k = i % l.pieces + 1;
                let share = k.min(l.steps) as f32 / l.steps as f32;
                (level, share, k > l.steps)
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
        let (level, share, tested) = pieces[piece.expect("a patch's model")];
        assert_eq!(level, p.level, "slot {slot}");
        let patch = Shown {
            slot,
            size: 0.5 * (1 << level) as f32,
            share,
            tested,
            now: now[slot],
            before: before[slot],
        };
        let place = (level, IVec2::new(p.x, p.z));
        assert!(out.insert(place, patch).is_none(), "{place:?} stands twice");
    }
    let selection = read_buffer(field.selection, 1)[0];
    Stands {
        patches: out,
        copies: field.copies..field.copies + field.slots,
        chosen: selection.standing,
        strain: selection.strain,
    }
}

/// Patches of all sizes together cover the ground once, whatever the distance and however it
/// bends, but for a path and a clearing, and as thick beside the path as elsewhere; they lie on it;
/// and as the eye moves, each keeps its slot and stands still. All of them stand in the field's first
/// frame, and where the eye jumps to ground that takes a fifth more of them than there is room for.
/// Rays find them by place, wherever their slots lie. A field with room for few patches covers the
/// ground as well, with bigger ones. A frame whose write fails shows none.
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
        // All of it lies in one of the squares below.
        const CLEARED: Vec2 = Vec2::new(-20.0, 20.0);
        const RADIUS: f32 = 8.0;
        let clearing = Clearing::new(CLEARED.as_dvec2(), RADIUS, 1.0);
        for tile in clearing.tiles() {
            field.set_clearings(tile, &[clearing]);
        }
        let mut step = |r: &mut Renderer, eye| step(r, scene, &mut field, &mut frame, eye);
        let eye = DVec3::new(0.3, 1.7, 4.1);
        let first = step(&mut r, eye);
        // Few patches grow until they suffice.
        if patches == 1 {
            for _ in 0..60 {
                step(&mut r, eye);
            }
        } else {
            assert_eq!(
                first.patches.len(),
                first.chosen as usize,
                "the first frame"
            );
        }
        let Stands {
            patches: near,
            chosen,
            strain,
            ..
        } = step(&mut r, eye);
        assert_eq!(near.len(), chosen as usize, "patches without a slot");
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
        let mut beside = 0.0;
        let mut cleared = 0.0;
        // m beside the path, where rays test the blades.
        const BESIDE: f32 = 0.2;
        for p in near.values() {
            let mut off = 0.0;
            for b in p.blades() {
                off += (b.y - height(b.xz())).powi(2) / BLADES as f32;
                let b = b.xz();
                if p.tested && b.y.abs() < PATH {
                    continue;
                }
                *squares.entry((b / SQUARE).round().as_ivec2()).or_default() += p.weight();
                if b.y.abs() < PATH && b.x.abs() < 40.0 {
                    path += p.weight();
                }
                if (PATH..PATH + BESIDE).contains(&b.y.abs()) && b.x.abs() < 4.0 {
                    beside += p.weight();
                }
                if b.distance(CLEARED) < RADIUS - 2.0 {
                    cleared += p.weight();
                }
            }
            // m a patch of its size may stand off the ground there: the smallest stand anywhere, as do
            // ones too far off for that to show.
            let away = strain * p.middle().distance(eye.as_vec3()) / SETTINGS.near;
            let most = (0.05 * away).max(0.03);
            assert!(
                off.sqrt() < most || p.size == 0.5 || away > 15.0 * p.size,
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
                let square = IVec2::new(x, z);
                let mut area = SQUARE * SQUARE;
                if square == (CLEARED / SQUARE).as_ivec2() {
                    area -= PI * (RADIUS + 0.5).powi(2);
                }
                let share = squares.get(&square).copied().unwrap_or(0.0) / area;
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
        let share = beside / (4.0 * BESIDE * 4.0);
        assert!(
            share > 0.9 || patches == 1,
            "{share} of the cover beside the path"
        );
        let share = cleared / (PI * (RADIUS - 2.0).powi(2));
        assert!(
            share < 0.1 || patches == 1,
            "{share} of the clearing is grown"
        );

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

        let far = step(&mut r, DVec3::new(90.0, 1.7, -90.0));
        // The field of few patches asks for more than it has room for until they have grown.
        if patches != 1 {
            assert_eq!(
                far.patches.len(),
                far.chosen as usize,
                "where the eye jumped"
            );
            assert!(5 * far.chosen > 6 * patches, "{} patches", far.chosen);
        }

        frame += 1;
        let list = [scene];
        let mut f = r.begin_frame(frame_desc(frame, &list)).unwrap();
        let look = std::mem::replace(
            &mut field.look,
            Look {
                gust_size: 0.0,
                ..Look::default()
            },
        );
        let input = still(f.id(), frame, eye);
        assert!(field.write(&mut f.scene(scene).unwrap(), &input).is_err());
        let mut root = GpuPtr::NULL;
        f.update_scenes(&mut |c| {
            root = c.root;
            field.record(c).unwrap();
        })
        .unwrap();
        wait(f.end().unwrap());
        let scene_root: SceneRoot = read_buffer(root, 1)[0];
        let copies = read_buffer(
            scene_root.instances.offset(u64::from(far.copies.start)),
            far.copies.len() as u64,
        );
        assert!(
            copies.iter().all(|c| c.flags == 0),
            "copies without a field"
        );
        field.look = look;
        let back = self::step(&mut r, scene, &mut field, &mut frame, eye);
        assert_eq!(
            back.patches.len(),
            back.chosen as usize,
            "after a failed frame"
        );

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
    let input = still(f.id(), *frame, eye);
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

/// The input of frame `frame`, whose id is `id`, for an eye at `eye` in still air.
fn still(id: u64, frame: u32, eye: DVec3) -> FrameInput {
    FrameInput {
        frame: id,
        eye,
        time: f64::from(frame) / 60.0,
        wind: Wind {
            speed: 0.0,
            ..Wind::default()
        },
        site: GpuAddress(0),
    }
}

fn frame_desc(frame: u32, scenes: &[SceneId]) -> FrameDesc<'_> {
    FrameDesc {
        time: time(frame),
        scenes,
        display: None,
    }
}
