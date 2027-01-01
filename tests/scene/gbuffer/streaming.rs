//! Streaming under demand that changes at random: views, copies and packs come and go, frames are
//! dropped and memory runs out.

use super::shortage::{shortage, with_takes};
use super::*;
use test_util::rng::Rng;

/// Views of the ground, its first the one every round ends at. The pages they want together
/// are more than the budget holds.
const VIEWS: [(DVec3, DVec3); 4] = [
    (DVec3::new(0.3, 1.2, 4.0), DVec3::new(0.0, 0.0, -10.0)),
    (DVec3::new(0.0, 0.1, -8.0), DVec3::new(3.0, -1.0, -12.0)),
    (DVec3::new(-4.0, 0.3, -16.0), DVec3::new(4.0, -1.0, -10.0)),
    (DVec3::new(0.0, 40.0, 30.0), DVec3::new(0.0, 0.0, -10.0)),
];

/// Copies that come and go beside the ground the last view shows.
const PASSING: usize = MODELS.len();
const MODELS: [&str; 3] = ["hidden ground", "wall", "fine ground"];

/// What a settled frame shows and holds.
#[derive(PartialEq, Debug)]
struct Settled {
    candidate_clusters: u32,
    rt_gathered: u32,
    rt_wanted_clas: u32,
    /// Copies that trace a coarser cut, and anything dropped or left for later.
    short: [u32; 7],
    memory_scale: f32,
    rt_scale: f32,
}

impl Settled {
    fn of(w: &World) -> Self {
        let s = w.scenes.stats();
        Self {
            candidate_clusters: s.cuts.candidate_clusters,
            rt_gathered: s.cuts.rt_gathered,
            rt_wanted_clas: s.cuts.rt_wanted_clas,
            short: [
                s.cuts.rt_fallback,
                s.cuts.rt_lost,
                s.cuts.rt_empty,
                s.cuts.nodes_dropped,
                s.cuts.candidates_dropped,
                s.rt.deferred,
                s.rt.dropped,
            ],
            memory_scale: s.detail.memory_scale,
            rt_scale: s.detail.rt_scale,
        }
    }
}

struct Streaming {
    w: World,
    placed: Placed,
    /// The copies that come and go, and the packs beside the first.
    passing: [Option<InstanceRange>; PASSING],
    others: [Option<MountId>; 2],
    frame: u32,
    /// The frames in which memory ran out since the scene last settled, less the failures told.
    /// One whose submit did not run whole tells it as a later frame begins.
    late: u32,
}

impl Streaming {
    fn new() -> Self {
        let mut w = World::with_pack(
            &RendererDesc {
                raster_error_pixels: 1.0,
                rt_error_pixels: 1.0,
                budgets: Budgets {
                    mesh_page_pool: PoolSize::Bytes(PAGES),
                    texture_pool: PoolSize::Bytes(4 << 20),
                    instance_page_pool: 4 << 20,
                    in_flight_bytes: 2 << 20,
                    ..renderer_desc().budgets
                },
                ..renderer_desc()
            },
            fine_ground_pack(),
        );
        let ground = Item {
            model: "fine ground",
            linear: Mat3::from_rotation_x(0.25) * Mat3::from_diagonal(Vec3::new(2.0, 1.0, 4.0)),
            at: Vec3::new(0.0, -1.0, -12.0),
        };
        let mut items = [ground; 1 + PASSING];
        for (item, model) in items[1..].iter_mut().zip(MODELS) {
            item.model = model;
        }
        let mut placed = place(&mut w, &items);
        let passing = placed.ranges.split_off(1);
        Self {
            w,
            placed,
            passing: std::array::from_fn(|i| Some(passing[i])),
            others: [None; 2],
            frame: 1,
            late: 0,
        }
    }

    /// [`Self::show`] with memory, once the frames in which it ran out have told that they failed.
    fn show_whole(
        &mut self,
        view: usize,
        drops: bool,
        mut changes: impl FnMut(&mut SceneWriter<'_>, &mut [Option<InstanceRange>; PASSING]),
    ) {
        while let Err(e) = self.show(view, drops, &mut changes) {
            self.told(&e);
        }
    }

    /// Takes `e`, which a frame with memory failed with, as an earlier one's that ran out of it.
    fn told(&mut self, e: &orr_scene::Error) {
        let why = e.to_string();
        assert!(
            why.contains("out of device memory") && self.late > 0,
            "{why}"
        );
        self.late -= 1;
    }

    /// A frame of the scene from `view`, `changes` applied, after one begun and dropped if `drops`.
    fn show(
        &mut self,
        view: usize,
        drops: bool,
        changes: impl FnOnce(&mut SceneWriter<'_>, &mut [Option<InstanceRange>; PASSING]),
    ) -> orr_scene::Result<()> {
        let (eye, target) = VIEWS[view];
        let list = [self.placed.scene];
        self.frame += 1;
        let desc = FrameDesc {
            time: time(self.frame),
            scenes: &list,
            low_latency: None,
        };
        if drops {
            drop(self.w.scenes.begin_frame(&desc)?);
        }
        let mut f = self.w.scenes.begin_frame(&desc)?;
        changes(&mut f.scene(self.placed.scene)?, &mut self.passing);
        f.add_focus(self.placed.scene, focus_at(eye))?;
        f.update_scenes(&mut |_| {})?;
        f.raster_view(&ViewDesc {
            scene: self.placed.scene,
            history: self.placed.history,
            position: eye,
            rotation: look(Vec3::ZERO, (target - eye).as_vec3()),
            projection: Projection::Centered {
                fov_y: 0.9,
                near: 0.1,
            },
            lens: Lens::default(),
            render_extent: UVec2::from(EXTENT),
            output_extent: UVec2::from(EXTENT),
            jitter: Vec2::ZERO,
            camera_cut: false,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: 0,
            seed: 0,
        })?;
        f.end(&[]).map(drop)
    }

    /// One random change under a random view, with memory running out in one frame of four.
    fn change(&mut self, rng: &mut Rng) {
        let mut below = |n: usize| rng.below(n);
        let other = below(self.others.len());
        if below(8) == 0 {
            match self.others[other].take() {
                Some(mount) => self.w.scenes.unmount(mount),
                None => {
                    let pack = PackSource::Memory(Arc::clone(fine_ground_pack()));
                    self.others[other] = Some(self.w.scenes.mount(pack));
                }
            }
        }
        let slot = below(PASSING);
        let model = self.others[other]
            .and_then(|mount| {
                (self.w.scenes)
                    .model(mount, AssetId::from_name(MODELS[slot]))
                    .ok()
            })
            .unwrap_or_else(|| self.w.model(MODELS[slot]));
        let group = self.placed.group;
        let at = Vec3::new(below(8) as f32 - 4.0, 0.0, -8.0 - below(8) as f32);
        let (view, drops) = (below(VIEWS.len()), below(8) == 0);
        let (short, takes) = (below(4) == 0, below(4) as u32);
        let moves = below(3) == 0;
        let changes = |s: &mut SceneWriter<'_>, passing: &mut [Option<InstanceRange>; PASSING]| {
            if !moves {
                return;
            }
            if let Some(range) = passing[slot].take() {
                s.remove(range);
                return;
            }
            let first = 1 + slot as u32;
            // One that finds no memory stays away.
            let Ok(transforms) = s.transforms(group, first, 1) else {
                return;
            };
            transforms[0] =
                Affine3::from_rotation_translation(Quat::from_rotation_x(1.5), at).into();
            passing[slot] = s
                .add_instances(&InstancesDesc {
                    model,
                    copies: 1,
                    transforms: group,
                    first,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: 100.0,
                    animation_range: 0.0,
                    user_tag: first,
                })
                .ok();
        };
        match shortage() {
            Some(layer) if short => {
                let frame = || self.show(view, drops, changes);
                let (done, ran_out) = with_takes(layer, takes, true, false, frame);
                match done {
                    Err(e) if !ran_out => self.told(&e),
                    _ => self.late += u32::from(ran_out),
                }
            }
            _ => self.show_whole(view, drops, changes),
        }
    }

    /// Frames of the first view alone until what it shows has held for `STILL` frames in which
    /// nothing loads and the budgets are whole again, and what its camera rays hit.
    fn settle(&mut self) -> (Settled, Vec<u8>) {
        const STILL: u32 = 12;
        for other in &mut self.others {
            if let Some(mount) = other.take() {
                self.w.scenes.unmount(mount);
            }
        }
        self.show_whole(0, false, |s, passing| {
            passing
                .iter_mut()
                .filter_map(Option::take)
                .for_each(|r| s.remove(r));
        });
        let start = Instant::now();
        let mut last = Settled::of(&self.w);
        let mut still = 0;
        while still < STILL {
            self.show_whole(0, false, |_, _| {});
            let r = *self.w.scenes.residency();
            let now = Settled::of(&self.w);
            let idle = r.loads + r.waiting + r.pending_cuts + r.evictions == 0
                && (r.classes.iter()).all(|c| c.loading_bytes == 0 && c.budget == c.configured)
                && now.memory_scale == 1.0;
            still = if idle && now == last { still + 1 } else { 0 };
            last = now;
            assert!(
                start.elapsed() < tests::gpu::load_patience(),
                "never settled: {last:?}, {r:?}"
            );
        }
        // Every frame of before has completed.
        self.late = 0;
        self.frame += 1;
        let (eye, target) = VIEWS[0];
        let g = shoot(
            &mut self.w,
            &self.placed,
            &Shot::at(eye, target, self.frame),
        );
        (last, traced_hits(&g))
    }
}

/// The mesh page budget, which holds what one view wants.
const PAGES: u64 = 24 << 20;

/// Whatever came before, a view that is looked at long enough shows and traces what it did when it
/// was the first, and nothing loads, builds or moves any more.
#[test]
fn a_view_streamed_after_random_demand_ends_as_the_first_one_did() {
    let _serial = serial();
    let mut s = Streaming::new();
    let (first, hits) = s.settle();
    assert_eq!(
        (first.short, first.memory_scale),
        ([0; 7], 1.0),
        "{first:?}"
    );
    let mut rng = Rng::new(1);
    for round in 0..6 {
        for _ in 0..40 {
            s.change(&mut rng);
        }
        let (last, now) = s.settle();
        assert_eq!(last, first, "round {round}");
        assert!(now == hits, "round {round}: the rays hit something else");
        assert_eq!(s.w.scenes.residency().failed, 0, "round {round}");
    }
    assert_clean();
}
