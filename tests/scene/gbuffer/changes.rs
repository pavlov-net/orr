//! A scene changed at random, frame after frame, shows what the same scene placed at once shows,
//! and gives back all it took.

use super::shortage::{Shortages, shortage, with_shortages};
use super::*;

/// Copies a scene holds at most.
const COPIES: u32 = 32;
/// Entries of the scenes' material sets.
const SETS: u32 = 6;
/// Transforms that take more upload memory than a change writes at once.
const UNUSED: u32 = 64;
/// Entries of them nothing writes, far past the room a new scene has.
const FAR_SET: u32 = 1 << 20;
/// The camera's foci and rays reach every copy.
const REACH: f32 = 1e4;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Of one part, with as many sections.
    Rigid(&'static str, u32),
    /// Of an animated part.
    Door,
    Skinned,
    /// An instance page.
    Page(&'static str),
}

const KINDS: [Kind; 9] = [
    Kind::Rigid("ball", 2),
    Kind::Rigid("ball", 2),
    Kind::Rigid("leaf", 1),
    Kind::Rigid("bumps", 1),
    Kind::Rigid("card", 1),
    Kind::Rigid("dag rig", 2),
    Kind::Door,
    Kind::Skinned,
    Kind::Page("rows"),
];

/// What a scene holds of one copy.
#[derive(Clone, Copy, Debug)]
struct Copy {
    kind: Kind,
    /// Its model's or page's place in the sources.
    source: usize,
    /// Its transform, and its blocks of poses.
    index: u32,
    place: Affine3,
    /// How far its animation is, s.
    pose: f32,
    flags: InstanceFlags,
    set: Option<u32>,
    mask: u16,
    lod: Option<DebugLod>,
}

#[derive(Clone, Copy)]
struct Ids {
    scene: SceneId,
    group: TransformGroupId,
    history: ViewHistoryId,
}

impl Ids {
    fn placed(self) -> Placed {
        Placed {
            scene: self.scene,
            ranges: Vec::new(),
            group: self.group,
            history: self.history,
            count: COPIES,
        }
    }
}

/// What copies are of: a mount's models and pages, or an edit's model.
struct Source {
    held: Held,
    /// By kind.
    assets: Vec<(usize, Asset)>,
}

enum Held {
    Mount(MountId),
    Edit(EditId),
}

/// The world's mount, a second one and an edit, which come and go.
type Sources = [Option<Source>; 3];

fn asset_of(sources: &Sources, c: &Copy) -> Asset {
    let source = sources[c.source]
        .as_ref()
        .expect("the source of a live copy");
    let of = |a: &&(usize, Asset)| KINDS[a.0] == c.kind;
    source
        .assets
        .iter()
        .find(of)
        .expect("an asset of the kind")
        .1
}

/// A scene and the groups its copies take their transforms and poses from.
struct Stage {
    placed: Ids,
    doors: TransformGroupId,
    palettes: TransformGroupId,
    /// Transforms of nothing.
    unused: TransformGroupId,
    /// The slots of each copy, in the order of the copies.
    ranges: Vec<InstanceRange>,
}

impl Stage {
    fn new(w: &mut World) -> Self {
        let joints = worm_palette(0.0).len() as u32;
        let scene = w.scenes.create_scene(&SceneDesc::default()).unwrap();
        let history = w.scenes.create_view_history().unwrap();
        let materials: [MaterialId; SETS as usize] = std::array::from_fn(|i| {
            let names = ["ball", "leaf", "bumps", "card", "plain", "ground"];
            let name = MaterialName::index(0).entry(names[i]);
            w.scenes
                .material(w.mount, AssetId::from_name(&name))
                .unwrap()
        });
        let f = w
            .scenes
            .begin_frame(&FrameDesc {
                time: time(0),
                scenes: &[scene],
                low_latency: None,
            })
            .unwrap();
        let mut s = f.scene(scene).unwrap();
        s.material_sets(0, SETS)
            .unwrap()
            .copy_from_slice(&materials);
        let mut group = |count, kind| {
            s.create_transform_group(&TransformGroupDesc {
                count,
                writer: GroupWriter::Cpu,
                kind,
                anchor: DVec3::ZERO,
            })
            .unwrap()
        };
        let transforms = group(COPIES, GroupKind::Placements);
        let doors = group(COPIES * 2, GroupKind::Poses);
        let palettes = group(COPIES * joints, GroupKind::Poses);
        let unused = group(UNUSED, GroupKind::Placements);
        drop(s);
        wait(f.end(&[]).unwrap());
        Self {
            placed: Ids {
                scene,
                group: transforms,
                history,
            },
            doors,
            palettes,
            unused,
            ranges: Vec::new(),
        }
    }

    /// Takes what upload memory the frame has left, so that what comes next allocates its own.
    fn use_up(&self, s: &mut SceneWriter<'_>) {
        let mut write = || {
            s.transforms(self.unused, 0, UNUSED)?
                .fill(Affine3::IDENTITY.into());
            Ok::<_, orr_scene::Error>(())
        };
        while shortage().is_some() && with_shortages(Shortages::First(1), &mut write).is_some() {}
    }

    fn write_pose(&self, s: &mut SceneWriter<'_>, c: &Copy) {
        match c.kind {
            Kind::Door => {
                let parts = s.transforms(self.doors, c.index * 2, 2).unwrap();
                parts[0] = Affine3::IDENTITY.into();
                parts[1] = Affine3::from_translation(Vec3::X * c.pose).into();
            }
            Kind::Skinned => {
                let palette = worm_palette(c.pose);
                let n = palette.len() as u32;
                let out = s.transforms(self.palettes, c.index * n, n).unwrap();
                for (o, p) in out.iter_mut().zip(palette) {
                    *o = p.into();
                }
            }
            Kind::Rigid(..) | Kind::Page(_) => {}
        }
    }

    /// Places `c`, whose model or page is `asset`; whether it had the memory in the end.
    fn add(&mut self, s: &mut SceneWriter<'_>, c: &Copy, asset: Asset, short: Shortages) -> bool {
        let group = self.placed.group;
        s.transforms(group, c.index, 1).unwrap()[0] = c.place.into();
        self.write_pose(s, c);
        let made = with_shortages(short, || match asset {
            Asset::Page(page) => s.add_instance_page(&InstancePageRef {
                page,
                frame: None,
                poses: &[],
                material_sets: &[],
                flags: c.flags,
                rt_range: REACH,
                animation_range: 0.0,
                user_tag: 0,
            }),
            Asset::Model(model) if c.kind == Kind::Skinned => s.add_skinned(&SkinnedDesc {
                model,
                copies: 1,
                transforms: group,
                first: c.index,
                palette: self.palettes,
                palette_first: c.index * worm_palette(0.0).len() as u32,
                material_set: c.set,
                flags: c.flags,
                rt_range: REACH,
                user_tag: 0,
            }),
            Asset::Model(model) => s.add_instances(&InstancesDesc {
                model,
                copies: 1,
                transforms: group,
                first: c.index,
                pose: (c.kind == Kind::Door).then_some(Pose {
                    group: self.doors,
                    index: 0,
                    variants: 1,
                    stride: 1,
                }),
                material_set: c.set,
                flags: c.flags,
                rt_range: REACH,
                animation_range: REACH,
                user_tag: 0,
            }),
        });
        let Some(range) = made else {
            return false;
        };
        if c.lod.is_some() {
            s.debug_lod(range, c.lod);
        }
        if c.mask != 0 {
            s.copy_variants(range, 0, &[variant(c.mask)]).unwrap();
        }
        self.ranges.push(range);
        true
    }

    fn destroy(self, w: &mut World) {
        w.scenes.destroy_view_history(self.placed.history);
        w.scenes.destroy_scene(self.placed.scene);
    }

    /// The copy each slot holds and the copy's own slot in its range.
    fn owner(&self, instance: u32) -> Option<(usize, u32)> {
        let slot = instance.checked_sub(1)?;
        let at = |r: &InstanceRange| (r.first..r.first + r.count).contains(&slot);
        let i = self.ranges.iter().position(at);
        let i = i.unwrap_or_else(|| panic!("slot {slot} shows and no copy holds it"));
        Some((i, slot - self.ranges[i].first))
    }
}

fn variant(section_mask: u16) -> CopyVariant {
    CopyVariant {
        pose: 0,
        material_set: 0,
        section_mask,
    }
}

#[derive(Clone, Copy)]
enum Asset {
    Model(ModelId),
    Page(PageId),
}

fn asset(w: &World, mount: MountId, kind: Kind) -> Asset {
    let model = |name| w.scenes.model(mount, AssetId::from_name(name)).unwrap();
    match kind {
        Kind::Rigid(name, _) => Asset::Model(model(name)),
        Kind::Door => Asset::Model(model("door")),
        Kind::Skinned => Asset::Model(model("worm")),
        Kind::Page(name) => {
            let a = Archive::from_memory(Arc::clone(pack())).unwrap();
            let prefix = format!("{name}/");
            let is_page = |e: &&Entry| {
                e.class == Class::InstancePage as u16 && a.name(e).starts_with(&prefix)
            };
            let entry = a.entries().iter().find(is_page).expect("the page");
            Asset::Page(w.scenes.instance_page(mount, entry.id).unwrap())
        }
    }
}

struct Changes {
    rng: Lcg,
    copies: Vec<Copy>,
    /// Transforms no copy takes.
    free: Vec<u32>,
}

impl Changes {
    fn below(&mut self, n: usize) -> usize {
        (self.rng.next() * n as f32) as usize
    }

    fn place(&mut self) -> Affine3 {
        let at = (self.rng.rgb() - 0.5) * Vec3::new(5.0, 2.5, 4.0);
        let turn = Quat::from_axis_angle(self.rng.unit(), self.rng.next() * 6.0);
        let scale = 0.3 + 0.5 * self.rng.next();
        Affine3::from_scale_rotation_translation(Vec3::splat(scale), turn, at)
    }

    fn flags(&mut self) -> InstanceFlags {
        let both = InstanceFlags::RASTER | InstanceFlags::RAY;
        [both, both, both, InstanceFlags::RASTER, InstanceFlags::RAY][self.below(5)]
    }

    fn lod(&mut self) -> Option<DebugLod> {
        [
            None,
            None,
            Some(DebugLod::Level(1)),
            Some(DebugLod::Level(9)),
        ][self.below(4)]
    }

    fn shortages(&mut self) -> Shortages {
        match self.below(4) {
            0 => Shortages::None,
            1 => Shortages::First(1 + self.below(4) as u32),
            _ => Shortages::All,
        }
    }

    /// One change to the scene of `stage`.
    fn change(&mut self, s: &mut SceneWriter<'_>, stage: &mut Stage, sources: &Sources) {
        stage.use_up(s);
        let add = self.copies.len() < 6 || (!self.free.is_empty() && self.below(3) == 0);
        if add {
            let live: Vec<usize> = (0..sources.len())
                .filter(|&i| sources[i].is_some())
                .collect();
            let source = live[self.below(live.len())];
            let assets = &sources[source].as_ref().expect("a live source").assets;
            let mut kind = KINDS[assets[self.below(assets.len())].0];
            // A page's copies stand where it was cooked, so two would hide each other.
            let page = |k: Kind| matches!(k, Kind::Page(_));
            if page(kind) && self.copies.iter().any(|c| page(c.kind)) {
                kind = KINDS[assets[0].0];
            }
            let sections = if let Kind::Rigid(_, n) = kind { n } else { 1 };
            let sets = matches!(kind, Kind::Rigid(..)) && self.below(3) == 0;
            // Now and then past every entry written, where they show the null material.
            let far = if self.below(4) == 0 { FAR_SET } else { 0 };
            let set = sets.then(|| far + self.below((SETS + 1 - sections) as usize) as u32);
            let mask = if sections > 1 {
                self.below(3) as u16
            } else {
                0
            };
            let c = Copy {
                kind,
                source,
                index: self.free.pop().unwrap(),
                place: self.place(),
                pose: self.rng.next(),
                flags: self.flags(),
                set,
                mask,
                lod: if page(kind) { None } else { self.lod() },
            };
            if stage.add(s, &c, asset_of(sources, &c), self.shortages()) {
                self.copies.push(c);
            } else {
                self.free.push(c.index);
            }
            return;
        }
        let i = self.below(self.copies.len());
        // What is set for each copy of a page is lost once its records land.
        let page = matches!(self.copies[i].kind, Kind::Page(_));
        match self.below(6) {
            0 => {
                let c = self.copies.swap_remove(i);
                self.free.push(c.index);
                s.remove(stage.ranges.swap_remove(i));
            }
            1 if !page => {
                let flags = self.flags();
                self.copies[i].flags = flags;
                s.set_instance_flags(stage.ranges[i], flags);
            }
            2 if !page => {
                let lod = self.lod();
                self.copies[i].lod = lod;
                s.debug_lod(stage.ranges[i], lod);
            }
            3 if matches!(self.copies[i].kind, Kind::Rigid(_, 2)) => {
                let mask = self.below(4) as u16;
                let variants = [variant(mask)];
                let write = || s.copy_variants(stage.ranges[i], 0, &variants);
                if with_shortages(self.shortages(), write).is_some() {
                    self.copies[i].mask = mask;
                }
            }
            4 => {
                self.copies[i].pose = self.rng.next();
                stage.write_pose(s, &self.copies[i]);
            }
            _ => {
                let place = if self.below(5) == 0 {
                    Affine3::ZERO
                } else {
                    self.place()
                };
                let index = self.copies[i].index;
                let write = || {
                    s.transforms(stage.placed.group, index, 1)?[0] = place.into();
                    Ok::<_, orr_scene::Error>(())
                };
                if with_shortages(self.shortages(), write).is_some() {
                    self.copies[i].place = place;
                }
            }
        }
    }
}

/// What a pixel shows: the copy and which of its slots, words that depend on neither slots nor
/// scenes, and how far it is.
#[derive(Clone, Copy, Debug)]
struct Shown {
    copy: Option<(usize, u32)>,
    words: [u32; 7],
    distance: f32,
}

impl Shown {
    fn same(&self, other: &Self) -> bool {
        // A ray meets structures in another order, which moves its hit by a rounding.
        self.copy == other.copy
            && self.words == other.words
            && (self.distance - other.distance).abs() <= 1e-6 * self.distance
    }
}

/// What the raster and the camera's rays show of `stage`.
fn shown(stage: &Stage, g: &Frame) -> [Vec<Shown>; 2] {
    let raster = (0..g.ids.len())
        .map(|i| {
            let (a, b) = (g.a[i], g.b[i]);
            Shown {
                copy: stage.owner(g.ids[i]),
                words: [a[0], a[1], a[2], a[3], b[0], b[1], g.clusters[i]],
                distance: g.depth[i],
            }
        })
        .collect();
    let traced = rays(&g.view, &trace::MODULE, "pixels", 0)
        .traced
        .iter()
        .map(|t| Shown {
            copy: stage.owner(t.instance),
            words: match t.instance {
                0 => [0; 7],
                _ => [t.cluster, t.primitive, t.material, t.valid, 0, 0, 0],
            },
            distance: if t.instance == 0 { 0.0 } else { t.t },
        })
        .collect();
    [raster, traced]
}

/// Checks that `probe` found what `g` holds at its pixel.
fn assert_probe(g: &Frame, probe: &PixelProbe) {
    let [x, y] = probe.pixel;
    let i = (y * EXTENT[0] + x) as usize;
    let seen = (probe.gpu.word != 0).then(|| {
        assert_eq!(probe.gpu.distance, g.depth[i], "{probe}");
        [probe.gpu.copy + 1, probe.gpu.cluster + 1]
    });
    let inside = x < EXTENT[0] && y < EXTENT[1];
    let holds = inside.then(|| [g.ids[i], g.clusters[i]]);
    assert_eq!(seen, holds.filter(|h| h[0] != 0), "{probe}");
}

/// Checks that `stage`, whose scene shows `g`, shows its `copies` as a scene does that has only
/// just been given them.
fn assert_shows(
    w: &mut World,
    stage: &Stage,
    g: &Frame,
    eye: DVec3,
    copies: &[Copy],
    sources: &Sources,
) {
    // Before other scenes' frames, which may free what a scene they do not list traces.
    let changed = shown(stage, g);
    let mut fresh = Stage::new(w);
    let placed = fresh.placed.placed();
    let mut now = shoot_with(w, &placed, &Shot::at(eye, DVec3::ZERO, 1), |s| {
        for c in copies {
            assert!(fresh.add(s, c, asset_of(sources, c), Shortages::None));
        }
    });
    for frame in 2..5 {
        now = shoot(w, &placed, &Shot::at(eye, DVec3::ZERO, frame));
    }
    let fresh_shows = shown(&fresh, &now);
    for (what, (a, b)) in ["raster", "rays"]
        .iter()
        .zip(changed.iter().zip(&fresh_shows))
    {
        let mut others = a.iter().zip(b).filter(|(a, b)| !a.same(b));
        if let Some((a, b)) = others.next() {
            let of = |s: &Shown| s.copy.map(|(i, _)| copies[i]);
            panic!(
                "{} pixels of the {what} differ from a fresh scene's, the first {a:?} of {:?} from {b:?} of {:?}",
                1 + others.count(),
                of(a),
                of(b)
            );
        }
    }
    fresh.destroy(w);
}

/// Checks that `stage`, whose copies are removed, has every slot free: copies that take as many
/// as its table holds leave the table as it is.
fn assert_slots_free(w: &mut World, stage: &Stage, ball: ModelId) {
    settle(w);
    let before = table_entries(&w.scenes, stage.placed.scene);
    let mut range = None;
    let shot = Shot::at(DVec3::Z, DVec3::ZERO, 1);
    shoot_with(w, &stage.placed.placed(), &shot, |s| {
        let transforms = s
            .create_transform_group(&TransformGroupDesc {
                count: before.slots,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        range = Some(s.add_instances(&InstancesDesc {
            model: ball,
            copies: before.slots,
            transforms,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: REACH,
            animation_range: 0.0,
            user_tag: 0,
        }));
    });
    let after = table_entries(&w.scenes, stage.placed.scene);
    assert_eq!(
        before.slots, after.slots,
        "slots of removed copies stay taken"
    );
}

/// Runs frames until what they and the ones before let go of is free.
fn settle(w: &mut World) {
    for _ in 0..8 {
        let f = w
            .scenes
            .begin_frame(&FrameDesc {
                time: time(0),
                scenes: &[],
                low_latency: None,
            })
            .unwrap();
        wait(f.end(&[]).unwrap());
    }
}

/// Mounts the pack again, or makes an edit that changes nothing of a model, unless memory runs out.
fn source(w: &mut World, c: &mut Changes, edit: bool) -> Option<Source> {
    let start = Instant::now();
    let held = if edit {
        let desc = EditDesc {
            model: w.model("ball"),
            touched: None,
            bounds: None,
            shapes: &[],
            expanded: &[],
        };
        Held::Edit(with_shortages(c.shortages(), || {
            w.scenes.create_edit(&desc)
        })?)
    } else {
        Held::Mount(w.scenes.mount(PackSource::Memory(Arc::clone(pack()))))
    };
    loop {
        empty_frame(&mut w.scenes);
        let state = match held {
            Held::Mount(m) => w.scenes.mount_state(m),
            Held::Edit(e) => w.scenes.edit_state(e),
        };
        match state {
            LoadState::Pending => std::thread::sleep(Duration::from_millis(1)),
            LoadState::Ready => break,
            LoadState::Failed(e) => panic!("{e}"),
        }
        assert!(start.elapsed() < tests::gpu::load_patience(), "pending");
    }
    let assets = match held {
        Held::Mount(m) => {
            load_meshes(&mut w.scenes, m, empty_frame);
            assets(w, m)
        }
        Held::Edit(e) => vec![(0, Asset::Model(w.scenes.edit(e).unwrap().model))],
    };
    Some(Source { held, assets })
}

fn let_go(w: &mut World, held: &Held) {
    match *held {
        Held::Mount(m) => w.scenes.unmount(m),
        Held::Edit(e) => w.scenes.destroy_edit(e),
    }
}

/// Every kind of `mount`.
fn assets(w: &World, mount: MountId) -> Vec<(usize, Asset)> {
    let of = |(i, &k)| (i, asset(w, mount, k));
    KINDS.iter().enumerate().map(of).collect()
}

/// Changes a scene at random from `seed` and checks what it shows, then removes it all.
fn change_scene(w: &mut World, seed: u64) {
    const ROUNDS: u32 = 10;
    let mut stage = Stage::new(w);
    let mut c = Changes {
        rng: Lcg(seed),
        copies: Vec::new(),
        free: (0..COPIES).collect(),
    };
    let own = Source {
        held: Held::Mount(w.mount),
        assets: assets(w, w.mount),
    };
    let mut sources: Sources = [Some(own), None, None];
    let mut frame = 0;
    // Ranges whose copies went with their source.
    let mut gone = Vec::new();
    for round in 0..ROUNDS {
        for (i, held) in sources.iter_mut().enumerate().skip(1) {
            if c.below(2) == 0 {
                continue;
            }
            if let Some(old) = held.take() {
                let_go(w, &old.held);
                for k in (0..c.copies.len()).rev() {
                    if c.copies[k].source == i {
                        c.free.push(c.copies.swap_remove(k).index);
                        gone.push(stage.ranges.swap_remove(k));
                    }
                }
            } else {
                *held = source(w, &mut c, i == 2);
            }
        }
        let eye = DVec3::new(0.3 + 0.2 * f64::from(round), 1.6, 5.5);
        let placed = stage.placed.placed();
        let mut last = None;
        // The last frames of a round change nothing.
        for changing in [true, true, true, false, false, false] {
            frame += 1;
            let shot = Shot::at(eye, DVec3::ZERO, frame);
            // Some past the image's edges.
            let probed = EXTENT.map(|n| c.below(n as usize * 9 / 8) as u32);
            let write = |s: &mut SceneWriter<'_>| {
                // They show nothing, removed or not.
                if changing && c.below(4) == 0 {
                    for range in gone.drain(..) {
                        s.remove(range);
                    }
                }
                for _ in 0..if changing { 1 + c.below(4) } else { 0 } {
                    c.change(s, &mut stage, &sources);
                }
            };
            let (shown, probe) = shoot_probed(w, &placed, &shot, write, |_| {}, &[probed]);
            assert_probe(&shown, &probe[0]);
            last = Some(shown);
        }
        let last = last.expect("a frame");
        assert_shows(w, &stage, &last, eye, &c.copies, &sources);
    }
    let shot = Shot::at(DVec3::Z, DVec3::ZERO, frame + 1);
    shoot_with(w, &stage.placed.placed(), &shot, |s| {
        for range in stage.ranges.drain(..).chain(gone) {
            s.remove(range);
        }
    });
    let ball = w.model("ball");
    assert_slots_free(w, &stage, ball);
    for source in sources[1..].iter().flatten() {
        let_go(w, &source.held);
    }
    stage.destroy(w);
}

/// Copies come, go, move, hide, change flags, materials and sections, and their pack leaves, while
/// memory runs out in the middle of changes.
#[test]
fn a_scene_changed_at_random_shows_what_a_fresh_one_does_and_gives_back_all_it_took() {
    let _serial = serial();
    // What the changes write has blocks of its own, whose allocation can fail.
    let mut w = World::with(&RendererDesc {
        raster_error_pixels: 1e-3,
        rt_error_pixels: 1e-3,
        budgets: Budgets {
            upload_block: 1,
            ..Budgets::default()
        },
        ..renderer_desc()
    });
    let mut held = Vec::new();
    for seed in [0, 1, 1] {
        change_scene(&mut w, seed);
        settle(&mut w);
        // Without the upload windows' blocks, which stay for the next frames.
        let kinds = [
            MemoryKind::DeviceLocal,
            MemoryKind::Readback,
            MemoryKind::Staging,
        ];
        held.push(kinds.map(|k| {
            let used = device().memory_report().kind(k);
            (used.bytes, used.allocations)
        }));
    }
    assert_eq!(held[1], held[2], "a scene left memory taken");
    assert_clean();
}
