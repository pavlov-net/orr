//! Foliage: a tree swaying in the wind on the GPU, and an instance page's aggregate standing in
//! for its copies far off.

use orr_cook::FoliageSettings;
use orr_gpu::Allocation;
use orr_pack::instance::InstancePageInfo;
use orr_scene::testing::{
    MARK_STANDS, REST_LOOKS, RT_ANIMATED, RT_STOOD_IN, TREES_LAG, renderer_desc,
};
use orr_scene::{EmissiveGpu, PixelSwitch, Swaying, Wake, Wind, WindField};
use tests::scene::shaders::air_over;

use super::*;

/// m from the focus the forest's copies are traced to.
const RT_RANGE: f32 = 1e4;

/// A GLB of accessors over one binary buffer; the caller writes the rest of the document.
#[derive(Default)]
struct Glb {
    bin: Vec<u8>,
    views: Vec<String>,
    accessors: Vec<String>,
}

impl Glb {
    fn accessor(&mut self, bytes: &[u8], component: u32, count: usize, ty: &str) -> usize {
        let at = self.bin.len();
        self.bin.extend_from_slice(bytes);
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        self.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{at},"byteLength":{}}}"#,
            bytes.len()
        ));
        let mut extra = String::new();
        if ty == "VEC3" && component == 5126 {
            let rows: &[[f32; 3]] = bytemuck::cast_slice(bytes);
            let lo: [f32; 3] =
                std::array::from_fn(|a| rows.iter().map(|v| v[a]).fold(f32::MAX, f32::min));
            let hi: [f32; 3] =
                std::array::from_fn(|a| rows.iter().map(|v| v[a]).fold(f32::MIN, f32::max));
            extra = format!(r#","min":{lo:?},"max":{hi:?}"#);
        }
        self.accessors.push(format!(
            r#"{{"bufferView":{},"componentType":{component},"count":{count},"type":"{ty}"{extra}}}"#,
            self.views.len() - 1
        ));
        self.accessors.len() - 1
    }

    fn floats<const N: usize>(&mut self, rows: &[[f32; N]], ty: &str) -> usize {
        self.accessor(bytemuck::cast_slice(rows), 5126, rows.len(), ty)
    }

    fn indices(&mut self, indices: &[u32]) -> usize {
        self.accessor(bytemuck::cast_slice(indices), 5125, indices.len(), "SCALAR")
    }

    /// Writes the GLB at `path`; `rest` is the document's other top-level members.
    fn write(self, path: &std::path::Path, rest: &str) {
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},{rest},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
            self.bin.len(),
            self.views.join(","),
            self.accessors.join(",")
        );
        let mut json = json.into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut glb = Vec::new();
        glb.extend(b"glTF");
        glb.extend(2u32.to_le_bytes());
        glb.extend(((12 + 8 + json.len() + 8 + self.bin.len()) as u32).to_le_bytes());
        glb.extend((json.len() as u32).to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(&json);
        glb.extend((self.bin.len() as u32).to_le_bytes());
        glb.extend(b"BIN\0");
        glb.extend(&self.bin);
        std::fs::write(path, glb).unwrap();
    }
}

/// Branches up a trunk.
const BRANCHES: usize = 8;
/// m from the trunk out to each twig, whose leaves cluster around it.
const TWIG_REACH: f32 = 1.2;

/// Double-sided quads of 5 cm, tilted at random.
struct Leaflets {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

impl Leaflets {
    /// `n` of them within `reach` m of the origin along each axis.
    fn new(n: u32, reach: f32) -> Self {
        let mut seed = 11u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let mut out = Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
        };
        for _ in 0..n {
            let c = Vec3::new(next(), next(), next()) * reach;
            let u = Vec3::new(next(), next(), next()).normalize_or(Vec3::X) * 0.05;
            let v = u
                .cross(Vec3::new(next(), next(), next()))
                .normalize_or(Vec3::Z)
                * 0.05;
            let base = out.positions.len() as u32;
            for (a, b) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                out.positions.push(c + u * (a - 0.5) + v * (b - 0.5));
                out.normals.push(u.cross(v).normalize());
                out.uvs.push(Vec2::new(a, b));
            }
            (out.indices).extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        out
    }
}

/// A tree rigged as glTF joints: a trunk joint holding a skinned trunk, branches up it, each
/// with a twig holding a cluster of double-sided leaves that follows it rigidly.
fn tree_glb() -> PathBuf {
    let mut g = Glb::default();
    let uv4 = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let trunk = [
        g.floats(
            &[
                [-0.1f32, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.1, 4.0, 0.0],
                [-0.1, 4.0, 0.0],
            ],
            "VEC3",
        ),
        g.floats(&[[0.0f32, 0.0, 1.0]; 4], "VEC3"),
        g.floats(&uv4, "VEC2"),
        g.accessor(&[0u8; 16], 5121, 4, "VEC4"),
        g.floats(&[[1.0f32, 0.0, 0.0, 0.0]; 4], "VEC4"),
        g.indices(&[0, 1, 2, 0, 2, 3]),
    ];
    let l = Leaflets::new(60, 0.3);
    let leaves = [
        g.floats(
            &l.positions.iter().map(Vec3::to_array).collect::<Vec<_>>(),
            "VEC3",
        ),
        g.floats(
            &l.normals.iter().map(Vec3::to_array).collect::<Vec<_>>(),
            "VEC3",
        ),
        g.floats(
            &l.uvs.iter().map(Vec2::to_array).collect::<Vec<_>>(),
            "VEC2",
        ),
        g.indices(&l.indices),
    ];
    // Joint nodes: the trunk, then the branches, then their twigs; leaf nodes; the trunk mesh.
    let mut globals = vec![Vec3::ZERO];
    let mut nodes = vec![format!(
        r#"{{"name":"trunk","children":[{}]}}"#,
        (1..=BRANCHES)
            .map(|b| b.to_string())
            .collect::<Vec<_>>()
            .join(",")
    )];
    for b in 0..BRANCHES {
        let at = Vec3::new(0.0, 1.5 + 0.3 * b as f32, 0.0);
        globals.push(at);
        nodes.push(format!(
            r#"{{"name":"branch{b}","translation":{:?},"children":[{}]}}"#,
            at.to_array(),
            1 + BRANCHES + b
        ));
    }
    for b in 0..BRANCHES {
        let a = b as f32 * std::f32::consts::TAU / BRANCHES as f32;
        let out = Vec3::new(a.cos(), 0.0, a.sin()) * TWIG_REACH;
        globals.push(globals[1 + b] + out);
        nodes.push(format!(
            r#"{{"name":"twig{b}","translation":{:?},"children":[{}]}}"#,
            out.to_array(),
            1 + 2 * BRANCHES + b
        ));
    }
    for _ in 0..BRANCHES {
        nodes.push(r#"{"mesh":1}"#.into());
    }
    nodes.push(r#"{"mesh":0,"skin":0}"#.into());
    let binds: Vec<[f32; 16]> = globals
        .iter()
        .map(|&p| orr_math::Mat4::from_translation(-p).to_cols_array())
        .collect();
    let ib = g.floats(&binds, "MAT4");
    let [tp, tn, tu, tj, tw, ti] = trunk;
    let [lp, ln, lu, li] = leaves;
    let path = temp("tree.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,{body}]}}],
"nodes":[{}],
"skins":[{{"joints":[{}],"inverseBindMatrices":{ib}}}],
"materials":[{{}},{{"doubleSided":true}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{tp},"NORMAL":{tn},"TEXCOORD_0":{tu},"JOINTS_0":{tj},"WEIGHTS_0":{tw}}},"indices":{ti},"material":0}}]}},
{{"primitives":[{{"attributes":{{"POSITION":{lp},"NORMAL":{ln},"TEXCOORD_0":{lu}}},"indices":{li},"material":1}}]}}]"#,
            nodes.join(","),
            (0..=2 * BRANCHES)
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join(","),
            body = 3 * BRANCHES + 1,
        ),
    );
    path
}

/// The swing a part level may lose, px: small, so the small tree's swing still shows where its
/// cards stand in.
const MOTION_PIXELS: f32 = 0.5;

/// A pack of the tree, its cards and proxy, and "forest": copies of it on one page, which cooks
/// the page's aggregate, over more than two blocks of instance slots.
fn forest_pack() -> &'static Arc<[u8]> {
    static PACK: OnceLock<Arc<[u8]>> = OnceLock::new();
    cook_forest(&PACK, false)
}

/// Cooks [`forest_pack`] into `pack`, where `rocks` with a rock for every third tree, which the
/// page's aggregate does not stand in for.
fn cook_forest(pack: &OnceLock<Arc<[u8]>>, rocks: bool) -> &Arc<[u8]> {
    pack.get_or_init(|| {
        let mut prototypes = vec![PrototypeSpec {
            model: "tree".into(),
            ..Default::default()
        }];
        if rocks {
            prototypes.push(PrototypeSpec {
                model: "rock".into(),
                ..Default::default()
            });
        }
        let settings = GltfSettings {
            parts_from_skin: true,
            mesh: MeshSettings {
                foliage: Some(FoliageSettings {
                    density: Some(0.05),
                    motion_pixels: MOTION_PIXELS,
                    ..FoliageSettings::default()
                }),
                ..MeshSettings::default()
            },
            ..Default::default()
        };
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![
                    AssetSpec {
                        name: "tree".into(),
                        source: Source::Gltf {
                            path: tree_glb(),
                            settings,
                        },
                    },
                    AssetSpec {
                        name: "rock".into(),
                        source: Source::Mesh {
                            mesh: sphere(8, 0.4),
                            materials: vec![Material::default(); 2],
                            settings: MeshSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "forest".into(),
                        source: Source::Instances(Instances {
                            records: (0..3 * SLOT_BLOCK)
                                .map(|i| Placement {
                                    position: [
                                        2.0 + 0.8 * f64::from(i % 16),
                                        0.0,
                                        2.0 + f64::from(i / 16),
                                    ],
                                    linear: Linear::Scaled {
                                        rotation: [0.0, 0.0, 0.0, 1.0],
                                        scale: [1.0 + 0.05 * (i % 16) as f32; 3],
                                    },
                                    prototype: u16::from(rocks && i % 3 == 0),
                                })
                                .collect(),
                            prototypes,
                            ..Default::default()
                        }),
                    },
                ],
            )],
        };
        orr_cook::cook(&manifest, &Default::default())
            .unwrap()
            .memory
            .remove(0)
    })
}

/// One pose block of the tree at rest, which every copy takes.
fn rest_pose(s: &mut SceneWriter<'_>, parts: u32) -> Pose {
    let group = s
        .create_transform_group(&TransformGroupDesc {
            count: parts,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Poses,
            anchor: DVec3::ZERO,
        })
        .unwrap();
    s.transforms(group, 0, parts)
        .unwrap()
        .fill(Affine3::IDENTITY.into());
    Pose {
        group,
        index: 0,
        variants: 1,
        stride: 0,
    }
}

/// The forest's page, placed `pages` times at one place and traced, its trees at rest and with a pose
/// where `posed`, in a frame whose focus lies at `seen_from`; and the m off per pixel its aggregate
/// stands in past.
fn place_forest(
    w: &mut World,
    pack: &Arc<[u8]>,
    posed: bool,
    pages: u32,
    seen_from: DVec3,
) -> (Placed, f32) {
    let a = Archive::from_memory(Arc::clone(pack)).unwrap();
    let entry = a
        .entries()
        .iter()
        .find(|e| e.class == Class::InstancePage as u16)
        .expect("the page");
    let info = InstancePageInfo::parse(&blob(&a, entry, 0)).unwrap();
    assert!(
        info.header.aggregate_start > 0.0,
        "the page has an aggregate"
    );
    let page = w.scenes.instance_page(w.mount, entry.id).unwrap();
    // The copies show once the page's records land.
    let start = Instant::now();
    while w.scenes.page(page).unwrap().records.address().0 == 0 {
        assert!(
            start.elapsed() < tests::gpu::load_patience(),
            "the page never landed"
        );
        w.scenes.prefetch_region(DVec3::new(8.0, 2.0, 8.0), 16.0);
        empty_frame(&mut w.scenes);
    }
    let tree = w.model("tree");
    let steps = [w.model("tree/cards"), w.model("tree/proxy")];
    w.scenes
        .set_pixel_chain(tree, &steps, PixelSwitch::default())
        .unwrap();
    let parts = posed.then(|| w.scenes.pose_block(tree).unwrap());
    let scene = w.scenes.create_scene(&SceneDesc::default()).unwrap();
    let history = w.scenes.create_view_history().unwrap();
    let list = [scene];
    let f = w
        .scenes
        .begin_frame(&FrameDesc {
            time: time(0),
            scenes: &list,
            low_latency: None,
        })
        .unwrap();
    let mut s = f.scene(scene).unwrap();
    f.add_focus(scene, focus(seen_from)).unwrap();
    let poses: Vec<(ModelId, Pose)> = parts
        .map(|n| (tree, rest_pose(&mut s, n)))
        .into_iter()
        .collect();
    let page = InstancePageRef {
        page,
        frame: None,
        poses: &poses,
        material_sets: &[],
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: RT_RANGE,
        animation_range: RT_RANGE,
        user_tag: 0,
    };
    let ranges: Vec<InstanceRange> = (0..pages)
        .map(|_| s.add_instance_page(&page).unwrap())
        .collect();
    drop(s);
    wait(f.end(&[]).unwrap());
    let placed = Placed {
        scene,
        count: ranges.iter().map(|r| r.first + r.count).max().unwrap(),
        ranges,
        group: TransformGroupId(0),
        history,
    };
    (placed, info.header.aggregate_start)
}

/// Seen from beside the page, the aggregate stands in for the copies on the frame the focus goes
/// far enough off, and they come back on the frame it returns: every frame exactly one side is
/// drawn, and only that side holds PTLAS instances once it has settled. The trees take no pose, so
/// the page sits in cell partitions.
#[test]
fn a_page_aggregate_stands_in_for_its_copies_past_its_start() {
    aggregate_stands_in(false);
}

/// So it does for trees that take a pose, whose page sits in zone partitions.
#[test]
fn a_page_aggregate_stands_in_for_posed_copies_past_its_start() {
    aggregate_stands_in(true);
}

fn aggregate_stands_in(posed: bool) {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let (placed, aggregate_start) = place_forest(&mut w, pack, posed, 1, DVec3::ZERO);
    let range = placed.ranges[0];
    let aggregate = range.first + range.count - 1;
    let copies = range.first..aggregate;
    let eye = DVec3::new(8.0, 8.0, 30.0);
    let target = DVec3::new(8.0, 2.0, 8.0);
    let near = target;
    // Past the aggregate's start from anywhere on the page, and near enough to stay traced.
    let far = target + DVec3::Z * f64::from(2.0 * aggregate_start * PIXELS_PER_RADIAN + 30.0);
    assert!(far.z < RT_RANGE.into(), "the far focus is in ray range");
    // Per frame: the focus, and whether the aggregate stands in.
    let mut frames = vec![(near, false); 4];
    frames.extend([(far, true); 6]);
    frames.extend([(near, false); 4]);
    let mut history = Vec::new();
    let mut slept = false;
    for (i, &(at, stands)) in frames.iter().enumerate() {
        let frame = i as u32 + 1;
        let mut shot = Shot::at(eye, target, frame);
        shot.focus = Some(at);
        let g = shoot(&mut w, &placed, &shot);
        let zones = orr_scene::SceneFeatures::ZONES;
        assert_eq!(g.view.features.contains(zones), posed);
        let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
        let states: Vec<SlotStateGpu> = read_buffer(root.slot_state, u64::from(placed.count));
        let aside = |slot: u32| states[slot as usize].rt_flags & RT_STOOD_IN != 0;
        let copy_states = &states[copies.start as usize..copies.end as usize];
        let steps: BTreeSet<u8> = copy_states.iter().map(|c| c.chain_step & 3).collect();
        let least = copy_states.iter().map(|c| c.pixels & 0x7fff).min();
        history.push(format!(
            "frame {frame} (index {}): stands {:#x}, copies' steps {steps:?}, least pixels {least:?}",
            root.frame_index,
            states[aggregate as usize].marks & MARK_STANDS,
        ));
        assert_eq!(
            !aside(aggregate),
            stands,
            "frame {frame}: the aggregate; frames so far: {history:#?}"
        );
        for slot in copies.clone() {
            assert_eq!(aside(slot), stands, "frame {frame}: copy {slot}");
        }
        let drawn: BTreeSet<u32> = g
            .ids
            .iter()
            .filter(|&&id| id != 0)
            .map(|id| id - 1)
            .collect();
        assert!(!drawn.is_empty(), "frame {frame}: nothing drawn");
        assert_eq!(
            drawn.contains(&aggregate),
            stands,
            "frame {frame}: drawn {drawn:?}"
        );
        assert!(
            drawn.iter().all(|&slot| slot == aggregate || !stands),
            "frame {frame}: copies drawn beside the aggregate: {drawn:?}"
        );
        let blocks = Blocks::read(&root, placed.count);
        let walked = |slot: u32| blocks.place(slot).is_some();
        assert!(walked(aggregate), "frame {frame}: the aggregate sleeps");
        if !copies.clone().any(walked) {
            slept = true;
            let taken = cut_tables(&g.view).1[33];
            assert_eq!(
                taken, 1,
                "frame {frame}: the aggregate takes a block's room alone"
            );
        }
        assert!(
            stands || copies.clone().all(walked),
            "frame {frame}: copies asleep beside no aggregate"
        );
        // Two frames on one side settle the PTLAS.
        let settled = i >= 2 && frames[i - 1].1 == stands && frames[i - 2].1 == stands;
        if settled {
            let written = |slot: u32| states[slot as usize].rt_flags & RT_WRITTEN != 0;
            assert_eq!(
                written(aggregate),
                stands,
                "frame {frame}: traced aggregate"
            );
            for slot in copies.clone() {
                assert_eq!(written(slot), !stands, "frame {frame}: traced copy {slot}");
            }
        }
    }
    assert!(slept, "every copy sleeps under the aggregate");
    assert_clean();
}

/// Per slot of `placed`, whether the copy there stood aside in frame `g`. No kernel reads a sleeping
/// copy, whose state may be from before it slept.
fn stood_aside(g: &Frame, placed: &Placed) -> Vec<bool> {
    let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
    let states: Vec<SlotStateGpu> = read_buffer(root.slot_state, u64::from(placed.count));
    let blocks = Blocks::read(&root, placed.count);
    (0..placed.count)
        .map(|slot| {
            blocks.place(slot).is_none() || states[slot as usize].rt_flags & RT_STOOD_IN != 0
        })
        .collect()
}

/// Rocks among the trees show beside the page's aggregate, which stands in for the trees alone, and
/// both show from the first frame a page that was hidden shows again.
#[test]
fn a_page_aggregate_stands_beside_the_copies_it_lacks() {
    static PACK: OnceLock<Arc<[u8]>> = OnceLock::new();
    let _serial = serial();
    let pack = cook_forest(&PACK, true);
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let near = DVec3::new(8.0, 2.0, 8.0);
    let far = near + DVec3::Z * f64::from(0.9 * RT_RANGE);
    let (placed, _) = place_forest(&mut w, pack, false, 1, far);
    let range = placed.ranges[0];
    let rock = w.model("rock").0;
    // Per frame: the focus, and whether the page shows.
    let frames = [
        (far, true),
        (far, true),
        (near, true),
        (near, true),
        (near, false),
        (near, false),
        (far, true),
        (near, false),
        (near, true),
    ];
    for (frame, (at, shown)) in (1..).zip(frames) {
        let mut shot = Shot::at(DVec3::new(8.0, 8.0, 30.0), near, frame);
        shot.focus = Some(at);
        let flags = if shown {
            InstanceFlags::RASTER | InstanceFlags::RAY
        } else {
            InstanceFlags(0)
        };
        let g = shoot_with(&mut w, &placed, &shot, |s| {
            s.set_instance_flags(range, flags);
        });
        if !shown {
            continue;
        }
        let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
        let records = slot_records(&root, 0, placed.count);
        let aside = stood_aside(&g, &placed);
        let aggregate = range.first + range.count - 1;
        for slot in range.first..=aggregate {
            let hides = if slot == aggregate {
                at == near
            } else {
                at == far && records[slot as usize].model != rock
            };
            assert_eq!(aside[slot as usize], hides, "frame {frame}: slot {slot}");
        }
    }
    assert_clean();
}

/// Pages whose copies come in all at once wake more blocks than the tables of the awake blocks hold.
/// Until the tables have grown, each page that finds no room keeps its aggregate and none of its
/// copies, so that every frame shows every page.
#[test]
fn pages_without_room_for_their_copies_keep_their_aggregate() {
    let _serial = serial();
    const PAGES: u32 = 400;
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let near = DVec3::new(8.0, 2.0, 8.0);
    let far = near + DVec3::Z * f64::from(0.9 * RT_RANGE);
    let (placed, _) = place_forest(&mut w, forest_pack(), false, PAGES, far);
    // The view looks away from the pages, so that nothing is drawn.
    let eye = DVec3::new(8.0, 2.0, 60.0);
    let mut waited = 0;
    let mut came = 0;
    let mut blocks = Vec::new();
    for frame in 1..=20 {
        let mut shot = Shot::at(eye, eye + DVec3::Z, frame);
        shot.focus = Some(if frame <= 4 { far } else { near });
        let g = shoot(&mut w, &placed, &shot);
        blocks.push(cut_tables(&g.view).1[33]);
        let aside = stood_aside(&g, &placed);
        came = 0;
        for r in &placed.ranges {
            let aggregate = r.first + r.count - 1;
            let stands = !aside[aggregate as usize];
            assert!(
                (r.first..aggregate).all(|copy| aside[copy as usize] == stands),
                "frame {frame}: page at {r:?} shows one side"
            );
            came += u32::from(!stands);
        }
        match frame {
            ..=4 => assert_eq!(came, 0, "frame {frame}: far pages show their aggregates"),
            5 => waited = PAGES - came,
            _ => {}
        }
    }
    assert!(
        waited > 0 && waited < PAGES,
        "{waited} pages waited: {blocks:?}"
    );
    assert_eq!(came, PAGES, "every page's copies came in: {blocks:?}");
    assert_clean();
}

/// Posed trees taller than a zone leaf, planted across several world cells by one group, sit in zone
/// partitions from the frame that places them: none is outside the grid sized for them. Unposed
/// ones among them sit in cell partitions.
#[test]
fn placed_trees_sit_in_zone_partitions_from_their_first_frame() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let tree = w.model("tree");
    let steps = [w.model("tree/cards"), w.model("tree/proxy")];
    w.scenes
        .set_pixel_chain(tree, &steps, PixelSwitch::default())
        .unwrap();
    let parts = w.scenes.pose_block(tree).unwrap();
    const SIDE: u32 = 8;
    let list = [w.scenes.create_scene(&SceneDesc::default()).unwrap()];
    let mut place = true;
    for frame in 0..3 {
        let mut f = w
            .scenes
            .begin_frame(&FrameDesc {
                time: time(frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        f.add_focus(list[0], focus(DVec3::ZERO)).unwrap();
        if std::mem::take(&mut place) {
            let mut s = f.scene(list[0]).unwrap();
            let group = s
                .create_transform_group(&TransformGroupDesc {
                    count: SIDE * SIDE,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            let rows = s.transforms(group, 0, SIDE * SIDE).unwrap();
            for (i, row) in (0..).zip(rows) {
                let at = |k: u32| 100.0 * k as f32 - 350.0;
                let at = Vec3::new(at(i % SIDE), 0.0, at(i / SIDE));
                *row = Affine3::from_mat3_translation(Mat3::from_diagonal(Vec3::splat(8.0)), at)
                    .into();
            }
            let pose = rest_pose(&mut s, parts);
            let half = SIDE * SIDE / 2;
            for (first, pose) in [(0, Some(pose)), (half, None)] {
                s.add_instances(&InstancesDesc {
                    model: tree,
                    copies: half,
                    transforms: group,
                    first,
                    pose,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: RT_RANGE,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .unwrap();
            }
        }
        f.update_scenes(&mut |_| {}).unwrap();
        wait(f.end(&[]).unwrap());
        let rt = last_rt(&mut w, frame);
        assert!(
            rt.zone_partitions > 0 && rt.partitions > 0,
            "frame {frame}: {rt:?}"
        );
        assert_eq!(
            (rt.zone_spilled, rt.global),
            (0, 0),
            "frame {frame}: {rt:?}"
        );
    }
    assert_clean();
}

/// One tree at the origin whose pose group the wind writer fills, others far off that sway with it,
/// its first animated part (earlier parts have no geometry, and nothing writes their pose entries),
/// and its part pivots' rest points (the centers of its parts' bounds).
struct SwayingTree {
    placed: Placed,
    others: InstanceRange,
    parts: u32,
    pose: TransformGroupId,
    animated: usize,
    centers: Vec<Vec3>,
    /// Where each part level starts, per chain step that sways: the tree's, then its cards'.
    motion_levels: [Vec<f32>; 2],
}

impl SwayingTree {
    /// Sways `copies`, pushed aside by `wake`.
    fn sway(&self, c: &mut SceneCompute<'_, '_>, copies: &[InstanceRange], wake: Option<&Wake>) {
        let copies: Vec<_> = copies
            .iter()
            .map(|&copies| Swaying {
                copies,
                parts: self.parts,
            })
            .collect();
        c.sway(&copies, wake).unwrap();
    }

    /// That `found` are the poses `expected`, up to `within`.
    fn assert_poses(&self, found: &[Affine3], expected: &[Affine3], within: f32, what: &str) {
        for (k, (a, b)) in (found.iter().zip(expected).enumerate()).skip(self.animated) {
            assert!(
                a.abs_diff_eq(*b, within),
                "{what}, part {k}: {a:?} and {b:?}"
            );
        }
    }

    /// How far `poses` move each animated part's center, m.
    fn moved(&self, poses: &[Affine3]) -> Vec<Vec3> {
        (self.centers.iter().zip(poses).skip(self.animated))
            .map(|(&c, p)| p.transform_point3(c) - c)
            .collect()
    }

    /// The width, relative to where it ends, of the narrower of part level `level`'s band at chain
    /// step `step` of model `m` and the band after it: where the copy's amplitudes blend.
    fn narrowest(&self, m: &ModelGpu, step: usize, level: usize) -> f32 {
        let starts = &self.motion_levels[step.min(1)];
        let mut edges: Vec<f32> = starts.iter().map(|s| s / m.motion_pixels).collect();
        edges.push(m.still_distance);
        if step < m.chain_count as usize {
            edges.push(m.chain_distance[step]);
        }
        if step > 0 {
            edges.push(m.chain_distance[step - 1]);
        }
        edges.retain(|&e| e > 0.0);
        edges.sort_by(f32::total_cmp);
        let from = starts.get(level).map_or(0.0, |s| s / m.motion_pixels);
        edges
            .windows(2)
            .filter(|e| e[1] > from)
            .take(2)
            .map(|e| (e[1] - e[0]) / e[1])
            .fold(1.0, f32::min)
    }
}

/// A wind without gusts.
fn steady(velocity: Vec2) -> Wind {
    Wind {
        velocity,
        gustiness: 0.0,
        field: None,
    }
}

/// Places the tree, which sways to `range` m, in a `wind` it has stood in for long, and three more
/// far from it.
fn place_tree(w: &mut World, range: f32, wind: &Wind) -> SwayingTree {
    let others = [500.0, 520.0, 540.0].map(|x| Vec3::X * x);
    place_tree_among(w, range, wind, &others, Some(DVec3::ZERO))
}

/// [`place_tree`] with the others at `others`, in a frame of focus `focus`.
fn place_tree_among(
    w: &mut World,
    range: f32,
    wind: &Wind,
    others: &[Vec3],
    focus: Option<DVec3>,
) -> SwayingTree {
    let a = Archive::from_memory(Arc::clone(forest_pack())).unwrap();
    let info = |name: &str| {
        let e = a.find(AssetId::from_name(name)).expect(name);
        MeshInfo::parse(&blob(&a, e, 0)).unwrap()
    };
    let source = info("tree/mesh");
    let motion_levels = ["tree/mesh", "tree/cards/mesh"]
        .map(|name| info(name).motion_levels.iter().map(|l| l.error).collect());
    let animated = source
        .parts
        .iter()
        .position(|p| p.sections != 0)
        .expect("an animated part");
    let centers = source
        .parts
        .iter()
        .map(|p| (Vec3::from(p.bounds.min) + Vec3::from(p.bounds.max)) * 0.5)
        .collect();
    let tree = w.model("tree");
    let steps = [w.model("tree/cards"), w.model("tree/proxy")];
    let parts = [tree, steps[0]]
        .map(|m| w.scenes.pose_block(m).unwrap())
        .into_iter()
        .max()
        .unwrap();
    assert_eq!(parts as usize, source.parts.len());
    w.scenes
        .set_pixel_chain(
            tree,
            &steps,
            PixelSwitch {
                motion: MOTION_PIXELS,
                ..PixelSwitch::default()
            },
        )
        .unwrap();
    let scene = w.scenes.create_scene(&SceneDesc::default()).unwrap();
    let history = w.scenes.create_view_history().unwrap();
    let list = [scene];
    let f = w
        .scenes
        .begin_frame(&FrameDesc {
            time: time(0),
            scenes: &list,
            low_latency: None,
        })
        .unwrap();
    let mut s = f.scene(scene).unwrap();
    s.set_wind(wind);
    if let Some(at) = focus {
        f.add_focus(scene, focus_at(at)).unwrap();
    }
    let mut plant = |at: &[Vec3]| {
        let count = at.len() as u32;
        let mut group = |count, writer, kind| {
            s.create_transform_group(&TransformGroupDesc {
                count,
                writer,
                kind,
                anchor: DVec3::ZERO,
            })
            .unwrap()
        };
        let places = group(count, GroupWriter::Cpu, GroupKind::Placements);
        let poses = group(count * parts, GroupWriter::Gpu, GroupKind::Poses);
        for (row, &at) in s.transforms(places, 0, count).unwrap().iter_mut().zip(at) {
            *row = Affine3::from_translation(at).into();
        }
        let range = s
            .add_instances(&InstancesDesc {
                model: tree,
                copies: count,
                transforms: places,
                first: 0,
                pose: Some(Pose {
                    group: poses,
                    index: 0,
                    variants: 1,
                    stride: 1,
                }),
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 1e4,
                animation_range: range,
                user_tag: 0,
            })
            .unwrap();
        (range, places, poses)
    };
    let (range, group, pose) = plant(&[Vec3::ZERO]);
    let (others, ..) = plant(others);
    drop(s);
    wait(f.end(&[]).unwrap());
    SwayingTree {
        placed: Placed {
            scene,
            ranges: vec![range],
            group,
            history,
            count: range.first + 1,
        },
        others,
        parts,
        pose,
        animated,
        centers,
        motion_levels,
    }
}

/// What one frame of the wind writer at focus `at` leaves: the scene's root, the copy's slot
/// state, its part level word and its parts' pose entries.
fn sway_frame(
    w: &mut World,
    t: &SwayingTree,
    frame: u32,
    at: DVec3,
    wind: Vec2,
) -> (SceneRoot, SlotStateGpu, u32, Vec<Affine3>) {
    wake_frame(w, t, frame, at, &steady(wind), None)
}

/// [`sway_frame`] with a body brushing through the foliage.
fn wake_frame(
    w: &mut World,
    t: &SwayingTree,
    frame: u32,
    at: DVec3,
    wind: &Wind,
    wake: Option<&Wake>,
) -> (SceneRoot, SlotStateGpu, u32, Vec<Affine3>) {
    let mut shot = Shot::at(DVec3::new(0.0, 3.0, 12.0), DVec3::new(0.0, 2.0, 0.0), frame);
    shot.focus = Some(at);
    let copies = t.placed.ranges[0];
    let g = shoot_computed(
        w,
        &t.placed,
        &shot,
        |s| s.set_wind(wind),
        |c| t.sway(c, &[t.others, copies], wake),
    );
    let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
    let state = read_buffer(root.slot_state, u64::from(t.placed.count))[copies.first as usize];
    let level = state.rt_flags >> RT_LEVEL_SHIFT;
    let group = read_buffer(root.groups.offset(u64::from(t.pose.0)), 1)[0];
    let poses = read_buffer(group.current.cast::<AffineRows>(), u64::from(t.parts))
        .into_iter()
        .map(Affine3::from)
        .collect();
    (root, state, level, poses)
}

/// In a wind, camera rays that meet too little of a tree's part for it to follow its pose shade the
/// part where they meet it, in the G-buffer and at the hit, and find it in the frame before where
/// rays met it then.
#[test]
fn a_part_that_keeps_its_pose_shades_where_the_rays_meet_it() {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let wind = steady(Vec2::new(0.0, 32.0));
    let t = place_tree(&mut w, 1e4, &wind);
    let copies = t.placed.ranges[0];
    let (mut met, mut kept, mut apart, mut strayed) = (0, 0, Vec::new(), Vec::new());
    let mut last: Vec<trace::Traced> = Vec::new();
    for frame in 1..=30 {
        let mut shot = Shot::at(DVec3::new(0.0, 3.0, 16.0), DVec3::new(0.0, 2.0, 0.0), frame);
        shot.focus = Some(shot.eye);
        // Hits count on pixels of even coordinates, which show other parts at either jitter.
        shot.jitter = Vec2::splat((frame / 5 % 2) as f32);
        let mut f = begin_shot(&mut w, &t.placed, &shot, |s| {
            s.set_wind(&wind);
        });
        f.update_scenes(&mut |c| t.sway(c, &[copies], None))
            .unwrap();
        let desc = shot_view(&t.placed, &shot, t.placed.history);
        let view = f.traced_view(&desc, &[], None, false).unwrap();
        wait(f.end(&[]).unwrap());
        if frame <= 10 {
            continue;
        }
        let g = read_back(&view);
        let now = rays(&view, &trace::MODULE, "pixels", 1).traced;
        let before = rays(&view, &trace::MODULE, "pixels", 2).traced;
        let constants: orr_scene::ViewConstants = read_buffer(view.view, 1)[0];
        let eye = Vec3::from_slice(&constants.eye_render[..3]);
        for (i, (n, b)) in now.iter().zip(&before).enumerate() {
            if n.instance == 0 {
                continue;
            }
            met += 1;
            let at = Vec3::from(n.position);
            kept += usize::from(at.distance(Vec3::from(b.position)) < 1e-5);
            let hit = (at.distance(eye) - n.t).abs();
            let resolved = (g.depth[i] / n.depth - 1.0).abs() * n.t;
            if hit.max(resolved) > 1e-3 {
                apart.push((frame, i, hit, resolved));
            }
            // The camera stands still, so a triangle met at the same pixel lay in that hit's plane.
            if let Some(l) = last.get(i)
                && (l.instance, l.cluster, l.primitive) == (n.instance, n.cluster, n.primitive)
            {
                let was = Vec3::from(b.position) - Vec3::from(l.position);
                let off = was.dot(Vec3::from(l.geometric_normal)).abs();
                if off > 1e-3 {
                    strayed.push((frame, i, off));
                }
            }
        }
        last = now;
    }
    assert!(
        apart.is_empty(),
        "{} of {met} hits shade apart from where the ray met them (frame, pixel, m at the hit, m \
         in the G-buffer): {:?}",
        apart.len(),
        &apart[..apart.len().min(8)]
    );
    assert!(
        strayed.is_empty(),
        "{} of {met} hits lie apart from where they were (frame, pixel, m): {:?}",
        strayed.len(),
        &strayed[..strayed.len().min(8)]
    );
    assert!(
        kept > 0 && kept < met,
        "{kept} of {met} hits are on a part that stood still"
    );
    assert_clean();
}

/// Parts no view meets keep an old pose while the wind moves them, and take the one it leaves them
/// once it stands still: rays meet them where the raster draws them in the first frame that shows
/// them.
#[test]
fn parts_no_view_met_trace_where_the_wind_left_them() {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let wind = steady(Vec2::new(0.0, 32.0));
    let t = place_tree(&mut w, 1e4, &wind);
    let blow = |c: &mut SceneCompute<'_, '_>| {
        t.sway(c, &t.placed.ranges[..1], None);
    };
    let eye = DVec3::new(0.0, 2.5, 4.0);
    let last = 12;
    // The tree's one side at the edge of the view. Its clock stands still from frame `last` on, for
    // longer than a copy goes between two looks at whether it rests.
    for frame in 1..=last + 2 + REST_LOOKS {
        let shot = Shot::at(eye, DVec3::new(2.3, 2.5, 0.7), frame.min(last));
        let mut f = begin_shot(&mut w, &t.placed, &shot, |s| {
            s.set_wind(&wind);
        });
        f.update_scenes(&mut |c| blow(c)).unwrap();
        let desc = shot_view(&t.placed, &shot, t.placed.history);
        f.traced_view(&desc, &[], None, false).unwrap();
        wait(f.end(&[]).unwrap());
    }
    let whole = Shot::at(eye, DVec3::new(0.0, 2.0, 0.0), last);
    let mut shown = || shoot_computed(&mut w, &t.placed, &whole, |_| {}, |c| blow(c));
    let g = shown();
    let r = rays(&g.view, &trace::MODULE, "pixels", 0);
    let met = r.traced.iter().filter(|t| t.instance != 0).count();
    let (matched, drawn) = parity(&g, &r, 1e-4);
    let apart = r.traced.len() - matched;
    assert!(met > 500, "{met} rays meet the tree");
    assert!(
        apart as f64 <= 0.02 * drawn as f64,
        "rays and raster differ in {apart} pixels where the raster draws {drawn}"
    );
    // Every part holds the standing pose, so the tree costs the PTLAS nothing more.
    for _ in 0..2 {
        shown();
    }
    // An empty frame takes in the completed one's figures.
    let f = w.scenes.begin_frame(&FrameDesc {
        time: time(last),
        scenes: &[],
        low_latency: None,
    });
    wait(f.unwrap().end(&[]).unwrap());
    let rt = w.scenes.stats().rt;
    assert_eq!((rt.writes, rt.rebuilt, rt.deferred), (0, 0, 0));
    assert_clean();
}

/// A swaying tree's part instances keep the pose of two frames ago from the frame after a view first
/// asks for motion blur, and take no memory for it before.
#[test]
fn parts_keep_the_pose_of_two_frames_ago_where_a_view_blurs_motion() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let wind = steady(Vec2::new(23.0, 0.0));
    let t = place_tree(&mut w, 1e4, &wind);
    let turns = orr_scene::turn_requests(EXTENT);
    let mut poses = Vec::new();
    for frame in 1..=6 {
        let shot = Shot::at(DVec3::new(0.0, 2.0, 6.0), DVec3::Y * 2.0, frame);
        let mut f = begin_shot(&mut w, &t.placed, &shot, |s| s.set_wind(&wind));
        f.update_scenes(&mut |c| t.sway(c, &t.placed.ranges[..1], None))
            .unwrap();
        let desc = shot_view(&t.placed, &shot, t.placed.history);
        let requests = if frame < 4 { &[][..] } else { &turns };
        let view = f.raster_view_with(&desc, requests, None).unwrap();
        wait(f.end(&[]).unwrap());
        let root: SceneRoot = read_buffer(view.scene, 1)[0];
        let state = read_buffer(root.slot_state, u64::from(t.placed.count));
        let run = slot_runs(&root, &state[t.placed.ranges[0].first as usize]).runs[0];
        let (first, count) = (u64::from(run.start & 0xff_ffff), u64::from(run.count));
        let held = read_buffer(root.part_poses.offset(first), count);
        poses.push(held.iter().map(|h| h.pose).collect::<Vec<_>>());
        let kept = root.part_poses_before != GpuPtr::NULL;
        assert_eq!(kept, frame > 4, "frame {frame}");
        if kept {
            let before = read_buffer(root.part_poses_before.offset(first), count);
            let two_ago = &poses[poses.len() - 3];
            let written = (0..held.len()).filter(|&i| held[i].frame == root.frame_index);
            let moved = written
                .inspect(|&i| assert_eq!(before[i], two_ago[i], "frame {frame}: instance {i}"))
                .filter(|&i| held[i].pose != two_ago[i]);
            assert!(moved.count() > BRANCHES, "frame {frame}: the parts sway");
        }
    }
    assert_clean();
}

/// More trees than a scene's first table of run states holds start to sway at once, behind the
/// camera and close enough that they would take most of their parts where it looks: those that wait
/// for a run state take the few that the others do, and ask the pool for no more.
#[test]
fn trees_that_wait_for_a_run_state_take_as_few_parts_as_the_others() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let wind = Vec2::new(12.0, 0.0);
    let others: Vec<Vec3> = (0..5000)
        .map(|i| Vec3::new(0.02 * (i % 50) as f32, 0.0, 49.0 + 0.015 * (i / 50) as f32))
        .collect();
    let t = place_tree_among(&mut w, 1e4, &steady(wind), &others, Some(DVec3::ZERO));
    let focus = DVec3::new(0.0, 2.0, 40.0);
    let mut figures = vec![last_rt(&mut w, 1)];
    for frame in [2, 4] {
        sway_frame(&mut w, &t, frame, focus, wind);
        figures.push(last_rt(&mut w, frame + 1));
    }
    assert!(figures[0].run_states_refused > 0, "{figures:?}");
    let few = |parts, states| parts <= 2 * states;
    assert!(
        figures
            .iter()
            .all(|rt| few(rt.parts_refused, rt.run_states_refused)),
        "{figures:?}"
    );
    let rt = figures[2];
    assert_eq!((rt.run_states, rt.parts_refused), (5001, 0), "{rt:?}");
    assert!(few(rt.parts, rt.run_states), "{rt:?}");
    assert_clean();
}

/// Trees that no view has seen yet stand still at their last step. The first frame seen from among
/// them gives them the step of their distance at once, and their parts.
#[test]
fn trees_take_no_parts_before_a_scenes_first_focus() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let wind = Vec2::new(12.0, 0.0);
    let others: Vec<Vec3> = (0..64).map(|i| Vec3::X * (3.0 + i as f32)).collect();
    let t = place_tree_among(&mut w, 1e4, &steady(wind), &others, None);
    let unseen = last_rt(&mut w, 1);
    assert_eq!(
        (unseen.run_states, unseen.parts, unseen.parts_refused),
        (0, 0, 0),
        "{unseen:?}"
    );
    let near = DVec3::new(0.0, 2.0, 6.0);
    let (_, state, _, _) = sway_frame(&mut w, &t, 2, near, wind);
    assert_eq!(state.chain_step, CHAIN_SEEN, "the first step");
    assert!(state.rt_flags & RT_ANIMATED != 0, "{:#x}", state.rt_flags);
    let seen = last_rt(&mut w, 3);
    assert!(seen.parts > 0 && seen.parts_refused == 0, "{seen:?}");
    assert_clean();
}

/// The wind writer poses a tree's parts rigidly: still without wind, leaning downwind on
/// average with it, and without a jump larger than the sway's own as the focus draws away
/// through the cards' part levels, where joints merge and the copy stops swaying.
#[test]
fn wind_sways_a_trees_parts_rigidly_downwind_and_without_a_jump_across_its_levels() {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let wind = Vec2::new(23.0, 0.0);
    let [still, t] = [Vec2::ZERO, wind].map(|wind| place_tree(&mut w, 1e4, &steady(wind)));
    let near = DVec3::new(0.0, 2.0, 6.0);
    let mut frame = 0;
    let mut next = || {
        frame += 1;
        frame
    };
    // Placing the copy drew it in no view, so it counts as unseen until a frame draws it.
    sway_frame(&mut w, &still, next(), near, Vec2::ZERO);
    for _ in 0..3 {
        let (_, state, level, poses) = sway_frame(&mut w, &still, next(), near, Vec2::ZERO);
        assert!(
            state.rt_flags & RT_ANIMATED != 0,
            "the copy takes its pose: flags {:#x}, step {:#x}, part level {:#x}",
            state.rt_flags,
            state.chain_step,
            level
        );
        for (k, p) in poses.iter().enumerate().skip(t.animated) {
            assert!(
                p.abs_diff_eq(Affine3::IDENTITY, 1e-6),
                "part {k} moves without wind: {p:?}"
            );
        }
    }
    sway_frame(&mut w, &t, next(), near, wind);
    // Where each part's center is, per frame.
    let posed = |poses: &[Affine3]| -> Vec<Vec3> {
        t.centers
            .iter()
            .zip(poses)
            .map(|(&c, p)| p.transform_point3(c))
            .collect()
    };
    let leaves: Vec<usize> = (t.animated..t.centers.len())
        .filter(|&k| Vec2::new(t.centers[k].x, t.centers[k].z).length() > 0.5 * TWIG_REACH)
        .collect();
    assert!(leaves.len() >= BRANCHES, "{} leaf parts", leaves.len());
    let mut mean = vec![Vec3::ZERO; t.centers.len()];
    let mut last: Option<Vec<Vec3>> = None;
    let mut sway_step = 0.0f32;
    let frames = 120;
    for _ in 0..frames {
        let (_, _, _, poses) = sway_frame(&mut w, &t, next(), near, wind);
        for (k, p) in poses.iter().enumerate().skip(t.animated) {
            let m = p.matrix3;
            assert!(
                (m.transpose() * m).abs_diff_eq(Mat3::IDENTITY, 1e-4) && m.determinant() > 0.0,
                "part {k} pose is not a rotation: {p:?}"
            );
        }
        let at = posed(&poses);
        for (m, (a, c)) in mean.iter_mut().zip(at.iter().zip(&t.centers)) {
            *m += (*a - *c) / frames as f32;
        }
        if let Some(l) = &last {
            for &k in &leaves {
                sway_step = sway_step.max((at[k] - l[k]).length());
            }
        }
        last = Some(at);
    }
    for &k in &leaves {
        let d = mean[k];
        assert!(
            d.x > 0.0 && d.z.abs() < d.x,
            "leaf part {k} leans {d:?} in a wind along +x"
        );
    }
    assert!(sway_step > 0.0, "the leaves stand still in the wind");

    // Away until the copy stops swaying or its proxy stands in, an eighth of the narrowest band
    // ahead a frame, at most 0.25%: a blend spans the distance between two part levels' starts,
    // which the cook may put a fraction of a percent apart, and a camera crossing it in a frame
    // or two jumps however fast it walks.
    let mut z = near.z;
    let mut levels = BTreeSet::new();
    let mut was = (0u8, 0u32);
    let mut rate = 1.0025;
    loop {
        z *= rate;
        let (root, state, level, poses) =
            sway_frame(&mut w, &t, next(), DVec3::new(0.0, 2.0, z), wind);
        let m = model_record(&w, w.model("tree"));
        let step = usize::from(state.chain_step & 3);
        let narrow = t.narrowest(&m, step, (level & 0x3f) as usize);
        rate = 1.0 + f64::from(narrow / 8.0).clamp(2e-4, 0.0025);
        let animated = state.rt_flags & RT_ANIMATED != 0;
        if !animated || state.chain_step & 3 >= 2 {
            break;
        }
        levels.insert(level & 0x3f);
        let at = posed(&poses);
        if let Some(l) = &last {
            for &k in &leaves {
                let step = (at[k] - l[k]).length();
                assert!(
                    step <= 4.0 * sway_step,
                    "leaf part {k} jumps {step} m at {z} m, where the sway moves it {sway_step}; \
                     step and part level {:#x}, {:#x}, the frame before {:#x}, {:#x}; part \
                     throttle {}",
                    state.chain_step,
                    level,
                    was.0,
                    was.1,
                    root.part_throttle
                );
            }
        }
        was = (state.chain_step, level);
        last = Some(at);
        assert!(z < 1e5, "the copy sways out to {z} m");
    }
    assert!(levels.len() > 1, "the walk crossed part levels {levels:?}");
    assert_clean();
}

/// A tree in a gentle breeze stirs, and does not lean as it does in a storm.
#[test]
fn a_gentle_breeze_only_stirs_a_tree() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let mut frame = 0;
    let [breeze, storm] = [5.0, 25.0].map(|speed| {
        let t = place_tree(&mut w, 1e4, &steady(Vec2::new(speed, 0.0)));
        let mut most = 0.0f32;
        for _ in 0..20 {
            frame += 1;
            let near = DVec3::new(0.0, 2.0, 6.0);
            let (_, _, _, poses) = sway_frame(&mut w, &t, frame, near, Vec2::new(speed, 0.0));
            most = (t.moved(&poses).iter().map(|d| d.length())).fold(most, f32::max);
        }
        most
    });
    assert!(
        breeze > 0.0 && breeze < 0.25 * storm,
        "the tree moves {breeze} m in a breeze and {storm} m in a storm"
    );
    assert_clean();
}

/// A tree sways by the wind at its place: halfway between the centers of two cells of a field, as
/// in the mean of their winds everywhere.
#[test]
fn a_tree_sways_by_the_wind_of_the_field_at_its_place() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let mut cells = device()
        .gpu_malloc::<[f32; 2]>(MemoryKind::Upload, 4, "wind field")
        .unwrap();
    // The second row, 10 m off along z, blows another way.
    cells.as_mut_slice().unwrap().copy_from_slice(&[
        [0.0, 12.0],
        [8.0, 36.0],
        [-40.0, 0.0],
        [-40.0, 0.0],
    ]);
    let field = Wind {
        velocity: Vec2::X * 30.0,
        field: Some(WindField {
            cells: cells.gpu(),
            size: UVec2::splat(2),
            corner: DVec3::new(-10.0, 0.0, -5.0),
            cell: 10.0,
            gusts: f32::INFINITY,
        }),
        ..steady(Vec2::ZERO)
    };
    let t = place_tree(&mut w, 1e4, &field);
    let by_field = stood(&mut w, 3, &field);
    let by_mean = stood(&mut w, 3, &steady(Vec2::new(4.0, 24.0)));
    t.assert_poses(&by_field, &by_mean, 1e-5, "a field");
    let most = (t.moved(&by_field).iter().map(|d| d.length())).fold(0.0, f32::max);
    assert!(most > 0.05, "the field moves the tree {most} m");
    assert_clean();
}

/// The poses at `frame` of a tree that has stood in `wind` for long.
fn stood(w: &mut World, frame: u32, wind: &Wind) -> Vec<Affine3> {
    let t = place_tree(w, 1e4, wind);
    // The frame that places the copy draws it in no view, so it holds no pose yet.
    (frame - 2..=frame)
        .map(|frame| wake_frame(w, &t, frame, NEAR_TREE, wind, None).3)
        .last()
        .unwrap()
}

/// A focus from which the tree sways by its finest part level.
const NEAR_TREE: DVec3 = DVec3::new(0.0, 2.0, 6.0);

/// A tree takes up a sudden wind as a critically damped spring that the wind pushes, whether the
/// wind is the scene's own or that of a field, which may lie elsewhere each frame.
#[test]
fn a_tree_takes_up_a_sudden_wind_as_a_spring() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let mut cells = field_cells();
    // The wind `at_tree` at the tree, everywhere or by a field that lies about the tree another way
    // each frame and over which the wind grows evenly.
    let mut wind = |at_tree: Vec2, by_field: bool, frame: u32| {
        if !by_field {
            return steady(at_tree);
        }
        let blows = |p: Vec2| at_tree + 0.02 * p;
        let field = blowing(
            &mut cells,
            moving_corner(frame),
            blows,
            at_tree,
            f32::INFINITY,
        );
        Wind {
            gustiness: 0.0,
            ..field
        }
    };
    let [before, after] = [Vec2::new(12.0, -5.0), Vec2::new(-3.0, 20.0)];
    let start = 3;
    for (from_field, to_field) in [(false, false), (true, true), (false, true), (true, false)] {
        let t = place_tree(&mut w, 1e4, &wind(before, from_field, 0));
        let mut poses = Vec::new();
        for frame in 1..=start + 60 {
            let wind = if frame <= start {
                wind(before, from_field, frame)
            } else {
                wind(after, to_field, frame)
            };
            poses.push(wake_frame(&mut w, &t, frame, NEAR_TREE, &wind, None).3);
        }
        // Time passes for all scenes in each frame, so the trees to compare with come afterwards.
        for steps in [0, 1, 12, 30, 60] {
            let frame = start + steps;
            let swung = steps as f32 / 60.0 / TREES_LAG;
            let taken_up = after + (before - after) * ((1.0 + swung) * (-swung).exp());
            let expected = stood(&mut w, frame, &steady(taken_up));
            let what = format!(
                "{steps} frames after the wind, by a field before: {from_field}, after: {to_field}"
            );
            t.assert_poses(&poses[frame as usize - 1], &expected, 1e-4, &what);
        }
    }
    assert_clean();
}

/// The corner of a field about the tree that moves by another part of a cell each frame.
fn moving_corner(frame: u32) -> Vec2 {
    Vec2::new(-326.0, -311.0) + Vec2::new(3.7, -5.3) * (frame % 5) as f32
}

/// A tree stands in the wind of a field at its place though the field moves on by whole cells, and at
/// once when a field comes to it that lay elsewhere.
#[test]
fn a_tree_stands_in_the_wind_of_a_field_that_moves() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let mut cells = field_cells();
    // Ten cells from one crest to the next, one of them at the tree.
    let crests = std::f32::consts::TAU / (10.0 * CELL);
    let blows = |p: Vec2| Vec2::new(12.0 + 8.0 * (crests * p.x).cos(), 0.0);
    let mut wind = |corner: Vec2| Wind {
        gustiness: 0.0,
        ..blowing(&mut cells, corner, blows, Vec2::ZERO, f32::INFINITY)
    };
    let near = |frame: u32| Vec2::new(-326.0, -311.0) + Vec2::new(CELL, -CELL) * (frame % 5) as f32;
    // It still lies over some of the same ground, and its nearest edge in a trough.
    let elsewhere = Vec2::new(250.0, -311.0);
    let t = place_tree(&mut w, 1e4, &wind(elsewhere));
    let mut poses = Vec::new();
    for frame in 1..=60 {
        let corner = if frame < 4 { elsewhere } else { near(frame) };
        poses.push(wake_frame(&mut w, &t, frame, NEAR_TREE, &wind(corner), None).3);
    }
    for frame in [4, 60] {
        let expected = stood(&mut w, frame, &wind(near(frame)));
        let what = format!("frame {frame}");
        t.assert_poses(&poses[frame as usize - 1], &expected, 1e-4, &what);
    }
    assert_clean();
}

/// The air of a scene over a grid of points.
struct Swells {
    w: World,
    scene: SceneId,
    kernel: ComputePipeline,
    grid: Vec<Vec2>,
    points: Allocation<[f32; 2]>,
    winds: Allocation<[f32; 2]>,
    /// A [`blowing`] field's.
    cells: Allocation<[f32; 2]>,
    clock: f64,
}

/// The cells of a [`blowing`] field along x and z, and the edge of each, m.
const SIDE: u32 = 64;
const CELL: f32 = 10.0;

/// A wind with a `velocity` of its own that blows as `blows` over a field from `corner` on, which
/// `cells` hold and whose shortest gusts are `gusts` m long.
fn blowing(
    cells: &mut Allocation<[f32; 2]>,
    corner: Vec2,
    blows: impl Fn(Vec2) -> Vec2,
    velocity: Vec2,
    gusts: f32,
) -> Wind {
    for (i, to) in (0..).zip(cells.as_mut_slice().unwrap()) {
        let center = Vec2::new((i % SIDE) as f32 + 0.5, (i / SIDE) as f32 + 0.5) * CELL;
        *to = blows(corner + center).to_array();
    }
    Wind {
        velocity,
        gustiness: 1.0,
        field: Some(WindField {
            cells: cells.gpu(),
            size: UVec2::splat(SIDE),
            corner: DVec3::new(f64::from(corner.x), 0.0, f64::from(corner.y)),
            cell: CELL,
            gusts,
        }),
    }
}

/// Cells for a [`blowing`] field.
fn field_cells() -> Allocation<[f32; 2]> {
    let count = u64::from(SIDE * SIDE);
    (device().gpu_malloc(MemoryKind::Upload, count, "wind field")).unwrap()
}

impl Swells {
    fn new() -> Self {
        let mut w = World::with_pack(&renderer_desc(), forest_pack());
        let scene = w.scenes.create_scene(&SceneDesc::default()).unwrap();
        let grid: Vec<Vec2> = (0..256)
            .map(|i| Vec2::new((i % 16) as f32, (i / 16) as f32) * 7.0)
            .collect();
        let count = grid.len() as u64;
        let buffer = |kind, count| device().gpu_malloc(kind, count, "air over a grid").unwrap();
        Self {
            w,
            scene,
            kernel: pipeline(&air_over::MODULE, "main"),
            points: buffer(MemoryKind::Upload, count),
            winds: buffer(MemoryKind::Readback, count),
            cells: field_cells(),
            grid,
            clock: 0.0,
        }
    }

    /// A wind that blows as `blows` over a field about the points ([`blowing`]).
    fn field(&mut self, blows: impl Fn(Vec2) -> Vec2, velocity: Vec2, gusts: f32) -> Wind {
        blowing(&mut self.cells, Vec2::splat(-200.0), blows, velocity, gusts)
    }

    /// A wind of `velocity` everywhere, without gusts, by a field or by itself.
    fn calm(&mut self, velocity: Vec2, by_field: bool) -> Wind {
        let wind = self.field(|_| velocity, velocity, f32::INFINITY);
        Wind {
            gustiness: 0.0,
            field: wind.field.filter(|_| by_field),
            ..wind
        }
    }

    /// A frame `delta` s after the last in which `wind` blows, which reads the air at the points or
    /// how
    /// `trees` there feel it.
    fn frame(&mut self, delta: f32, wind: &Wind, trees: bool) -> orr_scene::Frame<'_> {
        self.clock += f64::from(delta);
        let scenes = [self.scene];
        let mut f = (self.w.scenes)
            .begin_frame(&FrameDesc {
                time: FrameTime {
                    absolute: self.clock,
                    delta,
                },
                scenes: &scenes,
                low_latency: None,
            })
            .unwrap();
        f.scene(self.scene).unwrap().set_wind(wind);
        f.add_focus(self.scene, focus_at(DVec3::ZERO)).unwrap();
        let count = self.grid.len() as u32;
        f.update_scenes(&mut |c| {
            let root = c
                .put_root(&air_over::Root {
                    scene: c.root,
                    points: self.points.gpu(),
                    winds: self.winds.gpu(),
                    count,
                    trees: u32::from(trees),
                })
                .unwrap();
            c.cmd
                .dispatch(&self.kernel, root, [count.div_ceil(64), 1, 1]);
        })
        .unwrap();
        f
    }

    /// How far gusts swell `wind`, which blows as `blows`, `delta` s after the last call, at each
    /// point of the grid once it has gone along with that wind for `along` s, or how `trees` there
    /// feel them.
    fn after(
        &mut self,
        delta: f32,
        wind: &Wind,
        blows: impl Fn(Vec2) -> Vec2,
        along: f32,
        trees: bool,
    ) -> Vec<f32> {
        let points: Vec<Vec2> = (self.grid.iter())
            .map(|&at| {
                // By the midpoint of the way.
                let half = at + blows(at) * (0.5 * along);
                at + blows(half) * along
            })
            .collect();
        for (to, at) in (self.points.as_mut_slice().unwrap().iter_mut()).zip(&points) {
            *to = at.to_array();
        }
        wait(self.frame(delta, wind, trees).end(&[]).unwrap());
        (self.winds.as_slice().unwrap().iter().zip(points))
            .map(|(&found, at)| {
                let blows = blows(at);
                Vec2::from(found).dot(blows) / blows.length_squared() - 1.0
            })
            .collect()
    }

    /// That the gusts of `wind`, which blows as `blows` and in which they swelled as `before` at the
    /// last call, go along with it over the next moments.
    fn assert_along(&mut self, before: &[f32], wind: &Wind, blows: impl Fn(Vec2) -> Vec2 + Copy) {
        let carried = self.after(0.2, wind, blows, 0.2, false);
        let still = self.after(0.0, wind, blows, 0.0, false);
        let [along, at_a_place] = [&carried, &still].map(|now| apart(before, now));
        assert!(
            along < 0.25 * at_a_place && at_a_place > 0.05,
            "the gusts change by {along} going along with the wind and by {at_a_place} at a place"
        );
    }
}

/// The root of the mean square of what sets `a` and `b` apart.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    let squares: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
    (squares / a.len() as f32).sqrt()
}

/// Gusts cross a field with the field's wind, whichever way the scene's `velocity` blows, go on from
/// where they are when either changes, and leave out those the field holds itself.
#[test]
fn gusts_travel_with_the_wind_of_the_field() {
    let _serial = serial();
    let mut s = Swells::new();
    // Fast enough that a place sees the gusts go by more than it sees their drifts take turns.
    let (mut blows, mut velocity) = (Vec2::new(-9.0, 21.0), Vec2::new(18.0, 0.0));
    // Drifts set out within some of these.
    for lead in [5.0, 6.0, 6.0, 6.0] {
        let wind = s.field(|_| blows, velocity, f32::INFINITY);
        let old = s.after(lead, &wind, |_| blows, 0.0, false);
        (blows, velocity) = (blows.perp(), velocity + Vec2::new(-12.0, 6.0));
        let wind = s.field(|_| blows, velocity, f32::INFINITY);
        let before = s.after(0.0, &wind, |_| blows, 0.0, false);
        let jump = apart(&old, &before);
        assert!(jump < 1e-4, "the gusts jump by {jump} as the wind changes");
        velocity += Vec2::new(15.0, -9.0);
        let wind = Wind { velocity, ..wind };
        s.assert_along(&before, &wind, |_| blows);
    }
    // One whose last field is gone goes on from there too.
    let wind = s.field(|_| blows, velocity, f32::INFINITY);
    let old = s.after(0.0, &wind, |_| blows, 0.0, false);
    let bare = Wind {
        field: None,
        ..wind
    };
    let jump = apart(&old, &s.after(0.0, &bare, |_| velocity, 0.0, false));
    assert!(jump < 1e-4, "the gusts jump by {jump} as the field goes");
    for _ in 0..20 {
        let old = s.after(1.0, &bare, |_| velocity, 0.0, false);
        let now = s.after(0.02, &bare, |_| velocity, 0.02, false);
        let jump = apart(&old, &now);
        assert!(jump < 0.02, "the gusts change by {jump} in 0.02 s");
    }
    let [all, short, none] = [f32::INFINITY, 20.0, 1.0].map(|gusts| {
        let wind = s.field(|_| blows, velocity, gusts);
        let swells = s.after(0.0, &wind, |_| blows, 0.0, false);
        swells.into_iter().fold(0.0, |m: f32, s| m.max(s.abs()))
    });
    assert!(
        none < 1e-5 && short > 0.05 && short < 0.6 * all,
        "gusts swell the wind by {all}, by {short} under 20 m and by {none} under 1 m"
    );
    assert_clean();
}

/// Trees take up a gusty wind from where they are, whatever of it changes, also where it varies
/// over a few cells of a field and past the edge of one that moves on.
#[test]
fn trees_take_up_a_gusty_wind_without_a_jump() {
    let _serial = serial();
    let mut s = Swells::new();
    // Whether a field holds the wind before and after, where its far edges lie before, and how far it
    // moves in between, m. The points lie on both sides of its edges, or within them.
    let changes = [
        (false, false, 53.0, Vec2::ZERO),
        (false, true, 53.0, Vec2::ZERO),
        (true, false, 53.0, Vec2::ZERO),
        // Last: were the field to draw back again, places past its edge would read other cells.
        (true, true, 53.0, Vec2::splat(CELL)),
        (true, true, 143.0, Vec2::X * 400.0),
    ];
    for (from_field, to_field, edge, on) in changes {
        let corner = Vec2::splat(edge - SIDE as f32 * CELL);
        let wind = |s: &mut Swells, velocity: Vec2, gusts: f32, corner: Vec2, by_field: bool| {
            let crests = std::f32::consts::TAU / (4.0 * CELL);
            let blows =
                |p: Vec2| velocity * (1.0 + 0.8 * (crests * p.x).cos() * (crests * p.y).sin());
            let wind = blowing(&mut s.cells, corner, blows, velocity, gusts);
            Wind {
                field: wind.field.filter(|_| by_field),
                ..wind
            }
        };
        let calm = Wind {
            gustiness: 0.5,
            ..wind(
                &mut s,
                Vec2::new(5.0, 1.0),
                f32::INFINITY,
                corner,
                from_field,
            )
        };
        s.after(3.0, &calm, |_| Vec2::ONE, 0.0, true);
        let before = s.after(3.0, &calm, |_| Vec2::ONE, 0.0, true);
        let rough = wind(&mut s, Vec2::new(19.0, -8.0), 40.0, corner + on, to_field);
        let what = format!("by a field before: {from_field}, after: {to_field}, {on} m on");
        let jump = apart(&before, &s.after(0.0, &rough, |_| Vec2::ONE, 0.0, true));
        assert!(jump < 1e-3, "the wind in the trees jumps by {jump}, {what}");
        let after = s.after(4.0, &rough, |_| Vec2::ONE, 0.0, true);
        let most = apart(&before, &after);
        assert!(most > 1.0, "the trees feel no new wind, {what}: {most}");
    }
    assert_clean();
}

/// A dropped frame takes no part of a change of wind with it.
#[test]
fn trees_take_up_the_wind_over_a_dropped_frame() {
    let _serial = serial();
    let mut s = Swells::new();
    let [before, after] = [Vec2::new(6.0, 2.0), Vec2::new(15.0, -9.0)];
    for by_field in [false, true] {
        let calm = s.calm(before, by_field);
        for _ in 0..3 {
            s.after(20.0, &calm, |_| Vec2::X, 0.0, true);
        }
        let rough = s.calm(after, by_field);
        drop(s.frame(0.3, &rough, true));
        let felt = s.after(0.2, &rough, |_| Vec2::X, 0.0, true);
        let t = (0.3 + 0.2) / TREES_LAG;
        let expected = after.x + (before.x - after.x) * (1.0 + t) * (-t).exp();
        let off = apart(&felt, &[expected - 1.0; 256]);
        assert!(off < 1e-3, "off by {off} m/s, by a field: {by_field}");
    }
    assert_clean();
}

/// Where the wind of a field picks up along its way, gusts pick up with it.
#[test]
fn gusts_pick_up_with_the_wind_of_the_field() {
    let _serial = serial();
    let mut s = Swells::new();
    let blows = |p: Vec2| Vec2::new(14.0 + 0.07 * p.x, 1.0);
    let wind = s.field(blows, Vec2::ZERO, f32::INFINITY);
    // Past the first turns of the drifts, then through all of them.
    for k in 0..4 {
        for _ in 0..if k == 0 { 256 } else { 64 } {
            s.after(1.0 / 16.0, &wind, blows, 0.0, false);
        }
        let before = s.after(0.0, &wind, blows, 0.0, false);
        s.assert_along(&before, &wind, blows);
    }
    assert_clean();
}

/// Gusts blow on over a field at about one strength, though the drifts that take turns in them may
/// cancel each other out.
#[test]
fn gusts_keep_their_strength_over_a_field() {
    let _serial = serial();
    let mut s = Swells::new();
    let blows = Vec2::new(5.54, 2.3);
    let wind = s.field(|_| blows, Vec2::ZERO, f32::INFINITY);
    s.after(16.0, &wind, |_| blows, 0.0, false);
    let strengths: Vec<f32> = (0..32)
        .map(|_| {
            let swells = s.after(0.5, &wind, |_| blows, 0.0, false);
            apart(&swells, &vec![0.0; swells.len()])
        })
        .collect();
    let [least, most] =
        [f32::min, f32::max].map(|of| strengths.iter().copied().reduce(of).unwrap());
    assert!(
        least > 0.5 * most && most > 0.1,
        "the gusts swell the wind by {least} to {most}"
    );
    assert_clean();
}

/// What trails the gusts feels them as a critically damped spring that they push does, stepped along
/// with them, with and without a field.
#[test]
fn trees_trail_gusts_as_a_spring() {
    let _serial = serial();
    let mut s = Swells::new();
    let velocity = Vec2::new(5.0, 6.0);
    let everywhere = Wind {
        velocity,
        gustiness: 1.0,
        field: None,
    };
    for wind in [everywhere, s.field(|_| velocity, velocity, f32::INFINITY)] {
        let mut push = s.after(0.0, &wind, |_| velocity, 0.0, false);
        let mut springs = vec![[0.0f32; 2]; push.len()];
        // The springs forget how they started within 10 lags.
        let (steps, delta) = (320, 1.0 / 64.0);
        for _ in 0..steps {
            let now = s.after(delta, &wind, |_| velocity, 0.0, false);
            for ([x, v], (was, now)) in springs.iter_mut().zip(push.iter().zip(&now)) {
                // Exactly, for a push that holds through the step.
                let push = 0.5 * (was + now);
                let decay = (-delta / TREES_LAG).exp();
                let drift = *v + (*x - push) / TREES_LAG;
                *x = push + (*x - push + drift * delta) * decay;
                *v = (*v - drift * delta / TREES_LAG) * decay;
            }
            push = now;
        }
        let sprung: Vec<f32> = springs.iter().map(|s| s[0]).collect();
        let trailed = s.after(0.0, &wind, |_| velocity, 0.0, true);
        let [off, moved] = [apart(&trailed, &sprung), apart(&trailed, &push)];
        assert!(
            off < 0.005 && moved > 0.1,
            "{off} off the springs, which stand {moved} from the gusts that push them"
        );
    }
    assert_clean();
}

/// In a wind, a tree comes to rest by the end of its animation range, without a jump on the way:
/// past it the tree stands as it was cooked.
#[test]
fn a_swaying_tree_comes_to_rest_by_the_end_of_its_animation_range() {
    let _serial = serial();
    let mut w = World::with_pack(&renderer_desc(), forest_pack());
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let range = 30.0;
    let wind = Vec2::new(23.0, 0.0);
    let t = place_tree(&mut w, range, &steady(wind));
    let m = model_record(&w, w.model("tree"));
    let [lo, hi] = [m.bounds_min, m.bounds_max].map(Vec3::from);
    // The center of the tree's box, and where the focus is `share` of its range from the sphere
    // around it.
    let center = 0.5 * (lo + hi);
    let at =
        |share: f32| (center + Vec3::Z * (0.5 * (hi - lo).length() + share * range)).as_dvec3();
    let steps = 40;
    let mut last: Option<Vec<Vec3>> = None;
    let mut lean = 0.0f32;
    for k in 0..=steps {
        let share = 0.4 + 0.65 * k as f32 / steps as f32;
        let (_, state, _, poses) = sway_frame(&mut w, &t, k + 1, at(share), wind);
        assert!(
            state.rt_flags & RT_ANIMATED != 0,
            "the tree takes its pose at {share} of its range: flags {:#x}",
            state.rt_flags
        );
        let moved = t.moved(&poses);
        let most = moved.iter().map(|d| d.length()).fold(0.0, f32::max);
        if k == 0 {
            lean = most;
            assert!(lean > 0.05, "the tree leans {lean} m");
        }
        if let Some(l) = &last {
            let jump = (moved.iter().zip(l)).map(|(a, b)| (*a - *b).length());
            let jump = jump.fold(0.0, f32::max);
            assert!(
                jump < 0.2 * lean,
                "a part jumps {jump} m at {share} of the range, where the tree leans {lean} m"
            );
        }
        if share >= 1.0 {
            assert!(
                most < 1e-5,
                "a part is {most} m off at {share} of the range"
            );
        }
        last = Some(moved);
    }
    assert_clean();
}

/// A body beside the joint where a branch meets its twig, with no wind, turns both about the
/// horizontal axis across its push, so the leaves above them lean
/// away from the body, and leaves the far side of the tree still.
#[test]
fn a_body_beside_a_branch_turns_it_across_its_push_and_leaves_the_far_side_still() {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let t = place_tree(&mut w, 1e4, &Wind::default());
    // The first branch runs along +x to its twig, whose shaft runs on along +x. The body stands
    // beside the twig's pivot, where both shafts meet, and pushes them along +z; the focus is
    // there too, so the copy holds its whole skeleton.
    let twig = Vec3::new(TWIG_REACH, 1.5, 0.0);
    let body = twig - Vec3::Z * 0.4;
    let leaf = (t.animated..t.centers.len())
        .min_by(|&a, &b| {
            t.centers[a]
                .distance(twig)
                .total_cmp(&t.centers[b].distance(twig))
        })
        .unwrap();
    let mut wake = Wake::default();
    wake.center_below = 0.0;
    let mut frame = (Vec::new(), 0u8, 0u32);
    for k in 1..=4 {
        wake.update(body.as_dvec3(), 1.0 / 60.0);
        let (_, state, level, poses) = wake_frame(
            &mut w,
            &t,
            k,
            body.as_dvec3(),
            &Wind::default(),
            Some(&wake),
        );
        frame = (poses, state.chain_step, level);
    }
    let (poses, step, level) = frame;
    // Pushed along +z, both turn about up x +z = +x, through their pivots on one line.
    let (axis, angle) = Quat::from_mat3(&poses[leaf].matrix3).to_axis_angle();
    assert!(
        angle > 0.01 && axis.x > 0.99,
        "leaf part {leaf} turns {angle} about {axis}; step {step:#x}, part level {level:#x}"
    );
    let top = twig + Vec3::Y * 0.3;
    let moved = poses[leaf].transform_point3(top);
    assert!(
        moved.distance(body) > top.distance(body) + 0.005,
        "the top of leaf part {leaf} moves from {top} to {moved}, not away from the body at {body}"
    );
    for k in t.animated..t.centers.len() {
        if t.centers[k].x < 0.0 {
            assert!(
                poses[k].abs_diff_eq(Affine3::IDENTITY, 1e-6),
                "part {k} on the far side moves: {:?}",
                poses[k]
            );
        }
    }
    assert_clean();
}

/// m per pixel past which each farther step of the tree stands in.
fn tree_switches() -> [f32; 2] {
    let a = Archive::from_memory(Arc::clone(forest_pack())).unwrap();
    ["tree/cards/mesh", "tree/proxy/mesh"].map(|name| {
        let e = a.find(AssetId::from_name(name)).unwrap();
        let m = MeshInfo::parse(&blob(&a, e, 0)).unwrap();
        let motion = m.motion_levels.first().map_or(0.0, |l| l.error);
        m.levels[0].error.max(motion / MOTION_PIXELS)
    })
}

/// A pixel chain's copy behind the camera leaves the step it took before any view was drawn, by
/// which none is out of view, for the step of a copy out of view.
#[test]
fn a_copy_behind_the_camera_leaves_the_step_of_the_first_frame() {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let t = place_tree(&mut w, 1e4, &steady(Vec2::ZERO));
    let m = model_record(&w, w.model("tree"));
    // As far off as the tree itself is traced in view, and its next step out of view.
    let [next, last] = tree_switches();
    let away = f64::from((next * last).sqrt() / 8.0 * PIXELS_PER_RADIAN);
    let eye = DVec3::new(0.0, 2.0, f64::from(m.bounds_max[2]) + away);
    let mut step = |target: DVec3, frame: u32| {
        let shot = Shot::at(eye, target, frame);
        let copies = t.placed.ranges[0];
        let g = shoot_computed(
            &mut w,
            &t.placed,
            &shot,
            |_| {},
            |c| t.sway(c, &[t.others, copies], None),
        );
        let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
        let states: Vec<SlotStateGpu> = read_buffer(root.slot_state, u64::from(t.placed.count));
        states[copies.first as usize].chain_step & 3
    };
    let behind = eye + DVec3::Z;
    let steps = [1, 2, 3].map(|frame| step(behind, frame));
    assert_eq!([steps[0], steps[2]], [0, 1], "{steps:?}");
    assert_clean();
}

/// A pixel chain's copy takes each farther step as soon as that step's cooked error, its
/// geometry over a pixel or its lost swing over the motion budget, spans no more than the
/// copy's nearest point does per pixel at the focus, and switches without a fade.
#[test]
fn a_pixel_chain_takes_each_step_where_its_cooked_error_fits_the_pixel_budgets() {
    let _serial = serial();
    let pack = forest_pack();
    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let t = place_tree(&mut w, 1e4, &steady(Vec2::ZERO));
    let switches = tree_switches();
    assert!(switches[0] < switches[1], "{switches:?}");
    let (mut frame, mut z) = (0, 4.0f64);
    let mut taken = BTreeSet::new();
    while z < 1e4 {
        frame += 1;
        z *= 1.03;
        let at = DVec3::new(0.0, 2.0, z);
        let (root, state, _, _) = sway_frame(&mut w, &t, frame, at, Vec2::ZERO);
        let m = model_record(&w, w.model("tree"));
        let lo = Vec3::from(m.bounds_min);
        let hi = Vec3::from(m.bounds_max);
        let center = ((lo + hi) * 0.5).as_dvec3();
        let half = ((hi - lo) * 0.5).as_dvec3();
        let gap = ((at - center).abs() - half).max(DVec3::ZERO).length();
        let reach = gap as f32 / (PIXELS_PER_RADIAN * root.part_throttle);
        assert_eq!(state.fade, 0, "frame {frame}: a pixel chain fades");
        if switches.iter().any(|&s| (reach / s - 1.0).abs() < 0.03) {
            continue;
        }
        let want = switches.iter().take_while(|&&s| reach >= s).count() as u8;
        let step = state.chain_step & 3;
        assert_eq!(
            step, want,
            "frame {frame}: {reach} m per pixel, {switches:?}"
        );
        taken.insert(step);
    }
    assert_eq!(taken.len(), 3, "steps taken {taken:?}");
    assert_clean();
}

/// A foliage model of a trunk where `trunk` gives its material and copies of one sprig, 200
/// tilted leaflets of 5 cm in a ball of 10 cm, a copy per entry of `scales` scaled by it, its
/// leaves of `leaf`.
fn sprigged(name: &str, scales: &[f64], trunk: Option<Material>, leaf: Material) -> AssetSpec {
    use orr_math::DQuat;
    let mut m = MeshInput::default();
    let mut of = Vec::new();
    let mut push = |m: &mut MeshInput, p: Vec3, n: Vec3, uv: Vec2, copy: u32| {
        m.positions.push(p);
        m.normals.push(n);
        m.uvs.get_or_insert_default().push(uv);
        of.push(copy);
    };
    if trunk.is_some() {
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            let p = Vec3::new(0.2 * (u - 0.5), 2.0 * v, 0.0);
            push(&mut m, p, Vec3::Z, Vec2::new(u, v), MeshCopies::NONE);
        }
        m.indices.extend([0, 1, 2, 0, 2, 3]);
        m.sections.push(Span { first: 0, count: 6 });
    }
    let first = m.indices.len() as u32;
    let l = Leaflets::new(200, 0.1);
    let mut placements = Vec::new();
    for (k, &s) in scales.iter().enumerate() {
        let turn = DQuat::from_rotation_y(0.7 * k as f64) * DQuat::from_rotation_x(0.3);
        let at = DVec3::new(0.0, 1.0 + 0.04 * k as f64, 0.0) + turn * DVec3::X * 0.5;
        let placement = DAffine3::from_scale_rotation_translation(DVec3::splat(s), turn, at);
        let base = m.positions.len() as u32;
        let n = (turn * DVec3::Z).as_vec3();
        for (p, uv) in l.positions.iter().zip(&l.uvs) {
            let p = placement.transform_point3(p.as_dvec3()).as_vec3();
            push(&mut m, p, n, *uv, k as u32);
        }
        m.indices.extend(l.indices.iter().map(|i| base + i));
        placements.push(placement);
    }
    m.sections.push(Span {
        first,
        count: m.indices.len() as u32 - first,
    });
    let n = m.positions.len();
    m.parts = Some(MeshParts {
        values: vec![0; n],
        count: 1,
        copies: Some(MeshCopies {
            of,
            sources: vec![0; scales.len()],
            placements,
        }),
        ..Default::default()
    });
    AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh: m,
            materials: trunk.into_iter().chain([leaf]).collect(),
            settings: MeshSettings {
                lod: LodMode::Discrete {
                    errors: vec![0.002, 0.008],
                },
                foliage: Some(FoliageSettings {
                    cards_error: Some(0.03),
                    ..FoliageSettings::default()
                }),
                ..MeshSettings::default()
            },
        },
    }
}

/// The leaf colors of the two sprigged models of [`family_pack`].
const FAMILY_LEAVES: [[f32; 3]; 2] = [[0.7, 0.15, 0.1], [0.1, 0.3, 0.8]];

/// A pack of two sprigged models, a family whose cards models name one stored card set, each
/// showing its leaves in a color of its own.
fn family_pack() -> &'static Arc<[u8]> {
    static PACK: OnceLock<Arc<[u8]>> = OnceLock::new();
    PACK.get_or_init(|| {
        let leaf = |c: [f32; 3]| Material {
            base_color: rec2020(c),
            double_sided: 1,
            ..Material::default()
        };
        let small: Vec<f64> = (0..24).map(|k| 0.6 + 0.3 * f64::from(k) / 23.0).collect();
        let large: Vec<f64> = (0..24).map(|k| 1.0 + 0.5 * f64::from(k) / 23.0).collect();
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![
                    sprigged(
                        "d",
                        &small,
                        Some(Material::default()),
                        leaf(FAMILY_LEAVES[0]),
                    ),
                    sprigged(
                        "e",
                        &large,
                        Some(Material::default()),
                        leaf(FAMILY_LEAVES[1]),
                    ),
                ],
            )],
        };
        orr_cook::cook(&manifest, &Default::default())
            .unwrap()
            .memory
            .remove(0)
    })
}

/// Copies of two family members' cards models, which name one stored card set, trace their
/// cards where the raster draws them, and each shows its cards in its own model's materials in
/// both.
#[test]
fn family_members_trace_their_shared_cards_where_the_raster_draws_them_in_their_own_materials() {
    let _serial = serial();
    let pack = family_pack();
    let a = Archive::from_memory(Arc::clone(pack)).unwrap();
    let sets = |name: &str| -> Vec<AssetId> {
        let info = MeshInfo::parse(&blob(&a, a.find(AssetId::from_name(name)).unwrap(), 0));
        info.unwrap().card_sets.iter().map(|r| r.set).collect()
    };
    let (d, e) = (sets("d/cards/mesh"), sets("e/cards/mesh"));
    assert!(
        d.iter().any(|s| e.contains(s)),
        "one shared set: {d:?} {e:?}"
    );

    let mut w = World::with_pack(&renderer_desc(), pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let items = [
        Item {
            model: "d/cards",
            linear: Mat3::IDENTITY,
            at: Vec3::new(-0.8, 0.0, 0.0),
        },
        Item {
            model: "e/cards",
            linear: Mat3::IDENTITY,
            at: Vec3::new(0.8, 0.0, 0.0),
        },
    ];
    let meshes = [
        CpuMesh::of_pack(pack, "d/cards"),
        CpuMesh::of_pack(pack, "e/cards"),
    ];
    let card = |m: &CpuMesh, cluster: u32| {
        let p = m.firsts.partition_point(|&f| f <= cluster) - 1;
        let view = PageView::new(&m.pages[p], &m.header).unwrap();
        view.cluster(cluster - m.firsts[p]).flags & Cluster::CARDS != 0
    };
    let placed = place(&mut w, &items);
    let (eye, target) = (DVec3::new(0.0, 1.5, 3.0), DVec3::new(0.0, 1.45, 0.0));
    let g = shoot(&mut w, &placed, &Shot::at(eye, target, 1));
    let traced = rays(&g.view, &trace::MODULE, "pixels", 0);
    let (matched, covered) = parity(&g, &traced, 1e-4);
    let seen = rays(&g.view, &trace::MODULE, "same_point", 0).seen;
    let colors = FAMILY_LEAVES.map(|c| Vec3::from(rec2020(c)));
    let copy = |k: usize| placed.ranges[k].first + 1;
    // Per copy: card pixels drawn, those a camera ray meets on the same card triangle, and
    // those whose color is the other model's.
    let mut counts = [[0usize; 3]; 2];
    for (i, s) in seen.iter().enumerate() {
        let Some(k) = (0..2).find(|&k| g.ids[i] == copy(k)) else {
            continue;
        };
        if s.hit & 1 == 0 || !card(&meshes[k], s.cluster) {
            continue;
        }
        counts[k][0] += 1;
        let near = |c: [f32; 3]| (Vec3::from(c) - colors[k]).length() < 0.02;
        counts[k][2] += usize::from(!near(s.base_color[0]));
        if s.hit & 2 != 0 && s.triangle[1] == s.triangle[0] {
            counts[k][1] += 1;
            counts[k][2] += usize::from(!near(s.base_color[1]));
        }
    }
    let total = traced.traced.len();
    assert!(
        matched as f64 >= 0.999 * total as f64,
        "{matched} of {total} pixels agree, {covered} covered"
    );
    for (k, [drawn, met, other]) in counts.into_iter().enumerate() {
        assert!(drawn > 200, "copy {k}: {drawn} card pixels");
        assert!(
            met as f64 >= 0.99 * drawn as f64,
            "copy {k}: {met} of {drawn} card pixels traced on their card"
        );
        assert_eq!(other, 0, "copy {k}: card pixels not in its own leaf color");
    }
    assert_clean();
}

/// Once most of a scene's copies that hold runs leave ray tracing, its PTLAS shrinks to the runs
/// left and stays that size: frames still in flight when it does count what the larger pool held.
#[test]
fn a_part_pool_shrinks_once_when_copies_leave() {
    let _serial = serial();
    let leaf = Material {
        base_color: rec2020(FAMILY_LEAVES[1]),
        double_sided: 1,
        ..Material::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![sprigged("sprigged", &[1.0; 24], None, leaf)],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let mut w = World::with_pack(&renderer_desc(), &pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let model = w.model("sprigged");
    let placed = place_models_in(&mut w, &SceneDesc::default(), &[model; 16]);
    let list = [placed.scene];
    let mut frame = 1;
    // Leaves the frame in flight, so later ones record before its figures are read.
    let mut step = |w: &mut World, leaving: &[InstanceRange]| {
        let mut f = w
            .scenes
            .begin_frame(&FrameDesc {
                time: time(frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        frame += 1;
        f.add_focus(list[0], focus(DVec3::ZERO)).unwrap();
        let mut s = f.scene(list[0]).unwrap();
        let rows = s.transforms(placed.group, 0, placed.count).unwrap();
        for (k, row) in rows.iter_mut().enumerate() {
            *row = Affine3::from_translation(Vec3::X * 1.6 * k as f32).into();
        }
        for &r in leaving {
            s.set_instance_flags(r, InstanceFlags(0));
        }
        drop(s);
        f.update_scenes(&mut |_| {}).unwrap();
        f.end(&[]).unwrap();
        w.scenes.stats().rt
    };
    let start = Instant::now();
    let full = loop {
        assert!(start.elapsed() < 6 * tests::gpu::patience(), "runs refused");
        let rt = step(&mut w, &[]);
        if rt.parts > 0 && rt.parts_refused == 0 {
            break rt;
        }
    };
    step(&mut w, &placed.ranges[1..]);
    let bytes: Vec<u64> = (0..200).map(|_| step(&mut w, &[]).bytes).collect();
    assert!(bytes[199] < full.bytes, "{full:?}, then {bytes:?}");
    assert!(
        bytes.is_sorted_by(|a, b| a >= b),
        "{full:?}, then {bytes:?}"
    );
    assert_clean();
}

/// Pool instances that runs of one size held take runs of another, larger or smaller, though the
/// pool has room for no more.
#[test]
fn runs_of_another_size_take_the_room_runs_leave() {
    const SMALL: usize = 8;
    const LARGE: usize = 24;
    const COPIES: usize = 12;
    /// Frames the pool takes at most to pass from the runs of some copies to those of others.
    const SETTLE: u32 = 32;
    let _serial = serial();
    let leaf = Material::default;
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                sprigged("small", &[1.0; SMALL], None, leaf()),
                sprigged("large", &[1.0; LARGE], None, leaf()),
            ],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let mut w = World::with_pack(&renderer_desc(), &pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let small = COPIES * LARGE / SMALL;
    let mut models = vec![w.model("small"); small];
    models.extend([w.model("large"); COPIES]);
    let desc = SceneDesc {
        part_instances: Some((COPIES * LARGE) as u32),
        ..SceneDesc::default()
    };
    let placed = place_models_in(&mut w, &desc, &models);
    let mut frame = 0;
    for shown in [0..small, small..models.len(), 0..small] {
        let (start, first) = (Instant::now(), frame);
        loop {
            frame += 1;
            let eye = DVec3::new(0.0, 1.5, 3.0);
            let mut shot = Shot::at(eye, DVec3::new(0.0, 1.45, 0.0), frame);
            shot.focus = Some(DVec3::ZERO);
            shot.moved = (0..placed.count).map(|k| (k, Affine3::IDENTITY)).collect();
            shoot_with(&mut w, &placed, &shot, |s| {
                for (k, &r) in placed.ranges.iter().enumerate() {
                    let flags = if shown.contains(&k) {
                        InstanceFlags::RASTER | InstanceFlags::RAY
                    } else {
                        InstanceFlags(0)
                    };
                    s.set_instance_flags(r, flags);
                }
            });
            let rt = last_rt(&mut w, frame);
            if rt.parts as usize == COPIES * LARGE && rt.parts_refused == 0 {
                break;
            }
            assert!(
                if first == 0 {
                    start.elapsed() < tests::gpu::load_patience()
                } else {
                    frame - first < SETTLE
                },
                "copies {shown:?}: {rt:?}"
            );
        }
    }
    assert_clean();
}

/// Where a few of a scene's many copies take runs, all in one leaf of the zone grid, the PTLAS of its
/// first frame has room for them, and for a few copies more.
#[test]
fn the_first_runs_of_many_copies_need_no_second_ptlas() {
    const ELEMENTS: usize = 24;
    const SHOWN: usize = 48;
    /// Within the slots the PTLAS has ahead.
    const MORE: u32 = 32;
    /// Frames until the CPU has read what those before took.
    const READ: usize = 4;
    let _serial = serial();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![sprigged(
                "sprigged",
                &[1.0; ELEMENTS],
                None,
                Material::default(),
            )],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let mut w = World::with_pack(&renderer_desc(), &pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let model = w.model("sprigged");
    let placed = place_models_in(
        &mut w,
        &SceneDesc::default(),
        &[model; SHOWN * 2 * ELEMENTS],
    );
    let mut bytes = BTreeSet::new();
    let mut held = 0;
    let start = Instant::now();
    for frame in 1.. {
        assert!(start.elapsed() < tests::gpu::load_patience(), "no run held");
        let mut shot = Shot::at(DVec3::new(0.0, 1.5, 3.0), DVec3::new(0.0, 1.45, 0.0), frame);
        shot.focus = Some(DVec3::ZERO);
        shot.moved = (0..placed.count).map(|k| (k, Affine3::IDENTITY)).collect();
        shoot_with(&mut w, &placed, &shot, |s| {
            for &r in &placed.ranges[SHOWN..] {
                s.set_instance_flags(r, InstanceFlags(0));
            }
        });
        let rt = last_rt(&mut w, frame);
        assert_eq!(rt.parts_refused, 0, "{rt:?}");
        bytes.insert(rt.bytes);
        held += usize::from(rt.parts as usize >= SHOWN * ELEMENTS);
        if held > READ {
            break;
        }
    }
    assert_eq!(bytes.len(), 1, "PTLASes of {bytes:?} bytes");
    let partitions = || {
        let labels = device().memory_breakdown().labels;
        labels
            .iter()
            .find(|l| &*l.label == "zone partition table")
            .map(|l| l.bytes)
    };
    let before = partitions();
    for frame in 0..READ as u32 + 2 {
        let mut shot = Shot::at(
            DVec3::new(0.0, 1.5, 3.0),
            DVec3::new(0.0, 1.45, 0.0),
            1000 + frame,
        );
        shot.focus = Some(DVec3::ZERO);
        shoot_with(&mut w, &placed, &shot, |s| {
            if frame == 0 {
                s.add_instances(&InstancesDesc {
                    model,
                    copies: MORE,
                    transforms: placed.group,
                    first: 0,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RAY,
                    rt_range: 1000.0,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .unwrap();
            }
        });
    }
    assert_eq!(partitions(), before, "partitions for {MORE} copies more");
    assert_clean();
}

/// Copies that hold runs trace the same surfaces in the frame that takes them all outside the zone
/// grid as in their zone partitions before, and are back in zone partitions once a grid holds them.
#[test]
fn copies_moved_outside_the_zone_grid_trace_from_the_spill_partition() {
    const SIDE: u32 = 10;
    const ELEMENTS: usize = 24;
    // m: past the grid, and exact beside the copies' places.
    const AWAY: f32 = 64.0;
    let _serial = serial();
    let leaf = Material {
        base_color: rec2020(FAMILY_LEAVES[1]),
        double_sided: 1,
        ..Material::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![sprigged("sprigged", &[1.0; ELEMENTS], None, leaf)],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let mut w = World::with_pack(&renderer_desc(), &pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let models = [w.model("sprigged"); (SIDE * SIDE) as usize];
    let placed = place_models_in(&mut w, &SceneDesc::default(), &models);
    let instances = placed.count * (1 + ELEMENTS as u32);
    let shot = |frame: u32, away: f32| {
        let at = |x: f32, y: f32, z: f32| Vec3::new(x + away, y, z);
        let (eye, target) = (at(5.0, 2.5, 12.0), at(5.0, 1.5, 5.0));
        let mut shot = Shot::at(eye.as_dvec3(), target.as_dvec3(), frame);
        shot.moved = (0..placed.count)
            .map(|k| {
                let (x, z) = ((k % SIDE) as f32, (k / SIDE) as f32);
                let at = at(0.875 * x + 1.0, 0.0, 0.875 * z + 1.0);
                (k, Affine3::from_translation(at))
            })
            .collect();
        shot
    };
    let mut frame = 1;
    let mut settled = |w: &mut World, away: f32| {
        let start = Instant::now();
        loop {
            assert!(
                start.elapsed() < 6 * tests::gpu::patience(),
                "never settled"
            );
            let g = shoot(w, &placed, &shot(frame, away));
            let rt = last_rt(w, frame);
            frame += 1;
            if rt.parts_refused == 0 && rt.zone_spilled == 0 {
                return (rays(&g.view, &trace::MODULE, "pixels", 0).traced, frame);
            }
        }
    };
    let (before, next) = settled(&mut w, 0.0);
    let g = shoot(&mut w, &placed, &shot(next, AWAY));
    let moved = rays(&g.view, &trace::MODULE, "pixels", 0).traced;
    let rt = last_rt(&mut w, next);
    assert_eq!((rt.zone_partitions, rt.dropped), (0, 0), "{rt:?}");
    assert!(rt.zone_spilled >= instances, "{rt:?}");
    let covered = before.iter().filter(|h| h.instance != 0).count();
    assert!(covered > before.len() / 10, "{covered} pixels");
    let (other, outline) = moved_hits(&before, &moved);
    assert!(
        other - outline <= covered / 1000,
        "{other} of {covered} pixels hit other surfaces, {outline} of them at an edge"
    );
    settled(&mut w, AWAY);
    assert_clean();
}

/// With room in the part pool for the run of one of two copies whose mesh places elements, in a
/// scene that sets no chain, the other traces the model that stands in for its own: rays, their
/// hits and the emissive list find what they find of a copy of that model placed there. It traces
/// its own mesh once the pool has room.
#[test]
fn a_foliage_copy_refused_its_run_traces_its_stand_in_until_the_pool_has_room() {
    const COPIES: usize = 24;
    let _serial = serial();
    let leaf = Material {
        base_color: rec2020(FAMILY_LEAVES[1]),
        double_sided: 1,
        ..Material::default()
    };
    let trunk = Material {
        emission_color: [1.0; 3],
        emission_luminance: 50.0,
        ..Material::default()
    };
    let scales = [1.0; COPIES];
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![sprigged("sprigged", &scales, Some(trunk), leaf)],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let mut w = World::with_pack(&renderer_desc(), &pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let (model, cards) = (w.model("sprigged"), w.model("sprigged/cards"));
    let capped = SceneDesc {
        part_instances: Some(COPIES as u32 + COPIES as u32 / 2),
        ..SceneDesc::default()
    };
    let refused = place_models_in(&mut w, &capped, &[model, model]);
    let shown = place_models_in(&mut w, &SceneDesc::default(), &[model, cards]);
    let shot = |frame: u32| {
        let mut shot = Shot::at(DVec3::new(0.0, 1.5, 3.0), DVec3::new(0.0, 1.45, 0.0), frame);
        shot.focus = Some(DVec3::new(-0.8, 1.5, 0.0));
        let at = |k: u32| Affine3::from_translation(Vec3::X * (1.6 * k as f32 - 0.8));
        shot.moved = (0..2).map(|k| (k, at(k))).collect();
        shot
    };
    let held = |g: &Frame, placed: &Placed| {
        let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
        let states: Vec<SlotStateGpu> = read_buffer(root.slot_state, u64::from(placed.count));
        let entries: Vec<EmissiveGpu> =
            read_buffer(root.emissive, u64::from(root.emissive_capacity));
        let models = [0, 1].map(|k: usize| states[placed.ranges[k].first as usize].rt_model);
        let slot = placed.ranges[1].first;
        let lit: Vec<_> = (entries.iter())
            .filter(|e| e.kind != 0 && e.source == slot && e.cluster_count != 0)
            .map(|e| (e.rank, e.set, e.cluster_count, e.power, e.area))
            .collect();
        (models, lit)
    };
    // What a camera ray finds of the second copy, per pixel.
    let hits = |g: &Frame, placed: &Placed| -> Vec<Option<trace::Traced>> {
        let id = placed.ranges[1].first + 1;
        (rays(&g.view, &trace::MODULE, "pixels", 1).traced.iter())
            .map(|t| (t.instance == id).then_some(*t))
            .collect()
    };
    let start = Instant::now();
    let mut frame = 1;
    // Each copy traces from the first frame on, whether the pool holds its run or not.
    let compared = loop {
        assert!(start.elapsed() < tests::gpu::load_patience(), "no run held");
        let g = shoot(&mut w, &refused, &shot(frame));
        let rt = last_rt(&mut w, frame);
        frame += 1;
        let (models, lit) = held(&g, &refused);
        let found = hits(&g, &refused);
        assert_eq!(models[1], cards.0, "frame {frame}: {rt:?}");
        if rt.parts > 0 {
            assert_eq!(models[0], model.0, "the nearer copy holds its run");
            break (found, lit);
        }
        assert_eq!(models[0], cards.0, "frame {frame}: {rt:?}");
    };
    let mut other = 1;
    until_runs_held(&mut w, &mut other, |w, frame| {
        shoot(w, &shown, &shot(frame));
    });
    let g = shoot(&mut w, &shown, &shot(other));
    let (models, lit) = held(&g, &shown);
    assert_eq!(models, [model.0, cards.0]);
    let found = hits(&g, &shown);
    assert_eq!(compared.1, lit, "the emissive entries");
    assert!(!lit.is_empty(), "the trunk emits");
    let covered = found.iter().flatten().count();
    assert!(covered > 500, "{covered} pixels");
    // The two scenes' instances lie relative to other anchors, so a ray along an edge can meet
    // the triangle on its other side.
    let alike = |a: &trace::Traced, b: &trace::Traced| {
        let near = |a: [f32; 3], b: [f32; 3]| Vec3::from(a).distance(Vec3::from(b)) < 1e-3;
        (a.cluster, a.primitive, a.material) == (b.cluster, b.primitive, b.material)
            && near(a.position, b.position)
            && near(a.normal, b.normal)
            && near(a.base_color, b.base_color)
            && Vec2::from(a.uv).distance(Vec2::from(b.uv)) < 1e-3
    };
    let same = (compared.0.iter().zip(&found))
        .filter(|(a, b)| matches!((a, b), (Some(a), Some(b)) if alike(a, b)))
        .count();
    let leaves = (found.iter().flatten())
        .filter(|t| Vec3::from(t.base_color).distance(rec2020(FAMILY_LEAVES[1]).into()) < 1e-3)
        .count();
    assert!(leaves > 200, "{leaves} pixels show leaves");
    assert!(
        same as f64 >= 0.99 * covered as f64,
        "{same} of {covered} pixels show the stand-in's hit"
    );

    // No ray meets the first copy any more, and its run goes with it.
    let first = refused.ranges[0];
    shoot_with(&mut w, &refused, &shot(frame), |s| {
        s.set_instance_flags(first, InstanceFlags(0));
    });
    frame += 1;
    until_runs_held(&mut w, &mut frame, |w, frame| {
        shoot(w, &refused, &shot(frame));
    });
    let g = shoot(&mut w, &refused, &shot(frame));
    assert_eq!(held(&g, &refused).0[1], model.0, "it traces its own mesh");
    let r = rays(&g.view, &trace::MODULE, "pixels", 0);
    let id = refused.ranges[1].first + 1;
    let drawn = (0..g.ids.len()).filter(|&i| g.ids[i] == id);
    let (mut met, mut total) = (0, 0);
    for i in drawn {
        let (t, z) = (&r.traced[i], g.depth[i]);
        total += 1;
        met += usize::from(t.instance == id && (t.depth - z).abs() <= 1e-4 * z);
    }
    assert!(
        total > 500 && met as f64 >= 0.99 * f64::from(total),
        "{met} of {total} pixels trace where the raster draws them"
    );
    assert_clean();
}

/// A foliage mesh all of whose triangles its elements hold has no cluster of its own: a copy
/// traces its elements where the raster draws them, and its stand-in where the pool has no room.
#[test]
fn a_foliage_mesh_of_elements_alone_traces_where_the_raster_draws_it() {
    let _serial = serial();
    let leaf = Material {
        double_sided: 1,
        ..Material::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![sprigged("sprigs", &[1.0; 24], None, leaf)],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let a = Archive::from_memory(Arc::clone(&pack)).unwrap();
    let mesh = a.find(AssetId::from_name("sprigs/mesh")).unwrap();
    let info = MeshInfo::parse(&blob(&a, mesh, 0)).unwrap();
    assert!(info.pages.is_empty(), "no cluster of its own");
    let mut w = World::with_pack(&renderer_desc(), &pack);
    load_meshes(&mut w.scenes, w.mount, empty_frame);
    let (model, cards) = (w.model("sprigs"), w.model("sprigs/cards"));
    let none = SceneDesc {
        part_instances: Some(1),
        ..SceneDesc::default()
    };
    let shot = |frame: u32| {
        let mut shot = Shot::at(DVec3::new(0.0, 1.5, 3.0), DVec3::new(0.0, 1.45, 0.0), frame);
        shot.moved = vec![(0, Affine3::IDENTITY)];
        shot
    };
    for (desc, traced) in [(SceneDesc::default(), model), (none, cards)] {
        let placed = place_models_in(&mut w, &desc, &[model]);
        let mut frame = 1;
        if traced == model {
            until_runs_held(&mut w, &mut frame, |w, frame| {
                shoot(w, &placed, &shot(frame));
            });
        }
        let g = shoot(&mut w, &placed, &shot(frame));
        let root: SceneRoot = read_buffer(g.view.scene, 1)[0];
        let states: Vec<SlotStateGpu> = read_buffer(root.slot_state, u64::from(placed.count));
        let first = placed.ranges[0].first;
        assert_eq!(states[first as usize].rt_model, traced.0);
        let r = rays(&g.view, &trace::MODULE, "pixels", 0);
        let drawn = g.ids.iter().filter(|&&i| i == first + 1).count();
        let met = r.traced.iter().filter(|t| t.instance == first + 1).count();
        assert!(drawn > 500 && met > 500, "{drawn} drawn, {met} traced");
        if traced == model {
            let (matched, _) = parity(&g, &r, 1e-4);
            let total = r.traced.len();
            assert!(
                matched as f64 >= 0.99 * total as f64,
                "{matched} of {total} pixels agree"
            );
        }
    }
    assert_clean();
}
