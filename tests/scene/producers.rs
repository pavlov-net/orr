//! Producer entries in raster and ray tracing: a grass field whose cluster count changes
//! every frame against a CPU caster of the same blades, the producer words a linked surface
//! reads at primary and secondary hits, capacity and drops in `FrameStats`, particle
//! entries, drawn only at the transparency point and traced under the particle mask, a
//! drawn entry, whose blades an opaque hook's mesh stage draws and the resolve derives again,
//! and tessellated entries: a plane of patches with a uv seam diced at mixed rates against a CPU
//! reference of the pattern table, closed in raster and rays once displaced, with normals
//! of its displaced field, displaced by a material texture, and a rate that steps down
//! near capacity; and subdivision copies: closed cages with creases, a corner, n-gons and
//! extraordinary points diced at mixed rates onto a CPU limit surface, closed bit for bit,
//! rippled along the limit normal, agreeing in raster and rays, and a skinned cage posed
//! before it dices with last frame's pose for motion; and strand entries, whose ribbons
//! resolve where traced swept spheres or tubes are hit and whose swept-sphere shadows match
//! their tubes', and those that grooms fill, at rest and posed.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use orr_cook::{
    ArchiveSpec, AssetSpec, CageColor, CageInput, CageUv, CageValues, Corner, Crease, FaceVarying,
    Manifest, MeshInput, MeshSettings, Source, SubdSettings, Subdivision, UsdSettings,
};
use orr_gpu::{
    Blend, ClearColor, ColorAttachment, ColorLoad, ColorMask, ColorTarget, ComputePipeline, Device,
    DeviceDesc, Format, GpuPtr, Hazards, MemoryKind, MeshPipelineDesc, QueueKind, QueueRequest,
    RasterState, Rendering, SamplerDesc, ShaderStage, SpecData, Stages, StorageImageIndex, StoreOp,
    Texture, TextureDesc, TextureIndex, TextureMemory, TextureRegion, TextureUsage,
};
use orr_math::{Affine3, DVec3, Mat3, Quat, UVec2, Vec2, Vec3, Vec4};
use orr_pack::AffineRows;
use orr_pack::AssetId;
use orr_pack::groom::{GroomInfo, Strands as GroomStrands};
use orr_pack::subd::{Page as SubdPage, SubdInfo};
use orr_scene::{
    ClusterTopology, FocusPoint, Frame, FrameDesc, GeneratedClusterGpu, GroomDesc, GroomPose,
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, MaterialGpu, MaterialId, ModelId,
    MountId, Opacity, OpaquePass, OriginPolicy, ProducerBatch, ProducerClusterGpu, ProducerDesc,
    ProducerId, ProducerStateGpu, ProducerStats, ProducerUpdate, Projection, RasterView,
    RendererDesc, SceneCompute, SceneDesc, SceneId, SceneWriter, Scenes, SubdDesc,
    TessellationStats, TextureFilter, TransformGroupDesc, TransformGroupId, TransparencyPass,
    ViewDesc, ViewHistoryId, material_flags, tessellation,
};
use orr_shaders::bytemuck::Zeroable;
use test_util::images::{Image, Pixels, flip};
use tests::gpu::{
    assert_clean, assert_clean_on, device, pipeline, read_buffer, read_texture, wait, wait_on,
};
use tests::renderer::{Workers, mounted, renderer_desc, time};
use tests::scene::shaders::orr_scene::gbuffer::{ORIGIN_STRAND, VISIBLE_BY_SIZE};
use tests::scene::shaders::types::BladeField;
use tests::scene::shaders::{
    blades, cage_colors, drawn_blades, particle_draw, patches, producer_rays, strand_rays, strands,
    tess_rays,
};
use tests::scene::{linked, visible_clusters};

const EXTENT: [u32; 2] = [160, 96];
const FIELD: ProducerId = ProducerId(1);
const STORED: ProducerId = ProducerId(3);
const PARTICLES: ProducerId = ProducerId(2);
const FIELD_WORD: u32 = 1000;
const STORED_WORD: u32 = 5000;
const PARTICLE_WORD: u32 = 100;
const MAX_BLADES: u32 = 256;
/// The words surface's id in the suite's linked kernels.
const WORDS_SURFACE: u32 = 4;
/// `orr_shaders.trace` masks.
const MASK_OPAQUE: u32 = 1;
const MASK_PARTICLE: u32 = 2;
const MASK_DIELECTRIC: u32 = 0x80;

const BLADE: [[u8; 3]; 3] = [[0, 1, 2], [1, 3, 2], [2, 3, 4]];
/// `blade_shape.slang`.
const DRAWN_GROUP: u32 = 8;

/// The field's camera, whose projection `Plane::frame` renders with too.
const EYE: Vec3 = Vec3::new(0.0, 0.3, 1.0);
const TARGET: Vec3 = Vec3::new(-0.1, 0.1, -2.0);
const FOV_Y: f32 = 0.9;
const PROJECTION: Projection = Projection::Centered {
    fov_y: FOV_Y,
    near: 0.05,
};

/// Vertex `k` of blade `i` at `t`, as `blades.slang` places it.
fn blade_vertex(i: u32, k: usize, t: f32, z0: f32) -> Vec3 {
    let x = -2.0 + 0.25 * (i % 16) as f32;
    let z = z0 - 0.25 * (i / 16) as f32;
    let h = 0.3 + 0.05 * (i % 3) as f32;
    let sway = 0.1 * (t + i as f32).sin();
    let w = 0.08;
    let at = [
        Vec2::new(-w, 0.0),
        Vec2::new(w, 0.0),
        Vec2::new(-0.6 * w, 0.5),
        Vec2::new(0.6 * w, 0.5),
        Vec2::new(0.0, 1.0),
    ];
    let p = at[k];
    Vec3::new(x + p.x + sway * p.y * p.y, h * p.y, z)
}

/// A CPU caster's nearest hit: blade, triangle, distance.
fn cast(origin: Vec3, d: Vec3, blades: &[(u32, f32, f32)]) -> Option<(u32, usize, f64)> {
    let (o, d) = (origin.as_dvec3(), d.as_dvec3());
    let mut best: Option<(u32, usize, f64)> = None;
    for &(count, t, z0) in blades {
        for i in 0..count {
            for (j, tri) in BLADE.iter().enumerate() {
                let p = tri.map(|k| blade_vertex(i, k as usize, t, z0).as_dvec3());
                let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
                let q = d.cross(e2);
                let det = e1.dot(q);
                if det.abs() < 1e-12 {
                    continue;
                }
                let s = o - p[0];
                let u = s.dot(q) / det;
                let r = s.cross(e1);
                let v = d.dot(r) / det;
                let dist = e2.dot(r) / det;
                if u < 0.0 || v < 0.0 || u + v > 1.0 || dist <= 0.0 {
                    continue;
                }
                if best.is_none_or(|b| dist < b.2) {
                    best = Some((i, j, dist));
                }
            }
        }
    }
    best
}

fn look(eye: Vec3, target: Vec3) -> Quat {
    orr_math::camera::rh::view::look_at_quat(eye, target, Vec3::Y).inverse()
}

/// One emitting entry this frame: blades, time, first-row z and cluster-word base.
#[derive(Clone, Copy)]
struct Emit {
    id: ProducerId,
    count: u32,
    time: f32,
    z: f32,
    base: u32,
}

/// The drawn blades of a frame: the scene's surface data, their count and their draw.
struct Drawn<'a> {
    field: GpuPtr<BladeField>,
    count: u32,
    pipeline: &'a orr_gpu::MeshPipeline,
}

/// A transparency hook and the radiance it composites over.
type Hook<'a> = (
    StorageImageIndex,
    &'a mut dyn FnMut(&mut TransparencyPass<'_, '_>),
);

struct Field {
    scenes: Scenes,
    scene: SceneId,
    history: ViewHistoryId,
    group: TransformGroupId,
    material: MaterialId,
    triangles: orr_gpu::Allocation<u8>,
    frame: u32,
    /// The camera's view traces its camera rays.
    traced: bool,
    /// Where `group` is anchored from the next frame on, and where it is now.
    anchor: DVec3,
    anchored: DVec3,
}

/// Dispatches `blades.slang` for each of `emits` at the scene compute point.
fn emit_blades(c: &mut SceneCompute<'_, '_>, triangles: GpuPtr<u8>, emits: &[Emit]) {
    let p = pipeline(&blades::MODULE, "main");
    for e in emits {
        let r = c
            .put_root(&blades::Root {
                scene: c.root,
                triangles,
                producer: c.producer_entry(e.id).unwrap(),
                count: e.count,
                time: e.time,
                previous_time: e.time,
                base: e.base,
                z: e.z,
                _pad0: 0,
                _pad1: 0,
            })
            .unwrap();
        c.cmd.dispatch(&p, r, [e.count.div_ceil(64).max(1), 1, 1]);
    }
}

impl Field {
    fn new(software_raster_pixels: f32) -> Self {
        let d = device();
        let mut scenes = Scenes::new(
            d,
            &RendererDesc {
                kernels: &linked::KERNELS,
                software_raster_pixels,
                ..renderer_desc()
            },
        )
        .unwrap();
        let scene = scenes.create_scene(&SceneDesc::default()).unwrap();
        let history = scenes.create_view_history().unwrap();
        let mut triangles = d
            .gpu_malloc::<u8>(MemoryKind::Upload, 16, "blade triangles")
            .unwrap();
        triangles.as_mut_slice().unwrap()[..9].copy_from_slice(bytemuck::cast_slice(&BLADE));
        let list = [scene];
        let f = scenes
            .begin_frame(&FrameDesc {
                time: time(0),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let mut m = MaterialGpu::zeroed();
        m.base_color = [0.5; 3];
        m.base_weight = 1.0;
        m.flags = material_flags::DOUBLE_SIDED;
        m.surface = WORDS_SURFACE;
        let material = f.materials().create(&m).unwrap();
        let mut w = f.scene(scene).unwrap();
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
        drop(w);
        wait(f.end(&[]).unwrap());
        Self {
            scenes,
            scene,
            history,
            group,
            material,
            triangles,
            frame: 1,
            traced: false,
            anchor: DVec3::ZERO,
            anchored: DVec3::ZERO,
        }
    }

    /// Materials `make` makes of their indices.
    fn materials<const N: usize>(&mut self, make: impl Fn(u32) -> MaterialGpu) -> [MaterialId; N] {
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &[],
                low_latency: None,
            })
            .unwrap();
        let mut m = f.materials();
        let made = std::array::from_fn(|i| m.create(&make(i as u32)).unwrap());
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        made
    }

    /// The entry of the scene's producer table that producer `id` holds.
    fn entry(&self, id: ProducerId) -> u32 {
        entry(&self.scenes, self.scene, id)
    }

    fn set(&mut self, id: ProducerId, desc: &ProducerDesc<'_>) {
        self.set_emitting(id, desc, &[]);
    }

    /// [`Self::set`], with `emits` emitting in the same frame.
    fn set_emitting(&mut self, id: ProducerId, desc: &ProducerDesc<'_>, emits: &[Emit]) {
        let list = [self.scene];
        let mut f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        f.scene(self.scene)
            .unwrap()
            .set_producer(id, Some(desc))
            .unwrap();
        let triangles = self.triangles.gpu();
        f.update_scenes(&mut |c| emit_blades(c, triangles, emits))
            .unwrap();
        self.frame += 1;
        wait(f.end(&[]).unwrap());
    }

    /// Runs one frame emitting `emits` and the camera's view; `hook` runs at the
    /// transparency point over `radiance`.
    fn frame(&mut self, emits: &[Emit], hook: Option<Hook<'_>>) -> RasterView {
        self.frame_with(emits, None, hook)
    }

    /// [`Self::frame`], with the view's opaque hook drawing the blades of `drawn`.
    fn frame_with(
        &mut self,
        emits: &[Emit],
        drawn: Option<Drawn<'_>>,
        hook: Option<Hook<'_>>,
    ) -> RasterView {
        let list = [self.scene];
        let desc = self.view();
        let mut f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let triangles = self.triangles.gpu();
        {
            let mut w = f.scene(self.scene).unwrap();
            if let Some(d) = &drawn {
                w.set_surface_data(d.field.address());
            }
            if self.anchor != self.anchored {
                w.move_transform_group(self.group, self.anchor).unwrap();
                self.anchored = self.anchor;
            }
        }
        f.update_scenes(&mut |c| emit_blades(c, triangles, emits))
            .unwrap();
        let mut draw = |pass: &mut OpaquePass<'_, '_>| {
            let d = drawn.as_ref().expect("a hook only with blades to draw");
            let root = pass
                .put_root(&drawn_blades::Root {
                    scene: pass.scene,
                    view: pass.view,
                    raster: pass.raster,
                    field: d.field,
                })
                .unwrap();
            let groups = d.count.div_ceil(DRAWN_GROUP);
            pass.cmd.draw_mesh_tasks(d.pipeline, root, [groups, 1, 1]);
        };
        let opaque: Option<&mut orr_scene::OpaqueHook<'_>> = match &drawn {
            Some(_) => Some(&mut draw),
            None => None,
        };
        let view = if self.traced {
            f.traced_view(&desc, &[], opaque, false).unwrap()
        } else {
            f.raster_view_with(&desc, &[], opaque).unwrap()
        };
        if let Some((radiance, hook)) = hook {
            f.transparency(&view, radiance, hook).unwrap();
        }
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        view
    }

    /// The camera's view this frame.
    fn view(&self) -> ViewDesc {
        ViewDesc {
            scene: self.scene,
            history: self.history,
            position: EYE.as_dvec3(),
            rotation: look(EYE, TARGET),
            projection: PROJECTION,
            lens: Lens::default(),
            render_extent: UVec2::from(EXTENT),
            output_extent: UVec2::from(EXTENT),
            jitter: Vec2::ZERO,
            camera_cut: self.frame <= 2,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: self.frame,
            seed: 0,
        }
    }

    /// The producer stats of the last frame, which the next frame's start retires.
    fn stats(&mut self) -> ProducerStats {
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &[],
                low_latency: None,
            })
            .unwrap();
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        self.scenes.stats().producers
    }
}

/// A blade entry over `group`'s first transform, with vertex words and user tag 77.
fn blade_desc<'a>(
    group: TransformGroupId,
    topologies: &'a [ClusterTopology<'a>],
    materials: &'a [MaterialId],
) -> ProducerDesc<'a> {
    ProducerDesc {
        max_clusters: MAX_BLADES,
        max_vertices: 5 * MAX_BLADES,
        update: ProducerUpdate::EveryFrame,
        topologies,
        max_direct_clusters: MAX_BLADES,
        materials,
        transform: (group, 0),
        vertex_user: true,
        user_tag: 77,
        ..ProducerDesc::default()
    }
}

/// The entry of `scene`'s producer table that producer `id` holds.
fn entry(scenes: &Scenes, scene: SceneId, id: ProducerId) -> u32 {
    scenes.producer_entry(scene, id).unwrap().unwrap()
}

/// What `producer_rays` saw at every pixel of `view`.
fn rays(view: &RasterView, mode: u32, mask: u32) -> Vec<producer_rays::Seen> {
    let d = device();
    let n = u64::from(EXTENT[0] * EXTENT[1]);
    let seen = d
        .gpu_malloc::<producer_rays::Seen>(MemoryKind::Readback, n, "seen")
        .unwrap();
    let mut root = d
        .gpu_malloc::<producer_rays::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    root.as_mut_slice().unwrap()[0] = producer_rays::Root {
        scene: view.scene,
        view: view.view,
        gbuffer: view.gbuffer,
        seen: seen.gpu(),
        mode,
        mask,
        grid_x: -2.2,
        grid_z: -0.8,
        grid_step: 4.4 / EXTENT[0] as f32,
        height: 3.0,
        _pad0: 0,
        _pad1: 0,
    };
    let module = linked::KERNELS.module(&producer_rays::MODULE).unwrap();
    let p = pipeline(module, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::ACCEL_STRUCT);
    list.dispatch(&p, root.gpu(), [n.div_ceil(64) as u32, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    seen.as_slice().unwrap().to_vec()
}

/// The words a hit on triangle `tri` of blade `i` reports: cluster word, vertex words of its
/// corners.
fn words(base: u32, i: u32, tri: usize) -> [f32; 4] {
    let k = BLADE[tri];
    [
        (base + i) as f32,
        (8 * i + u32::from(k[0])) as f32,
        (8 * i + u32::from(k[1])) as f32,
        (8 * i + u32::from(k[2])) as f32,
    ]
}

fn traced_words(s: &producer_rays::Seen) -> [f32; 4] {
    let [a, b, c] = s.traced_words;
    [a, b, c, s.traced_more[0]]
}

fn raster_words(s: &producer_rays::Seen) -> [f32; 4] {
    let [a, b, c] = s.raster_words;
    [a, b, c, s.raster_more[0]]
}

/// Pixels whose `got` disagrees with the CPU caster's `want`, and the pixels the caster
/// covered.
fn disagree(
    want: &[Option<[f32; 4]>],
    got: impl Iterator<Item = Option<[f32; 4]>>,
) -> (usize, usize) {
    let mut bad = 0;
    for (w, g) in want.iter().zip(got) {
        if *w != g {
            bad += 1;
        }
    }
    (bad, want.iter().filter(|w| w.is_some()).count())
}

fn traced(available: bool) -> bool {
    let caps = device().caps().cluster;
    tests::gpu::require(
        !available || (caps.max_tris > 0 && caps.max_partitions > 0),
        "cluster acceleration structures",
    )
}

#[test]
fn grass_changes_cluster_count_every_frame_and_draws_and_traces_only_this_frames_blades() {
    if !traced(true) {
        return;
    }
    for software in [0.0, 32.0] {
        let mut field = Field::new(software);
        let topology = [ClusterTopology {
            vertex_count: 5,
            triangles: &BLADE,
        }];
        let materials = [field.material];
        let desc = blade_desc(field.group, &topology, &materials);
        field.set(FIELD, &desc);
        for (n, &(count, t)) in [
            (37, 0.0),
            (256, 0.7),
            (5, 1.3),
            (120, 2.1),
            (0, 2.5),
            (200, 3.0),
        ]
        .iter()
        .enumerate()
        {
            let emit = Emit {
                id: FIELD,
                count,
                time: t,
                z: -1.0,
                base: FIELD_WORD,
            };
            let view = field.frame(&[emit], None);
            let (entries, strands) = (
                orr_scene::SceneFeatures::PRODUCERS,
                orr_scene::SceneFeatures::STRANDS,
            );
            assert!(view.features.contains(entries) && !view.features.contains(strands));
            let what = format!("software {software}, frame {n}, {count} blades");
            let seen = rays(&view, 0, MASK_OPAQUE);
            let want: Vec<Option<[f32; 4]>> = seen
                .iter()
                .map(|s| {
                    cast(
                        Vec3::from(s.origin),
                        Vec3::from(s.direction),
                        &[(count, t, -1.0)],
                    )
                    .map(|(i, tri, _)| words(FIELD_WORD, i, tri))
                })
                .collect();
            let entry = field.entry(FIELD) + 1;
            // No pixel shows a blade this frame did not emit.
            for s in &seen {
                for (e, w) in [
                    (s.raster_entry, s.raster_words[0]),
                    (s.traced_entry, s.traced_words[0]),
                ] {
                    if e == entry {
                        assert!(
                            w >= FIELD_WORD as f32 && w < (FIELD_WORD + count) as f32,
                            "{what}: stale blade {w}"
                        );
                    }
                }
            }
            let (bad, covered) = disagree(
                &want,
                seen.iter()
                    .map(|s| (s.raster_entry == entry).then(|| raster_words(s))),
            );
            assert!(
                bad * 50 <= covered.max(50),
                "{what}: raster {bad} of {covered}"
            );
            let (bad, covered) = disagree(
                &want,
                seen.iter().map(|s| {
                    (s.traced_entry == entry && s.traced_valid == 1).then(|| traced_words(s))
                }),
            );
            assert!(
                bad * 50 <= covered.max(50),
                "{what}: traced {bad} of {covered}"
            );
            for s in seen.iter().filter(|s| s.traced_entry == entry) {
                assert_eq!(s.traced_more[1], 77.0, "{what}: user tag");
                assert_eq!(s.traced_more[2], 0.0, "{what}: primary kind");
            }
            if count > 0 {
                assert!(covered > 100, "{what}: the field covers {covered} pixels");
            }

            // Rays from above see the same words as secondary hits.
            let seen = rays(&view, 1, MASK_OPAQUE);
            let want: Vec<Option<[f32; 4]>> = seen
                .iter()
                .map(|s| {
                    cast(
                        Vec3::from(s.origin),
                        Vec3::from(s.direction),
                        &[(count, t, -1.0)],
                    )
                    .map(|(i, tri, _)| words(FIELD_WORD, i, tri))
                })
                .collect();
            let (bad, covered) = disagree(
                &want,
                seen.iter().map(|s| {
                    (s.traced_entry == entry && s.traced_valid == 1).then(|| traced_words(s))
                }),
            );
            assert!(
                bad * 20 <= covered.max(20),
                "{what}: from above {bad} of {covered}"
            );
            for s in seen.iter().filter(|s| s.traced_entry == entry) {
                assert_eq!(s.traced_more[2], 1.0, "{what}: secondary kind");
            }
        }
        let stats = field.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.cluster_capacity, MAX_BLADES);
    }
    assert_clean();
}

/// Clusters built from an entry's own templates, and directly, give their hits the material they
/// were emitted with, whichever of the entry's it is.
#[test]
fn every_material_of_an_entry_gives_its_clusters_hits_its_color() {
    if !traced(true) {
        return;
    }
    // Odd, so that templates and direct clusters, which alternate, both take every one.
    const MATERIALS: u32 = 5;
    let color = |m: u32| [(m + 1) as f32 / 8.0; 3];
    let mut field = Field::new(0.0);
    let materials: [_; MATERIALS as usize] = field.materials(|m| MaterialGpu {
        base_color: color(m),
        base_weight: 1.0,
        flags: material_flags::DOUBLE_SIDED,
        ..MaterialGpu::zeroed()
    });
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    field.set(FIELD, &blade_desc(field.group, &topology, &materials));
    let (count, t, z) = (200, 2.1, -1.0);
    let emit = Emit {
        id: FIELD,
        count,
        time: t,
        z,
        base: FIELD_WORD,
    };
    let view = field.frame(&[emit], None);
    let entry = field.entry(FIELD) + 1;
    let seen = rays(&view, 0, MASK_OPAQUE);
    let mut shown = BTreeSet::new();
    let want: Vec<Option<[f32; 4]>> = seen
        .iter()
        .map(|s| {
            let ray = (Vec3::from(s.origin), Vec3::from(s.direction));
            cast(ray.0, ray.1, &[(count, t, z)]).map(|(i, ..)| {
                shown.insert((i % 2, i % MATERIALS));
                Vec3::from(color(i % MATERIALS)).extend(0.0).into()
            })
        })
        .collect();
    let traced = seen
        .iter()
        .map(|s| (s.traced_entry == entry && s.traced_valid == 1).then(|| traced_words(s)));
    let (bad, covered) = disagree(&want, traced);
    assert!(bad * 50 <= covered, "{bad} of {covered} disagree");
    assert_eq!(shown.len() as u32, 2 * MATERIALS, "kinds and materials");
    assert_clean();
}

/// A static entry, emitted once, moves with its group's anchor in rays as in the raster while
/// its transform stays as it was.
#[test]
fn a_static_entry_follows_its_group_s_moved_anchor_in_rays_and_the_raster() {
    if !traced(true) {
        return;
    }
    let mut field = Field::new(0.0);
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    let materials = [field.material];
    let desc = ProducerDesc {
        update: ProducerUpdate::Static,
        ..blade_desc(field.group, &topology, &materials)
    };
    let (count, t) = (200, 2.1);
    let emit = Emit {
        id: FIELD,
        count,
        time: t,
        z: -1.0,
        base: FIELD_WORD,
    };
    field.set_emitting(FIELD, &desc, &[emit]);
    let entry = field.entry(FIELD) + 1;
    // Off the rows' spacing, so a stale place shows other blades.
    for (n, back) in [0.0, 0.4, 0.4].into_iter().enumerate() {
        field.anchor = DVec3::new(0.0, 0.0, -back);
        let view = field.frame(&[], None);
        let seen = rays(&view, 0, MASK_OPAQUE);
        let want: Vec<Option<[f32; 4]>> = seen
            .iter()
            .map(|s| {
                let ray = (Vec3::from(s.origin), Vec3::from(s.direction));
                cast(ray.0, ray.1, &[(count, t, -1.0 - back as f32)])
                    .map(|(i, tri, _)| words(FIELD_WORD, i, tri))
            })
            .collect();
        let raster = seen
            .iter()
            .map(|s| (s.raster_entry == entry).then(|| raster_words(s)));
        let (bad, covered) = disagree(&want, raster);
        assert!(
            covered > 100,
            "frame {n}: the blades cover {covered} pixels"
        );
        assert!(bad * 50 <= covered, "frame {n}: raster {bad} of {covered}");
        let traced = seen
            .iter()
            .map(|s| (s.traced_entry == entry && s.traced_valid == 1).then(|| traced_words(s)));
        let (bad, covered) = disagree(&want, traced);
        assert!(bad * 50 <= covered, "frame {n}: traced {bad} of {covered}");
    }
    assert_clean();
}

/// The reverse-Z depth and the uv of `p` through the field's camera.
fn project(p: Vec3) -> (f32, Vec2) {
    let view = look(EYE, TARGET).inverse() * (p - EYE);
    let clip = PROJECTION.clip_from_view(UVec2::from(EXTENT)) * view.extend(1.0);
    (
        clip.z / clip.w,
        Vec2::new(clip.x, clip.y) / clip.w * 0.5 + 0.5,
    )
}

#[test]
fn a_drawn_entry_shows_its_hook_s_blades_among_stored_ones_with_their_words_depth_and_motion() {
    for traced in [false, true] {
        draw_among_stored(traced);
    }
}

fn draw_among_stored(traced: bool) {
    let d = device();
    let mut field = Field::new(0.0);
    field.traced = traced;
    let materials = [field.material];
    field.set(
        FIELD,
        &ProducerDesc {
            materials: &materials,
            transform: (field.group, 0),
            flags: InstanceFlags::RASTER,
            drawn: linked::drawn::BLADES,
            user_tag: 77,
            ..ProducerDesc::default()
        },
    );
    let stage =
        |entry| ShaderStage::new(d, &drawn_blades::MODULE, entry, SpecData::default()).unwrap();
    let draw = d
        .create_mesh_pipeline(
            &MeshPipelineDesc {
                pixel: Some(stage("pixel")),
                ..MeshPipelineDesc::new(stage("mesh"))
            },
            "drawn blades",
        )
        .unwrap();
    // Stored blades stand between the drawn rows, so each kind hides the other somewhere.
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    let raster_only = ProducerDesc {
        flags: InstanceFlags::RASTER,
        ..blade_desc(field.group, &topology, &materials)
    };
    field.set(STORED, &raster_only);
    let stored = Emit {
        id: STORED,
        count: 32,
        time: 0.4,
        z: -1.6,
        base: STORED_WORD,
    };
    let (count, t, before, z) = (200, 2.1, 1.9, -1.0);
    let mut blades = d
        .gpu_malloc::<BladeField>(MemoryKind::Upload, 1, "blade field")
        .unwrap();
    blades.as_mut_slice().unwrap()[0] = BladeField {
        count,
        time: t,
        previous_time: before,
        z,
        base: FIELD_WORD,
        producer: field.entry(FIELD),
        _pad0: 0,
        _pad1: 0,
    };
    // The third frame culls in both passes, with the hook in each.
    let mut frame = || {
        let drawn = Drawn {
            field: blades.gpu(),
            count,
            pipeline: &draw,
        };
        field.frame_with(&[stored], Some(drawn), None)
    };
    let mut view = frame();
    for _ in 0..2 {
        view = frame();
    }
    let seen = rays(&view, 0, MASK_OPAQUE);
    // The nearer of the drawn and the stored blades on each pixel's ray, as its entry + 1, and
    // the drawn hit where that is the nearer.
    let (entry, stored_entry) = (field.entry(FIELD) + 1, field.entry(STORED) + 1);
    let mut want = Vec::new();
    let mut hits = Vec::new();
    for s in &seen {
        let ray = |set| cast(Vec3::from(s.origin), Vec3::from(s.direction), &[set]);
        let (a, b) = (
            ray((count, t, z)),
            ray((stored.count, stored.time, stored.z)),
        );
        let front = match (a, b) {
            (Some(a), Some(b)) => a.2 < b.2,
            (a, _) => a.is_some(),
        };
        hits.push(a.filter(|_| front));
        want.push(if front {
            a.map(|(i, tri, _)| (entry, words(FIELD_WORD, i, tri)))
        } else {
            b.map(|(i, tri, _)| (stored_entry, words(STORED_WORD, i, tri)))
        });
    }
    let got: Vec<_> = seen
        .iter()
        .map(|s| (s.raster_entry != 0).then(|| (s.raster_entry, raster_words(s))))
        .collect();
    for (name, e) in [("drawn", entry), ("stored", stored_entry)] {
        let of = |x: &Option<(u32, [f32; 4])>| x.filter(|x| x.0 == e);
        let covered = want.iter().filter(|w| of(w).is_some()).count();
        let bad = want
            .iter()
            .zip(&got)
            .filter(|(w, g)| of(w) != of(g))
            .count();
        assert!(covered > 100, "{name} blades cover {covered} pixels");
        assert!(bad * 50 <= covered, "{name} words: {bad} of {covered}");
    }

    let whole = |t: &Texture| read_texture(t, &TextureRegion::whole_mip(t.desc(), 0));
    let depth: Vec<f32> = bytemuck::pod_collect_to_vec(&whole(&view.depth));
    let motion: Vec<[u16; 2]> = bytemuck::pod_collect_to_vec(&whole(&view.motion));
    let mut checked = 0;
    for (k, (s, hit)) in seen.iter().zip(&hits).enumerate() {
        let Some((i, tri, distance)) = *hit else {
            continue;
        };
        if s.raster_entry != entry || raster_words(s) != words(FIELD_WORD, i, tri) {
            continue;
        }
        assert_eq!(s.raster_more[1], 77.0, "user tag");
        let at = Vec3::from(s.origin) + Vec3::from(s.direction) * distance as f32;
        let corner = |time: f32| BLADE[tri].map(|c| blade_vertex(i, usize::from(c), time, z));
        let now = corner(t);
        // The hit's weights of corners 1 and 2, which hold on the blade as it was.
        let (e1, e2, r) = (now[1] - now[0], now[2] - now[0], at - now[0]);
        let n = e1.cross(e2);
        let (u, v) = (r.cross(e2).dot(n) / n.dot(n), e1.cross(r).dot(n) / n.dot(n));
        let was = corner(before);
        let last = was[0] + (was[1] - was[0]) * u + (was[2] - was[0]) * v;
        let (want_depth, uv) = project(at);
        let (_, last_uv) = project(last);
        assert!(
            (depth[k] - want_depth).abs() <= 1e-4 * want_depth,
            "pixel {k}: depth {} for {want_depth}",
            depth[k]
        );
        let got = Vec2::from(motion[k].map(|bits| half::f16::from_bits(bits).to_f32()));
        assert!(
            (got - (last_uv - uv)).abs().max_element() <= 2e-4,
            "pixel {k}: motion {got} for {}",
            last_uv - uv
        );
        checked += 1;
    }
    assert!(checked > 100, "{checked} pixels checked");
    assert_eq!(
        field.stats().built,
        stored.count,
        "only the stored entry meets rays"
    );
    assert_clean();
}

/// The room a scene's light tables name for producer clusters follows the clusters its set
/// producers' batches hold between them: a producer set again counts as it now is, a cleared
/// one leaves the sum, and the room grows as a table does, once the sum passes it.
#[test]
fn the_room_for_producer_clusters_follows_the_producers_set_set_again_and_cleared() {
    let mut field = Field::new(32.0);
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    let materials = [field.material];
    let group = field.group;
    let mut room = |id: u32, max_clusters: Option<u32>| {
        let desc = max_clusters.map(|max_clusters| ProducerDesc {
            max_clusters,
            max_vertices: 5 * max_clusters,
            ..blade_desc(group, &topology, &materials)
        });
        let list = [field.scene];
        let mut f = field
            .scenes
            .begin_frame(&FrameDesc {
                time: time(field.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        f.scene(field.scene)
            .unwrap()
            .set_producer(ProducerId(id), desc.as_ref())
            .unwrap();
        let mut room = 0;
        f.update_scenes(&mut |c| room = c.light_tables.producer_clusters)
            .unwrap();
        field.frame += 1;
        wait(f.end(&[]).unwrap());
        room
    };
    assert_eq!(room(0, Some(10)), 10);
    assert_eq!(room(1, Some(30)), 40);
    assert_eq!(room(0, Some(5)), 40, "a producer set again counts twice");
    assert_eq!(room(1, None), 40);
    assert_eq!(room(2, Some(35)), 40, "a cleared producer still counts");
    assert_eq!(room(3, Some(1)), 80, "the room grows as a table does");
    assert_clean();
}

#[test]
fn clusters_and_vertices_past_capacity_are_dropped_and_counted() {
    let mut field = Field::new(32.0);
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    let materials = [field.material];
    let few_clusters = ProducerDesc {
        max_clusters: 64,
        ..blade_desc(field.group, &topology, &materials)
    };
    let few_vertices = ProducerDesc {
        max_vertices: 200,
        ..blade_desc(field.group, &topology, &materials)
    };
    field.set(ProducerId(0), &few_clusters);
    field.set(ProducerId(3), &few_vertices);
    let emit = |id, z| Emit {
        id,
        count: 100,
        time: 0.0,
        z,
        base: FIELD_WORD,
    };
    let view = field.frame(
        &[emit(ProducerId(0), -1.0), emit(ProducerId(3), -3.0)],
        None,
    );
    let clusters = visible_clusters(&view);
    let stats = field.stats();
    assert_eq!(stats.entries, 2);
    // 100 vertex runs of 5 into 1280 and 200 vertices; 100 and 40 clusters into 64 and 256.
    assert_eq!(stats.vertices, 500 + 200);
    assert_eq!(stats.dropped_vertices, 300);
    assert_eq!(stats.clusters, 64 + 40);
    assert_eq!(stats.dropped_clusters, 36);
    assert_eq!(stats.cluster_capacity, 64 + MAX_BLADES);
    assert_eq!(stats.vertex_capacity, 5 * MAX_BLADES + 200);
    assert_eq!(stats.refused, 0);
    if traced(true) {
        assert_eq!(stats.built, 64 + 40);
    }
    assert!(clusters.iter().all(|c| c.cluster < 64));
    assert_clean();
}

#[test]
fn direct_clusters_past_their_room_are_dropped_and_counted() {
    let mut field = Field::new(32.0);
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    let materials = [field.material];
    let desc = ProducerDesc {
        max_direct_clusters: 20,
        ..blade_desc(field.group, &topology, &materials)
    };
    field.set(ProducerId(0), &desc);
    let emit = Emit {
        id: ProducerId(0),
        count: 100,
        time: 0.0,
        z: -1.0,
        base: FIELD_WORD,
    };
    field.frame(&[emit], None);
    let stats = field.stats();
    // The odd blades build directly: 50 of them, into room for 20.
    assert_eq!(stats.clusters, 50 + 20);
    assert_eq!(stats.dropped_clusters, 30);
    assert_eq!(stats.refused, 0);
    if traced(true) {
        assert_eq!(stats.built, 50 + 20);
    }
    assert_clean();
}

#[test]
fn particles_are_drawn_only_at_the_transparency_point_and_traced_only_under_their_mask() {
    if !traced(true) {
        return;
    }
    for camera_rays in [false, true] {
        draw_particles(camera_rays);
    }
}

fn draw_particles(camera_rays: bool) {
    let d = device();
    let mut field = Field::new(32.0);
    field.traced = camera_rays;
    let topology = [ClusterTopology {
        vertex_count: 5,
        triangles: &BLADE,
    }];
    let materials = [field.material];
    let grass = blade_desc(field.group, &topology, &materials);
    field.set(FIELD, &grass);
    let particles = ProducerDesc {
        opacity: Opacity::Particle,
        ..blade_desc(field.group, &topology, &materials)
    };
    field.set(PARTICLES, &particles);

    let radiance = d
        .create_texture(
            &TextureDesc::d2(
                Format::Rgba16Float,
                EXTENT[0],
                EXTENT[1],
                TextureUsage::STORAGE | TextureUsage::COLOR,
            ),
            TextureMemory::Dedicated,
            "radiance",
        )
        .unwrap();
    let slot = d.alloc_image_slot().unwrap();
    let store = d.write_storage(slot, &radiance, &orr_gpu::ViewDesc::default());
    let draw = d
        .create_mesh_pipeline(
            &MeshPipelineDesc {
                task: None,
                mesh: ShaderStage::new(d, &particle_draw::MODULE, "mesh", SpecData::default())
                    .unwrap(),
                pixel: Some(
                    ShaderStage::new(d, &particle_draw::MODULE, "pixel", SpecData::default())
                        .unwrap(),
                ),
                colors: &[ColorTarget {
                    format: Format::Rgba16Float,
                    blend: Some(Blend::PREMULTIPLIED),
                    write: ColorMask::ALL,
                }],
                depth: None,
                raster: RasterState::default(),
                samples: 1,
            },
            "particles",
        )
        .unwrap();
    clear(&radiance);

    let emits = [
        Emit {
            id: FIELD,
            count: 64,
            time: 0.4,
            z: -1.5,
            base: FIELD_WORD,
        },
        Emit {
            id: PARTICLES,
            count: 16,
            time: 1.1,
            z: -0.6,
            base: PARTICLE_WORD,
        },
    ];
    let mut hook = |pass: &mut TransparencyPass<'_, '_>| {
        let (scene, view) = (pass.scene, pass.view);
        pass.overlay.begin_rendering(pass.cmd, None);
        pass.draw_particles(&draw, |raster| particle_draw::Root {
            scene,
            view,
            raster,
            _pad: 0,
        })
        .unwrap();
        pass.cmd.end_rendering();
    };
    let view = field.frame(&emits, Some((store, &mut hook)));

    let seen = rays(&view, 0, MASK_OPAQUE);
    let image: Vec<[u16; 4]> = bytemuck::pod_collect_to_vec(&read_texture(
        &radiance,
        &TextureRegion::whole_mip(radiance.desc(), 0),
    ));
    let particle_entry = field.entry(PARTICLES) + 1;
    assert!(
        seen.iter().all(|s| s.raster_entry != particle_entry),
        "particles in the G-buffer"
    );
    assert!(
        seen.iter().all(|s| s.traced_entry != particle_entry),
        "particles under the opaque mask"
    );
    let want: Vec<Option<[f32; 4]>> = seen
        .iter()
        .map(|s| {
            cast(
                Vec3::from(s.origin),
                Vec3::from(s.direction),
                &[(16, 1.1, -0.6)],
            )
            .map(|(i, tri, _)| words(PARTICLE_WORD, i, tri))
        })
        .collect();
    // The hook writes the cluster word and the first two vertex words.
    let three: Vec<Option<[f32; 4]>> = want
        .iter()
        .map(|w| w.map(|w| [w[0], w[1], w[2], 0.0]))
        .collect();
    let (bad, covered) = disagree(
        &three,
        image.iter().map(|p| {
            let c = p.map(|bits| half::f16::from_bits(bits).to_f32());
            assert!(c.iter().all(|v| !v.is_nan()), "NaN overlay");
            (c[0] > 0.0).then_some([c[0], c[1], c[2], 0.0])
        }),
    );
    assert!(covered > 50, "the particles cover {covered} pixels");
    assert!(bad * 20 <= covered, "overlay: {bad} of {covered}");

    // The particle mask sees them.
    let seen = rays(&view, 0, MASK_PARTICLE);
    let (bad, covered) = disagree(
        &want,
        seen.iter().map(|s| {
            (s.traced_entry == particle_entry && s.traced_valid == 1).then(|| traced_words(s))
        }),
    );
    assert!(bad * 20 <= covered, "particle mask: {bad} of {covered}");
    d.free_image_slot_after_submitted(slot);
    assert_clean();
}

/// Clears `t`, a color target, to zero.
fn clear(t: &Texture) {
    let render = device().queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.discard(t);
    list.begin_rendering(&Rendering {
        extent: EXTENT,
        colors: &[ColorAttachment {
            texture: t,
            load: ColorLoad::Clear(ClearColor::Float([0.0; 4])),
            store: StoreOp::Store,
        }],
        depth: None,
    });
    list.end_rendering();
    list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
}

/// The ripple displacement's height at `uv` (`surfaces/ripple.slang`).
fn ripple(uv: Vec2) -> f32 {
    0.05 * (9.0 * uv.x).sin() * (7.0 * uv.y).cos()
}

/// Displacement id of `surfaces/ripple.slang` in the suite's linked kernels.
const RIPPLE: u8 = 1;
const PLANE: ProducerId = ProducerId(0);
/// The plane's halves meet at x = 0 with uv this far apart.
const SEAM_UV: Vec2 = Vec2::new(0.37, 0.11);

/// The plane's uv at (x, z) on the side `right` of the seam.
fn plane_uv(x: f32, z: f32, right: bool) -> Vec2 {
    Vec2::new(x, z) * 0.25 + if right { SEAM_UV } else { Vec2::ZERO }
}

/// A plane of patch triangles over x in [-2, 2], z in [-6, 0]: one cluster per half and
/// row of 1 m quads, so the two halves meet at a uv seam.
struct PatchMesh {
    positions: Vec<Vec3>,
    uvs: Vec<Vec2>,
    triangles: Vec<[u8; 3]>,
    /// First vertex, vertex count, first triangle, triangle count.
    clusters: Vec<[u32; 4]>,
}

impl PatchMesh {
    /// The mesh with the right half's uv moved by `seam`.
    fn new(seam: Vec2) -> Self {
        let mut m = Self {
            positions: Vec::new(),
            uvs: Vec::new(),
            triangles: Vec::new(),
            clusters: Vec::new(),
        };
        for row in 0..6 {
            for right in [false, true] {
                let first = m.positions.len() as u32;
                let tri_first = m.triangles.len() as u32;
                let x0 = if right { 0.0 } else { -2.0 };
                let (z0, z1) = (-(row as f32), -(row as f32) - 1.0);
                for z in [z0, z1] {
                    for i in 0..3 {
                        let x = x0 + i as f32;
                        m.positions.push(Vec3::new(x, 0.0, z));
                        let shift = if right { seam } else { Vec2::ZERO };
                        m.uvs.push(plane_uv(x, z, false) + shift);
                    }
                }
                for q in 0..2u8 {
                    m.triangles.push([q, q + 3, q + 1]);
                    m.triangles.push([q + 1, q + 3, q + 4]);
                }
                m.clusters.push([first, 6, tri_first, 4]);
            }
        }
        m
    }
}

/// A tessellated plane entry, its patches emitted once, and a camera above it.
struct Plane {
    scenes: Scenes,
    scene: SceneId,
    history: ViewHistoryId,
    group: TransformGroupId,
    /// The linear part of the entry's transform.
    linear: Mat3,
    /// Its translation, which `frame` writes when it moves.
    translation: Vec3,
    /// The translation last written.
    placed: Vec3,
    material: MaterialId,
    mesh: PatchMesh,
    /// Positions, attributes, triangles and cluster records of `mesh`, for `patches.slang`.
    gpu: [orr_gpu::Allocation<u8>; 4],
    frame: u32,
    /// Foci each frame adds before its own.
    before: Vec<Vec3>,
    /// A second view each frame renders after its own: its history, eye and target.
    second: Option<(ViewHistoryId, Vec3, Vec3)>,
}

impl Plane {
    fn new(dice_pixels: f32) -> Self {
        let software = RendererDesc::default().software_raster_pixels;
        Self::build(dice_pixels, software, SEAM_UV)
    }

    /// The plane with its halves' uv `seam` apart.
    fn build(dice_pixels: f32, software_raster_pixels: f32, seam: Vec2) -> Self {
        let d = device();
        let mut scenes = Scenes::new(
            d,
            &RendererDesc {
                kernels: &linked::KERNELS,
                dice_pixels,
                software_raster_pixels,
                ..renderer_desc()
            },
        )
        .unwrap();
        let scene = scenes.create_scene(&SceneDesc::default()).unwrap();
        let history = scenes.create_view_history().unwrap();
        let mesh = PatchMesh::new(seam);
        let attrs: Vec<[u32; 3]> = mesh
            .uvs
            .iter()
            .map(|uv| {
                [
                    orr_pack::mesh::oct_encode([0.0, 1.0, 0.0]),
                    uv.x.to_bits(),
                    uv.y.to_bits(),
                ]
            })
            .collect();
        let upload = |bytes: &[u8], name| {
            let len = bytes.len().next_multiple_of(16) as u64;
            let mut a = d.gpu_malloc::<u8>(MemoryKind::Upload, len, name).unwrap();
            a.as_mut_slice().unwrap()[..bytes.len()].copy_from_slice(bytes);
            a
        };
        let positions: Vec<[f32; 3]> = mesh.positions.iter().map(Vec3::to_array).collect();
        let gpu = [
            upload(bytemuck::cast_slice(&positions), "plane positions"),
            upload(bytemuck::cast_slice(&attrs), "plane attributes"),
            upload(bytemuck::cast_slice(&mesh.triangles), "plane triangles"),
            upload(bytemuck::cast_slice(&mesh.clusters), "plane clusters"),
        ];
        let list = [scene];
        let f = scenes
            .begin_frame(&FrameDesc {
                time: time(0),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let mut m = MaterialGpu::zeroed();
        m.base_color = [0.5; 3];
        m.base_weight = 1.0;
        m.flags = material_flags::DOUBLE_SIDED;
        let material = f.materials().create(&m).unwrap();
        let mut w = f.scene(scene).unwrap();
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
        drop(w);
        wait(f.end(&[]).unwrap());
        Self {
            scenes,
            scene,
            history,
            group,
            linear: Mat3::IDENTITY,
            translation: Vec3::ZERO,
            placed: Vec3::ZERO,
            material,
            mesh,
            gpu,
            frame: 1,
            before: Vec::new(),
            second: None,
        }
    }

    fn desc<'a>(
        &self,
        materials: &'a [MaterialId],
        displacement: u8,
        max_clusters: u32,
    ) -> ProducerDesc<'a> {
        ProducerDesc {
            max_clusters,
            max_vertices: tessellation::MAX_VERTICES * max_clusters,
            update: ProducerUpdate::Static,
            tessellated: true,
            max_patch_clusters: self.mesh.clusters.len() as u32,
            max_patch_vertices: self.mesh.positions.len() as u32,
            displacement,
            displacement_reach: 0.05,
            materials,
            transform: (self.group, 0),
            generated_records: true,
            ..ProducerDesc::default()
        }
    }

    /// One frame with the camera at `eye` looking at `target` and the focus at `focus`, after
    /// the foci of `before`; with `desc` the entry is set and its patches emitted this frame.
    fn frame(
        &mut self,
        desc: Option<&ProducerDesc<'_>>,
        eye: Vec3,
        target: Vec3,
        focus: Vec3,
    ) -> RasterView {
        let p = pipeline(&patches::MODULE, "main");
        let list = [self.scene];
        let mut f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        {
            let mut w = f.scene(self.scene).unwrap();
            if desc.is_some() || self.translation != self.placed {
                w.transforms(self.group, 0, 1).unwrap()[0] =
                    Affine3::from_mat3_translation(self.linear, self.translation).into();
                self.placed = self.translation;
            }
            if let Some(desc) = desc {
                w.set_producer(PLANE, Some(desc)).unwrap();
            }
            for &at in self.before.iter().chain([&focus]) {
                f.add_focus(
                    self.scene,
                    FocusPoint::new(at.as_dvec3(), EXTENT[1] as f32 / FOV_Y),
                )
                .unwrap();
            }
        }
        let emit = desc.is_some();
        let g = self.gpu.each_ref().map(orr_gpu::Allocation::gpu);
        let clusters = self.mesh.clusters.len() as u32;
        f.update_scenes(&mut |c| {
            if !emit {
                return;
            }
            let r = c
                .put_root(&patches::Root {
                    scene: c.root,
                    positions: g[0].cast(),
                    attrs: g[1].cast(),
                    triangles: g[2],
                    clusters: g[3].cast(),
                    producer: c.producer_entry(PLANE).unwrap(),
                    count: clusters,
                })
                .unwrap();
            c.cmd.dispatch(&p, r, [1, 1, 1]);
        })
        .unwrap();
        let view_desc = |history, eye: Vec3, target| ViewDesc {
            scene: self.scene,
            history,
            position: eye.as_dvec3(),
            rotation: look(eye, target),
            projection: PROJECTION,
            lens: Lens::default(),
            render_extent: UVec2::from(EXTENT),
            output_extent: UVec2::from(EXTENT),
            jitter: Vec2::ZERO,
            camera_cut: self.frame <= 2,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: self.frame,
            seed: 0,
        };
        let view = f
            .raster_view(&view_desc(self.history, eye, target))
            .unwrap();
        if let Some((history, eye, target)) = self.second {
            f.raster_view(&view_desc(history, eye, target)).unwrap();
        }
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        view
    }

    /// A material made in a frame of its own.
    fn material(&mut self, m: &MaterialGpu) -> MaterialId {
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &[],
                low_latency: None,
            })
            .unwrap();
        let id = f.materials().create(m).unwrap();
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        id
    }

    /// The tessellation figures of the last frame.
    fn stats(&mut self) -> TessellationStats {
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &[],
                low_latency: None,
            })
            .unwrap();
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        self.scenes.stats().tessellation
    }
}

/// A tessellated entry's generated and patch batches as `view`'s scene holds them after
/// its frame.
struct Generated {
    clusters: Vec<ProducerClusterGpu>,
    /// Empty where the entry keeps no dicing records.
    records: Vec<GeneratedClusterGpu>,
    positions: Vec<Vec3>,
    /// Empty where the entry keeps no previous positions.
    previous: Vec<Vec3>,
    attrs: Vec<[u32; 3]>,
    /// Uv set 1; empty where the entry keeps none.
    uv1: Vec<[f32; 2]>,
    /// The vertex color stream; empty where the entry keeps none.
    colors: Vec<[f32; 4]>,
    patch_clusters: Vec<ProducerClusterGpu>,
    patch_positions: Vec<Vec3>,
    patch_previous: Vec<Vec3>,
    state: ProducerStateGpu,
}

fn generated(view: &RasterView, entry: u32) -> Generated {
    let root = read_buffer(view.scene, 1)[0];
    let i = u64::from(entry);
    let b = read_buffer(root.batches.offset(i), 1)[0];
    let p = read_buffer(root.patches.offset(i), 1)[0];
    let count = |b: &ProducerBatch| {
        let [c, v] = read_buffer(b.cluster_count.cast::<[u32; 2]>(), 1)[0];
        (
            u64::from(c.min(b.max_clusters)),
            u64::from(v.min(b.max_vertices)),
        )
    };
    let (clusters, vertices) = count(&b);
    let (patch_clusters, patch_vertices) = count(&p);
    let v3 = |p: Vec<[f32; 3]>| p.into_iter().map(Vec3::from).collect();
    let previous = |b: &ProducerBatch, n| v3(optional(b.previous.cast(), n));
    let words: Vec<[half::f16; 4]> = optional(b.colors.cast(), vertices);
    Generated {
        uv1: optional(b.uv1.cast(), vertices),
        colors: words.iter().map(|c| c.map(half::f16::to_f32)).collect(),
        clusters: read_buffer(b.clusters, clusters),
        records: optional(b.generated, clusters),
        positions: v3(read_buffer(b.positions.cast(), vertices)),
        previous: previous(&b, vertices),
        attrs: read_buffer(b.attrs.cast(), vertices),
        patch_clusters: read_buffer(p.clusters, patch_clusters),
        patch_positions: v3(read_buffer(p.positions.cast(), patch_vertices)),
        patch_previous: previous(&p, patch_vertices),
        state: read_buffer(root.producer_state.offset(i), 1)[0],
    }
}

/// `n` elements at `p`; empty where `p` is null or `n` is 0.
fn optional<T: bytemuck::Pod>(p: GpuPtr<T>, n: u64) -> Vec<T> {
    if p.address().0 == 0 || n == 0 {
        Vec::new()
    } else {
        read_buffer(p, n)
    }
}

/// The undisplaced point at weights `w` of corners `p`, as the tessellator interpolates it.
fn interpolate(p: [Vec3; 3], w: [u32; 3]) -> Vec3 {
    let f = w.map(|x| x as f32 * (1.0 / tessellation::BARY_ONE as f32));
    p[0] * f[0] + p[1] * f[1] + p[2] * f[2]
}

/// The uv at weights `w` of corner uvs `uv`, as the tessellator interpolates it.
fn interpolate_uv(uv: [Vec2; 3], w: [u32; 3]) -> Vec2 {
    let f = w.map(|x| x as f32 * (1.0 / tessellation::BARY_ONE as f32));
    uv[0] * f[0] + uv[1] * f[1] + uv[2] * f[2]
}

/// One generated vertex: its index, its patch triangle (cluster, triangle), its weights in
/// that triangle and the triangle's corners.
struct Weighted {
    vertex: usize,
    patch: u32,
    w: [u32; 3],
    corners: [Vec3; 3],
    /// Last frame's corners, where the batch keeps them.
    previous: Option<[Vec3; 3]>,
    /// The corners' uvs.
    uvs: [Vec2; 3],
}

/// The triangles of generated cluster `k`: its pattern's, or a batch's own.
fn cluster_triangles(k: &ProducerClusterGpu) -> Vec<[u8; 3]> {
    if k.topology == tessellation::DIRECT_CLUSTER {
        read_buffer(k.triangles.cast::<[u8; 3]>(), u64::from(k.tri_count))
    } else {
        tessellation::pattern(u32::from(k.topology)).triangles
    }
}

/// The patch triangles of batched cluster `k`, whose record is `r`, each with its packed
/// fixed-point edge factors.
fn batch_triangles(k: &ProducerClusterGpu, r: &GeneratedClusterGpu) -> Vec<(u32, [u32; 2])> {
    let factors = read_buffer(
        k.triangles
            .cast::<u8>()
            .offset(tessellation::BATCH_FACTORS)
            .cast::<[u32; 2]>(),
        128,
    );
    (0..128)
        .filter(|&t| r.batched[t as usize / 32] & 1 << (t % 32) != 0)
        .map(|t| (t, factors[t as usize]))
        .collect()
}

/// The counts of the patterns that dice `g`'s clusters, a batch's patch triangles each.
fn diced_counts(g: &Generated) -> BTreeSet<[u32; 4]> {
    assert_eq!(g.records.len(), g.clusters.len(), "dicing records");
    let pattern = |q| tessellation::factor_pattern(q).counts;
    g.clusters
        .iter()
        .zip(&g.records)
        .flat_map(|(k, r)| {
            if k.topology == tessellation::DIRECT_CLUSTER {
                batch_triangles(k, r)
                    .into_iter()
                    .map(|(_, f)| pattern(tessellation::unpack_factors(f)))
                    .collect()
            } else {
                vec![tessellation::pattern(u32::from(k.topology)).counts]
            }
        })
        .collect()
}

/// The generated vertices of `g`, diced from the patches of `mesh`: a batched cluster's patch
/// vertices once per patch triangle that uses them.
fn vertex_weights(g: &Generated, mesh: &PatchMesh) -> Vec<Weighted> {
    assert_eq!(g.records.len(), g.clusters.len(), "dicing records");
    let mut out = Vec::new();
    for (k, r) in g.clusters.iter().zip(&g.records) {
        let patch = &g.patch_clusters[(r.patch >> 7) as usize];
        let cpu = mesh.clusters[patch.user as usize];
        let at = |c: u8| (patch.first_vertex + u32::from(c)) as usize;
        let weighted = |triangle: u32, vertex: usize, w: [u32; 3]| {
            let tri = mesh.triangles[(cpu[2] + triangle) as usize];
            Weighted {
                vertex,
                patch: (r.patch & !127) | triangle,
                w,
                corners: tri.map(|c| g.patch_positions[at(c)]),
                previous: (!g.patch_previous.is_empty())
                    .then(|| tri.map(|c| g.patch_previous[at(c)])),
                uvs: tri.map(|c| mesh.uvs[(cpu[0] + u32::from(c)) as usize]),
            }
        };
        if k.topology == tessellation::DIRECT_CLUSTER {
            // A batch's vertices are the patch vertices its patch triangles use, in order,
            // then each patch triangle's other pattern vertices; its triangles are each patch
            // triangle's pattern's over them.
            let batched = batch_triangles(k, r);
            let tri = |t: u32| mesh.triangles[(cpu[2] + t) as usize];
            let used: BTreeSet<u8> = batched.iter().flat_map(|&(t, _)| tri(t)).collect();
            let mut own = used.len();
            let mut triangles = Vec::new();
            for &(t, f) in &batched {
                let q = tessellation::unpack_factors(f);
                let pattern = tessellation::factor_pattern(q);
                let index = |v: u8| match v {
                    0..3 => used.range(..tri(t)[usize::from(v)]).count(),
                    _ => own + usize::from(v) - 3,
                };
                for (v, w) in pattern.weights(q).into_iter().enumerate() {
                    let vertex = k.first_vertex as usize + index(v as u8);
                    out.push(weighted(t, vertex, w));
                }
                triangles.extend(pattern.triangles.iter().map(|c| c.map(|v| index(v) as u8)));
                own += pattern.keys.len() - 3;
            }
            assert_eq!(own, usize::from(k.vertex_count), "batch vertices");
            assert_eq!(triangles, cluster_triangles(k), "batch triangles");
            continue;
        }
        let pattern = tessellation::pattern(u32::from(k.topology));
        let w = pattern.place(tessellation::unpack_factors(r.factors), r.corners, r.zeros);
        assert_eq!(w.len(), usize::from(k.vertex_count));
        for (i, &w) in w.iter().enumerate() {
            out.push(weighted(r.patch & 127, k.first_vertex as usize + i, w));
        }
    }
    out
}

/// The points of each patch triangle's edge vertices, by edge (its end points' bits,
/// sorted) and patch triangle.
type EdgePoints = BTreeMap<[[u32; 3]; 2], HashMap<u32, HashSet<[u32; 3]>>>;

fn edge_points(weights: &[Weighted], point: impl Fn(&Weighted) -> Vec3) -> EdgePoints {
    // Zeros of either sign are one point.
    let bits = |p: Vec3| p.to_array().map(|x| (x + 0.0).to_bits());
    let mut edges = EdgePoints::default();
    for v in weights {
        for e in 0..3 {
            if v.w[e] != 0 {
                continue;
            }
            let mut ends = [bits(v.corners[(e + 1) % 3]), bits(v.corners[(e + 2) % 3])];
            ends.sort_unstable();
            edges
                .entry(ends)
                .or_default()
                .entry(v.patch)
                .or_default()
                .insert(bits(point(v)));
        }
    }
    edges
}

#[test]
fn patch_triangles_of_one_segment_dice_whole_into_one_cluster_per_patch_cluster() {
    // A dice rate this coarse gives every edge one segment.
    let mut plane = Plane::build(1e6, RendererDesc::default().software_raster_pixels, SEAM_UV);
    let materials = [plane.material];
    let desc = ProducerDesc {
        previous_positions: true,
        ..plane.desc(&materials, 0, 4096)
    };
    let (eye, target) = (Vec3::new(0.3, 1.0, 0.5), Vec3::new(0.0, 0.0, -3.0));
    plane.frame(Some(&desc), eye, target, eye);
    let view = plane.frame(None, eye, target, eye);
    let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
    let stats = plane.stats();
    assert_eq!(stats.batched, stats.patches, "{stats:?}");
    assert_eq!(stats.subpatches, 0, "{stats:?}");
    assert_eq!(g.clusters.len(), g.patch_clusters.len(), "clusters");
    // Each patch vertex is one generated vertex, exactly where the patch holds it.
    let vertices: usize = g.clusters.iter().map(|k| usize::from(k.vertex_count)).sum();
    assert_eq!(vertices, g.patch_positions.len(), "generated vertices");
    let weights = vertex_weights(&g, &plane.mesh);
    for v in &weights {
        assert_eq!(
            g.positions[v.vertex].to_array(),
            interpolate(v.corners, v.w).to_array(),
            "vertex {}",
            v.vertex
        );
        assert_eq!(
            attr_uv(g.attrs[v.vertex]).to_array(),
            interpolate_uv(v.uvs, v.w).to_array(),
            "uv of vertex {}",
            v.vertex
        );
        let previous = v.previous.expect("previous corners");
        assert_eq!(
            g.previous[v.vertex].to_array(),
            interpolate(previous, v.w).to_array(),
            "previous of vertex {}",
            v.vertex
        );
    }
    assert_clean();
}

#[test]
fn tessellated_patches_dice_at_mixed_rates_with_bit_identical_shared_edges() {
    // The right half's uvs start at a repeat and a UDIM tile far from 0, where a half float's
    // steps are texels wide.
    let far = Vec2::new(37.3, 9.4871);
    let mut plane = Plane::build(4.0, RendererDesc::default().software_raster_pixels, far);
    let materials = [plane.material];
    let desc = ProducerDesc {
        previous_positions: true,
        ..plane.desc(&materials, 0, 4096)
    };
    let (eye, target) = (Vec3::new(0.3, 1.0, 0.5), Vec3::new(0.0, 0.0, -3.0));
    plane.frame(Some(&desc), eye, target, eye);
    let view = plane.frame(None, eye, target, eye);
    let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
    let stats = plane.stats();
    assert_eq!(stats.patches, 48, "{stats:?}");
    assert!(
        stats.subpatches > 2 * (stats.patches - stats.batched),
        "{stats:?}"
    );
    assert_eq!(
        stats.dice_dropped + stats.split_dropped + stats.weld_dropped,
        0,
        "{stats:?}"
    );
    let patterns = diced_counts(&g);
    assert!(patterns.len() > 10, "{} patterns", patterns.len());

    // Every vertex lies where the CPU interpolates its weights, exactly, and last frame's
    // position interpolates last frame's corners at the same weights. Its stored uv is the one
    // its displacement read, the patch corners' uvs interpolated, exactly.
    let weights = vertex_weights(&g, &plane.mesh);
    for v in &weights {
        assert_eq!(
            g.positions[v.vertex].to_array(),
            interpolate(v.corners, v.w).to_array(),
            "vertex {}",
            v.vertex
        );
        assert_eq!(
            attr_uv(g.attrs[v.vertex]).to_array(),
            interpolate_uv(v.uvs, v.w).to_array(),
            "uv of vertex {}",
            v.vertex
        );
        let previous = v.previous.expect("previous corners");
        assert_eq!(
            g.previous[v.vertex].to_array(),
            interpolate(previous, v.w).to_array(),
            "previous of vertex {}",
            v.vertex
        );
    }
    // The two patch triangles on each side of a shared edge put the same points on it.
    let edges = edge_points(&weights, |v| g.positions[v.vertex]);
    let mut shared = 0;
    for (ends, sides) in &edges {
        if sides.len() == 2 {
            let mut s = sides.values();
            let (a, b) = (s.next().unwrap(), s.next().unwrap());
            assert_eq!(a, b, "edge {ends:?}");
            assert!(a.len() >= 2, "edge {ends:?}");
            shared += 1;
        }
    }
    assert_eq!(shared, 62, "shared edges");
    // The right half's corner at the origin keeps its uv through the patch batch and the dice.
    assert!(
        g.attrs.iter().any(|&a| attr_uv(a) == far),
        "no vertex holds the uv {far}"
    );
    assert_clean();
}

/// The land between a triangle's corners puts its slope off by up to as many times what it does an
/// even one's as the circle through its corners is larger: far enough to turn it from the sun.
#[test]
fn few_diced_triangles_are_much_blunter_than_even_ones() {
    let dice_pixels = 2.0;
    let mut plane = Plane::new(dice_pixels);
    let materials = [plane.material];
    let desc = plane.desc(&materials, 0, 8192);
    let (mut seen, mut blunt) = (0.0, 0.0);
    // The view comes closer, so patches pass from whole ones to split ones edge by edge.
    for i in 0..3 {
        let eye = Vec3::new(0.3, 1.0, 1.5 - 0.6 * i as f32);
        let target = Vec3::new(0.0, 0.0, -3.0);
        let view = plane.frame((i == 0).then_some(&desc), eye, target, eye);
        let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
        for k in &g.clusters {
            for t in cluster_triangles(k) {
                let p = t.map(|c| g.positions[k.first_vertex as usize + usize::from(c)] - eye);
                let middle = (p[0] + p[1] + p[2]) / 3.0;
                let away = middle.length();
                if middle.angle_between(target - eye) > 0.5 * FOV_Y {
                    continue;
                }
                let sides = [0, 1, 2].map(|e| p[e].distance(p[(e + 1) % 3]));
                let twice = (p[1] - p[0]).cross(p[2] - p[0]).length();
                let solid = 0.5 * twice * eye.y / away.powi(3);
                let segment = away * dice_pixels * FOV_Y / EXTENT[1] as f32;
                seen += solid;
                // The circle's radius is the product of the sides over twice `twice`.
                if sides.iter().product::<f32>() > 2.0 * twice * 2.0 * segment {
                    blunt += solid;
                }
            }
        }
    }
    let share = 100.0 * blunt / seen;
    assert!(
        share < 1.0,
        "blunt triangles cover {share:.2}% of the plane seen"
    );
    assert_clean();
}

/// Per pixel of `view`: the distance to the producer surface the raster shows and to the
/// one the camera ray hits, 0 for none.
fn depths(view: &RasterView) -> Vec<tess_rays::Depths> {
    depths_under(view, MASK_OPAQUE)
}

fn depths_under(view: &RasterView, mask: u32) -> Vec<tess_rays::Depths> {
    let d = device();
    let n = u64::from(EXTENT[0] * EXTENT[1]);
    let out = d
        .gpu_malloc::<tess_rays::Depths>(MemoryKind::Readback, n, "depths")
        .unwrap();
    let mut root = d
        .gpu_malloc::<tess_rays::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    root.as_mut_slice().unwrap()[0] = tess_rays::Root {
        scene: view.scene,
        view: view.view,
        gbuffer: view.gbuffer,
        out: out.gpu(),
        mask,
        _pad0: 0,
        _pad1: 0,
    };
    let module = linked::KERNELS.module(&tess_rays::MODULE).unwrap();
    let p = pipeline(module, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::ACCEL_STRUCT);
    list.dispatch(&p, root.gpu(), [n.div_ceil(64) as u32, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    out.as_slice().unwrap().to_vec()
}

/// The unit normal of the rippled plane at (x, z) on side `right` of the seam.
fn ripple_normal(x: f32, z: f32, right: bool) -> Vec3 {
    let step = 1e-3;
    let h = |x: f32, z: f32| ripple(plane_uv(x, z, right));
    let dx = (h(x + step, z) - h(x - step, z)) / (2.0 * step);
    let dz = (h(x, z + step) - h(x, z - step)) / (2.0 * step);
    Vec3::new(-dx, 1.0, -dz).normalize()
}

/// Traced hits on a tessellated entry read the material of the patch they lie on, in an entry of a
/// few materials and then in one of as many as an entry can have.
#[test]
fn every_patch_of_a_tessellated_entry_gives_its_hits_its_material_however_many_it_has() {
    if !traced(true) {
        return;
    }
    let mut plane = Plane::new(2.0);
    let patches = plane.mesh.clusters.len();
    let color = |cluster: usize| [(cluster + 1) as f32 / 16.0; 3];
    // Cluster `c` takes the material `c` before the last.
    let own: Vec<MaterialId> = (0..patches)
        .rev()
        .map(|c| {
            plane.material(&MaterialGpu {
                base_color: color(c),
                base_weight: 1.0,
                flags: material_flags::DOUBLE_SIDED,
                ..MaterialGpu::zeroed()
            })
        })
        .collect();
    let (eye, target) = (Vec3::new(0.0, 5.0, -2.9), Vec3::new(0.0, 0.0, -3.0));
    for count in [patches, orr_pack::mesh::MAX_SECTIONS] {
        let mut materials = vec![plane.material; count - patches];
        materials.extend(&own);
        let desc = plane.desc(&materials, 0, 8192);
        plane.frame(Some(&desc), eye, target, eye);
        let view = plane.frame(None, eye, target, eye);
        let mut shown = vec![false; patches];
        for s in rays(&view, 1, MASK_OPAQUE) {
            // Rows are 1 m deep, two clusters each. Rays along their edges hit either side.
            let (x, z) = (s.origin[0], -s.origin[2]);
            let on_edge = x.abs() < 0.01 || (z - z.round()).abs() < 0.01;
            if s.traced_entry == 0 || on_edge {
                continue;
            }
            let cluster = 2 * z as usize + usize::from(x > 0.0);
            let got = Vec3::from(s.traced_words);
            assert!(
                got.abs_diff_eq(Vec3::from(color(cluster)), 1e-3),
                "{got} on cluster {cluster} of an entry of {count} materials"
            );
            shown[cluster] = true;
        }
        // The rays reach the first four rows.
        assert!(
            shown[..8].iter().all(|&s| s),
            "{shown:?} of {count} materials"
        );
    }
    assert_clean();
}

#[test]
fn a_displaced_plane_with_a_uv_seam_closes_in_raster_and_rays_with_normals_of_its_field() {
    if !traced(true) {
        return;
    }
    let mut plane = Plane::new(3.0);
    let materials = [plane.material];
    let desc = ProducerDesc {
        displaced_words: true,
        ..plane.desc(&materials, RIPPLE, 8192)
    };
    // The camera looks across the seam from one side; rates fall away from the focus at
    // the eye, and part of the plane is out of view.
    let (eye, target) = (Vec3::new(2.4, 0.8, -1.5), Vec3::new(-1.0, 0.0, -3.0));
    plane.frame(Some(&desc), eye, target, eye);
    for _ in 0..2 {
        plane.frame(None, eye, target, eye);
    }
    let view = plane.frame(None, eye, target, eye);
    let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
    let seen = depths(&view);
    let stats = plane.stats();
    assert!(stats.welded > 0, "{stats:?}");
    assert_eq!(
        stats.dice_dropped + stats.split_dropped + stats.weld_dropped,
        0,
        "{stats:?}"
    );
    let patterns = diced_counts(&g);
    assert!(patterns.len() > 10, "{} patterns", patterns.len());

    // Seam vertices took one displaced position: the two sides of every patch edge put
    // their vertices at the same displaced points.
    let weights = vertex_weights(&g, &plane.mesh);
    let edges = edge_points(&weights, |v| g.positions[v.vertex]);
    for (ends, sides) in &edges {
        if sides.len() == 2 {
            let mut s = sides.values();
            assert_eq!(s.next(), s.next(), "edge {ends:?}");
        }
    }

    // Bounds hold every displaced vertex.
    let lo = g.state.lo.map(unordered);
    let hi = g.state.hi.map(unordered);
    for p in &g.positions {
        assert!(
            (0..3).all(|k| lo[k] <= p[k] && p[k] <= hi[k]),
            "{p} outside {lo:?}..{hi:?}"
        );
    }
    assert!(
        hi[1] - lo[1] > 0.05,
        "the ripple moves the plane: {lo:?}..{hi:?}"
    );

    // No pixel inside the plane's footprint shows the background, through the raster or a
    // camera ray, and both agree on depth.
    let (mut inside, mut far_apart) = (0, 0);
    for (i, s) in seen.iter().enumerate() {
        if !in_footprint(eye, target, i, 0.05) {
            continue;
        }
        inside += 1;
        assert!(s.raster > 0.0, "pixel {i}: raster shows the background");
        assert!(s.traced > 0.0, "pixel {i}: the camera ray misses");
        assert_eq!(s.words, 3, "pixel {i}: words of other vertices");
        if (s.raster - s.traced).abs() > 1e-3 * s.traced {
            far_apart += 1;
        }
    }
    assert!(inside > EXTENT[0] * EXTENT[1] / 4, "{inside} pixels inside");
    assert!(
        far_apart * 1000 <= inside,
        "{far_apart} of {inside} disagree on depth"
    );

    // Written normals follow the displaced field away from the seam.
    let mut worst = 0.0f32;
    for (p, a) in g.positions.iter().zip(&g.attrs) {
        if p.x.abs() < 1e-4 {
            continue;
        }
        let n = Vec3::from(orr_pack::mesh::oct_decode(a[0]));
        let want = ripple_normal(p.x, p.z, p.x > 0.0);
        worst = worst.max(n.dot(want).clamp(-1.0, 1.0).acos());
    }
    assert!(worst < NORMAL_TOLERANCE, "normals within {worst} rad");
    assert_clean();
}

/// The unit direction of the camera ray through pixel `i`'s center.
fn pixel_ray(eye: Vec3, target: Vec3, i: usize) -> Vec3 {
    let aspect = EXTENT[0] as f32 / EXTENT[1] as f32;
    let (px, py) = ((i as u32 % EXTENT[0]) as f32, (i as u32 / EXTENT[0]) as f32);
    let ndc = Vec2::new(
        (px + 0.5) / EXTENT[0] as f32 * 2.0 - 1.0,
        1.0 - (py + 0.5) / EXTENT[1] as f32 * 2.0,
    );
    let t = (FOV_Y * 0.5).tan();
    look(eye, target) * Vec3::new(ndc.x * t * aspect, ndc.y * t, -1.0).normalize()
}

/// Whether the camera ray of pixel `i` crosses the plane's patches, lifted or lowered by up
/// to `reach`, inside their rectangle and away from its border.
fn in_footprint(eye: Vec3, target: Vec3, i: usize, reach: f32) -> bool {
    let d = pixel_ray(eye, target, i);
    if d.y >= -0.05 {
        return false;
    }
    let within = |y: f32| {
        let hit = eye + d * ((y - eye.y) / d.y);
        hit.x.abs() <= 1.9 && hit.z <= -0.1 && hit.z >= -5.9
    };
    within(reach) && within(-reach)
}

/// Radians between a written normal and the field's, at most (0.0007 measured): central
/// differences and the 16-bit octahedral code.
const NORMAL_TOLERANCE: f32 = 0.003;

/// `producer.slang`'s `unordered`.
fn unordered(u: u32) -> f32 {
    f32::from_bits(if u & 0x8000_0000 != 0 {
        u & 0x7fff_ffff
    } else {
        !u
    })
}

/// A tessellated entry's rate goes by the frames that ask for the most of the room its patches leave.
/// No frame leaves anything out, the first one neither, and while all fits the rate changes too
/// little from frame to frame to see.
#[test]
fn tessellation_steers_its_rate_by_the_frames_that_ask_for_the_most() {
    let (eye, target) = (Vec3::new(0.0, 0.6, 0.2), Vec3::new(0.0, 0.0, -3.0));
    let far = Vec3::new(0.0, 60.0, 40.0);
    let rate = |plane: &mut Plane, desc: Option<&ProducerDesc<'_>>, focus| {
        plane.frame(desc, eye, target, focus);
        let stats = plane.stats();
        assert_eq!(stats.dice_dropped + stats.split_dropped, 0, "{stats:?}");
        stats.lowest_rate_scale
    };

    let mut plane = Plane::new(2.0);
    let materials = [plane.material];
    let desc = plane.desc(&materials, 0, 640);
    let first = rate(&mut plane, Some(&desc), eye);
    assert!(first < 0.9, "rate scale {first}");
    // The first frame that counts, as no view had seen the plane before.
    rate(&mut plane, None, eye);
    // The focus comes near for one frame in 40, and the frames between have room to spare.
    let rates = Vec::from_fn(240, |i| {
        rate(&mut plane, None, if i % 40 == 39 { eye } else { far })
    });
    for (i, w) in rates.windows(2).enumerate() {
        let step = w[1] / w[0];
        assert!((step - 1.0).abs() < 0.011, "frame {i}: a step of {step}");
    }
    let settled = &rates[160..];
    let (lo, hi) = settled
        .iter()
        .fold((f32::MAX, 0.0f32), |(lo, hi), &r| (lo.min(r), hi.max(r)));
    assert!(hi < 0.95 && hi < 1.05 * lo, "rate scales {lo} to {hi}");
    // It climbs back once no frame asks for much any more.
    let last = Vec::from_fn(300, |_| rate(&mut plane, None, far));
    assert_eq!(last[299], 1.0, "rate scale after recovering");

    // Patches that take nearly all the entry has, but ask for nothing more, keep the full rate.
    let mut plane = Plane::new(2.0);
    let materials = [plane.material];
    let desc = plane.desc(&materials, 0, plane.mesh.clusters.len() as u32 + 1);
    let rates = Vec::from_fn(20, |i| rate(&mut plane, (i == 0).then_some(&desc), far));
    assert_eq!(rates, [1.0; 20], "rate scales of a nearly full entry");
    assert_clean();
}

/// The first frame, which no view has seen yet, asks for far more than those after it, and doesn't
/// hold their rate down.
#[test]
fn tessellation_does_not_steer_its_rate_by_a_frame_before_any_view() {
    // Most of the plane is beside the view, which only the frames after the first can tell.
    let (eye, target) = (Vec3::new(0.0, 0.6, 0.2), Vec3::new(3.0, 0.6, 0.2));
    let mut plane = Plane::new(2.0);
    let materials = [plane.material];
    let desc = plane.desc(&materials, 0, 256);
    let mut first = Some(&desc);
    let [early, settled] = [3, 200].map(|frames| {
        for _ in 0..frames {
            plane.frame(first.take(), eye, target, eye);
        }
        plane.stats().lowest_rate_scale
    });
    assert!(early > 0.9 * settled, "rate scales {early}, then {settled}");
    assert_clean();
}

/// No frame leaves out any of what the patches are cut into, though it asks for far more than fits,
/// grows otherwise than with the square of the rate or has no room beside the patches at all, and
/// the rate of a still view never jumps.
#[test]
fn tessellation_leaves_nothing_out_whatever_its_patches_ask_for() {
    let (eye, target) = (Vec3::new(0.0, 0.6, 0.2), Vec3::new(0.0, 0.0, -3.0));
    let rates = |capacity: u32, user_tag: u32, foci: &mut dyn Iterator<Item = Vec3>| {
        let mut plane = Plane::new(2.0);
        let materials = [plane.material];
        let desc = ProducerDesc {
            user_tag,
            ..plane.desc(&materials, LIFTED * u8::from(user_tag != 0), capacity)
        };
        let mut first = Some(&desc);
        let mut rates = Vec::new();
        for focus in foci {
            plane.frame(first.take(), eye, target, focus);
            let stats = plane.stats();
            assert_eq!(stats.dice_dropped + stats.split_dropped, 0, "{stats:?}");
            rates.push(stats.lowest_rate_scale);
        }
        rates
    };
    let above = |height: f32| Vec3::new(0.0, height, -3.0);

    // The focus comes down on an entry with room for its patches alone.
    let patches = PatchMesh::new(SEAM_UV).clusters.len() as u32;
    rates(patches, 0, &mut (0..60).map(|i| above(60.0 - i as f32)));

    // What a curved surface asks for grows with the rate itself.
    let curved = rates(2 * patches, 1, &mut std::iter::repeat_n(eye, 8));
    assert!(curved[7] > 0.0, "rate scales {curved:?}");

    // All patches come to need clusters of their own at about one rate, below which they need none.
    let still = rates(2 * patches, 0, &mut std::iter::repeat_n(above(15.0), 300));
    assert!(still[299] > 0.0 && still[299] < 1.0, "{}", still[299]);
    for (i, w) in still.windows(2).enumerate() {
        let step = w[1] / w[0];
        assert!((step - 1.0).abs() < 0.011, "frame {i}: a step of {step}");
    }
    assert_clean();
}

/// Edges judged unseen in the frame the plane moves to `end`, after two frames at `start`, the
/// camera high above it and the whole plane in view at both.
fn unseen_after_move(start: Vec3, end: Vec3) -> u32 {
    let mut plane = Plane::new(1.0);
    let materials = [plane.material];
    let desc = plane.desc(&materials, 0, 8192);
    let (eye, target) = (Vec3::new(0.0, 5.0, 2.5), Vec3::new(0.0, -0.5, -3.0));
    plane.translation = start;
    plane.frame(Some(&desc), eye, target, eye);
    plane.frame(None, eye, target, eye);
    plane.translation = end;
    plane.frame(None, eye, target, eye);
    let stats = plane.stats();
    assert!(
        stats.subpatches > 4 * (stats.patches - stats.batched),
        "{stats:?}"
    );
    assert_eq!(stats.dice_dropped + stats.split_dropped, 0, "{stats:?}");
    assert_eq!(stats.lowest_rate_scale, 1.0, "{stats:?}");
    stats.unseen_edges
}

#[test]
fn an_entry_moving_away_from_last_frames_view_keeps_the_rate_of_what_it_saw() {
    // One meter down, deeper than any edge's test sphere, behind where last frame's depth holds
    // the plane: its edges were seen there.
    let end = Vec3::new(0.0, -1.0, 0.0);
    let still = unseen_after_move(end, end);
    assert_eq!(still, 0, "edges unseen on the still plane");
    let receding = unseen_after_move(Vec3::ZERO, end);
    assert_eq!(receding, still, "edges unseen on the receding plane");
    assert_clean();
}

/// A generated subpatch's record: its patch, corners, factors and zero weights.
type Subpatch = (u32, [u32; 6], [u32; 2], u32);

/// The plane's subpatches after frames of a view at `eye` looking at `target`, each frame adding
/// the foci `foci` and then `eye`, and rendering `second`, an eye and target, after the view:
/// their records, sorted, and the last frame's tessellation figures.
fn diced(
    eye: Vec3,
    target: Vec3,
    foci: &[Vec3],
    second: Option<(Vec3, Vec3)>,
) -> (Vec<Subpatch>, TessellationStats) {
    let mut plane = Plane::new(1.0);
    let materials = [plane.material];
    let desc = plane.desc(&materials, 0, 8192);
    plane.before = foci.to_vec();
    plane.second = second.map(|(eye, target)| {
        let history = plane.scenes.create_view_history().unwrap();
        (history, eye, target)
    });
    let mut view = plane.frame(Some(&desc), eye, target, eye);
    for _ in 0..3 {
        view = plane.frame(None, eye, target, eye);
    }
    let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
    // A batch's patch triangles each as a record of their own.
    let mut records: Vec<_> = g
        .clusters
        .iter()
        .zip(&g.records)
        .flat_map(|(k, r)| {
            if k.topology == tessellation::DIRECT_CLUSTER {
                batch_triangles(k, r)
                    .into_iter()
                    .map(|(t, f)| (r.patch | t, [0; 6], f, 0))
                    .collect()
            } else {
                vec![(r.patch, r.corners, r.factors, r.zeros)]
            }
        })
        .collect();
    records.sort_unstable();
    let stats = plane.stats();
    assert_eq!(stats.dice_dropped + stats.split_dropped, 0, "{stats:?}");
    assert_eq!(stats.lowest_rate_scale, 1.0, "{stats:?}");
    (records, stats)
}

#[test]
fn a_focus_a_kilometer_away_leaves_the_plane_diced_as_its_view_alone_dices_it() {
    // High above the plane, which the view holds whole.
    let (eye, target) = (Vec3::new(0.0, 5.0, 2.5), Vec3::new(0.0, -0.5, -3.0));
    let far = eye + Vec3::new(1000.0, 0.0, 0.0);
    let (alone, stats) = diced(eye, target, &[], None);
    assert!(
        stats.subpatches > 4 * (stats.patches - stats.batched),
        "{stats:?}"
    );
    assert_eq!(stats.unseen_edges, 0, "{stats:?}");
    // The far focus first anchors the render origin a kilometer from the plane.
    for foci in [[eye, far], [far, eye]] {
        let (both, stats) = diced(eye, target, &foci, None);
        assert_eq!(stats.unseen_edges, 0, "foci {foci:?}: {stats:?}");
        assert!(
            both == alone,
            "foci {foci:?}: {} subpatches against {} for the view's focus alone",
            both.len(),
            alone.len()
        );
    }
    assert_clean();
}

#[test]
fn an_edge_only_the_second_of_two_views_saw_dices_at_the_full_rate() {
    let eye = Vec3::new(0.0, 5.0, 2.5);
    // At the plane, which it holds whole, and away from it.
    let (toward, away) = (Vec3::new(0.0, -0.5, -3.0), Vec3::new(0.0, 5.0, 10.0));
    let (seen, _) = diced(eye, toward, &[], None);
    let (unseen, stats) = diced(eye, away, &[], None);
    assert!(stats.unseen_edges > 0, "{stats:?}");
    assert!(
        unseen.len() < seen.len(),
        "the unseen plane dices as finely"
    );
    let (second, stats) = diced(eye, away, &[], Some((eye, toward)));
    assert_eq!(stats.unseen_edges, 0, "{stats:?}");
    assert!(
        second == seen,
        "{} subpatches against {} for the second view alone",
        second.len(),
        seen.len()
    );
    assert_clean();
}

#[test]
fn texture_displacement_moves_patches_along_the_normal_by_the_materials_texture() {
    let double = Mat3::from_diagonal(Vec3::splat(2.0));
    textured_heights(Mat3::IDENTITY, 1.0);
    // A mesh space length scales with the entry, in whose space a generated point stands.
    textured_heights(double, 1.0);
    // Heights across the surface follow its uvs: u up x, and t, against the cook's v, down z.
    moved_patches(Mat3::IDENTITY, 1.0, [0.3, -0.2], true);
    moved_patches(double, 1.0, [0.3, -0.2], true);
    // Uvs that span no surface give those heights no direction.
    moved_patches(double, 1.0, [0.3, -0.2], false);
}

/// A plane placed by `linear` displaces by the texture's height times `share` along y in the
/// entry's space.
fn textured_heights(linear: Mat3, share: f32) {
    moved_patches(linear, share, [0.0; 2], true);
}

/// [`textured_heights`] with heights of `across` along u and t, which `share` scales too, on a
/// plane of one uv everywhere unless `uvs`.
fn moved_patches(linear: Mat3, share: f32, across: [f32; 2], uvs: bool) {
    let d = device();
    // Halves an exact shift of uv apart, so the directions their uvs give agree to the bit.
    let seam = Vec2::new(0.375, 0.125);
    let mut plane = Plane::build(4.0, RendererDesc::default().software_raster_pixels, seam);
    plane.linear = linear;
    if !uvs {
        let attrs = plane.gpu[1].as_mut_slice().unwrap();
        bytemuck::cast_slice_mut::<u8, [u32; 3]>(attrs)
            .iter_mut()
            .for_each(|a| [a[1], a[2]] = [0; 2]);
    }
    // Every texel of a 4 x 4 R16 displacement texture at 0.75.
    let texel = (0.75f32 * 65535.0).round() as u16;
    let desc = TextureDesc::d2(Format::R16Unorm, 4, 4, TextureUsage::SAMPLED);
    let texture = d
        .create_texture(&desc, TextureMemory::Dedicated, "displacement texture")
        .unwrap();
    let mut staging = d
        .gpu_malloc::<u16>(MemoryKind::Upload, 16, "displacement texels")
        .unwrap();
    staging.as_mut_slice().unwrap().fill(texel);
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.discard(&texture);
    list.copy_to_texture(
        &texture,
        &TextureRegion::whole_mip(&desc, 0),
        staging.gpu().cast(),
    );
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    let slot = d.alloc_image_slot().unwrap();
    let mut m = MaterialGpu::zeroed();
    m.base_color = [0.5; 3];
    m.base_weight = 1.0;
    m.flags = material_flags::DOUBLE_SIDED | material_flags::DISPLACED;
    m.textures = [TextureIndex::NONE; orr_pack::material::slot::COUNT];
    m.textures[orr_pack::material::slot::DISPLACEMENT] =
        d.write_sampled(slot, &texture, &orr_gpu::ViewDesc::default());
    m.samplers[orr_pack::material::slot::DISPLACEMENT].sampler =
        d.sampler(&SamplerDesc::default()).unwrap();
    m.displacement_scale = 0.2;
    m.displacement_offset = -0.1;
    if across != [0.0; 2] {
        m.flags |= material_flags::DISPLACED_TANGENT;
        m.displacement_tangent = [0.0, across[0], 0.0, across[1]];
    }
    let material = plane.material(&m);
    let materials = [material];
    let desc = plane.desc(&materials, 0, 4096);
    let (eye, target) = (Vec3::new(0.3, 1.0, 0.5), Vec3::new(0.0, 0.0, -3.0));
    plane.frame(Some(&desc), eye, target, eye);
    let view = plane.frame(None, eye, target, eye);
    let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
    let stats = plane.stats();
    // The same texel and the same directions on both sides of the seam: nothing for the weld
    // to move.
    assert_eq!(stats.welded, 0, "{stats:?}");
    let want = share * (0.2 * f32::from(texel) / 65535.0 - 0.1);
    assert!(!g.positions.is_empty());
    if across != [0.0; 2] {
        let moved = across.map(|a| if uvs { share * a } else { 0.0 });
        let lowest_x = g.positions.iter().map(|p| p.x).fold(f32::MAX, f32::min);
        let highest_z = g.positions.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        assert!((lowest_x + 2.0 - moved[0]).abs() < 1e-4, "{lowest_x}");
        assert!((highest_z + moved[1]).abs() < 1e-4, "{highest_z}");
    }
    for (p, a) in g.positions.iter().zip(&g.attrs) {
        assert!((p.y - want).abs() < 1e-4, "{p} against height {want}");
        let n = Vec3::from(orr_pack::mesh::oct_decode(a[0]));
        assert!(n.dot(Vec3::Y) > 0.9999, "normal {n}");
    }
    d.free_image_slot_after_submitted(slot);
    assert_clean();
}

/// Pixels whose depth may jump in a step: a thin subpatch beside a count change can win a
/// pixel or two through its extended plane, while a pop moves a whole region.
const ISOLATED: usize = 16;

/// The largest change of raster depth, past the [`ISOLATED`] largest, between consecutive
/// frames as the focus rises from the eye by 2 m in `steps`, the camera still over the
/// rippled plane, and the pattern counts of the first and the last frame. The plane has no
/// seam: where a seam's sides displace differently, the weld closes it with a wall whose
/// width follows the pattern beside it, which jumps as counts change.
fn rate_sweep(steps: u32) -> (f32, [BTreeSet<[u32; 4]>; 2]) {
    let (eye, target) = (Vec3::new(0.2, 1.4, 0.6), Vec3::new(0.0, 0.0, -3.0));
    let focus = |i: u32| eye + Vec3::Y * (2.0 * i as f32 / steps as f32);
    let mut plane = Plane::build(
        8.0,
        RendererDesc::default().software_raster_pixels,
        Vec2::ZERO,
    );
    let materials = [plane.material];
    let desc = plane.desc(&materials, RIPPLE, 8192);
    plane.frame(Some(&desc), eye, target, focus(0));
    plane.frame(None, eye, target, focus(0));
    let held = entry(&plane.scenes, plane.scene, PLANE);
    let counts = |view: &RasterView| diced_counts(&generated(view, held));
    let view = plane.frame(None, eye, target, focus(0));
    let first = counts(&view);
    let mut last = depths(&view);
    let mut worst = 0.0f32;
    let mut view = view;
    for i in 1..=steps {
        view = plane.frame(None, eye, target, focus(i));
        let d = depths(&view);
        let mut moved: Vec<f32> = last
            .iter()
            .zip(&d)
            .filter(|(a, b)| a.raster > 0.0 && b.raster > 0.0)
            .map(|(a, b)| (a.raster - b.raster).abs())
            .collect();
        moved.sort_by(|a, b| b.total_cmp(a));
        worst = worst.max(moved[ISOLATED]);
        last = d;
    }
    // Nothing dropped and the rate never stepped, which would move the surface at once.
    let stats = plane.stats();
    assert_eq!(stats.dice_dropped + stats.split_dropped, 0, "{stats:?}");
    assert_eq!(stats.lowest_rate_scale, 1.0, "{stats:?}");
    (worst, [first, counts(&view)])
}

#[test]
fn rates_moving_through_count_changes_move_the_displaced_surface_without_steps() {
    if !traced(true) {
        return;
    }
    // Pattern counts change along the sweep, yet the surface only moves as far as the rates
    // do: four times the steps move it a quarter as far per step, where a pop would stay.
    let (coarse, counts) = rate_sweep(6);
    let (fine, _) = rate_sweep(24);
    assert_ne!(counts[0], counts[1], "the sweep changes pattern counts");
    assert!(coarse > 0.0, "the surface moves");
    assert!(
        fine < 0.4 * coarse,
        "largest step {fine} m in 24 steps against {coarse} m in 6"
    );
    assert_clean();
}

/// Displacement id of `surfaces/lifted.slang` in the suite's linked kernels.
const LIFTED: u8 = 3;

/// Segments are as long as the displacement says, also on edges that the screen asks for less than
/// one of, vertices take its normals, and what it lifts out of the entry's reach is seen there.
#[test]
fn a_displacement_sets_its_segments_normals_and_bounds() {
    let mut plane = Plane::new(2.0);
    let materials = [plane.material];
    let desc = plane.desc(&materials, LIFTED, 8192);
    // The whole lifted plane is in view, in front of where it was.
    let (eye, target) = (Vec3::new(0.0, 8.0, 2.5), Vec3::new(0.0, 2.5, -3.0));
    let far = Vec3::new(0.0, 60.0, 40.0);
    plane.frame(Some(&desc), eye, target, far);
    for _ in 0..2 {
        plane.frame(None, eye, target, far);
    }
    let view = plane.frame(None, eye, target, far);
    let g = generated(&view, entry(&plane.scenes, plane.scene, PLANE));
    let stats = plane.stats();
    assert_eq!(stats.unseen_edges, 0, "{stats:?}");
    assert_eq!(g.clusters.len(), 48, "a cluster for each patch triangle");
    for [a, b, c, _] in diced_counts(&g) {
        // Sides of 1 m, and the diagonal between them.
        let mut edges = [a, b, c];
        edges.sort_unstable();
        assert_eq!(edges, [5, 5, 7]);
    }
    for (p, a) in g.positions.iter().zip(&g.attrs) {
        assert_eq!(p.y, 3.0);
        let n = Vec3::from(orr_pack::mesh::oct_decode(a[0]));
        assert!(n.dot(Vec3::new(0.6, 0.8, 0.0)) > 0.9999, "normal {n}");
    }
    assert_clean();
}

/// Displacement id of `surfaces/cliffs.slang` in the suite's linked kernels.
const CLIFFS: u8 = 2;

#[test]
fn steep_cliffs_draw_stretched_diced_triangles_in_hardware_without_holes() {
    if !traced(true) {
        return;
    }
    let (eye, target) = (Vec3::new(1.8, 1.1, 0.4), Vec3::new(-0.6, 0.0, -3.0));
    // With a low software limit most diced clusters are split by size between the paths;
    // without the software raster every cluster draws in hardware.
    let render = |software_pixels: f32| {
        let mut plane = Plane::build(3.0, software_pixels, SEAM_UV);
        let materials = [plane.material];
        let desc = ProducerDesc {
            displacement_reach: 0.2,
            ..plane.desc(&materials, CLIFFS, 16_384)
        };
        plane.frame(Some(&desc), eye, target, eye);
        for _ in 0..2 {
            plane.frame(None, eye, target, eye);
        }
        let view = plane.frame(None, eye, target, eye);
        let counts: Vec<u32> = read_buffer(view.counts, 8);
        let clusters = visible_clusters(&view);
        let stats = plane.stats();
        assert_eq!(
            stats.dice_dropped + stats.split_dropped + stats.weld_dropped,
            0,
            "{stats:?}"
        );
        (depths(&view), clusters, counts)
    };
    let (split, clusters, counts) = render(8.0);
    let by_size = clusters
        .iter()
        .filter(|c| c.flags & VISIBLE_BY_SIZE != 0)
        .count();
    assert!(by_size > 0, "no cluster split by size");
    assert!(counts[5] > 0 && counts[7] > 0, "draws {counts:?}");
    let (hardware, _, _) = render(0.0);

    let (mut inside, mut differ) = (0, 0);
    for (i, (s, h)) in split.iter().zip(&hardware).enumerate() {
        if !in_footprint(eye, target, i, 0.2) {
            continue;
        }
        inside += 1;
        assert!(s.traced > 0.0, "pixel {i}: the camera ray misses");
        assert!(
            s.raster > 0.0,
            "pixel {i}: the split raster shows the background"
        );
        assert!(
            h.raster > 0.0,
            "pixel {i}: the hardware raster shows the background"
        );
        // Both paths snap and sample alike; pixels on an edge between a wall and the
        // ground behind it may go to either.
        if (s.raster - h.raster).abs() > 1e-3 * h.raster {
            differ += 1;
        }
    }
    assert!(inside > EXTENT[0] * EXTENT[1] / 4, "{inside} pixels inside");
    assert!(
        differ * 100 <= inside,
        "{differ} of {inside} pixels differ from the hardware raster"
    );
    assert_clean();
}

/// A cube with one infinitely sharp edge, an icosahedron (triangles around valence-5
/// points) with a semi-sharp edge and a pentagonal prism with a sharp corner, side by side
/// along x, each closed and wound outward, with planar uvs.
fn closed_cages() -> CageInput {
    let mut c = CageInput::default();
    let mut add = |points: Vec<Vec3>, faces: Vec<Vec<u32>>, at: Vec3| {
        let base = c.positions.len() as u32;
        for f in faces {
            // Wound so the face's normal points away from the shape's center.
            let p: Vec<Vec3> = f.iter().map(|&i| points[i as usize]).collect();
            let mut n = Vec3::ZERO;
            for k in 0..p.len() {
                n += p[k].cross(p[(k + 1) % p.len()]);
            }
            let mut f: Vec<u32> = f.iter().map(|&i| base + i).collect();
            if n.dot(p.iter().sum::<Vec3>()) < 0.0 {
                f.reverse();
            }
            c.face_counts.push(f.len() as u32);
            c.face_indices.extend(f);
        }
        c.positions.extend(points.iter().map(|&p| p + at));
        base
    };
    let cube: Vec<Vec3> = Vec::from_fn(8, |i| {
        let b = |k: u32| if i & (1 << k) != 0 { 0.5 } else { -0.5 };
        Vec3::new(b(0), b(1), b(2))
    });
    let cube_faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let first = add(
        cube,
        cube_faces.iter().map(|f| f.to_vec()).collect(),
        Vec3::new(-2.0, 0.0, 0.0),
    );
    c.creases.push(Crease {
        edge: [first, first + 1],
        sharpness: 10.0,
    });
    let phi = (1.0 + 5f32.sqrt()) / 2.0;
    let mut ico = Vec::new();
    for a in [-1.0, 1.0] {
        for b in [-phi, phi] {
            ico.push(Vec3::new(0.0, a, b));
            ico.push(Vec3::new(a, b, 0.0));
            ico.push(Vec3::new(b, 0.0, a));
        }
    }
    let mut ico_faces = Vec::new();
    for i in 0..12 {
        for j in i + 1..12 {
            for k in j + 1..12 {
                let edge = |a: usize, b: usize| (ico[a].distance(ico[b]) - 2.0).abs() < 1e-4;
                if edge(i, j) && edge(j, k) && edge(i, k) {
                    ico_faces.push(vec![i as u32, j as u32, k as u32]);
                }
            }
        }
    }
    assert_eq!(ico_faces.len(), 20);
    let ico: Vec<Vec3> = ico.iter().map(|p| *p * 0.4).collect();
    let [a, b] = [ico_faces[0][0], ico_faces[0][1]];
    let first = add(ico, ico_faces, Vec3::ZERO);
    c.creases.push(Crease {
        edge: [first + a, first + b],
        sharpness: 2.5,
    });
    let mut prism = Vec::new();
    for y in [-0.5, 0.5] {
        for k in 0..5 {
            let a = std::f32::consts::TAU * k as f32 / 5.0;
            prism.push(Vec3::new(0.6 * a.cos(), y, 0.6 * a.sin()));
        }
    }
    let mut prism_faces = vec![(0..5).collect::<Vec<u32>>(), (5..10).collect()];
    for k in 0..5 {
        prism_faces.push(vec![k, (k + 1) % 5, 5 + (k + 1) % 5, 5 + k]);
    }
    let first = add(prism, prism_faces, Vec3::new(2.0, 0.0, 0.0));
    c.corners.push(Corner {
        point: first + 5,
        sharpness: 3.0,
    });
    let values = c
        .positions
        .iter()
        .map(|p| Vec2::new(p.x + 0.4 * p.y, p.z + 0.3 * p.y) * 0.5)
        .collect();
    c.uvs.push(CageUv {
        values: CageValues::FaceVarying(FaceVarying {
            values,
            indices: c.face_indices.clone(),
        }),
        set: 0,
        faces: Vec::new(),
    });
    c
}

/// A box arm of three rings along y, skinned to a root joint at y = 0 and a tip joint at
/// y = 1 under a SkelRoot, cooked as a cage.
const ARM: &str = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def Xform "World"
{
    def SkelRoot "Arm"
    {
        def Skeleton "Rig"
        {
            uniform token[] joints = ["Root", "Root/Tip"]
            uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
            uniform matrix4d[] restTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
        }

        def Mesh "Body" (
            prepend apiSchemas = ["MaterialBindingAPI", "SkelBindingAPI"]
        )
        {
            uniform token subdivisionScheme = "catmullClark"
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7, 4, 5, 9, 8, 5, 6, 10, 9, 6, 7, 11, 10, 7, 4, 8, 11, 3, 2, 1, 0, 8, 9, 10, 11]
            point3f[] points = [(-0.3, 0, -0.3), (-0.3, 0, 0.3), (0.3, 0, 0.3), (0.3, 0, -0.3), (-0.3, 1, -0.3), (-0.3, 1, 0.3), (0.3, 1, 0.3), (0.3, 1, -0.3), (-0.3, 2, -0.3), (-0.3, 2, 0.3), (0.3, 2, 0.3), (0.3, 2, -0.3)]
            int[] primvars:skel:jointIndices = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0] (
                elementSize = 2
                interpolation = "vertex"
            )
            float[] primvars:skel:jointWeights = [1, 0, 1, 0, 1, 0, 1, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 0, 1, 0, 1, 0, 1, 0] (
                elementSize = 2
                interpolation = "vertex"
            )
            rel skel:skeleton = </World/Arm/Rig>
            rel material:binding = </World/Looks/Skin>
        }
    }

    def Scope "Looks"
    {
        def Material "Skin"
        {
            token outputs:surface.connect = </World/Looks/Skin/S.outputs:surface>
            def Shader "S"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.6, 0.5, 0.4)
                token outputs:surface
            }
        }
    }
}
"#;

/// A cube cage stretched to twice its height, of a material that raises it by [`RAISED`].
const STRETCHED: &str = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def Mesh "Box" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{
    uniform token subdivisionScheme = "catmullClark"
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 3, 7, 6, 2, 0, 4, 7, 3, 1, 2, 6, 5]
    point3f[] points = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]
    float3 xformOp:scale = (1, 2, 1)
    uniform token[] xformOpOrder = ["xformOp:scale"]
    rel material:binding = </Looks/Raised>
}

def Scope "Looks"
{
    def Material "Raised"
    {
        token outputs:surface.connect = </Looks/Raised/S.outputs:surface>
        token outputs:displacement.connect = </Looks/Raised/S.outputs:displacement>
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.6, 0.5, 0.4)
            float inputs:displacement = 0.05
            token outputs:surface
            token outputs:displacement
        }
    }
}
"#;

/// Strands of two materials on the arm's skeleton: `Hair` of uneven lengths, whose colors change
/// along them, with the uvs and skin of [`ALONG`] or [`WHOLE`], and `Brow`.
const HAIR: &str = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def SkelRoot "Head" (
    prepend apiSchemas = ["SkelBindingAPI"]
)
{
    rel skel:skeleton = </Head/Rig>

    def Skeleton "Rig"
    {
        uniform token[] joints = ["Root", "Root/Tip"]
        uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
        uniform matrix4d[] restTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
    }

    def BasisCurves "Hair" (
        prepend apiSchemas = ["MaterialBindingAPI", "SkelBindingAPI"]
    )
    {
        uniform token type = "linear"
        int[] curveVertexCounts = [3, 4, 2]
        point3f[] points = [(0, 0, 0), (0, 1, 0), (0.1, 2, 0), (0.3, 0, 0), (0.3, 0.6, 0), (0.3, 1.2, 0), (0.4, 1.8, 0.1), (-0.3, 0, 0), (-0.3, 1.5, 0)]
        float[] widths = [0.04, 0.03, 0.02, 0.05, 0.04, 0.03, 0.01, 0.06, 0.02] (
            interpolation = "vertex"
        )
        UVS
        color3f[] primvars:displayColor = [(1, 0, 0), (0.5, 0, 0), (0, 0, 0), (0, 1, 0), (0, 0.7, 0), (0, 0.3, 0), (0, 0, 0), (0, 0, 1), (0, 0, 0)] (
            interpolation = "vertex"
        )
        int[] primvars:skel:jointIndices = JOINTS (
            elementSize = 2
            interpolation = "vertex"
        )
        float[] primvars:skel:jointWeights = WEIGHTS (
            elementSize = 2
            interpolation = "vertex"
        )
        rel material:binding = </Looks/Painted>
    }

    def BasisCurves "Brow" (
        prepend apiSchemas = ["MaterialBindingAPI", "SkelBindingAPI"]
    )
    {
        uniform token type = "linear"
        int[] curveVertexCounts = [2, 3]
        point3f[] points = [(0, 0, 0.5), (0, 0.4, 0.5), (0.2, 0, 0.5), (0.2, 0.2, 0.5), (0.2, 0.4, 0.6)]
        float[] widths = [0.02] (
            interpolation = "constant"
        )
        int[] primvars:skel:jointIndices = [0] (
            elementSize = 1
            interpolation = "constant"
        )
        float[] primvars:skel:jointWeights = [1] (
            elementSize = 1
            interpolation = "constant"
        )
        rel material:binding = </Looks/Plain>
    }
}

def Scope "Looks"
{
    def Material "Painted"
    {
        token outputs:surface.connect = </Looks/Painted/S.outputs:surface>
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Looks/Painted/Color.outputs:result>
            token outputs:surface
        }
        def Shader "Color"
        {
            uniform token info:id = "UsdPrimvarReader_float3"
            string inputs:varname = "displayColor"
            float3 outputs:result
        }
    }
    def Material "Plain"
    {
        token outputs:surface.connect = </Looks/Plain/S.outputs:surface>
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.2, 0.1, 0.05)
            token outputs:surface
        }
    }
}
"#;

/// `UVS`, `JOINTS` and `WEIGHTS` of [`HAIR`] that change along the strands.
const ALONG: [&str; 3] = [
    r#"texCoord2f[] primvars:st = [(0, 0), (0, 0.5), (0, 1), (0.5, 0), (0.5, 0.3), (0.5, 0.6), (0.5, 1), (1, 0), (1, 1)] (
            interpolation = "vertex"
        )"#,
    "[0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0]",
    "[1, 0, 0.5, 0.5, 1, 0, 1, 0, 0.75, 0.25, 0.75, 0.25, 1, 0, 1, 0, 1, 0]",
];
/// Those with one value per strand.
const WHOLE: [&str; 3] = [
    r#"texCoord2f[] primvars:st = [(0, 0.2), (0.5, 0.4), (1, 0.6)] (
            interpolation = "uniform"
        )"#,
    "[0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1]",
    "[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 1, 0, 1, 0]",
];

/// The height [`STRETCHED`]'s material states, m.
const RAISED: f32 = 0.05;

/// Quads of the painted cage along x and along z, and the row and column its features lie on.
const PAINTED_QUADS: u32 = 6;
const PAINTED_MIDDLE: u32 = 3;
/// m between the painted cage's points.
const PAINTED_STEP: f32 = 0.4;
/// The painted cage's face that reads none of its colors.
const PAINTED_BARE: u32 = 7;
/// What the face-varying color adds to its green past the seam.
const PAINTED_JUMP: f32 = 0.3;

/// A grid folded along an infinitely sharp crease at column [`PAINTED_MIDDLE`]. Red is the
/// height, on the surface's basis, so the limit surface states what it reads. Green and blue are
/// face-varying with a seam along row [`PAINTED_MIDDLE`], across the crease. Alpha is a checker
/// of the points, linear over each face. Uv set 0 rides the surface as red does, and uv set 1 is
/// the checker.
fn painted_cage() -> CageInput {
    let n = PAINTED_QUADS;
    let point = |i: u32, j: u32| j * (n + 1) + i;
    let mut c = CageInput::default();
    let (mut seamed, mut checker, mut heights) = (Vec::new(), Vec::new(), Vec::new());
    let (mut plane, mut uv_checker) = (Vec::new(), Vec::new());
    for j in 0..=n {
        for i in 0..=n {
            let height = 0.2 * i.abs_diff(PAINTED_MIDDLE) as f32 + 0.05 * (j % 3) as f32;
            let centered = |k: u32| (k as f32 - PAINTED_MIDDLE as f32) * PAINTED_STEP;
            c.positions
                .push(Vec3::new(centered(i), height, centered(j)));
            heights.push(Vec4::new(height, 0.0, 0.0, 0.0));
            plane.push(Vec2::new(height, 0.1 * j as f32));
            uv_checker.push(Vec2::splat(if (i + j).is_multiple_of(2) {
                0.25
            } else {
                0.75
            }));
            seamed.push(Vec4::new(0.0, 0.1 * i as f32, 0.15 * j as f32, 0.0));
            checker.push(Vec4::new(
                0.0,
                0.0,
                0.0,
                if (i + j).is_multiple_of(2) {
                    0.25
                } else {
                    0.75
                },
            ));
        }
    }
    let mut seam_indices = Vec::new();
    let first_copy = seamed.len() as u32;
    for i in 0..=n {
        let at = seamed[point(i, PAINTED_MIDDLE) as usize];
        seamed.push(at + Vec4::new(0.0, PAINTED_JUMP, 0.0, 0.0));
    }
    for j in 0..n {
        for i in 0..n {
            let corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
            c.face_counts.push(4);
            c.face_indices.extend(corners.map(|(i, j)| point(i, j)));
            seam_indices.extend(corners.map(|(a, b)| {
                if b == PAINTED_MIDDLE && j == PAINTED_MIDDLE {
                    first_copy + a
                } else {
                    point(a, b)
                }
            }));
        }
    }
    for j in 0..n {
        c.creases.push(Crease {
            edge: [point(PAINTED_MIDDLE, j), point(PAINTED_MIDDLE, j + 1)],
            sharpness: 10.0,
        });
    }
    c.uvs = vec![
        CageUv {
            values: CageValues::Vertex(plane),
            set: 0,
            faces: Vec::new(),
        },
        CageUv {
            values: CageValues::Linear(FaceVarying {
                values: uv_checker,
                indices: c.face_indices.clone(),
            }),
            set: 1,
            faces: Vec::new(),
        },
    ];
    let faces: Vec<u32> = (0..n * n).filter(|&f| f != PAINTED_BARE).collect();
    let color = |values, channels| CageColor {
        values,
        channels,
        faces: faces.clone(),
    };
    c.colors = vec![
        color(CageValues::Vertex(heights), 0b0001),
        color(
            CageValues::FaceVarying(FaceVarying {
                values: seamed,
                indices: seam_indices,
            }),
            0b0110,
        ),
        color(
            CageValues::Linear(FaceVarying {
                values: checker,
                indices: c.face_indices.clone(),
            }),
            0b1000,
        ),
    ];
    c
}

/// Quads a side of the quilts: 15 x 20 in all, each its own section.
const QUILT_COLUMNS: u32 = 15;
const QUILT_ROWS: u32 = 20;
const QUILT_SECTIONS: u32 = QUILT_COLUMNS * QUILT_ROWS;

/// The corners of quilt quad `i`, 0.9 m wide in a 1 m cell, its columns running from x = 1 away
/// from the origin along the sign `side`.
fn quilt_quad(i: u32, side: f32) -> [Vec3; 4] {
    let x = 1.05 + (i % QUILT_COLUMNS) as f32;
    let y = 0.05 + (i / QUILT_COLUMNS) as f32 - QUILT_ROWS as f32 / 2.0;
    [(0.0, 0.0), (0.9, 0.0), (0.9, 0.9), (0.0, 0.9)]
        .map(|(a, b)| Vec3::new(side * (x + a), y + b, 0.0))
}

/// The quilt quad at `p`.
fn quilt_at(p: Vec3) -> u32 {
    let column = (p.x.abs() - 1.0).floor() as u32;
    let row = (p.y + QUILT_ROWS as f32 / 2.0).floor() as u32;
    row * QUILT_COLUMNS + column
}

/// The base color of quilt section `i`: a gray of its own, which working primaries keep.
fn quilt_color(i: u32) -> [f32; 3] {
    [(i + 1) as f32 / QUILT_SECTIONS as f32; 3]
}

fn quilt_materials() -> Vec<orr_pack::material::Material> {
    (0..QUILT_SECTIONS)
        .map(|i| orr_pack::material::Material {
            base_color: quilt_color(i),
            double_sided: 1,
            ..Default::default()
        })
        .collect()
}

/// Quilt quads at negative x, one section each.
fn quilt_mesh() -> MeshInput {
    let mut m = MeshInput::default();
    for i in 0..QUILT_SECTIONS {
        let first = m.positions.len() as u32;
        m.positions.extend(quilt_quad(i, -1.0));
        m.normals.extend([Vec3::Z; 4]);
        m.sections.push(orr_pack::Span {
            first: m.indices.len() as u32,
            count: 6,
        });
        m.indices.extend([0, 2, 1, 0, 3, 2].map(|k| first + k));
    }
    m
}

/// Quilt quads at positive x as a cage of lone faces, one section each.
fn quilt_cage() -> CageInput {
    let mut c = CageInput::default();
    for i in 0..QUILT_SECTIONS {
        let first = c.positions.len() as u32;
        c.positions.extend(quilt_quad(i, 1.0));
        c.face_counts.push(4);
        c.face_indices.extend(first..first + 4);
        c.face_sections.push(i as u16);
    }
    c
}

/// A cube of side 1 around the origin, wound outward, its top face in section 1.
fn lidded_cage() -> CageInput {
    let mut c = CageInput {
        positions: Vec::from_fn(8, |i| {
            let b = |k: u32| if i & (1 << k) != 0 { 0.5 } else { -0.5 };
            Vec3::new(b(0), b(1), b(2))
        }),
        ..CageInput::default()
    };
    for (face, section) in [
        ([0, 1, 5, 4], 0),
        ([2, 6, 7, 3], 1),
        ([0, 4, 6, 2], 0),
        ([1, 3, 7, 5], 0),
        ([0, 2, 3, 1], 0),
        ([4, 5, 7, 6], 0),
    ] {
        c.face_counts.push(4);
        c.face_indices.extend(face);
        c.face_sections.push(section);
    }
    c
}

/// The cages: `cages` (cage only), `painted`, `lidded` of an opaque cube under a glass lid (cage
/// only), `cube` of the same cube all opaque (cage only), the skinned `arm/Arm` from USD, and a
/// mesh and a cage past 256 sections, `quilt mesh` and `quilt cage`, and [`STRETCHED`].
fn cage_pack() -> &'static Arc<[u8]> {
    static PACK: OnceLock<Arc<[u8]>> = OnceLock::new();
    PACK.get_or_init(|| {
        let dir = test_util::dirs::scratch().join("subd-arm");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("arm.usda"), ARM).unwrap();
        std::fs::write(dir.join("stretched.usda"), STRETCHED).unwrap();
        for (name, [uvs, joints, weights]) in [("hair", ALONG), ("locks", WHOLE)] {
            let stage = HAIR
                .replace("UVS", uvs)
                .replace("JOINTS", joints)
                .replace("WEIGHTS", weights);
            std::fs::write(dir.join(name).with_extension("usda"), stage).unwrap();
        }
        let material = orr_pack::material::Material {
            double_sided: 1,
            ..Default::default()
        };
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                orr_pack::Target::Memory,
                vec![
                    AssetSpec {
                        name: "cages".into(),
                        source: Source::Subd {
                            cage: closed_cages(),
                            materials: vec![material],
                            settings: SubdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "painted".into(),
                        source: Source::Subd {
                            cage: painted_cage(),
                            materials: vec![material],
                            settings: SubdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "lidded".into(),
                        source: Source::Subd {
                            cage: lidded_cage(),
                            materials: vec![
                                material,
                                orr_pack::material::Material {
                                    transmission_weight: 1.0,
                                    ..material
                                },
                            ],
                            settings: SubdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "cube".into(),
                        source: Source::Subd {
                            cage: CageInput {
                                face_sections: vec![0; 6],
                                ..lidded_cage()
                            },
                            materials: vec![material],
                            settings: SubdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "quilt mesh".into(),
                        source: Source::Mesh {
                            mesh: quilt_mesh(),
                            materials: quilt_materials(),
                            settings: MeshSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "quilt cage".into(),
                        source: Source::Subd {
                            cage: quilt_cage(),
                            materials: quilt_materials(),
                            settings: SubdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "stretched".into(),
                        source: Source::Usd {
                            path: dir.join("stretched.usda"),
                            settings: UsdSettings {
                                subdivision: Subdivision::Cage,
                                ..UsdSettings::default()
                            },
                        },
                    },
                    AssetSpec {
                        name: "hair".into(),
                        source: Source::Usd {
                            path: dir.join("hair.usda"),
                            settings: UsdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "locks".into(),
                        source: Source::Usd {
                            path: dir.join("locks.usda"),
                            settings: UsdSettings::default(),
                        },
                    },
                    AssetSpec {
                        name: "arm".into(),
                        source: Source::Usd {
                            path: dir.join("arm.usda"),
                            settings: UsdSettings {
                                subdivision: Subdivision::Cage,
                                ..UsdSettings::default()
                            },
                        },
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

/// The blobs of entry `name` of the pack.
fn cage_pack_blobs(name: &str) -> Vec<Vec<u8>> {
    let a = orr_pack::Archive::from_memory(Arc::clone(cage_pack())).unwrap();
    let e = a.find(AssetId::from_name(name)).unwrap();
    let read = |b: &orr_pack::Blob| {
        let mut v = vec![0; b.raw_len as usize];
        a.read(b, &mut v).unwrap();
        v
    };
    a.blobs(e).iter().map(read).collect()
}

/// A cage entry's blob 0 and pages, parsed from the pack.
fn cage_entry(name: &str) -> (SubdInfo, Vec<SubdPage>) {
    let blobs = cage_pack_blobs(name);
    let info = SubdInfo::parse(&blobs[0]).unwrap();
    let pages = info
        .pages
        .iter()
        .map(|p| SubdPage::parse(&blobs[p.blob as usize]).unwrap())
        .collect();
    (info, pages)
}

/// A cage's limit surface on the CPU, posed by `points`, and the nearest point of it to
/// any point near it.
struct LimitSurface {
    pages: Vec<PosedPage>,
    /// Samples by grid cell.
    cells: HashMap<[i32; 3], Vec<(Vec3, Spot)>>,
    cell: f32,
}

/// A page with its points and value points.
struct PosedPage {
    page: SubdPage,
    points: Vec<[f32; 3]>,
    value_points: Vec<[f32; 4]>,
}

/// Face coordinates on face `face` of page `page`.
#[derive(Clone, Copy)]
struct Spot {
    page: usize,
    face: usize,
    u: f64,
    v: f64,
}

/// A point [`LimitSurface`] finds.
#[derive(Clone, Copy)]
struct Nearest {
    position: Vec3,
    /// From differences of positions: Gregory patches' basis derivatives leave out their
    /// rational blend.
    normal: Vec3,
    uv: Vec2,
    uv1: Vec2,
    color: [f32; 4],
    spot: Spot,
    distance: f32,
    /// Radians between the normals of the faces that meet at the point.
    spread: f32,
}

impl LimitSurface {
    fn new(info: &SubdInfo, pages: &[SubdPage], points: &[[f32; 3]]) -> Self {
        const GRID: usize = 12;
        let mut s = Self {
            pages: pages
                .iter()
                .map(|p| PosedPage {
                    page: p.clone(),
                    points: p.points(points),
                    value_points: p.value_points(&info.values),
                })
                .collect(),
            cells: HashMap::new(),
            cell: 0.08,
        };
        for page in 0..s.pages.len() {
            for face in 0..s.pages[page].page.faces.len() {
                for i in 0..=GRID {
                    for j in 0..=GRID {
                        let (u, v) = (i as f64 / GRID as f64, j as f64 / GRID as f64);
                        let spot = Spot { page, face, u, v };
                        let p = Vec3::from(s.at(spot).position);
                        let key = (p / s.cell).floor().as_ivec3().to_array();
                        s.cells.entry(key).or_default().push((p, spot));
                    }
                }
            }
        }
        s
    }

    fn at(&self, s: Spot) -> orr_pack::subd::Limit {
        let p = &self.pages[s.page];
        p.page
            .limit(s.face, s.u as f32, s.v as f32, &p.points)
            .unwrap()
    }

    /// The faces with samples nearest `x`, each at its nearest sample.
    fn starts(&self, x: Vec3) -> Vec<Spot> {
        let c = (x / self.cell).floor().as_ivec3();
        let mut near: Vec<(f32, Spot)> = Vec::new();
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let key = (c + orr_math::IVec3::new(dx, dy, dz)).to_array();
                    for &(p, spot) in self.cells.get(&key).into_iter().flatten() {
                        near.push((p.distance(x), spot));
                    }
                }
            }
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut starts: Vec<Spot> = Vec::new();
        for (_, n) in near {
            if starts.len() < 8 && !starts.iter().any(|s| (s.page, s.face) == (n.page, n.face)) {
                starts.push(n);
            }
        }
        starts
    }

    /// The point of `from`'s face nearest `x`, by Gauss-Newton from `from` with coordinates
    /// clamped to the face.
    fn project(&self, x: Vec3, from: Spot) -> Spot {
        let mut s = from;
        for _ in 0..48 {
            let l = self.at(s);
            let r = (Vec3::from(l.position) - x).as_dvec3();
            let (a, b) = (Vec3::from(l.du).as_dvec3(), Vec3::from(l.dv).as_dvec3());
            let (aa, ab, bb) = (a.dot(a), a.dot(b), b.dot(b));
            let det = aa * bb - ab * ab;
            if det.abs() < 1e-20 {
                break;
            }
            let (ra, rb) = (a.dot(r), b.dot(r));
            let (du, dv) = ((bb * ra - ab * rb) / det, (aa * rb - ab * ra) / det);
            s.u = (s.u - du).clamp(0.0, 1.0);
            s.v = (s.v - dv).clamp(0.0, 1.0);
            if du.abs().max(dv.abs()) < 1e-10 {
                break;
            }
        }
        s
    }

    /// The surface points nearest `x` on each of the faces with samples nearest it.
    fn candidates(&self, x: Vec3) -> Vec<Nearest> {
        self.starts(x)
            .into_iter()
            .map(|s| self.describe(x, self.project(x, s)))
            .collect()
    }

    /// How far `x` is from the surface displaced along its normal by `height` of the uv,
    /// and that height, on the face that explains it best: on each face, the point whose
    /// displacement lands nearest `x`, found by projecting `x` moved back along the normal.
    fn displaced_distance(&self, x: Vec3, height: impl Fn(Vec2) -> f32) -> (f32, f32) {
        self.starts(x)
            .into_iter()
            .map(|s| {
                let mut s = self.project(x, s);
                for _ in 0..8 {
                    let n = self.describe(x, s);
                    s = self.project(x - n.normal * height(n.uv), s);
                }
                let n = self.describe(x, s);
                let h = height(n.uv);
                ((x - n.position - n.normal * h).length(), h)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or_else(|| panic!("no surface near {x}"))
    }

    fn describe(&self, x: Vec3, s: Spot) -> Nearest {
        let position = Vec3::from(self.at(s).position);
        let page = &self.pages[s.page];
        // Differences of positions, one-sided at the face's borders.
        let h = 1e-3;
        let p = |u: f64, v: f64| Vec3::from(self.at(Spot { u, v, ..s }).position).as_dvec3();
        let (u0, u1) = ((s.u - h).max(0.0), (s.u + h).min(1.0));
        let (v0, v1) = ((s.v - h).max(0.0), (s.v + h).min(1.0));
        let normal = (p(u1, s.v) - p(u0, s.v)).cross(p(s.u, v1) - p(s.u, v0));
        let (u, v) = (s.u as f32, s.v as f32);
        let uv = |set| page.page.limit_uv(s.face, u, v, set, &page.value_points);
        let color = page
            .page
            .limit_color(s.face, u, v, &page.value_points)
            .unwrap();
        Nearest {
            position,
            normal: normal.normalize().as_vec3(),
            uv: Vec2::from(uv(0).unwrap()),
            uv1: Vec2::from(uv(1).unwrap()),
            color,
            spot: s,
            distance: position.distance(x),
            spread: 0.0,
        }
    }

    /// The surface point nearest `x`, with the spread of the normals of the faces that
    /// meet there.
    fn nearest(&self, x: Vec3) -> Nearest {
        let found = self.candidates(x);
        let best = found
            .iter()
            .min_by(|a, b| a.distance.total_cmp(&b.distance))
            .unwrap_or_else(|| panic!("no surface near {x}"));
        let spread = found
            .iter()
            .filter(|c| c.position.distance(best.position) < 1e-5)
            .map(|c| c.normal.dot(best.normal).clamp(-1.0, 1.0).acos())
            .fold(0.0, f32::max);
        Nearest { spread, ..*best }
    }
}

/// Asserts the generated surface is closed and consistently wound: every edge of its
/// triangles is walked the other way, between the same two end points bit for bit, and in
/// each direction by at most one triangle that is not a sliver ([`SLIVER`]). Triangles with
/// two corners at one point are left out. Returns the triangle count.
fn assert_closed(g: &Generated) -> usize {
    let bits = |v: u32| {
        g.positions[v as usize]
            .to_array()
            .map(|x| (x + 0.0).to_bits())
    };
    let mut directed: BTreeMap<([u32; 3], [u32; 3]), Vec<f64>> = BTreeMap::new();
    let mut triangles = 0;
    for k in &g.clusters {
        for t in &cluster_triangles(k) {
            let v = t.map(|c| k.first_vertex + u32::from(c));
            if (0..3).any(|e| bits(v[e]) == bits(v[(e + 1) % 3])) {
                continue;
            }
            let p = v.map(|i| g.positions[i as usize].as_dvec3());
            let longest = (0..3)
                .map(|e| p[e].distance(p[(e + 1) % 3]))
                .fold(0.0, f64::max);
            let height = (p[1] - p[0]).cross(p[2] - p[0]).length() / longest;
            for e in 0..3 {
                directed
                    .entry((bits(v[e]), bits(v[(e + 1) % 3])))
                    .or_default()
                    .push(height);
            }
            triangles += 1;
        }
    }
    let (mut open, mut overlapping) = (0, 0);
    for (&(a, b), heights) in &directed {
        if !directed.contains_key(&(b, a)) {
            open += 1;
        }
        if heights.iter().filter(|&&h| h > SLIVER).count() > 1 {
            overlapping += 1;
        }
    }
    assert_eq!(
        (open, overlapping),
        (0, 0),
        "open and overlapping of {} edges",
        directed.len()
    );
    triangles
}

/// m: triangles lower than this are slivers. Subpatches near a change of count can be
/// thinner than a float's resolution, and their inner vertices sit on their own patch's
/// limit surface, which the neighbor's evaluation differs from by up to the 5.4e-5 m the
/// rippled copy is held to; the fixtures' diced triangles are centimeters high.
const SLIVER: f64 = 1e-3;

/// A mounted cage pack and a scene with room for two copies.
struct CageScene {
    scenes: Scenes,
    _workers: Workers,
    mount: MountId,
    scene: SceneId,
    history: ViewHistoryId,
    frame: u32,
}

impl CageScene {
    fn new(dice_pixels: f32) -> Self {
        Self::with(&RendererDesc {
            kernels: &linked::KERNELS,
            dice_pixels,
            ..renderer_desc()
        })
    }

    fn with(desc: &RendererDesc) -> Self {
        let mut scenes = Scenes::new(device(), desc).unwrap();
        let workers = Workers::start(&scenes, 2);
        let mount = mounted(&mut scenes, cage_pack());
        let scene = scenes.create_scene(&SceneDesc::default()).unwrap();
        let history = scenes.create_view_history().unwrap();
        Self {
            scenes,
            _workers: workers,
            mount,
            scene,
            history,
            frame: 1,
        }
    }

    fn model(&self, name: &str) -> ModelId {
        self.scenes
            .model(self.mount, AssetId::from_name(name))
            .unwrap()
    }

    /// One frame: `write` fills the scene, the focus is at `focus` and the camera at `eye`
    /// looks at `target`.
    fn frame(
        &mut self,
        write: impl FnOnce(&mut SceneWriter<'_>),
        eye: Vec3,
        target: Vec3,
        focus: Vec3,
    ) -> RasterView {
        let list = [self.scene];
        let mut f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &list,
                low_latency: None,
            })
            .unwrap();
        let fov_y = 0.9;
        {
            let mut w = f.scene(self.scene).unwrap();
            write(&mut w);
            f.add_focus(
                self.scene,
                FocusPoint::new(focus.as_dvec3(), EXTENT[1] as f32 / fov_y),
            )
            .unwrap();
        }
        let desc = ViewDesc {
            scene: self.scene,
            history: self.history,
            position: eye.as_dvec3(),
            rotation: look(eye, target),
            projection: Projection::Centered { fov_y, near: 0.05 },
            lens: Lens::default(),
            render_extent: UVec2::from(EXTENT),
            output_extent: UVec2::from(EXTENT),
            jitter: Vec2::ZERO,
            camera_cut: self.frame <= 2,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: self.frame,
            seed: 0,
        };
        f.expect_view(&desc, false).unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        let view = f.raster_view(&desc).unwrap();
        for x in (0..EXTENT[0]).step_by(8) {
            f.probe(&view, [x, EXTENT[1] / 2]).unwrap();
        }
        let id = f.id();
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        // A cage's pixels name its entry, wherever the PTLAS holds it.
        let entry = |id| self.scenes.producer_entry(self.scene, id).unwrap();
        let entries: Vec<_> = [SMOOTH, RIPPLED]
            .into_iter()
            .filter_map(entry)
            .map(|entry| format!("producer entry {entry},"))
            .collect();
        for probe in self.scenes.probes(self.history, id) {
            let probe = probe.to_string();
            assert!(
                !probe.contains("producer entry") || entries.iter().any(|e| probe.contains(e)),
                "{entries:?}: {probe}"
            );
        }
        view
    }

    fn stats(&mut self) -> TessellationStats {
        let f = self
            .scenes
            .begin_frame(&FrameDesc {
                time: time(self.frame),
                scenes: &[],
                low_latency: None,
            })
            .unwrap();
        self.frame += 1;
        wait(f.end(&[]).unwrap());
        self.scenes.stats().tessellation
    }
}

/// Copies of the closed cages: entry 0 on the limit surface, entry 1 rippled.
const SMOOTH: ProducerId = ProducerId(0);
const RIPPLED: ProducerId = ProducerId(1);
/// m along z from entry 0 to entry 1.
const RIPPLED_Z: f32 = -3.0;

/// m between a generated vertex and the CPU limit surface, at most (1.2e-6 measured): f32
/// evaluation of the patches against the CPU's f64 sums.
const LIMIT_TOLERANCE: f32 = 2e-5;
/// Radians between a generated normal and the CPU limit normal, at most (0.0035 measured,
/// next to the creases): differences of the field and the 16-bit octahedral code.
const LIMIT_NORMAL_TOLERANCE: f32 = 0.006;
/// m between a rippled vertex and the ripple along the limit normal, at most (5.4e-5
/// measured).
const RIPPLE_TOLERANCE: f32 = 2e-4;
/// Radians between the normals of faces meeting at a point beyond which it is on a sharp
/// edge or corner.
const SHARP: f32 = 0.01;
/// m from the prism's semi-sharp corner point within which the surface turns faster than
/// differences resolve, the dice's (0.017 rad) and the CPU's (0.04 rad between the faces
/// at the corner).
const CORNER_REACH: f32 = 0.25;

/// A height is a length of the cage prim's space, which the cook baked a stretch of 2 along y into:
/// it raises the top twice as far as the sides, as the prim's transform would take it.
#[test]
fn a_cage_displaces_through_the_stretch_its_cook_baked_into_it() {
    // Coarse dicing keeps the whole box under the copy's cluster cap.
    let mut s = CageScene::new(8.0);
    let whole = orr_pack::names::ModelName::WHOLE;
    let model = s.model(&whole.entry("stretched"));
    let (info, pages) = cage_entry(&whole.subd("stretched"));
    assert_eq!(info.frames.len(), info.sections.len());
    let limit = LimitSurface::new(&info, &pages, &info.points);
    let (eye, target) = (Vec3::new(1.6, 2.4, 1.8), Vec3::ZERO);
    s.frame(
        |w| {
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            let desc = SubdDesc {
                model,
                transform: (group, 0),
                max_clusters: 16_384,
                max_vertices: 16_384 * tessellation::MAX_VERTICES,
                displacement_reach: RAISED,
                ..SubdDesc::default()
            };
            w.set_subd(SMOOTH, Some(&desc)).unwrap();
        },
        eye,
        target,
        target,
    );
    for _ in 0..2 {
        s.frame(|_| {}, eye, target, target);
    }
    let view = s.frame(|_| {}, eye, target, target);
    let raised = generated(&view, entry(&s.scenes, s.scene, SMOOTH));
    let stats = s.stats();
    assert_eq!(
        stats.dice_dropped + stats.split_dropped + stats.weld_dropped,
        0,
        "{stats:?}"
    );
    let most = |points: &mut dyn Iterator<Item = Vec3>, axis: Vec3| {
        points.map(|p| p.dot(axis)).fold(f32::MIN, f32::max)
    };
    let rest = || limit.cells.values().flatten().map(|&(p, _)| p);
    for (axis, want) in [(Vec3::Y, 2.0 * RAISED), (Vec3::X, RAISED)] {
        let moved = most(&mut raised.positions.iter().copied(), axis) - most(&mut rest(), axis);
        assert!(
            (moved - want).abs() < 2e-3,
            "{moved} along {axis}, not {want}"
        );
    }
    assert_clean();
}

/// A subdivision copy reads its cage every frame, so it ends with its pack; its entry stays the
/// consumer's to clear or set again.
#[test]
fn a_subdivision_copy_ends_with_its_pack() {
    let mut s = CageScene::new(1.5);
    let model = s.model("cages");
    let (eye, target) = (Vec3::new(-3.6, 1.4, 1.6), Vec3::new(0.0, 0.0, -1.0));
    s.frame(
        |w| {
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            let desc = SubdDesc {
                model,
                transform: (group, 0),
                max_clusters: 8192,
                max_vertices: 8192 * tessellation::MAX_VERTICES,
                ..SubdDesc::default()
            };
            w.set_subd(SMOOTH, Some(&desc)).unwrap();
        },
        eye,
        target,
        eye,
    );
    s.frame(|_| {}, eye, target, eye);
    assert_eq!(s.stats().entries, 1);
    s.scenes.unmount(s.mount);
    s.frame(|_| {}, eye, target, eye);
    assert_eq!(s.stats().entries, 0, "the copy outlived its cage");
    s.frame(|w| w.set_subd(SMOOTH, None).unwrap(), eye, target, eye);
    assert_clean();
}

/// What the center ray from above a copy of `model` with `materials` meets: under
/// `MASK_OPAQUE`, then under `MASK_OPAQUE | MASK_DIELECTRIC`.
fn cage_from_above(
    s: &mut CageScene,
    model: ModelId,
    materials: &[MaterialId],
) -> [tess_rays::Depths; 2] {
    let (eye, target) = (Vec3::new(0.0, 2.5, 1.0), Vec3::ZERO);
    let mut group = TransformGroupId(0);
    s.frame(
        |w| {
            group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            let desc = SubdDesc {
                model,
                materials,
                transform: (group, 0),
                max_clusters: 16_384,
                max_vertices: 16_384 * tessellation::MAX_VERTICES,
                ..SubdDesc::default()
            };
            w.set_subd(SMOOTH, Some(&desc)).unwrap();
        },
        eye,
        target,
        target,
    );
    for _ in 0..2 {
        s.frame(|_| {}, eye, target, target);
    }
    let view = s.frame(|_| {}, eye, target, target);
    let center = (EXTENT[1] / 2 * EXTENT[0] + EXTENT[0] / 2) as usize;
    [MASK_OPAQUE, MASK_OPAQUE | MASK_DIELECTRIC].map(|mask| depths_under(&view, mask)[center])
}

/// A cage of opaque sides under a glass lid dices into clusters of both classes in one entry:
/// the raster shows the opaque clusters past the lid, an opaque ray passes the lid to them, and a
/// ray that takes dielectrics stops at the lid and reads its class.
#[test]
fn a_cage_mixing_classes_takes_each_clusters_class_from_its_material() {
    if !traced(true) {
        return;
    }
    let mut s = CageScene::new(32.0);
    let model = s.model("lidded");
    let [opaque, both] = cage_from_above(&mut s, model, &[]);
    assert!((opaque.raster - opaque.traced).abs() < 0.02, "{opaque:?}");
    assert_eq!(opaque.class_id, 0, "{opaque:?}");
    assert!(
        both.traced > 0.0 && both.traced < opaque.traced - 0.5,
        "the lid stopped no ray: {opaque:?}, {both:?}"
    );
    assert_eq!(both.class_id, 1, "{both:?}");
    assert_clean();
}

/// An opaque cage bound to glass is glass: rays that don't take dielectrics pass it.
#[test]
fn a_cage_takes_the_class_of_the_materials_its_copy_binds() {
    if !traced(true) {
        return;
    }
    let mut s = CageScene::new(32.0);
    let model = s.model("cube");
    let glass = s
        .scenes
        .material(s.mount, AssetId::from_name("lidded/material/1"))
        .unwrap();
    let [opaque, both] = cage_from_above(&mut s, model, &[glass]);
    assert_eq!(opaque.traced, 0.0, "{opaque:?}");
    assert!(both.traced > 0.0, "{both:?}");
    assert_eq!(both.class_id, 1, "{both:?}");
    assert_clean();
}

#[test]
fn subdivision_cages_dice_closed_at_mixed_rates_on_their_limit_surface_in_raster_and_rays() {
    let mut s = CageScene::new(1.5);
    let model = s.model("cages");
    let (info, pages) = cage_entry("cages/subd");
    let limit = LimitSurface::new(&info, &pages, &info.points);
    let desc = |group, index: u32, displacement: u8| SubdDesc {
        model,
        transform: (group, index),
        max_clusters: 16_384,
        max_vertices: 16_384 * tessellation::MAX_VERTICES,
        displacement,
        displacement_reach: if displacement == 0 { 0.0 } else { 0.05 },
        ..SubdDesc::default()
    };
    // The camera looks along the row from beyond the cube, with the focus at the cube:
    // rates fall from the cube to the prism and the rippled copy behind.
    let (eye, target, focus) = (
        Vec3::new(-3.6, 1.4, 1.6),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(-2.0, 0.6, 0.6),
    );
    let mut group = TransformGroupId(0);
    s.frame(
        |w| {
            group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 2,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            let t = w.transforms(group, 0, 2).unwrap();
            t[0] = Affine3::IDENTITY.into();
            t[1] = Affine3::from_translation(Vec3::new(0.0, 0.0, RIPPLED_Z)).into();
            w.set_subd(SMOOTH, Some(&desc(group, 0, 0))).unwrap();
            w.set_subd(RIPPLED, Some(&desc(group, 1, RIPPLE))).unwrap();
        },
        eye,
        target,
        focus,
    );
    for _ in 0..2 {
        s.frame(|_| {}, eye, target, focus);
    }
    let view = s.frame(|_| {}, eye, target, focus);
    let smooth = generated(&view, entry(&s.scenes, s.scene, SMOOTH));
    let rippled = generated(&view, entry(&s.scenes, s.scene, RIPPLED));
    let seen = depths(&view);
    let stats = s.stats();
    assert_eq!(stats.entries, 2, "{stats:?}");
    assert_eq!(
        stats.dice_dropped + stats.split_dropped + stats.weld_dropped,
        0,
        "{stats:?}"
    );
    assert!(
        stats.subpatches > stats.patches - stats.batched,
        "{stats:?}"
    );
    assert!(stats.welded > 0, "{stats:?}");
    let patterns: HashSet<u16> = smooth.clusters.iter().map(|k| k.topology).collect();
    assert!(patterns.len() > 20, "{} patterns", patterns.len());

    // Both copies close: every edge shared by patches, faces, transition edges and creases
    // puts the same points on both sides.
    assert!(assert_closed(&smooth) > 1000);
    assert_closed(&rippled);

    // Every vertex of the smooth copy lies on the CPU limit surface, and its normal is the
    // surface's wherever the faces that meet there nearly agree on one (not on the sharp
    // edge or at the sharp corner) and away from the semi-sharp corner.
    let cage = closed_cages();
    let corner = cage.positions[cage.corners[0].point as usize];
    let (mut worst, mut worst_normal) = (0.0f32, 0.0f32);
    for (p, a) in smooth.positions.iter().zip(&smooth.attrs) {
        let n = limit.nearest(*p);
        worst = worst.max(n.distance);
        if n.spread < SHARP && p.distance(corner) > CORNER_REACH {
            let got = Vec3::from(orr_pack::mesh::oct_decode(a[0]));
            // Faces that meet at the point may disagree by up to their spread.
            let err = got.dot(n.normal).clamp(-1.0, 1.0).acos() - n.spread;
            worst_normal = worst_normal.max(err);
        }
    }
    assert!(worst < LIMIT_TOLERANCE, "{worst} m from the limit surface");
    assert!(
        worst_normal < LIMIT_NORMAL_TOLERANCE,
        "normals within {worst_normal} rad"
    );

    // Each rippled vertex away from the semi-sharp corner lies along the limit normal of a
    // nearby face by the ripple at its limit uv (batch positions are relative to the copy's
    // transform): on the sharp edge and corner the faces displace along different normals
    // and the weld keeps one.
    let (mut worst_ripple, mut moved) = (0.0f32, 0);
    for &x in &rippled.positions {
        if x.distance(corner) < CORNER_REACH {
            continue;
        }
        let (e, h) = limit.displaced_distance(x, ripple);
        worst_ripple = worst_ripple.max(e);
        if h.abs() > 0.02 {
            moved += 1;
        }
    }
    assert!(moved > rippled.positions.len() / 10, "{moved} moved");
    assert!(
        worst_ripple < RIPPLE_TOLERANCE,
        "ripple off by {worst_ripple} m"
    );

    // Raster and camera rays see the same surfaces at the same depths.
    if traced(true) {
        let (mut covered, mut coverage, mut far_apart) = (0, 0, 0);
        for s in &seen {
            if s.raster > 0.0 || s.traced > 0.0 {
                covered += 1;
            }
            if (s.raster > 0.0) != (s.traced > 0.0) {
                coverage += 1;
            } else if s.raster > 0.0 && (s.raster - s.traced).abs() > 1e-3 * s.traced {
                far_apart += 1;
            }
        }
        assert!(
            covered > EXTENT[0] * EXTENT[1] / 8,
            "{covered} pixels covered"
        );
        assert!(
            coverage * 500 <= covered,
            "{coverage} of {covered} disagree on coverage"
        );
        assert!(
            far_apart * 1000 <= covered,
            "{far_apart} of {covered} disagree on depth"
        );
    }
    assert_clean();
}

/// What `view` shows of producer entries, per pixel.
fn seen_colors(view: &RasterView) -> Vec<cage_colors::Seen> {
    let d = device();
    let n = u64::from(EXTENT[0] * EXTENT[1]);
    let out = d
        .gpu_malloc::<cage_colors::Seen>(MemoryKind::Readback, n, "seen")
        .unwrap();
    let mut root = d
        .gpu_malloc::<cage_colors::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    root.as_mut_slice().unwrap()[0] = cage_colors::Root {
        scene: view.scene,
        view: view.view,
        gbuffer: view.gbuffer,
        out: out.gpu(),
    };
    let p = pipeline(&cage_colors::MODULE, "main");
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
    list.dispatch(&p, root.gpu(), [n.div_ceil(64) as u32, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
    out.as_slice().unwrap().to_vec()
}

/// Uv set 0 of an attribute word.
fn attr_uv(a: [u32; 3]) -> Vec2 {
    Vec2::new(f32::from_bits(a[1]), f32::from_bits(a[2]))
}

/// Half floats near the painted colors round by up to this, with room for the f32 evaluation.
const COLOR_TOLERANCE: f32 = 1e-3;
/// Uvs, f32 throughout, against the CPU limit at the point its search finds: under the steps of
/// a half float near the painted uvs.
const UV_TOLERANCE: f32 = 5e-5;

/// The largest difference between two colors' channels.
fn color_error(a: [f32; 4], b: [f32; 4]) -> f32 {
    (0..4).map(|k| (a[k] - b[k]).abs()).fold(0.0, f32::max)
}

#[test]
fn a_cage_carries_its_colors_across_a_crease_and_a_seam_to_what_the_raster_shows() {
    let mut s = CageScene::with(&RendererDesc {
        dice_pixels: 2.0,
        ..renderer_desc()
    });
    let model = s.model("painted");
    let (info, pages) = cage_entry("painted/subd");
    let limit = LimitSurface::new(&info, &pages, &info.points);
    let (eye, target) = (Vec3::new(0.0, 2.6, 1.8), Vec3::new(0.0, 0.2, 0.0));
    let mut group = TransformGroupId(0);
    s.frame(
        |w| {
            group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            let desc = SubdDesc {
                model,
                transform: (group, 0),
                max_clusters: 16_384,
                max_vertices: 16_384 * tessellation::MAX_VERTICES,
                ..SubdDesc::default()
            };
            w.set_subd(SMOOTH, Some(&desc)).unwrap();
        },
        eye,
        target,
        target,
    );
    for _ in 0..2 {
        s.frame(|_| {}, eye, target, target);
    }
    let view = s.frame(|_| {}, eye, target, target);
    let g = generated(&view, entry(&s.scenes, s.scene, SMOOTH));
    let seen = seen_colors(&view);
    let stats = s.stats();
    assert_eq!(stats.dice_dropped + stats.split_dropped, 0, "{stats:?}");
    assert_eq!(g.colors.len(), g.positions.len());

    let cage = painted_cage();
    let CageValues::Linear(checker) = &cage.colors[2].values else {
        panic!("the checker is linear");
    };
    let bare = |spot: Spot| limit.pages[spot.page].page.faces[spot.face].base == PAINTED_BARE;
    // Of the faces at a point, the one that explains its color: a seam or a face's border has
    // more than one.
    let closest = |p: Vec3, color: [f32; 4]| {
        limit
            .candidates(p)
            .into_iter()
            .filter(|c| c.distance < LIMIT_TOLERANCE)
            .min_by(|a, b| color_error(a.color, color).total_cmp(&color_error(b.color, color)))
            .unwrap_or_else(|| panic!("no surface at {p}"))
    };

    // Every generated vertex holds the CPU limit's color, and away from the bare face what the
    // spec of each interpolation says without the color tables: red rides the surface, and
    // alpha is bilinear in its face's corners.
    let (mut worst, mut worst_red, mut worst_alpha) = (0.0f32, 0.0f32, 0.0f32);
    let mut worst_uv = 0.0f32;
    let mut bare_vertices = 0;
    let mut greens: HashMap<[u32; 3], (f32, f32)> = HashMap::new();
    assert_eq!(g.uv1.len(), g.positions.len());
    for (v, (&p, &color)) in g.positions.iter().zip(&g.colors).enumerate() {
        let n = closest(p, color);
        worst = worst.max(color_error(n.color, color));
        let uv1 = Vec2::from(g.uv1[v]);
        let uv = attr_uv(g.attrs[v]);
        worst_uv = worst_uv.max((uv - n.uv).abs().max_element());
        worst_uv = worst_uv.max((uv1 - n.uv1).abs().max_element());
        if bare(n.spot) {
            bare_vertices += 1;
            assert_eq!(color, [1.0; 4], "the bare face at {p}");
            continue;
        }
        worst_red = worst_red.max((color[0] - p.y).abs());
        let face = limit.pages[n.spot.page].page.faces[n.spot.face].base as usize;
        let corners = &checker.indices[4 * face..4 * face + 4];
        let a = |c: usize| checker.values[corners[c] as usize].w;
        let (u, v) = (n.spot.u as f32, n.spot.v as f32);
        let alpha = (1.0 - v) * ((1.0 - u) * a(0) + u * a(1)) + v * ((1.0 - u) * a(3) + u * a(2));
        worst_alpha = worst_alpha.max((color[3] - alpha).abs());
        let green = greens
            .entry(p.to_array().map(f32::to_bits))
            .or_insert((color[1], color[1]));
        *green = (green.0.min(color[1]), green.1.max(color[1]));
    }
    assert!(worst < COLOR_TOLERANCE, "{worst} from the CPU limit");
    assert!(worst_uv < UV_TOLERANCE, "uvs {worst_uv} from the CPU");
    assert!(
        worst_red < COLOR_TOLERANCE,
        "red {worst_red} from the height"
    );
    assert!(
        worst_alpha < COLOR_TOLERANCE,
        "alpha {worst_alpha} from bilinear"
    );
    assert!(bare_vertices > 0);

    // Both sides of the seam meet at one point of the surface with their own colors, the jump
    // apart.
    let jumps = greens
        .values()
        .filter(|&&(lo, hi)| (hi - lo - PAINTED_JUMP).abs() < 0.01)
        .count();
    assert!(
        jumps > 2 * PAINTED_QUADS as usize,
        "{jumps} points on the seam"
    );

    // Hits read the stream between those vertices.
    let (mut shown, mut worst_shown) = (0, 0.0f32);
    for s in seen.iter().filter(|s| s.shown != 0) {
        shown += 1;
        let [a, b, c] = s.corners.map(|v| Vec4::from(g.colors[v as usize]));
        let [u, v] = s.barycentrics;
        let color = a * (1.0 - u - v) + b * u + c * v;
        worst_shown = worst_shown.max(color_error(color.to_array(), s.color));
        // As the hit interpolates them, along the triangle's edges from its first corner.
        let [a, b, c] = s.corners.map(|v| Vec2::from(g.uv1[v as usize]));
        let uv1 = a + (b - a) * u + (c - a) * v;
        worst_shown = worst_shown.max((uv1 - Vec2::from(s.uv[1])).abs().max_element());
    }
    assert!(shown > EXTENT[0] * EXTENT[1] / 8, "{shown} pixels shown");
    assert!(
        worst_shown < 1e-5,
        "{worst_shown} from the triangle's corners"
    );
    assert_clean();
}

#[test]
fn every_section_of_a_model_past_256_gives_its_hits_its_material() {
    let mut s = CageScene::with(&RendererDesc {
        dice_pixels: 2.0,
        ..renderer_desc()
    });
    let (mesh, cage) = (s.model("quilt mesh"), s.model("quilt cage"));
    let (eye, target) = (Vec3::new(0.0, 0.0, 23.0), Vec3::ZERO);
    s.frame(
        |w| {
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            w.add_instances(&InstancesDesc {
                model: mesh,
                copies: 1,
                transforms: group,
                first: 0,
                pose: None,
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 100.0,
                animation_range: 0.0,
                user_tag: 0,
            })
            .unwrap();
            let desc = SubdDesc {
                model: cage,
                transform: (group, 0),
                max_clusters: 16_384,
                max_vertices: 16_384 * tessellation::MAX_VERTICES,
                ..SubdDesc::default()
            };
            w.set_subd(SMOOTH, Some(&desc)).unwrap();
        },
        eye,
        target,
        target,
    );
    for _ in 0..2 {
        s.frame(|_| {}, eye, target, target);
    }
    let view = s.frame(|_| {}, eye, target, target);
    let seen = seen_colors(&view);
    // Rays take a cage's material from the geometry index its clusters were instantiated with.
    let rays = traced(true).then(|| rays(&view, 0, MASK_OPAQUE));
    let sections = QUILT_SECTIONS as usize;
    let mut shown = vec![vec![false; sections]; 2 + usize::from(rays.is_some())];
    for (n, s) in seen.iter().enumerate().filter(|(_, s)| s.shown != 0) {
        let p = Vec3::from(s.object);
        let i = quilt_at(p);
        let mut reads = |kind: usize, color: [f32; 3]| {
            let error = (Vec3::from(color) - Vec3::from(quilt_color(i)))
                .abs()
                .max_element();
            assert!(error < 1e-3, "section {i} at {p} reads {color:?}");
            shown[kind][i as usize] = true;
        };
        reads(s.shown as usize - 1, s.base_color);
        if let Some(rays) = &rays
            && s.shown == 1
            && rays[n].traced_entry != 0
        {
            reads(2, rays[n].traced_words);
        }
    }
    for (kind, shown) in ["cage", "mesh", "traced cage"].iter().zip(&shown) {
        let missed: Vec<usize> = (0..sections).filter(|&i| !shown[i]).collect();
        assert!(
            missed.is_empty(),
            "{kind} sections {missed:?} show no pixel"
        );
    }
    assert_clean();
}

/// The arm's palette: the root joint fixed, the tip joint bent by `angle` about z at y = 1.
fn arm_palette(angle: f32) -> [Affine3; 2] {
    let r = Mat3::from_rotation_z(angle);
    let pivot = Vec3::new(0.0, 1.0, 0.0);
    [
        Affine3::IDENTITY,
        Affine3::from_mat3_translation(r, pivot - r * pivot),
    ]
}

#[test]
fn a_skinned_cage_poses_before_it_dices_and_moves_from_last_frames_pose() {
    let mut s = CageScene::new(2.0);
    let arm = orr_pack::names::ModelName::source("Arm");
    let model = s.model(&arm.entry("arm"));
    let (info, pages) = cage_entry(&arm.subd("arm"));
    assert!(!info.skin.is_empty(), "the arm cooks its skin");
    assert!(s.scenes.model_skeleton(model).unwrap().is_some());
    let (eye, target) = (Vec3::new(1.5, 1.4, 3.0), Vec3::new(0.0, 1.2, 0.0));
    let mut ids = (TransformGroupId(0), TransformGroupId(0));
    let angles = [0.2, 0.5];
    s.frame(
        |w| {
            let make = |w: &mut SceneWriter<'_>, count, kind| {
                w.create_transform_group(&TransformGroupDesc {
                    count,
                    writer: GroupWriter::Cpu,
                    kind,
                    anchor: DVec3::ZERO,
                })
                .unwrap()
            };
            ids = (
                make(w, 1, GroupKind::Placements),
                make(w, 2, GroupKind::Poses),
            );
            w.transforms(ids.0, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            w.transforms(ids.1, 0, 2)
                .unwrap()
                .copy_from_slice(&arm_palette(angles[0]).map(AffineRows::from));
            let desc = SubdDesc {
                model,
                transform: (ids.0, 0),
                palette: Some((ids.1, 0)),
                max_clusters: 8192,
                max_vertices: 8192 * tessellation::MAX_VERTICES,
                ..SubdDesc::default()
            };
            w.set_subd(SMOOTH, Some(&desc)).unwrap();
        },
        eye,
        target,
        eye,
    );
    let view = s.frame(
        |w| {
            w.transforms(ids.1, 0, 2)
                .unwrap()
                .copy_from_slice(&arm_palette(angles[1]).map(AffineRows::from));
        },
        eye,
        target,
        eye,
    );
    let g = generated(&view, entry(&s.scenes, s.scene, SMOOTH));
    let stats = s.stats();
    assert_eq!(
        stats.dice_dropped + stats.split_dropped + stats.weld_dropped,
        0,
        "{stats:?}"
    );
    assert_closed(&g);
    let posed = |angle: f32| {
        let palette = arm_palette(angle);
        let points = info.skinned_points(&palette);
        LimitSurface::new(&info, &pages, &points)
    };
    let (now, before) = (posed(angles[1]), posed(angles[0]));
    let mut worst = 0.0f32;
    for (p, q) in g.positions.iter().zip(&g.previous) {
        worst = worst.max(now.nearest(*p).distance);
        worst = worst.max(before.nearest(*q).distance);
    }
    assert!(
        worst < LIMIT_TOLERANCE,
        "{worst} m from the posed limit surfaces"
    );
    // The tip moved between the poses.
    let moved = g
        .positions
        .iter()
        .zip(&g.previous)
        .filter(|(p, q)| p.distance(**q) > 0.1)
        .count();
    assert!(moved > g.positions.len() / 10, "{moved} vertices moved");
    assert_clean();
}

/// What a strand entry's batch holds.
struct Filled {
    positions: Vec<Vec3>,
    previous: Vec<Vec3>,
    radii: Vec<f32>,
    uvs: Vec<Vec2>,
    colors: Vec<[u16; 4]>,
    /// Each segment's first vertex and word.
    segments: Vec<(u32, u32)>,
}

fn filled(view: &RasterView, entry: u32) -> Filled {
    let root = read_buffer(view.scene, 1)[0];
    let b = read_buffer(root.batches.offset(u64::from(entry)), 1)[0];
    let [vertices, segments] = [b.vertex_count, b.segment_count].map(|c| read_buffer(c, 1)[0]);
    let [vertices, segments] = [vertices, segments].map(u64::from);
    let v3 = |p: Vec<[f32; 3]>| p.into_iter().map(Vec3::from).collect();
    let words = optional(b.segment_user, segments);
    Filled {
        positions: v3(optional(b.positions.cast(), vertices)),
        previous: v3(optional(b.previous.cast(), vertices)),
        radii: optional(b.radii, vertices),
        uvs: (optional(b.attrs.cast(), vertices).into_iter())
            .map(attr_uv)
            .collect(),
        colors: optional(b.colors.cast(), vertices),
        segments: optional(b.segments, segments)
            .into_iter()
            .zip(words)
            .collect(),
    }
}

/// The hair's entry holds the strands its pack does, moved by the palettes of this frame and of
/// the last and as thick as they make them, and the brow's holds its strands at rest.
#[test]
fn a_groom_fills_strand_entries_at_rest_and_posed() {
    groom_fills_strand_entries("hair", true);
}

/// The same of a groom that keeps one uv and one influence per strand.
#[test]
fn a_groom_fills_strand_entries_from_values_per_strand() {
    groom_fills_strand_entries("locks", false);
}

/// Draws the groom of stage `asset`, whose uvs and skin are `per_vertex` or per strand.
fn groom_fills_strand_entries(asset: &str, per_vertex: bool) {
    const HAIR: ProducerId = ProducerId(0);
    const BROW: ProducerId = ProducerId(1);
    let mut s = CageScene::new(2.0);
    let name = orr_pack::names::ModelName::source("Head");
    let model = s.model(&name.entry(asset));
    let blobs = cage_pack_blobs(&name.groom(asset));
    let info = GroomInfo::parse(&blobs[0]).unwrap();
    let held = GroomStrands::parse(&info, &blobs[1]).unwrap();
    for table in [info.header.uvs, info.header.skin] {
        assert_eq!(info.header.per_vertex(table), per_vertex);
    }
    assert_eq!(s.scenes.groom_sections(model).unwrap(), info.sections);
    let hair = info.sections.iter().position(|s| s.strands.count == 3);
    let hair = hair.expect("the hair's section") as u32;

    let (eye, target) = (Vec3::new(0.4, 1.2, 3.0), Vec3::new(0.0, 1.0, 0.0));
    let mut palette = TransformGroupId(0);
    let view = s.frame(
        |w| {
            let make = |w: &mut SceneWriter<'_>, count, kind| {
                w.create_transform_group(&TransformGroupDesc {
                    count,
                    writer: GroupWriter::Cpu,
                    kind,
                    anchor: DVec3::ZERO,
                })
                .unwrap()
            };
            let group = make(w, 1, GroupKind::Placements);
            palette = make(w, 2, GroupKind::Poses);
            w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            let desc = GroomDesc {
                model,
                transform: (group, 0),
                ..GroomDesc::default()
            };
            let posed = GroomDesc {
                section: hair,
                pose: GroomPose::Palette(palette, 0),
                ..desc
            };
            let still = GroomDesc {
                section: 1 - hair,
                ..desc
            };
            w.set_groom(HAIR, Some(&posed)).unwrap();
            w.set_groom(BROW, Some(&still)).unwrap();
        },
        eye,
        target,
        eye,
    );
    let unposed = filled(&view, entry(&s.scenes, s.scene, HAIR));
    assert!(unposed.segments.is_empty(), "shown before its palette");

    // The tip's joint also swells what it moves.
    let palettes = [0.2, 0.5].map(|angle| {
        let [root, tip] = arm_palette(angle);
        [root, tip * Affine3::from_scale(Vec3::splat(1.0 + angle))]
    });
    let mut view = None;
    for p in &palettes {
        let write = |w: &mut SceneWriter<'_>| {
            let rows = w.transforms(palette, 0, 2).unwrap();
            rows.copy_from_slice(&p.map(AffineRows::from));
        };
        view = Some(s.frame(write, eye, target, eye));
    }
    let view = view.unwrap();
    let sections = [(HAIR, hair), (BROW, 1 - hair)];
    let sections = sections.map(|(id, k)| (id, &info.sections[k as usize]));
    let mut drawn = 0;
    for (id, section) in sections {
        let got = filled(&view, entry(&s.scenes, s.scene, id));
        let own = section.vertices.range();
        let first = section.vertices.first;
        let starts =
            &held.strands[section.strands.first as usize..][..=section.strands.count as usize];
        let segments: Vec<(u32, u32)> = (starts.windows(2).enumerate())
            .flat_map(|(k, s)| (s[0] - first..s[1] - first - 1).map(move |v| (v, k as u32)))
            .collect();
        assert_eq!(got.segments, segments);
        drawn += segments.len() as u32;
        // Where in the uvs and the skin each vertex's are.
        let rows: Vec<usize> = match per_vertex {
            true => own.clone().collect(),
            false => (section.strands.range().zip(starts.windows(2)))
                .flat_map(|(strand, s)| (s[0]..s[1]).map(move |_| strand))
                .collect(),
        };
        assert_eq!(got.colors, held.colors[own.clone()]);
        let uvs = rows.iter().map(|&i| Vec2::from(held.uvs[i]));
        assert!(got.uvs.iter().copied().eq(uvs), "{:?}", got.uvs);

        let near = |got: &[Vec3], want: &[[f32; 3]]| {
            assert_eq!(got.len(), want.len());
            let far = |(g, w): (&Vec3, &[f32; 3])| g.distance(Vec3::from(*w));
            let worst = got.iter().zip(want).map(far).fold(0.0, f32::max);
            assert!(worst < 1e-6, "{worst} m from the pose");
        };
        let vertices = &held.vertices[own.clone()];
        if id == BROW {
            let rest: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
            near(&got.positions, &rest);
            assert!(got.previous.is_empty());
            assert!(
                got.radii
                    .iter()
                    .copied()
                    .eq(vertices.iter().map(|v| v.radius))
            );
            continue;
        }
        near(&got.positions, &held.posed(&palettes[1])[own.clone()]);
        near(&got.previous, &held.posed(&palettes[0])[own]);
        for ((radius, v), skin) in got.radii.iter().zip(vertices).zip(&rows) {
            let skin = held.skin[*skin];
            let joints = skin.joints.iter().zip(&skin.weights);
            let blend: Mat3 = joints
                .map(|(&j, &w)| {
                    let joint = palettes[1][usize::from(j)].matrix3;
                    joint * orr_pack::mesh::unorm16(w)
                })
                .fold(Mat3::ZERO, |a, b| a + b);
            let squares = blend.to_cols_array().map(|x| x * x);
            let want = v.radius * (squares.iter().sum::<f32>() / 3.0).sqrt();
            assert!((radius - want).abs() < 1e-7, "{radius}, not {want}");
        }
    }
    s.stats();
    let stats = s.scenes.stats().producers;
    assert_eq!((stats.entries, stats.segments), (2, drawn), "{stats:?}");
    assert_eq!(stats.refused, 0, "{stats:?}");
    if traced(true) {
        assert_eq!(stats.built, drawn, "{stats:?}");
    }
    s.scenes.unmount(s.mount);
    s.frame(|_| {}, eye, target, eye);
    s.stats();
    let stats = s.scenes.stats().producers;
    assert_eq!(stats.entries, 0, "the copies outlived their groom");
    assert_clean();
}

/// A posed groom behind the camera takes its pose once in several frames and holds still in between.
/// Rays that hit it bring it back to a pose a frame, and a camera that turns to it does at once. A
/// pose it takes after a rest moves it from where it was. Its strands go with its palette even while
/// it holds still, and come back with it.
#[test]
fn a_groom_no_view_sees_moves_less_often() {
    const HAIR: ProducerId = ProducerId(0);
    let mut s = CageScene::new(2.0);
    let name = orr_pack::names::ModelName::source("Head");
    let model = s.model(&name.entry("hair"));
    let blobs = cage_pack_blobs(&name.groom("hair"));
    let info = GroomInfo::parse(&blobs[0]).unwrap();
    let held = GroomStrands::parse(&info, &blobs[1]).unwrap();
    let hair = info.sections.iter().position(|s| s.strands.count == 3);
    let hair = hair.expect("the hair's section");
    let own = info.sections[hair].vertices.range();
    let eye = Vec3::new(0.4, 1.2, 6.0);
    let (toward, away) = (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.8, 1.4, 9.0));

    let mut palette = TransformGroupId(0);
    let pose = |frame: u32| arm_palette(0.2 + 0.01 * frame as f32);
    let hidden = std::cell::Cell::new(false);
    let mut step = |s: &mut CageScene, frame: u32, target| {
        let view = s.frame(
            |w| {
                if frame == 0 {
                    let mut make = |count, kind| {
                        w.create_transform_group(&TransformGroupDesc {
                            count,
                            writer: GroupWriter::Cpu,
                            kind,
                            anchor: DVec3::ZERO,
                        })
                        .unwrap()
                    };
                    let group = make(1, GroupKind::Placements);
                    palette = make(2, GroupKind::Poses);
                    w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
                    let desc = GroomDesc {
                        model,
                        section: hair as u32,
                        transform: (group, 0),
                        pose: GroomPose::Palette(palette, 0),
                        ..GroomDesc::default()
                    };
                    w.set_groom(HAIR, Some(&desc)).unwrap();
                }
                let rows = w.transforms(palette, 0, 2).unwrap();
                rows.copy_from_slice(&pose(frame).map(AffineRows::from));
                if hidden.get() {
                    rows.fill(AffineRows::zeroed());
                }
            },
            eye,
            target,
            eye,
        );
        let e = entry(&s.scenes, s.scene, HAIR);
        let got = filled(&view, e);
        (view, e, got)
    };
    // Whether the strands are in the pose of `frame`.
    let posed = |got: &Filled, frame: u32| {
        let want = &held.posed(&pose(frame))[own.clone()];
        assert_eq!(got.positions.len(), want.len());
        let far = |(g, w): (&Vec3, &[f32; 3])| g.distance(Vec3::from(*w));
        got.positions.iter().zip(want).map(far).fold(0.0, f32::max) < 1e-6
    };
    for frame in 0..60 {
        let (.., got) = step(&mut s, frame, toward);
        assert!(posed(&got, frame), "late in frame {frame}, in view");
    }
    let mut moves = Vec::new();
    let mut last = Vec::new();
    for frame in 60..140 {
        let (.., got) = step(&mut s, frame, away);
        if frame >= 100 {
            assert_eq!(got.previous, last, "came from elsewhere in frame {frame}");
        }
        last.clone_from(&got.positions);
        if posed(&got, frame) {
            moves.push(frame);
        }
    }
    let rests = moves.iter().filter(|&&frame| frame >= 100).count();
    assert_eq!(rests, 40 / 8, "moved in {moves:?}");
    // A ray straight up through the middle of a segment.
    let probe = pipeline(&strand_rays::MODULE, "main");
    let mut hit = Vec::new();
    for frame in 140..150 {
        let (view, entry, got) = step(&mut s, frame, away);
        hit.push(posed(&got, frame));
        let under = 0.5 * (got.positions[0] + got.positions[1]);
        let root = strand_rays::Root {
            scene: view.scene,
            view: view.view,
            gbuffer: view.gbuffer,
            seen: GpuPtr::NULL,
            mode: 1,
            entry,
            width: 1,
            height: 1,
            grid_x: under.x,
            grid_z: under.z,
            grid_step: 0.0,
            spread: 0.0,
            light_x: 0.0,
            light_y: 1.0,
            light_z: 0.0,
            _pad: 0,
        };
        let seen = strand_seen(device(), &probe, root, 1)[0];
        assert_eq!(seen.lit, 0.0, "the ray missed in frame {frame}");
    }
    assert!(hit[5..].iter().all(|&now| now), "rests under rays: {hit:?}");
    // The rays keep it awake for 32 frames more.
    for frame in 150..200 {
        step(&mut s, frame, away);
    }
    let woken = (200..210).map(|frame| posed(&step(&mut s, frame, toward).2, frame));
    let woken: Vec<bool> = woken.collect();
    assert!(woken.iter().all(|&now| now), "still rests: {woken:?}");
    let mut stood = Vec::new();
    let mut frame = 210;
    while frame < 250 || !moves.contains(&(frame - 1)) {
        let (.., got) = step(&mut s, frame, away);
        if posed(&got, frame) {
            moves.push(frame);
        }
        stood = got.positions;
        frame += 1;
    }
    hidden.set(true);
    let (.., got) = step(&mut s, frame, away);
    assert!(got.positions.is_empty(), "strands without a palette");
    hidden.set(false);
    let (.., got) = step(&mut s, frame + 1, away);
    assert!(
        got.positions == stood || posed(&got, frame + 1),
        "strands whose palette is back"
    );
    assert_clean();
}

const STRANDS: ProducerId = ProducerId(0);
const STRAND_COUNT: u32 = 128;
const STRAND_SEGMENTS: u32 = 6;
const STRAND_WORD: u32 = 5000;
const STRAND_RADIUS: f32 = 0.02;
const SHADOW_GRID: [u32; 2] = [128, 96];

/// A second device that leaves linear swept spheres off, so strands trace as tubes.
fn tube_device() -> Device {
    let _ = device();
    let d = Device::new(&DeviceDesc {
        name: "orr-test-tubes",
        queues: QueueRequest {
            render_compute: true,
            async_compute: true,
            copy: true,
            present: false,
        },
        skip_lss: true,
        ..DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    assert!(!d.caps().lss);
    d
}

/// One scene on `d` holding `strands.slang`'s strand entry, emitted every frame.
struct Strands<'d> {
    d: &'d Device,
    emit: ComputePipeline,
    probe: ComputePipeline,
    scenes: Scenes,
    scene: SceneId,
    history: ViewHistoryId,
    frame: u32,
}

impl<'d> Strands<'d> {
    fn new(d: &'d Device) -> Self {
        let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
        let scene = scenes.create_scene(&SceneDesc::default()).unwrap();
        let history = scenes.create_view_history().unwrap();
        let mut frame = 0;
        let list = [scene];
        let f = begin(&mut scenes, &mut frame, &list);
        let mut m = MaterialGpu::zeroed();
        m.base_color = [0.5; 3];
        m.base_weight = 1.0;
        let material = f.materials().create(&m).unwrap();
        let mut w = f.scene(scene).unwrap();
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        w.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
        w.set_producer(
            STRANDS,
            Some(&ProducerDesc {
                max_vertices: STRAND_COUNT * (STRAND_SEGMENTS + 1),
                max_segments: STRAND_COUNT * STRAND_SEGMENTS,
                materials: &[material],
                transform: (group, 0),
                origin: OriginPolicy::Surface,
                ..ProducerDesc::default()
            }),
        )
        .unwrap();
        drop(w);
        finish(d, f);
        let pipeline = |module, name| {
            let stage = ShaderStage::new(d, module, "main", SpecData::default()).unwrap();
            d.create_compute_pipeline(&stage, name).unwrap()
        };
        Self {
            d,
            emit: pipeline(&strands::MODULE, "strands"),
            probe: pipeline(&strand_rays::MODULE, "strand rays"),
            scenes,
            scene,
            history,
            frame,
        }
    }

    /// Emits the strands and rasters the camera's view.
    fn frame(&mut self) -> RasterView {
        let p = &self.emit;
        let list = [self.scene];
        let first = self.frame <= 2;
        let scene = self.scene;
        let history = self.history;
        let mut f = begin(&mut self.scenes, &mut self.frame, &list);
        f.update_scenes(&mut |c| {
            let r = c
                .put_root(&strands::Root {
                    scene: c.root,
                    producer: c.producer_entry(STRANDS).unwrap(),
                    count: STRAND_COUNT,
                    segments: STRAND_SEGMENTS,
                    base: STRAND_WORD,
                    radius: STRAND_RADIUS,
                    height: 0.5,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    _pad3: 0,
                })
                .unwrap();
            c.cmd.dispatch(p, r, [STRAND_COUNT.div_ceil(64), 1, 1]);
        })
        .unwrap();
        let eye = Vec3::new(0.0, 0.35, 0.8);
        let view = f
            .raster_view(&ViewDesc {
                scene,
                history,
                position: eye.as_dvec3(),
                rotation: look(eye, Vec3::new(0.0, 0.2, -0.7)),
                projection: Projection::Centered {
                    fov_y: 0.9,
                    near: 0.05,
                },
                lens: Lens::default(),
                render_extent: UVec2::from(EXTENT),
                output_extent: UVec2::from(EXTENT),
                jitter: Vec2::ZERO,
                camera_cut: first,
                mip_bias: 0.0,
                texture_filter: TextureFilter::Hardware,
                sample_index: 0,
                seed: 0,
            })
            .unwrap();
        finish(self.d, f);
        view
    }

    /// The producer stats of the last frame, which the next frame's start retires.
    fn stats(&mut self) -> ProducerStats {
        let f = begin(&mut self.scenes, &mut self.frame, &[]);
        finish(self.d, f);
        self.scenes.stats().producers
    }

    /// What `strand_rays` saw in `mode` over `cells` cells.
    fn rays(&self, view: &RasterView, mode: u32, cells: [u32; 2]) -> Vec<strand_rays::Seen> {
        let light = Vec3::new(0.4, 0.8, 0.45).normalize();
        let root = strand_rays::Root {
            scene: view.scene,
            view: view.view,
            gbuffer: view.gbuffer,
            seen: GpuPtr::NULL,
            mode,
            entry: entry(&self.scenes, self.scene, STRANDS),
            width: cells[0],
            height: cells[1],
            grid_x: -1.6,
            grid_z: 0.0,
            grid_step: 3.2 / cells[0] as f32,
            spread: 0.03,
            light_x: light.x,
            light_y: light.y,
            light_z: light.z,
            _pad: 0,
        };
        strand_seen(self.d, &self.probe, root, cells[0] * cells[1])
    }
}

/// What `strand_rays`, the kernel of `probe`, saw by `root` over `cells` cells.
fn strand_seen(
    d: &Device,
    probe: &ComputePipeline,
    root: strand_rays::Root,
    cells: u32,
) -> Vec<strand_rays::Seen> {
    let seen = d
        .gpu_malloc::<strand_rays::Seen>(MemoryKind::Readback, cells.into(), "seen")
        .unwrap();
    let mut memory = d
        .gpu_malloc::<strand_rays::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    memory.as_mut_slice().unwrap()[0] = strand_rays::Root {
        seen: seen.gpu(),
        ..root
    };
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::ACCEL_STRUCT);
    list.dispatch(probe, memory.gpu(), [cells.div_ceil(64), 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait_on(d, render.submit(vec![list], &[]).unwrap());
    seen.as_slice().unwrap().to_vec()
}

fn begin<'a>(scenes: &'a mut Scenes, frame: &mut u32, list: &'a [SceneId]) -> Frame<'a> {
    let t = time(*frame);
    *frame += 1;
    scenes
        .begin_frame(&FrameDesc {
            time: t,
            scenes: list,
            low_latency: None,
        })
        .unwrap()
}

fn finish(d: &Device, f: Frame<'_>) {
    wait_on(d, f.end(&[]).unwrap());
}

#[test]
fn strand_raster_depth_matches_swept_sphere_and_tube_traces() {
    if !traced(true) {
        return;
    }
    let tubes = tube_device();
    for d in [device(), &tubes] {
        let swept = d.caps().lss;
        let what = if swept { "swept spheres" } else { "tubes" };
        let mut s = Strands::new(d);
        let view = s.frame();
        assert!(
            view.features
                .contains(orr_scene::SceneFeatures::PRODUCERS | orr_scene::SceneFeatures::STRANDS)
        );
        let seen = s.rays(&view, 0, EXTENT);
        let raster = seen.iter().filter(|o| o.raster_t > 0.0).count();
        let traced = seen.iter().filter(|o| o.traced_t > 0.0).count();
        let both: Vec<_> = seen
            .iter()
            .filter(|o| o.raster_t > 0.0 && o.traced_t > 0.0)
            .collect();
        assert!(raster > 500, "{what}: the raster covers {raster} pixels");
        // The strands are wide on screen, so the raster tests each pixel's ray against them. Tubes'
        // facets move their silhouettes by up to a tenth of the radius.
        let share = if swept { 0.995 } else { 0.85 };
        assert!(
            both.len() as f32 >= share * raster.max(traced) as f32,
            "{what}: raster {raster}, traced {traced}, both {}",
            both.len()
        );
        assert!(
            both.iter()
                .all(|o| o.valid == 1 && o.swept == u32::from(swept)),
            "{what}: unresolved or misclassified hits"
        );
        // Rays clear a tube's reach past the strand even where the entry's policy clears none.
        assert!(
            both.iter()
                .all(|o| o.origin == if swept { ORIGIN_STRAND } else { 0 }),
            "{what}: hits' origin policies"
        );
        let same: Vec<_> = both
            .iter()
            .filter(|o| o.raster_word == o.traced_word)
            .collect();
        // Where strands cross, a tube's facets can put the other strand in front.
        let named = if swept { 0.98 } else { 0.95 };
        assert!(
            same.len() as f32 >= named * both.len() as f32,
            "{what}: {} of {} pixels name the same strand",
            same.len(),
            both.len()
        );
        assert!(
            same.iter()
                .all(|o| { (STRAND_WORD..STRAND_WORD + STRAND_COUNT).contains(&o.raster_word) })
        );
        // Swept spheres meet the raster's resolve exactly. A tube's facets lie within a
        // tenth of the radius of the swept surface, which grows along rays that graze it.
        let slack = if swept { 0.0 } else { 0.12 * STRAND_RADIUS };
        let compared: Vec<_> = same.iter().filter(|o| swept || o.facing > 0.5).collect();
        let off = compared
            .iter()
            .filter(|o| (o.raster_t - o.traced_t).abs() > 1e-3 * o.traced_t + slack)
            .count();
        assert!(
            off * 200 <= compared.len(),
            "{what}: depth off on {off} of {} pixels",
            compared.len()
        );
        // Tubes' hits shade at the swept surface too, whatever facet the ray met.
        let (least, most) = if swept { (0.95, 0.02) } else { (0.99, 0.005) };
        let turned = same.iter().filter(|o| o.normal_dot < least).count();
        assert!(
            turned as f32 <= most * same.len() as f32,
            "{what}: normals disagree on {turned} of {} pixels",
            same.len()
        );
        let stats = s.stats();
        assert_eq!(stats.segments, STRAND_COUNT * STRAND_SEGMENTS, "{what}");
        assert_eq!(stats.dropped_segments, 0, "{what}");
        assert_eq!(stats.refused, 0, "{what}");
        assert_eq!(stats.built, STRAND_COUNT * STRAND_SEGMENTS, "{what}");
    }
    assert_clean();
    assert_clean_on(&tubes);
}

/// The lit fraction of each shadow-grid cell as a gray display-encoded image.
fn shadow_image(seen: &[strand_rays::Seen]) -> Image {
    let pixels = seen
        .iter()
        .flat_map(|o| {
            let g = (orr_color::srgb_encode(f64::from(o.lit)) * 255.0).round() as u8;
            [g, g, g, 255]
        })
        .collect();
    Image {
        width: SHADOW_GRID[0],
        height: SHADOW_GRID[1],
        pixels: Pixels::Rgba8(pixels),
    }
}

#[test]
fn swept_sphere_shadows_match_tube_shadows() {
    if !traced(true) || !tests::gpu::require(device().caps().lss, "linear swept spheres") {
        return;
    }
    let tubes = tube_device();
    let [swept, tube] = [device(), &tubes].map(|d| {
        let mut s = Strands::new(d);
        let view = s.frame();
        s.rays(&view, 1, SHADOW_GRID)
    });
    let shaded = swept.iter().filter(|o| o.lit < 0.5).count();
    assert!(shaded > 300, "{shaded} cells in shadow");
    let e = flip(&shadow_image(&tube), &shadow_image(&swept));
    assert!(e.mean <= 0.05, "FLIP {e:?}");
    assert_clean();
    assert_clean_on(&tubes);
}
