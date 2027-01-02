//! The scene area's kernels and helpers for tests of orr_scene.

use std::sync::Arc;

use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshInput, MeshSettings, Source};
use orr_gpu::{Device, GpuPtr, MemoryKind, Texture, TextureRegion};
use orr_math::{Affine3, DVec3, Vec2, Vec3};
use orr_pack::material::Material;
use orr_pack::mesh::PageInfo;
use orr_pack::{AssetId, Span, Target};
use orr_scene::{
    FocusPoint, FrameDesc, FrameTime, GBufferGpu, GroupKind, GroupWriter, InstanceFlags,
    InstanceGpu, InstancesDesc, LoadState, ModelId, PackSource, Projection, RasterGpu, RasterView,
    SceneDesc, SceneId, SceneRoot, SceneWriter, Scenes, TransformGroupDesc, TransformGroupId,
    VisibleClusterGpu,
};

use crate::gpu::{device, dispatch, read_buffer, read_buffer_on, read_texture, wait, wait_on};
use crate::renderer::{Workers, mounted, time};
use shaders::orr_scene::gbuffer::{
    VISIBILITY_DRAWN, VISIBLE_CLUSTER_SHIFT, VISIBLE_MATERIAL, VISIBLE_TRACED,
};

pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/scene/orr_shaders.rs"));
}

/// `scene/hot/`, for the test that edits a copy of it.
pub mod hot {
    include!(concat!(env!("OUT_DIR"), "/scene/hot/orr_shaders.rs"));
}

/// orr_scene's kernels with `scene/surfaces/parallax.slang` linked as surface 1.
pub mod linked {
    include!(concat!(env!("OUT_DIR"), "/scene/linked/orr_kernels.rs"));
}

/// A focus at `position` at the detail of a view 1000 render pixels per radian.
pub fn focus(position: DVec3) -> FocusPoint {
    FocusPoint::new(position, 1000.0)
}

/// The records kernels read of the copies in slots `first..first + count` of the scene of `root`.
pub fn slot_records(root: &SceneRoot, first: u32, count: u32) -> Vec<InstanceGpu> {
    let d = device();
    let mut scene = d.gpu_malloc(MemoryKind::Upload, 1, "scene root").unwrap();
    scene.as_mut_slice().unwrap()[0] = *root;
    let out = d
        .gpu_malloc::<InstanceGpu>(MemoryKind::Readback, u64::from(count), "slot records")
        .unwrap();
    let mut args = d.gpu_malloc(MemoryKind::Upload, 1, "root").unwrap();
    args.as_mut_slice().unwrap()[0] = shaders::slot_records::Root {
        scene: scene.gpu(),
        out: out.gpu(),
        first,
        count,
        _pad: 0,
    };
    dispatch(
        &shaders::slot_records::MODULE,
        "main",
        args.gpu(),
        count.div_ceil(64),
    );
    out.as_slice().unwrap().to_vec()
}

/// Mounts a pack of one opaque model, a unit quad of one section, and returns the model once
/// the mount is ready, with the workers that loaded it.
pub fn mount_quad(scenes: &mut Scenes) -> (Workers, ModelId) {
    let mesh = MeshInput {
        positions: vec![Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::new(1.0, 0.0, 1.0)],
        normals: vec![Vec3::Y; 4],
        uvs: Some(vec![Vec2::ZERO; 4]),
        indices: vec![0, 2, 1, 1, 2, 3],
        sections: vec![Span { first: 0, count: 6 }],
        ..MeshInput::default()
    };
    let asset = AssetSpec {
        name: "quad".into(),
        source: Source::Mesh {
            mesh,
            materials: vec![Material::default()],
            settings: MeshSettings::default(),
        },
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, vec![asset])],
    };
    let bytes = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let workers = Workers::start(scenes, 1);
    let m = mounted(scenes, &bytes);
    (
        workers,
        scenes.model(m, AssetId::from_name("quad")).unwrap(),
    )
}

/// The finest mip of `t`, after all work submitted so far.
pub fn texels<T: bytemuck::Pod>(t: &Texture) -> Vec<T> {
    let bytes = read_texture(t, &TextureRegion::whole_mip(t.desc(), 0));
    bytemuck::pod_collect_to_vec(&bytes)
}

/// The projection of the pixels of `size` from `first`, right and down, of an image of `whole`
/// pixels seen through `fov_y`.
pub fn crop(fov_y: f32, near: f32, whole: [u32; 2], first: [u32; 2], size: [u32; 2]) -> Projection {
    let [w, h] = whole.map(|n| n as f32);
    let slope = 2.0 * (0.5 * fov_y).tan() / h;
    let across = |x: u32| (x as f32 - 0.5 * w) * slope;
    let up = |y: u32| (0.5 * h - y as f32) * slope;
    Projection::OffCenter {
        left: across(first[0]),
        right: across(first[0] + size[0]),
        bottom: up(first[1] + size[1]),
        top: up(first[1]),
        near,
    }
}

/// Mounts `pack` on `r` and runs empty frames from `frame` on until it has loaded; something
/// must be running the loading jobs.
pub fn mount_pack(r: &mut orr::Renderer, pack: &Arc<[u8]>, frame: &mut u32) -> orr_scene::MountId {
    let mount = r.mount(PackSource::Memory(Arc::clone(pack)));
    let start = std::time::Instant::now();
    while matches!(r.mount_state(mount), LoadState::Pending) {
        *frame += 1;
        let f = r
            .begin_frame(orr::FrameDesc {
                time: time(*frame),
                scenes: &[],
                display: None,
            })
            .unwrap();
        wait(f.end().unwrap());
        assert!(
            start.elapsed() < std::time::Duration::from_secs(3600),
            "mount pending"
        );
    }
    if let LoadState::Failed(e) = r.mount_state(mount) {
        panic!("mount failed: {e}");
    }
    mount
}

/// What pinned page `p` takes of a mesh page budget: its bytes, and its clusters' entries in the
/// resident cluster table.
pub fn pinned_page_bytes(p: &PageInfo) -> u64 {
    u64::from(p.resident_len).next_multiple_of(256) + 24 * u64::from(p.cluster_count)
}

/// What streamed page `p` takes of a mesh page budget on `dev` until its CLAS are built.
pub fn streamed_page_bytes(p: &PageInfo, dev: &Device) -> u64 {
    let c = dev.caps().cluster;
    let clas = if c.max_tris > 0 && c.max_partitions > 0 {
        dev.clas_estimate(u32::from(p.cluster_count), p.tri_count, p.vertex_count, 128)
    } else {
        0
    };
    pinned_page_bytes(p) + clas
}

/// A visible cluster of a view as `orr_scene.visibility`'s `load_visible` reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisibleCluster {
    /// The slot copy, or the producer entry's PTLAS index.
    pub instance: u32,
    /// The mesh cluster index, or what the entry's record names.
    pub cluster: u32,
    /// The MaterialId.
    pub material: u32,
    /// VISIBLE_* flags.
    pub flags: u32,
}

/// The visible clusters `view`'s culling or camera rays wrote, zero for a pixel whose ray wrote none.
/// Its count holds those past the list's capacity too.
pub fn visible_clusters(view: &RasterView) -> Vec<VisibleCluster> {
    let count = read_buffer(view.counts, 1)[0];
    let raster: RasterGpu = read_buffer(view.raster, 1)[0];
    let n = count.min(raster.visible_capacity);
    let mut clusters = read_buffer(view.targets.clusters, u64::from(n.max(1)));
    clusters.truncate(n as usize);
    let g = &view.targets;
    let traced = if g.traced != 0 {
        read_buffer(g.visibility, first_drawn(g) as u64)
    } else {
        Vec::new()
    };
    // A drawn pixel does not say whether its ray hit.
    let written: Vec<bool> = (0..clusters.len())
        .map(|i| {
            (traced.get(i))
                .is_none_or(|&w| w != 0 && w as u32 >> VISIBLE_CLUSTER_SHIFT < VISIBILITY_DRAWN)
        })
        .collect();

    let root: SceneRoot = read_buffer(view.scene, 1)[0];
    let pool = u64::from(root.producer_base - root.part_base);
    let part_slots = if pool > 0 {
        read_buffer(root.part_slots, pool)
    } else {
        Vec::new()
    };
    let producers = root.producer_base..root.proxy_base;
    let cooked = |c: &VisibleClusterGpu| !producers.contains(&c.instance);
    let ids = (clusters.iter().zip(&written))
        .filter(|&(c, &written)| written && cooked(c))
        .map(|(c, _)| c.cluster + 1)
        .max();
    let refs = ids.map_or(Vec::new(), |n| read_buffer(root.clusters, u64::from(n)));
    (clusters.iter().zip(written))
        .map(|(c, written)| {
            if !written {
                return VisibleCluster::default();
            }
            let flags = c.material & !VISIBLE_MATERIAL;
            let of_pool = flags & VISIBLE_TRACED != 0
                && (root.part_base..root.producer_base).contains(&c.instance);
            VisibleCluster {
                instance: if of_pool {
                    part_slots[(c.instance - root.part_base) as usize]
                } else {
                    c.instance
                },
                cluster: if cooked(c) {
                    refs[c.cluster as usize].mesh_cluster
                } else {
                    c.cluster
                },
                material: c.material & VISIBLE_MATERIAL,
                flags,
            }
        })
        .collect()
}

/// `orr_scene.gbuffer`'s `first_drawn`.
fn first_drawn(g: &GBufferGpu) -> usize {
    if g.traced != 0 {
        g.extent[0] as usize * g.extent[1] as usize
    } else {
        0
    }
}

/// The triangle, in its visible cluster, of visibility word `word`.
pub fn visibility_triangle(word: u64) -> u32 {
    word as u32 & ((1 << VISIBLE_CLUSTER_SHIFT) - 1)
}

/// The index in [`visible_clusters`] of what visibility word `word` of the pixel at `index` in rows of
/// `g` shows, as `orr_scene.gbuffer`'s `visibility_cluster` finds it.
pub fn visibility_cluster(g: &GBufferGpu, index: usize, word: u64) -> usize {
    let shown = word as u32 >> VISIBLE_CLUSTER_SHIFT;
    if shown < VISIBILITY_DRAWN {
        return index;
    }
    first_drawn(g) + (shown - VISIBILITY_DRAWN) as usize
}

/// The root of a new scene with nothing in it, which names the tables every scene shares, after a
/// frame of it alone.
pub fn empty_root(scenes: &mut Scenes) -> SceneRoot {
    let scene = scenes.create_scene(&SceneDesc::default()).unwrap();
    let mut f = scenes
        .begin_frame(&FrameDesc {
            time: FrameTime::default(),
            scenes: &[scene],
            low_latency: None,
        })
        .unwrap();
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| root = c.root).unwrap();
    let end = f.end(&[]).unwrap();
    wait_on(scenes.device(), end);
    let root = read_buffer_on(scenes.device(), root, 1)[0];
    scenes.destroy_scene(scene);
    root
}

/// What the table `name` of `scene`, or the one every scene shares if none, holds room for now
/// ([`orr_scene::SceneMemory::tables`]). A test that grows a table tells by it: a table that moves
/// more than once can come back to an address it left.
pub fn table_entries(scenes: &Scenes, scene: impl Into<Option<SceneId>>, name: &str) -> u32 {
    let scene = scene.into();
    let tables = scenes.memory().tables;
    (tables.iter())
        .find(|t| t.scene == scene && t.name == name)
        .unwrap_or_else(|| panic!("no table {name}"))
        .entries
}

/// Places one copy of each of `models` at `anchor` with `flags`.
pub fn place_copies_as(
    s: &mut SceneWriter<'_>,
    anchor: DVec3,
    models: &[ModelId],
    flags: InstanceFlags,
) -> TransformGroupId {
    let group = s
        .create_transform_group(&TransformGroupDesc {
            count: models.len() as u32,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor,
        })
        .unwrap();
    s.transforms(group, 0, models.len() as u32)
        .unwrap()
        .fill(Affine3::IDENTITY.into());
    for (i, &model) in models.iter().enumerate() {
        s.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: i as u32,
            pose: None,
            material_set: None,
            flags,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .unwrap();
    }
    group
}
