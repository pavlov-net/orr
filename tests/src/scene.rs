//! The scene area's kernels and helpers for tests of orr_scene on `orr_scene::testing`'s
//! device.

use std::sync::Arc;
use std::thread::JoinHandle;

use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshInput, MeshSettings, Source};
use orr_gpu::{
    ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, QueueKind, ShaderModule, ShaderStage,
    SpecData, Stages, Texture, TextureRegion,
};
use orr_math::{DVec3, Vec2, Vec3};
use orr_pack::material::Material;
use orr_pack::mesh::PageInfo;
use orr_pack::{AssetId, Span, Target};
use orr_scene::testing::{device, mount_pending, read_texture, wait};
use orr_scene::{
    FocusPoint, FrameDesc, FrameTime, InstanceGpu, LoadState, Loading, ModelId, PackSource,
    Projection, SceneRoot, Scenes,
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

/// Threads lent to the loading side until dropped.
pub struct Workers {
    loading: Arc<Loading>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    pub fn start(scenes: &Scenes, n: usize) -> Self {
        Self::with_loading(scenes.loading(), n)
    }

    pub fn with_loading(loading: Arc<Loading>, n: usize) -> Self {
        let threads = Vec::from_fn(n, |_| {
            let l = Arc::clone(&loading);
            std::thread::spawn(move || l.run_worker())
        });
        Self { loading, threads }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.loading.stop_workers();
        for t in self.threads.drain(..) {
            t.join().unwrap();
        }
    }
}

/// The compute pipeline of `module`'s `entry`.
pub fn pipeline(module: &'static ShaderModule, entry: &str) -> ComputePipeline {
    let stage = ShaderStage::new(device(), module, entry, SpecData::default()).unwrap();
    device()
        .create_compute_pipeline(&stage, module.name)
        .unwrap()
}

/// Runs `groups` workgroups of `module`'s `main` after all work submitted so far, and waits for them.
pub fn dispatch_once<R>(module: &'static ShaderModule, root: GpuPtr<R>, groups: u32) {
    let kernel = pipeline(module, "main");
    let render = device().queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
    list.dispatch(&kernel, root, [groups, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    wait(render.submit(vec![list], &[]).unwrap());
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
    dispatch_once(
        &shaders::slot_records::MODULE,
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
    let m = scenes.mount(PackSource::Memory(bytes));
    let frame = FrameDesc {
        time: FrameTime::default(),
        scenes: &[],
        low_latency: None,
    };
    while mount_pending(scenes, m) {
        scenes.begin_frame(&frame).unwrap().end(&[]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    if let LoadState::Failed(e) = scenes.mount_state(m) {
        panic!("the quad failed to mount: {e}");
    }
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

/// Frame `frame` of a clock at 60 frames a second.
pub fn time(frame: u32) -> FrameTime {
    FrameTime {
        absolute: f64::from(frame) / 60.0,
        delta: 1.0 / 60.0,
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

/// What pinned page `p` takes of a mesh page budget.
pub fn pinned_page_bytes(p: &PageInfo) -> u64 {
    u64::from(p.resident_len).next_multiple_of(256)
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
