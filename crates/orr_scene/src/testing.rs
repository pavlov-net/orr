//! Headless testing: one device, with the validation and diagnostics the environment asks for,
//! and readback.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytemuck::Pod;
use orr_gpu::{
    Device, DeviceDesc, GpuPtr, Hazards, MemoryKind, QueueKind, QueueRequest, Stages, Texture,
    TextureRegion, TimelinePoint,
};

use crate::residency::InFlight;
pub use crate::shaders::air::TREES_LAG;
pub use crate::shaders::cut::{CUT_EMPTY, CUT_FALLBACK, CUT_FELL_BACK, CUT_LOST, RT_CUT_BUILT};
pub use crate::shaders::gbuffer::{ORIGIN_STRAND, VISIBLE_BY_SIZE};
use crate::shaders::gbuffer::{
    VISIBILITY_DRAWN, VISIBLE_CLUSTER_SHIFT, VISIBLE_MATERIAL, VISIBLE_TRACED,
};
pub use crate::shaders::ptlas::REST_LOOKS;
pub use crate::shaders::tables::{
    BLOCK_ASLEEP, BLOCK_FIRST, BLOCK_LISTED, BLOCK_LONE, BLOCK_PLACE_SHIFT, BLOCK_STATE,
    BLOCK_WORDS, CHAIN_FADE_FRAMES, CHAIN_SEEN, COPY_FAR, MARK_STANDS, RT_ANIMATED, RT_FADING,
    RT_LEVEL_SHIFT, RT_STEP_SHIFT, RT_STOOD_IN, RT_WRITTEN, RUN_CUT_SHIFT, SLOT_BLOCK,
};
use crate::{Budgets, Loading, RendererDesc, Scenes};

/// Bytes of run data immediately after a hit record's handle.
pub const HIT_DATA_BYTES: u32 = crate::shaders::runs::HIT_DATA_BYTES;

struct StderrLog;

impl log::Log for StderrLog {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Info
    }

    #[allow(clippy::print_stderr)]
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata()) {
            eprintln!("{} {}", r.level(), r.args());
        }
    }

    fn flush(&self) {}
}

/// The process's test device: every queue kind, messages logged to stderr.
pub fn device() -> &'static Device {
    static DEVICE: OnceLock<Device> = OnceLock::new();
    DEVICE.get_or_init(|| {
        if log::set_logger(&StderrLog).is_ok() {
            log::set_max_level(log::LevelFilter::Info);
        }
        // `bazel test` sets them, so test executables share compiled pipelines on Metal and each
        // keeps a record of what it compiled, which `xtask compiles` reads.
        let store = std::env::var_os("ORR_TEST_PIPELINE_STORE").map(PathBuf::from);
        let records = std::env::var_os("TEST_UNDECLARED_OUTPUTS_DIR")
            .map(|dir| PathBuf::from(dir).join("compiles.txt"));
        let desc = DeviceDesc {
            name: "orr-test",
            pipeline_store: store.as_deref(),
            compile_records: records.as_deref(),
            queues: QueueRequest {
                render_compute: true,
                async_compute: true,
                copy: true,
                present: true,
            },
            ..DeviceDesc::from_env().expect("device settings")
        };
        Device::new(&desc).expect("test device")
    })
}

/// The default renderer with less room for loads in flight, which sizes the read arena it takes
/// when it is made: the tests of one program hold many renderers at once.
pub fn renderer_desc() -> RendererDesc {
    RendererDesc {
        budgets: Budgets {
            in_flight_bytes: 32 << 20,
            ..Budgets::default()
        },
        ..RendererDesc::default()
    }
}

/// Whether `d` decodes neural sets, whose textures sample their BC entries elsewhere.
pub fn decodes_neural(d: &Device) -> bool {
    crate::neural::precision(d, crate::NeuralTextures::Fp16).is_some()
}

/// A loading side with no renderer, for a test that only queues jobs on it.
pub fn loading() -> Loading {
    Loading::new(false, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).expect("read buffers")
}

/// Runs frames with `frame` until every page of the meshes of ready mount `m` is resident,
/// which stay while the budget holds them.
pub fn load_meshes(scenes: &mut Scenes, m: crate::MountId, mut frame: impl FnMut(&mut Scenes)) {
    let models = scenes.models_of(m);
    let start = Instant::now();
    for frames in 1.. {
        for &model in &models {
            scenes.prefetch(model, 0);
        }
        frame(scenes);
        let r = scenes.residency();
        if frames > 1 && !r.busy() {
            return;
        }
        assert!(start.elapsed() < MOUNT_WAIT, "mesh pages pending: {r:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// How long a test waits for a mount before it fails with what the loading side holds.
const MOUNT_WAIT: Duration = Duration::from_secs(60);

/// Whether mount `m` of `scenes` is still pending, for a loop that runs frames until it lands.
/// Panics with [`crate::Scenes::loading_report`] once the mount has stayed pending for
/// `MOUNT_WAIT` of such calls on this thread.
pub fn mount_pending(scenes: &Scenes, m: crate::MountId) -> bool {
    thread_local! {
        static SINCE: std::cell::RefCell<Vec<((usize, u32), Instant)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let key = (std::ptr::from_ref(scenes) as usize, m.0);
    SINCE.with_borrow_mut(|since| {
        let at = since.iter().position(|(k, _)| *k == key);
        if !matches!(scenes.mount_state(m), crate::LoadState::Pending) {
            if let Some(at) = at {
                since.swap_remove(at);
            }
            return false;
        }
        let started = match at {
            Some(at) => since[at].1,
            None => {
                since.push((key, Instant::now()));
                since[since.len() - 1].1
            }
        };
        assert!(
            started.elapsed() < MOUNT_WAIT,
            "{m:?} stayed pending for {MOUNT_WAIT:?}:\n{}",
            scenes.loading_report()
        );
        true
    })
}

/// Fails the calling test if the validation layer has reported anything on [`device`].
pub fn assert_clean() {
    assert_clean_on(device());
}

/// Fails the calling test if the validation layer has reported anything on device `d`.
pub fn assert_clean_on(d: &Device) {
    assert_eq!(
        d.validation_messages(),
        0,
        "validation messages (see the log)"
    );
}

/// Waits for `point` on [`device`].
#[track_caller]
pub fn wait(point: TimelinePoint) {
    wait_on(device(), point);
}

/// How long to wait for work `d` should finish.
pub fn patience(d: &Device) -> Duration {
    crate::scenes::patience(d)
}

/// [`wait`] on device `d`.
#[track_caller]
pub fn wait_on(d: &Device, point: TimelinePoint) {
    let render = d.queue(QueueKind::Render).unwrap();
    render
        .wait_while_completing(point, patience(d))
        .expect("wait");
}

/// Copies `count` values at `src` back to the CPU, after all work submitted so far.
pub fn read_buffer<T: Pod>(src: GpuPtr<T>, count: u64) -> Vec<T> {
    read_buffer_on(device(), src, count)
}

/// [`read_buffer`] on device `d`.
pub fn read_buffer_on<T: Pod>(d: &Device, src: GpuPtr<T>, count: u64) -> Vec<T> {
    assert!(src != GpuPtr::NULL, "nothing is resident at address 0");
    let out = d
        .gpu_malloc::<T>(MemoryKind::Readback, count, "test readback")
        .unwrap();
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
    list.copy(out.gpu().cast(), src.cast(), out.size());
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    let point = render.submit(vec![list], &[]).unwrap();
    render
        .wait_while_completing(point, patience(d))
        .expect("wait");
    out.as_slice().unwrap().to_vec()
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
pub fn visible_clusters(view: &crate::RasterView) -> Vec<VisibleCluster> {
    let count = read_buffer(view.counts, 1)[0];
    let raster: crate::RasterGpu = read_buffer(view.raster, 1)[0];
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

    let root: crate::SceneRoot = read_buffer(view.scene, 1)[0];
    let pool = u64::from(root.producer_base - root.part_base);
    let part_slots = if pool > 0 {
        read_buffer(root.part_slots, pool)
    } else {
        Vec::new()
    };
    let producers = root.producer_base..root.proxy_base;
    let cooked = |c: &crate::VisibleClusterGpu| !producers.contains(&c.instance);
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
fn first_drawn(g: &crate::GBufferGpu) -> usize {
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
pub fn visibility_cluster(g: &crate::GBufferGpu, index: usize, word: u64) -> usize {
    let shown = word as u32 >> VISIBLE_CLUSTER_SHIFT;
    if shown < VISIBILITY_DRAWN {
        return index;
    }
    first_drawn(g) + (shown - VISIBILITY_DRAWN) as usize
}

/// Copies `region` of `t` back to the CPU, tightly packed, after all work submitted so far.
pub fn read_texture(t: &Texture, region: &TextureRegion) -> Vec<u8> {
    read_texture_on(device(), t, region)
}

/// [`read_texture`] on device `d`.
pub fn read_texture_on(d: &Device, t: &Texture, region: &TextureRegion) -> Vec<u8> {
    let bytes = region.bytes(t.desc().format);
    let out = d
        .gpu_malloc::<u8>(MemoryKind::Readback, bytes, "test readback")
        .unwrap();
    let render = d.queue(QueueKind::Render).unwrap();
    let mut list = render.command_list().unwrap();
    list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
    list.copy_from_texture(out.gpu(), t, region);
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    let point = render.submit(vec![list], &[]).unwrap();
    render
        .wait_while_completing(point, patience(d))
        .expect("wait");
    out.as_slice().unwrap().to_vec()
}

/// The global model, mesh and material tables.
pub fn global_tables(
    scenes: &Scenes,
) -> (
    GpuPtr<crate::ModelGpu>,
    GpuPtr<crate::MeshGpu>,
    GpuPtr<crate::MaterialGpu>,
) {
    scenes.tables()
}

/// The global table of model section materials, which `ModelGpu::materials` indexes.
pub fn model_materials(scenes: &Scenes) -> GpuPtr<u32> {
    scenes.model_materials()
}

/// Entries the global tables hold room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalTableEntries {
    /// Models.
    pub models: u32,
    /// Meshes.
    pub meshes: u32,
    /// Materials.
    pub materials: u32,
    /// Model section materials.
    pub model_materials: u32,
}

/// What the global tables hold room for now, which tells that one grew as [`table_entries`] does.
pub fn global_table_entries(scenes: &Scenes) -> GlobalTableEntries {
    scenes.global_table_entries()
}

/// The mesh page table and the page bases beside it, which `MeshGpu::pages` and `node_pages`
/// index, and the entries they hold room for.
pub fn mesh_page_tables(scenes: &Scenes) -> (GpuPtr<u64>, GpuPtr<u32>, u32) {
    scenes.mesh_page_tables()
}

/// Entries a scene's tables hold room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableEntries {
    /// Instance slots.
    pub slots: u32,
    /// Transform groups.
    pub groups: u32,
    /// The consumer's material sets, then the placed pages'.
    pub material_sets: u32,
    /// The placed pages' material sets.
    pub page_material_sets: u32,
    /// Entries of the skinned copy table.
    pub skinned: u32,
}

/// What `scene`'s tables hold room for now. A test that grows a table tells by it: a table
/// that moves more than once can come back to an address it left.
pub fn table_entries(scenes: &Scenes, scene: crate::SceneId) -> TableEntries {
    scenes.table_entries(scene).expect("the scene")
}

/// The texture of cooked texture `id` in a ready mount.
pub fn mounted_texture(
    scenes: &Scenes,
    m: crate::MountId,
    id: orr_pack::AssetId,
) -> Option<Arc<Texture>> {
    scenes.texture_object(m, id)
}

/// The order-free hash the traversal gives a set of mesh clusters, as orr_scene computes it on
/// the CPU.
pub fn cut_hash(clusters: &[u32]) -> [u32; 2] {
    crate::accel::cut_hash(clusters)
}
