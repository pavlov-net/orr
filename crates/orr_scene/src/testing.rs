//! Headless testing: one device (validated when the environment enables the layer), readback,
//! and image comparison.
//!
//! 8-bit images are display-encoded (sRGB) and compare with FLIP; float images compare per
//! pixel.

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytemuck::Pod;
use orr_gpu::{
    Device, DeviceDesc, GpuPtr, Hazards, MemoryKind, QueueKind, QueueRequest, Stages, Texture,
    TextureRegion, TimelinePoint,
};

use crate::Loading;
/// Bytes of run data immediately after a hit record's handle.
pub const HIT_DATA_BYTES: u32 = crate::shaders::runs::HIT_DATA_BYTES;
use crate::residency::InFlight;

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
        // The test runner sets them, so test executables share compiled pipelines and it can
        // report what each one compiled.
        let store = std::env::var_os("ORR_TEST_PIPELINE_STORE").map(PathBuf::from);
        let records = std::env::var_os("ORR_TEST_COMPILE_RECORDS").map(PathBuf::from);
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
            ..DeviceDesc::default()
        };
        Device::new(&desc).expect("test device")
    })
}

/// A loading side with no renderer, for a test that only queues jobs on it.
pub fn loading() -> Loading {
    Loading::new(false, 1 << 20, None, Arc::new(InFlight::new(u64::MAX))).expect("read buffers")
}

/// How long a test waits for a mount before it fails with what the loading side holds.
const MOUNT_WAIT: Duration = Duration::from_secs(60);

/// Whether mount `m` of `scenes` is still pending, for a loop that runs frames until it lands.
/// Panics with [`crate::Scenes::loading_report`] once the mount has stayed pending for
/// `MOUNT_WAIT` of such calls on this thread.
pub fn mount_pending(scenes: &crate::Scenes, m: crate::MountId) -> bool {
    thread_local! {
        static SINCE: std::cell::RefCell<Vec<((usize, u32), std::time::Instant)>> =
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
                since.push((key, std::time::Instant::now()));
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
pub fn wait(point: TimelinePoint) {
    wait_on(device(), point);
}

/// [`wait`] on device `d`.
pub fn wait_on(d: &Device, point: TimelinePoint) {
    let render = d.queue(QueueKind::Render).unwrap();
    render
        .wait_while_completing(point, Duration::from_secs(10))
        .expect("wait");
}

/// Copies `count` values at `src` back to the CPU, after all work submitted so far.
pub fn read_buffer<T: Pod>(src: GpuPtr<T>, count: u64) -> Vec<T> {
    read_buffer_on(device(), src, count)
}

/// [`read_buffer`] on device `d`.
pub fn read_buffer_on<T: Pod>(d: &Device, src: GpuPtr<T>, count: u64) -> Vec<T> {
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
        .wait_while_completing(point, Duration::from_secs(10))
        .expect("wait");
    out.as_slice().unwrap().to_vec()
}

/// The visible clusters `view`'s culling wrote. Its count holds those past the list's capacity
/// too.
pub fn visible_clusters(view: &crate::RasterView) -> Vec<crate::VisibleCluster> {
    let count = read_buffer(view.counts, 1)[0];
    let raster: crate::RasterGpu = read_buffer(view.raster, 1)[0];
    let n = count.min(raster.visible_capacity);
    let mut clusters = read_buffer(view.targets.clusters, u64::from(n.max(1)));
    clusters.truncate(n as usize);
    clusters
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
        .wait_while_completing(point, Duration::from_secs(10))
        .expect("wait");
    out.as_slice().unwrap().to_vec()
}

/// An image's pixels.
#[derive(Clone, Debug, PartialEq)]
pub enum Pixels {
    /// Display-encoded RGBA, 4 bytes per pixel.
    Rgba8(Vec<u8>),
    /// Linear RGBA, 4 floats per pixel.
    Rgba32F(Vec<f32>),
}

/// An image to compare, rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    /// Pixels per row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The pixels, rows top to bottom.
    pub pixels: Pixels,
}

/// FLIP error of an image against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipError {
    /// The mean error over the pixels.
    pub mean: f32,
    /// The 99th percentile of the error over the pixels.
    pub p99: f32,
}

fn rgb8(i: &Image) -> nv_flip::FlipImageRgb8 {
    let Pixels::Rgba8(p) = &i.pixels else {
        panic!("FLIP compares 8-bit display-encoded images");
    };
    let rgb: Vec<u8> = p
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|c| [c[0], c[1], c[2]])
        .collect();
    nv_flip::FlipImageRgb8::with_data(i.width, i.height, &rgb)
}

fn flip_map(reference: &Image, test: &Image) -> nv_flip::FlipImageFloat {
    assert_eq!(
        (reference.width, reference.height),
        (test.width, test.height),
        "image sizes differ"
    );
    nv_flip::flip(
        &rgb8(reference),
        &rgb8(test),
        nv_flip::DEFAULT_PIXELS_PER_DEGREE,
    )
}

/// Mean LDR FLIP of `test` against `reference` over the pixels `mask` marks, in rows of the
/// images' width.
pub fn flip_mean_where(reference: &Image, test: &Image, mask: &[bool]) -> f32 {
    let map = flip_map(reference, test).to_vec();
    assert_eq!(map.len(), mask.len(), "the mask's size differs");
    let marked: Vec<f32> = map
        .iter()
        .zip(mask)
        .filter(|(_, m)| **m)
        .map(|(v, _)| *v)
        .collect();
    marked.iter().sum::<f32>() / marked.len() as f32
}

/// LDR FLIP of `test` against `reference` at the default viewing distance.
pub fn flip(reference: &Image, test: &Image) -> FlipError {
    let map = flip_map(reference, test);
    let mut pool = nv_flip::FlipPool::from_image(&map);
    FlipError {
        mean: pool.mean(),
        p99: pool.get_percentile(0.99, false),
    }
}

/// The largest per-channel difference: in [0, 1] for 8-bit images, in the images' units
/// for float images. A NaN on one side only counts as infinite.
pub fn max_difference(reference: &Image, test: &Image) -> f32 {
    assert_eq!(
        (reference.width, reference.height),
        (test.width, test.height),
        "image sizes differ"
    );
    match (&reference.pixels, &test.pixels) {
        (Pixels::Rgba8(a), Pixels::Rgba8(b)) => a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f32::from(x.abs_diff(y)) / 255.0)
            .fold(0.0, f32::max),
        (Pixels::Rgba32F(a), Pixels::Rgba32F(b)) => a
            .iter()
            .zip(b)
            .map(|(&x, &y)| match (x.is_nan(), y.is_nan()) {
                (true, true) => 0.0,
                (false, false) if x == y => 0.0,
                (false, false) => (x - y).abs(),
                _ => f32::INFINITY,
            })
            .fold(0.0, f32::max),
        _ => panic!("images of different pixel types"),
    }
}

/// The global model, mesh and material tables.
pub fn global_tables(
    scenes: &crate::Scenes,
) -> (
    GpuPtr<crate::ModelGpu>,
    GpuPtr<crate::MeshGpu>,
    GpuPtr<crate::MaterialGpu>,
) {
    scenes.tables()
}

/// The global table of model section materials, which `ModelGpu::materials` indexes.
pub fn model_materials(scenes: &crate::Scenes) -> GpuPtr<u32> {
    scenes.model_materials()
}

/// The mesh page table and the page bases beside it, which `MeshGpu::pages` and `node_pages`
/// index, and the entries they hold room for.
pub fn mesh_page_tables(scenes: &crate::Scenes) -> (GpuPtr<u64>, GpuPtr<u32>, u32) {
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
pub fn table_entries(scenes: &crate::Scenes, scene: crate::SceneId) -> TableEntries {
    scenes.table_entries(scene).expect("the scene")
}

/// The texture of cooked texture `id` in a ready mount.
pub fn mounted_texture(
    scenes: &crate::Scenes,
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
