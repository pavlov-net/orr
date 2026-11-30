//! Headless testing: one device (validated when the environment enables the layer), readback,
//! and comparison against reference images. `ORR_BLESS=1` rewrites the references instead of
//! comparing.
//!
//! 8-bit images are display-encoded (sRGB) and compare with FLIP or by block means; float
//! images compare per pixel.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytemuck::Pod;
use orr_gpu::{
    Device, DeviceDesc, GpuPtr, Hazards, MemoryKind, QueueKind, QueueRequest, Stages, Texture,
    TextureRegion, TimelinePoint,
};

use crate::Loading;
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
/// [`MOUNT_WAIT`] of such calls on this thread.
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
    pub width: u32,
    pub height: u32,
    pub pixels: Pixels,
}

impl Image {
    fn extension(&self) -> &'static str {
        match self.pixels {
            Pixels::Rgba8(_) => "png",
            Pixels::Rgba32F(_) => "exr",
        }
    }

    fn save(&self, path: &Path) {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).unwrap();
        }
        let saved = match &self.pixels {
            Pixels::Rgba8(p) => image::RgbaImage::from_raw(self.width, self.height, p.clone())
                .expect("image size")
                .save(path),
            Pixels::Rgba32F(p) => image::Rgba32FImage::from_raw(self.width, self.height, p.clone())
                .expect("image size")
                .save(path),
        };
        saved.unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
    }

    fn load(path: &Path, like: &Image) -> Image {
        let img = image::open(path).unwrap_or_else(|e| {
            panic!(
                "reading reference {}: {e} (ORR_BLESS=1 writes it)",
                path.display()
            )
        });
        let (width, height) = (img.width(), img.height());
        let pixels = match like.pixels {
            Pixels::Rgba8(_) => Pixels::Rgba8(img.into_rgba8().into_raw()),
            Pixels::Rgba32F(_) => Pixels::Rgba32F(img.into_rgba32f().into_raw()),
        };
        Image {
            width,
            height,
            pixels,
        }
    }
}

/// FLIP error of an image against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipError {
    pub mean: f32,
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

/// How close an image must be to its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tolerance {
    /// 8-bit images: FLIP mean and 99th percentile at most these.
    Flip { mean: f32, p99: f32 },
    /// Largest per-channel difference at most this ([`max_difference`]).
    PerPixel(f32),
    /// 8-bit images: over every `size` x `size` block (smaller at the right and bottom edges),
    /// the mean linear value of each channel at most `relative` of the reference's plus `floor`
    /// from it ([`block_excess`]), but in the blocks that meet a `skip` rectangle, `[x0, y0, x1,
    /// y1)` in pixels. A noisy image passes where its noise averages out over a block and fails
    /// where it is biased over one.
    Blocks {
        size: u32,
        relative: f32,
        floor: f32,
        skip: &'static [[u32; 4]],
    },
}

/// The block where `test` strays furthest from `reference` past the bound of
/// [`Tolerance::Blocks`]: the block's origin, the channel, both means and the difference over
/// the bound, which is above 1 where the block fails.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockExcess {
    pub origin: [u32; 2],
    pub channel: usize,
    pub reference: f32,
    pub test: f32,
    pub ratio: f32,
}

/// Each `size` x `size` block's mean linear RGB, blocks row by row.
fn block_means(image: &Image, size: u32) -> Vec<[f64; 3]> {
    let Pixels::Rgba8(p) = &image.pixels else {
        panic!("block means compare 8-bit display-encoded images");
    };
    let (bw, bh) = (image.width.div_ceil(size), image.height.div_ceil(size));
    let mut sums = vec![([0.0f64; 3], 0u32); (bw * bh) as usize];
    for (i, px) in p.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i as u32 % image.width, i as u32 / image.width);
        let (sum, n) = &mut sums[((y / size) * bw + x / size) as usize];
        for c in 0..3 {
            sum[c] += f64::from(orr_color::srgb8_decode(px[c]));
        }
        *n += 1;
    }
    sums.into_iter()
        .map(|(sum, n)| sum.map(|v| v / f64::from(n)))
        .collect()
}

/// The furthest block of `test` from `reference` under [`Tolerance::Blocks`].
pub fn block_excess(
    reference: &Image,
    test: &Image,
    size: u32,
    relative: f32,
    floor: f32,
    skip: &[[u32; 4]],
) -> BlockExcess {
    assert_eq!(
        (reference.width, reference.height),
        (test.width, test.height),
        "image sizes differ"
    );
    let bw = reference.width.div_ceil(size);
    let (r, t) = (block_means(reference, size), block_means(test, size));
    let mut worst = BlockExcess {
        origin: [0; 2],
        channel: 0,
        reference: 0.0,
        test: 0.0,
        ratio: 0.0,
    };
    for (i, (r, t)) in r.iter().zip(&t).enumerate() {
        let [x, y] = [i as u32 % bw * size, i as u32 / bw * size];
        if skip
            .iter()
            .any(|s| x < s[2] && s[0] < x + size && y < s[3] && s[1] < y + size)
        {
            continue;
        }
        for c in 0..3 {
            let bound = f64::from(relative) * r[c] + f64::from(floor);
            let ratio = ((t[c] - r[c]).abs() / bound) as f32;
            if ratio > worst.ratio {
                worst = BlockExcess {
                    origin: [x, y],
                    channel: c,
                    reference: r[c] as f32,
                    test: t[c] as f32,
                    ratio,
                };
            }
        }
    }
    worst
}

/// Compares `image` with the reference at `reference`, whose extension is set from the
/// pixel type (`.png` or `.exr`). With `ORR_BLESS=1` writes `image` as the reference
/// instead. On a mismatch the image is written to the system temp directory and the test
/// panics naming both files.
pub fn check(reference: &Path, image: &Image, tolerance: Tolerance) {
    let path = reference.with_extension(image.extension());
    if std::env::var_os("ORR_BLESS").is_some_and(|v| v == "1") {
        image.save(&path);
        return;
    }
    let expected = Image::load(&path, image);
    let failure = if (expected.width, expected.height) != (image.width, image.height) {
        Some(format!(
            "size {}x{} against the reference's {}x{}",
            image.width, image.height, expected.width, expected.height
        ))
    } else {
        match tolerance {
            Tolerance::Flip { mean, p99 } => {
                let e = flip(&expected, image);
                (e.mean > mean || e.p99 > p99)
                    .then(|| format!("FLIP mean {} p99 {} (allowed {mean}, {p99})", e.mean, e.p99))
            }
            Tolerance::PerPixel(max) => {
                let d = max_difference(&expected, image);
                (d > max).then(|| format!("largest difference {d} (allowed {max})"))
            }
            Tolerance::Blocks {
                size,
                relative,
                floor,
                skip,
            } => {
                let e = block_excess(&expected, image, size, relative, floor, skip);
                (e.ratio > 1.0).then(|| {
                    format!(
                        "the {size} px block at {:?} has a mean of {} in channel {} against \
                         the reference's {}: {} times the allowed {relative} of it plus {floor}",
                        e.origin, e.test, e.channel, e.reference, e.ratio
                    )
                })
            }
        }
    };
    if let Some(why) = failure {
        let name = path.file_name().unwrap_or_default();
        let actual: PathBuf = std::env::temp_dir().join("orr-test-output").join(name);
        image.save(&actual);
        panic!(
            "{} differs from its reference: {why}; this run's image is {}",
            path.display(),
            actual.display()
        );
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
    pub slots: u32,
    pub groups: u32,
    /// The consumer's material sets, then the placed pages'.
    pub material_sets: u32,
    pub page_material_sets: u32,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: u32, height: u32) -> Image {
        let mut p = Vec::new();
        for y in 0..height {
            for x in 0..width {
                p.extend([(x * 255 / width) as u8, (y * 255 / height) as u8, 96, 255]);
            }
        }
        Image {
            width,
            height,
            pixels: Pixels::Rgba8(p),
        }
    }

    #[test]
    fn references_round_trip_and_catch_a_changed_block() {
        let dir = std::env::temp_dir().join(format!("orr-testing-{}", std::process::id()));
        let reference = dir.join("gradient");
        let img = gradient(64, 48);
        img.save(&reference.with_extension("png"));
        let tight = Tolerance::Flip {
            mean: 1e-4,
            p99: 1e-3,
        };
        check(&reference, &img, tight);

        let mut changed = img.clone();
        let Pixels::Rgba8(p) = &mut changed.pixels else {
            unreachable!()
        };
        for y in 10..18 {
            for x in 20..28 {
                p[(y * 64 + x) * 4] = 255;
            }
        }
        let e = flip(&img, &changed);
        assert!(e.mean > 1e-3 && e.p99 > 0.1, "{e:?}");
        let caught = std::panic::catch_unwind(|| check(&reference, &changed, tight));
        assert!(caught.is_err(), "a changed block passed");

        // Noise that averages out over a block passes the block means; the changed block fails.
        let blocks = Tolerance::Blocks {
            size: 8,
            relative: 0.02,
            floor: 0.002,
            skip: &[],
        };
        let mut noisy = img.clone();
        let Pixels::Rgba8(p) = &mut noisy.pixels else {
            unreachable!()
        };
        for (i, px) in p.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let step: i16 = if (i % 64 + i / 64) % 2 == 0 { 3 } else { -3 };
            px[2] = (i16::from(px[2]) + step) as u8;
        }
        assert!(flip(&img, &noisy).mean > 1e-4, "the noise shows per pixel");
        check(&reference, &noisy, blocks);
        let caught = std::panic::catch_unwind(|| check(&reference, &changed, blocks));
        assert!(caught.is_err(), "a changed block passed the block means");
        let skipped = Tolerance::Blocks {
            size: 8,
            relative: 0.02,
            floor: 0.002,
            skip: &[[16, 8, 32, 24]],
        };
        check(&reference, &changed, skipped);

        let float = Image {
            width: 2,
            height: 1,
            pixels: Pixels::Rgba32F(vec![1.0, 2.0, 3.0, 1.0, 1e4, 0.0, 0.5, 1.0]),
        };
        float.save(&dir.join("float.exr"));
        check(&dir.join("float"), &float, Tolerance::PerPixel(0.0));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
