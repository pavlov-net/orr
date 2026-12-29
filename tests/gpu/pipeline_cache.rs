//! Compiled pipelines kept in the driver's cache on Vulkan and in the pipeline store on Metal: warm
//! loads, damaged files, and creation from several devices and threads.

use std::assert_matches;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use orr_gpu::{
    ClearColor, ColorAttachment, ColorLoad, ColorTarget, CompileThreads, ComputePipeline, Device,
    DeviceDesc, Error, Format, Hazards, HitGroup, HitTable, MemoryKind, MeshPipeline,
    MeshPipelineDesc, PipelineReport, QueueKind, RayPipeline, RayPipelineDesc, RayPipelineFlags,
    Rendering, ShaderRecord, ShaderStage, SpecData, Stages, StoreOp, TextureDesc, TextureMemory,
    TextureRegion, TextureUsage, Validation,
};
#[cfg(target_vendor = "apple")]
use orr_gpu::{Cull, RasterState};
use tests::gpu::shaders::{cached, cached_rays};
use tests::gpu::{log_to_stderr, on_cpu, raygen_pipeline, require};

/// An empty directory for the store of `test`.
fn store_dir(test: &str) -> PathBuf {
    let dir = test_util::dirs::scratch().join(test);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A specialization no earlier run compiled, since the driver's disk cache outlives the process.
fn fresh() -> u32 {
    let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    now.unwrap().subsec_nanos()
}

/// Whether pipelines outlive their device: Metal's store takes none under shader validation.
fn kept() -> bool {
    driver_caches()
        && (cfg!(not(target_vendor = "apple"))
            || (!full_validation()
                && std::env::var_os("MTL_SHADER_VALIDATION").is_none_or(|v| v == "0")))
}

/// Whether the driver finds a pipeline it compiled when asked for it again.
fn driver_caches() -> bool {
    require(!on_cpu(), "lavapipe keeps no pipeline")
        && require(
            cfg!(target_vendor = "apple") || !full_validation(),
            "full validation numbers each shader it adds checks to, so no two compiles are alike",
        )
}

fn full_validation() -> bool {
    DeviceDesc::from_env().expect("device settings").validation == Validation::Full
}

/// A device, and its report once its own pipelines were made.
struct Opened(Device, PipelineReport);

impl std::ops::Deref for Opened {
    type Target = Device;

    fn deref(&self) -> &Device {
        &self.0
    }
}

impl Opened {
    /// The hits and misses since it opened.
    fn counts(&self) -> (u32, u32) {
        let now = self.pipeline_report();
        (now.hits - self.1.hits, now.misses - self.1.misses)
    }
}

fn open(dir: &Path) -> Opened {
    log_to_stderr();
    let d = Device::new(&DeviceDesc {
        name: "tests pipeline store",
        pipeline_store: Some(dir),
        ..DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    let report = d.pipeline_report();
    Opened(d, report)
}

/// One pipeline of each kind, all specialized on `value`.
struct Set {
    value: u32,
    compute: ComputePipeline,
    mesh: MeshPipeline,
    /// A ray tracing pipeline of a raygen alone.
    raygen: Option<RayPipeline>,
    /// A ray tracing pipeline with a shader of every kind.
    traced: Option<RayPipeline>,
}

impl Set {
    fn new(d: &Device, value: u32) -> Set {
        let spec = cached::Spec { value }.bytes();
        let data = SpecData {
            entries: cached::Spec::ENTRIES,
            bytes: &spec,
        };
        let stage = |e| ShaderStage::new(d, &cached::MODULE, e, data).unwrap();
        let compute = d
            .create_compute_pipeline(&stage("compute_main"), "cached compute")
            .unwrap();
        let mesh = d
            .create_mesh_pipeline(
                &MeshPipelineDesc {
                    pixel: Some(stage("pixel_main")),
                    colors: &[ColorTarget::new(Format::R32Uint)],
                    ..MeshPipelineDesc::new(stage("mesh_main"))
                },
                "cached mesh",
            )
            .unwrap();
        let raygen = d.caps().ray_dispatch.then(|| {
            let spec = cached_rays::Spec { value }.bytes();
            let data = SpecData {
                entries: cached_rays::Spec::ENTRIES,
                bytes: &spec,
            };
            let stage = ShaderStage::new(d, &cached_rays::MODULE, "raygen_main", data).unwrap();
            raygen_pipeline(d, &stage, "cached raygen").unwrap()
        });
        let traced = d.caps().ray_dispatch.then(|| {
            let spec = cached_rays::Spec { value }.bytes();
            let data = SpecData {
                entries: cached_rays::Spec::ENTRIES,
                bytes: &spec,
            };
            let stages: Vec<_> = [
                "pipeline_main",
                "miss_main",
                "hit_main",
                "any_main",
                "span_main",
                "span_hit_main",
                "callable_main",
            ]
            .iter()
            .map(|e| ShaderStage::new(d, &cached_rays::MODULE, e, data).unwrap())
            .collect();
            d.create_ray_pipeline(
                &RayPipelineDesc {
                    stages: &stages,
                    raygens: &[ShaderRecord::new(0).into()],
                    misses: &[ShaderRecord::new(1)],
                    hit_groups: &[
                        HitGroup {
                            closest_hit: Some(2),
                            any_hit: None,
                            intersection: None,
                        },
                        HitGroup {
                            closest_hit: Some(2),
                            any_hit: Some(3),
                            intersection: None,
                        },
                        HitGroup {
                            closest_hit: Some(5),
                            any_hit: None,
                            intersection: Some(4),
                        },
                    ],
                    callables: &[Some(ShaderRecord::new(6))],
                    max_recursion: 1,
                    flags: RayPipelineFlags::empty(),
                    threads: CompileThreads::Spawned(1),
                },
                "cached ray pipeline",
            )
            .unwrap()
        });
        Set {
            value,
            compute,
            mesh,
            raygen,
            traced,
        }
    }

    fn kinds(&self) -> u32 {
        2 + u32::from(self.raygen.is_some()) + u32::from(self.traced.is_some())
    }

    /// Runs every pipeline and checks what it wrote.
    fn check(&self, d: &Device) {
        let mut out = d
            .gpu_malloc::<u32>(MemoryKind::Readback, 3, "cached out")
            .unwrap();
        out.as_mut_slice().unwrap().fill(0);
        let mut root = d
            .gpu_malloc::<cached::Root>(MemoryKind::Upload, 1, "cached root")
            .unwrap();
        root.as_mut_slice().unwrap()[0] = cached::Root {
            out: out.gpu(),
            pad0: 0,
            pad1: 0,
        };
        let desc = TextureDesc::d2(Format::R32Uint, 4, 4, TextureUsage::COLOR);
        let tex = d
            .create_texture(&desc, TextureMemory::Dedicated, "cached target")
            .unwrap();
        let texels = d
            .gpu_malloc::<u32>(MemoryKind::Readback, 16, "cached texels")
            .unwrap();
        let queue = d.queue(QueueKind::Render).unwrap();
        let mut list = queue.command_list().unwrap();
        list.discard(&tex);
        list.dispatch(&self.compute, root.gpu(), [1, 1, 1]);
        if let Some(r) = &self.raygen {
            let rays_root = cached_rays::Root {
                out: out.gpu(),
                pad0: 0,
                pad1: 0,
            };
            list.trace_rays(r, 0, &HitTable::NONE, &rays_root, [1, 1, 1]);
        }
        if let Some(p) = &self.traced {
            let rays_root = cached_rays::Root {
                out: out.gpu(),
                pad0: 0,
                pad1: 0,
            };
            list.trace_rays(p, 0, &HitTable::NONE, &rays_root, [1, 1, 1]);
        }
        list.begin_rendering(&Rendering {
            extent: [4, 4],
            colors: &[ColorAttachment {
                texture: &tex,
                load: ColorLoad::Clear(ClearColor::Uint([0; 4])),
                store: StoreOp::Store,
            }],
            depth: None,
        });
        list.draw_mesh_tasks(&self.mesh, root.gpu(), [1, 1, 1]);
        list.end_rendering();
        list.barrier(Stages::COLOR_OUT, Stages::TRANSFER, Hazards::empty());
        list.copy_from_texture(
            texels.gpu().cast(),
            &tex,
            &TextureRegion::whole_mip(&desc, 0),
        );
        list.barrier(Stages::ALL, Stages::HOST, Hazards::empty());
        let point = queue.submit(vec![list], &[]).unwrap();
        queue.wait(point, Duration::from_secs(10)).unwrap();
        let v = self.value;
        let ray = if self.raygen.is_some() { v + 1 } else { 0 };
        let traced = if self.traced.is_some() { 2 * v + 3 } else { 0 };
        assert_eq!(out.as_slice().unwrap(), [v, ray, traced]);
        assert!(texels.as_slice().unwrap().iter().all(|&t| t == v + 2));
    }
}

fn assert_clean(d: &Device) {
    assert_eq!(
        d.validation_messages(),
        0,
        "validation messages (see the log)"
    );
}

/// A new device finds every pipeline of the set of `value`.
fn assert_warm(dir: &Path, value: u32) {
    let d = open(dir);
    let set = Set::new(&d, value);
    assert_eq!(d.counts(), (set.kinds(), 0));
    set.check(&d);
    assert_clean(&d);
}

/// A handle that only takes cached pipelines refuses a pipeline no cache holds, without compiling
/// or counting a miss, and takes it once it is compiled.
#[test]
fn a_cached_only_handle_compiles_nothing() {
    let d = open(&store_dir("cached_only"));
    let value = fresh();
    let spec = cached::Spec { value }.bytes();
    let data = SpecData {
        entries: cached::Spec::ENTRIES,
        bytes: &spec,
    };
    let stage = ShaderStage::new(&d, &cached::MODULE, "compute_main", data).unwrap();
    let only = d.cached_pipelines_only();
    assert_matches!(
        only.create_compute_pipeline(&stage, "cached compute").err(),
        Some(Error::CompileRequired)
    );
    assert_eq!(d.counts().1, 0);
    d.create_compute_pipeline(&stage, "cached compute").unwrap();
    if !driver_caches() {
        return;
    }
    only.create_compute_pipeline(&stage, "cached compute")
        .unwrap();
    if d.caps().ray_dispatch {
        let spec = cached_rays::Spec { value }.bytes();
        let data = SpecData {
            entries: cached_rays::Spec::ENTRIES,
            bytes: &spec,
        };
        let stage = ShaderStage::new(&d, &cached_rays::MODULE, "raygen_main", data).unwrap();
        assert_matches!(
            raygen_pipeline(&only, &stage, "cached raygen").err(),
            Some(Error::CompileRequired)
        );
        raygen_pipeline(&d, &stage, "cached raygen").unwrap();
        raygen_pipeline(&only, &stage, "cached raygen").unwrap();
    }
    assert_clean(&d);
}

/// A pipeline is kept as it compiles, with no save, so another device and a cached-only handle
/// find it.
#[test]
fn a_compiled_pipeline_is_kept() {
    if !kept() {
        return;
    }
    let dir = store_dir("kept");
    let value = fresh();
    let d = open(&dir);
    let set = Set::new(&d, value);
    let n = set.kinds();
    assert_eq!(d.counts(), (0, n));
    set.check(&d);
    assert_clean(&d);
    drop((set, d));
    assert_warm(&dir, value);

    let d = open(&dir);
    let spec = cached::Spec { value }.bytes();
    let data = SpecData {
        entries: cached::Spec::ENTRIES,
        bytes: &spec,
    };
    let stage = ShaderStage::new(&d, &cached::MODULE, "compute_main", data).unwrap();
    d.cached_pipelines_only()
        .create_compute_pipeline(&stage, "cached compute")
        .unwrap();
    assert_eq!(d.counts().0, 1);
}

/// A damaged file of Metal's store costs one compile, which rewrites it.
#[cfg(target_vendor = "apple")]
#[test]
fn a_damaged_file_compiles_again() {
    if !kept() {
        return;
    }
    let dir = store_dir("damaged");
    let value = fresh();
    let n = Set::new(&open(&dir), value).kinds();
    for file in std::fs::read_dir(&dir).unwrap() {
        let path = file.unwrap().path();
        let mut bytes = std::fs::read(&path).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        std::fs::write(&path, bytes).unwrap();
    }
    let d = open(&dir);
    let set = Set::new(&d, value);
    assert_eq!(d.counts().1, n);
    drop(set);
    let set = Set::new(&d, value);
    assert_eq!(d.counts(), (n, n));
    set.check(&d);
    assert_clean(&d);
    drop((set, d));
    assert_warm(&dir, value);
}

/// The folders Metal's compiler service made for compiles of `cached`'s kernels.
#[cfg(target_vendor = "apple")]
fn scratch_folders() -> std::collections::HashSet<PathBuf> {
    let user = std::process::Command::new("getconf")
        .arg("DARWIN_USER_CACHE_DIR")
        .output()
        .unwrap();
    let user = String::from_utf8(user.stdout).unwrap();
    let files = |dir: &Path| {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
        entries.map(|e| e.path())
    };
    let ours = |folder: &PathBuf| {
        files(folder)
            .flat_map(|dir| files(&dir))
            .filter_map(|file| std::fs::read(file).ok())
            .any(|b| {
                ["compute_main", "mesh_main", "pipeline_main"]
                    .iter()
                    .any(|n| b.windows(n.len()).any(|w| w == n.as_bytes()))
            })
    };
    let dir = Path::new(user.trim()).join("com.apple.gpuarchiver");
    files(&dir).filter(ours).collect()
}

/// Metal's compiler service never removes the folder it makes for each compile the store keeps.
#[cfg(target_vendor = "apple")]
#[test]
fn a_compile_leaves_no_scratch_folder() {
    if !kept() {
        return;
    }
    let before = scratch_folders();
    let d = open(&store_dir("scratch"));
    let set = Set::new(&d, fresh());
    set.check(&d);
    let mut left = scratch_folders();
    left.retain(|f| !before.contains(f));
    // Tests that run beside this one remove theirs when their compiles end.
    let start = std::time::Instant::now();
    while !left.is_empty() && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
        left.retain(|f| f.exists());
    }
    assert!(left.is_empty(), "left behind: {left:?}");
}

/// Threads asking for one pipeline at once compile it once.
#[test]
fn one_pipeline_requested_at_once_compiles_once() {
    if !driver_caches() {
        return;
    }
    let d = open(&store_dir("at_once"));
    let spec = cached::Spec { value: fresh() }.bytes();
    let data = SpecData {
        entries: cached::Spec::ENTRIES,
        bytes: &spec,
    };
    let stage = ShaderStage::new(&d, &cached::MODULE, "compute_main", data).unwrap();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| d.create_compute_pipeline(&stage, "at once").unwrap());
        }
    });
    assert_eq!(d.counts(), (7, 1));
    assert_clean(&d);
}

/// Threads asking for mesh pipelines with one set of stages and two raster states compile each
/// state once. A Vulkan driver may make both from one compile.
#[cfg(target_vendor = "apple")]
#[test]
fn mesh_pipelines_that_differ_in_state_compile_apart() {
    let d = open(&store_dir("mesh_state"));
    let spec = cached::Spec { value: 88 }.bytes();
    let data = SpecData {
        entries: cached::Spec::ENTRIES,
        bytes: &spec,
    };
    let stage = |e| ShaderStage::new(&d, &cached::MODULE, e, data).unwrap();
    let colors = [ColorTarget::new(Format::R32Uint)];
    std::thread::scope(|s| {
        for cull in [Cull::None, Cull::Back] {
            let desc = MeshPipelineDesc {
                pixel: Some(stage("pixel_main")),
                colors: &colors,
                raster: RasterState {
                    cull,
                    ..RasterState::default()
                },
                ..MeshPipelineDesc::new(stage("mesh_main"))
            };
            for _ in 0..4 {
                let d = &d;
                s.spawn(move || d.create_mesh_pipeline(&desc, "mesh state").unwrap());
            }
        }
    });
    assert_eq!(d.counts(), (6, 2));
    assert_clean(&d);
}

#[test]
fn concurrent_creation() {
    let dir = store_dir("concurrent");
    let base = fresh();
    for warm in [false, true] {
        let d = open(&dir);
        // Threads 0 and 1 compile the same first set as threads 2 and 3.
        let sets: Vec<(Set, Set)> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..4u32)
                .map(|t| {
                    let d = &d;
                    s.spawn(move || (Set::new(d, base + t % 2), Set::new(d, base + 10 + t)))
                })
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        for (a, b) in &sets {
            a.check(&d);
            b.check(&d);
        }
        let (hits, misses) = d.counts();
        let created = 8 * sets[0].0.kinds();
        assert_eq!(hits + misses, created);
        if warm && kept() {
            assert_eq!(misses, 0);
        }
        assert_clean(&d);
    }
}
