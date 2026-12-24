//! The pipeline store: warm loads, damaged files, and creation from several devices and threads.

use std::assert_matches;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use orr_gpu::{
    ClearColor, ColorAttachment, ColorLoad, ColorTarget, CompileThreads, ComputePipeline, Cull,
    Device, DeviceDesc, Error, Format, Hazards, HitGroup, HitTable, MemoryKind, MeshPipeline,
    MeshPipelineDesc, QueueKind, RasterState, RayPipeline, RayPipelineDesc, RayPipelineFlags,
    Rendering, ShaderRecord, ShaderStage, SpecData, Stages, StoreOp, TextureDesc, TextureMemory,
    TextureRegion, TextureUsage,
};
use tests::gpu::shaders::{cached, cached_rays};
use tests::gpu::{log_to_stderr, raygen_pipeline};

/// An empty directory for the store of `test`.
fn store_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("orr_tests-{}", std::process::id()))
        .join(test);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn open(dir: &Path) -> Device {
    log_to_stderr();
    Device::new(&DeviceDesc {
        name: "tests pipeline store",
        pipeline_store: Some(dir),
        ..DeviceDesc::default()
    })
    .unwrap()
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

/// A handle that only takes cached pipelines refuses a pipeline no cache holds, without compiling
/// or counting a miss, and takes it once it is compiled. The spec value is new each run, since the
/// driver's disk cache outlives the process.
#[test]
fn a_cached_only_handle_compiles_nothing() {
    let d = open(&store_dir("cached_only"));
    let value = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos();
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
    assert_eq!(d.pipeline_store_report().misses, 0);
    d.create_compute_pipeline(&stage, "cached compute").unwrap();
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

/// A pipeline reaches the store when it compiles, with no save, and a cached-only handle finds
/// it there. A damaged file costs one compile, which rewrites it.
#[test]
fn a_store_keeps_each_pipeline_as_it_compiles() {
    let dir = store_dir("store");
    let d = open(&dir);
    let set = Set::new(&d, 21);
    let n = set.kinds();
    assert_eq!(d.pipeline_store_report().misses, n);
    set.check(&d);
    assert_clean(&d);
    drop((set, d));

    let warm = |what: &str| {
        let d = open(&dir);
        let set = Set::new(&d, 21);
        let report = d.pipeline_store_report();
        assert_eq!((report.hits, report.misses), (n, 0), "{what}: {report:?}");
        set.check(&d);
        assert_clean(&d);
    };
    warm("from the store");

    let d = open(&dir);
    let spec = cached::Spec { value: 21 }.bytes();
    let data = SpecData {
        entries: cached::Spec::ENTRIES,
        bytes: &spec,
    };
    let stage = ShaderStage::new(&d, &cached::MODULE, "compute_main", data).unwrap();
    d.cached_pipelines_only()
        .create_compute_pipeline(&stage, "cached compute")
        .unwrap();
    assert_eq!(d.pipeline_store_report().hits, 1);
    drop(d);

    for file in std::fs::read_dir(&dir).unwrap() {
        let path = file.unwrap().path();
        let mut bytes = std::fs::read(&path).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        std::fs::write(&path, bytes).unwrap();
    }
    let d = open(&dir);
    let set = Set::new(&d, 21);
    assert_eq!(d.pipeline_store_report().misses, n);
    drop(set);
    let set = Set::new(&d, 21);
    let report = d.pipeline_store_report();
    assert_eq!((report.hits, report.misses), (n, n), "{report:?}");
    set.check(&d);
    assert_clean(&d);
    drop((set, d));
    warm("after a damaged file");
}

/// Devices sharing a store compile a pipeline once: the second waits for the first and hits. On
/// Metal each could compile some parts of a ray tracing pipeline, which both then count as a miss.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn devices_sharing_a_store_compile_a_pipeline_once() {
    let dir = store_dir("store_shared");
    let devices = [open(&dir), open(&dir)];
    let n = std::thread::scope(|s| {
        let made = devices
            .iter()
            .map(|d| s.spawn(move || Set::new(d, 22).kinds()))
            .collect::<Vec<_>>();
        made.into_iter().map(|t| t.join().unwrap()).sum::<u32>() / 2
    });
    let reports = devices.each_ref().map(Device::pipeline_store_report);
    let (hits, misses) = (
        reports[0].hits + reports[1].hits,
        reports[0].misses + reports[1].misses,
    );
    assert_eq!((hits, misses), (n, n), "{reports:?}");
}

/// Threads asking for one pipeline at once compile it once.
#[test]
fn one_pipeline_requested_at_once_compiles_once() {
    let d = open(&store_dir("at_once"));
    let spec = cached::Spec { value: 77 }.bytes();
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
    let report = d.pipeline_store_report();
    assert_eq!((report.misses, report.hits), (1, 7), "{report:?}");
    assert_clean(&d);
}

/// Threads asking for mesh pipelines with one set of stages and two raster states compile each
/// state once.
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
    let report = d.pipeline_store_report();
    assert_eq!((report.misses, report.hits), (2, 6), "{report:?}");
    assert_clean(&d);
}

#[test]
fn concurrent_creation() {
    let dir = store_dir("concurrent");
    for warm in [false, true] {
        let d = open(&dir);
        // Threads 0 and 1 compile the same first set as threads 2 and 3.
        let sets: Vec<(Set, Set)> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..4u32)
                .map(|t| {
                    let d = &d;
                    s.spawn(move || (Set::new(d, t % 2), Set::new(d, 10 + t)))
                })
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        for (a, b) in &sets {
            a.check(&d);
            b.check(&d);
        }
        let report = d.pipeline_store_report();
        let created = 8 * sets[0].0.kinds();
        assert_eq!(report.hits + report.misses, created);
        if warm {
            assert_eq!(report.misses, 0, "{report:?}");
        }
        assert_clean(&d);
    }
}
