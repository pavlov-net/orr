//! Compares finite differences and forward autodiff on a smooth displaced patch.
//! Run with Vulkan validation to check accuracy. Pass `--timing` without validation to time the dispatches.

use std::time::Duration;

use orr_gpu::{
    Allocation, ComputePipeline, Device, DeviceDesc, GpuPtr, Hazards, MemoryKind, QueueKind,
    ShaderStage, SpecData, Stages,
};
use orr_math::DVec3;
use shader_math::gpu::displacement;

fn main() {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next()) {
        (None, None) => compare_accuracy(),
        (Some("--timing"), None) => compare_gpu_cost(),
        _ => panic!("usage: displacement-bench [--timing]"),
    }
}

fn displaced_vertex(u: f64, v: f64) -> (DVec3, DVec3) {
    let raw = DVec3::new(0.4 * (u - 0.5), 1.0, -0.3 * (v - 0.5));
    let normal = raw.normalize();
    let (sin_u, cos_u) = (9.0 * u).sin_cos();
    let (sin_v, cos_v) = (7.0 * v).sin_cos();
    let height = 0.05 * sin_u * cos_v;
    let offset_change =
        |dr: DVec3, dh| normal * dh + (dr - normal * normal.dot(dr)) * (height / raw.length());
    let du = DVec3::X + offset_change(0.4 * DVec3::X, 0.45 * cos_u * cos_v);
    let dv = DVec3::Z + offset_change(-0.3 * DVec3::Z, -0.35 * sin_u * sin_v);
    (
        DVec3::new(u, 0.0, v) + normal * height,
        dv.cross(du).normalize(),
    )
}

fn displacement_pipeline(device: &Device, entry: &str) -> ComputePipeline {
    let stage = ShaderStage::new(&displacement::MODULE, entry, SpecData::default())
        .expect("displacement stage");
    device
        .create_compute_pipeline(&stage, entry)
        .expect("displacement pipeline")
}

fn displacement_root(
    device: &Device,
    vertices: &Allocation<displacement::PatchVertex>,
    side: u32,
) -> Allocation<displacement::Root> {
    let mut root = device
        .gpu_malloc::<displacement::Root>(MemoryKind::Upload, 1, "patch root")
        .expect("patch root");
    root.as_mut_slice().expect("mapped")[0] = displacement::Root {
        vertices: vertices.gpu(),
        side,
        step: 0.25 / 128.0,
    };
    root
}

fn dispatch_displacement(
    device: &Device,
    pipeline: &ComputePipeline,
    root: GpuPtr<displacement::Root>,
    side: u32,
) -> Option<f64> {
    let queue = device.queue(QueueKind::Render).expect("render queue");
    let mut list = queue.command_list().expect("command list");
    list.set_exact_timing(true);
    list.begin_pass("displaced normals", false);
    list.dispatch(pipeline, root, [(side * side).div_ceil(64), 1, 1]);
    list.end_pass();
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    let point = queue.submit(vec![list], &[]).expect("submit");
    queue
        .wait(point, Duration::from_secs(60))
        .expect("displaced normals");
    let pass = &device.pass_results(point).expect("completed")[0];
    pass.exact.then_some(pass.gpu_ms)
}

fn compare_accuracy() {
    const SIDE: u32 = 129;
    let _ = env_logger::Builder::new()
        .parse_filters("warn")
        .parse_default_env()
        .try_init();
    let device = Device::new(&DeviceDesc {
        name: "displacement correctness",
        ..DeviceDesc::default()
    })
    .expect("Vulkan device");
    let vertices = device
        .gpu_malloc(
            MemoryKind::Readback,
            u64::from(SIDE * SIDE),
            "patch vertices",
        )
        .expect("patch vertices");
    let root = displacement_root(&device, &vertices, SIDE);
    let error = |entry| {
        let pipeline = displacement_pipeline(&device, entry);
        let _ = dispatch_displacement(&device, &pipeline, root.gpu(), SIDE);
        let vertices = vertices.as_slice().expect("mapped");
        let mut worst = 0.0_f64;
        for (i, vertex) in vertices.iter().enumerate() {
            let i = i as u32;
            let u = f64::from(i % SIDE) / f64::from(SIDE - 1);
            let v = f64::from(i / SIDE) / f64::from(SIDE - 1);
            let (position, normal) = displaced_vertex(u, v);
            let position_error =
                DVec3::from_array(vertex.position.map(f64::from)).distance(position);
            assert!(
                position_error < 1e-6,
                "{entry} at ({u}, {v}): position error {position_error}"
            );
            let error = DVec3::from_array(vertex.normal.map(f64::from)).distance(normal);
            assert!(
                error.is_finite(),
                "{entry} at ({u}, {v}): normal error {error}"
            );
            worst = worst.max(error);
        }
        worst
    };
    let stencil = error("stencil");
    let forward = error("forward");
    #[allow(clippy::print_stdout)]
    {
        println!(
            "worst displacement normal error: finite differences {stencil:.3e}, forward AD {forward:.3e}"
        );
    }
    assert!(stencil < 1e-3, "finite difference error {stencil}");
    assert!(forward < 2e-6, "forward derivative error {forward}");
    assert_eq!(device.validation_messages(), 0, "validation messages");
}

fn compare_gpu_cost() {
    const SIDE: u32 = 1024;
    let device = Device::new(&DeviceDesc {
        name: "displacement cost",
        ..DeviceDesc::default()
    })
    .expect("Vulkan device");
    let vertices = device
        .gpu_malloc(
            MemoryKind::DeviceLocal,
            u64::from(SIDE * SIDE),
            "patch vertices",
        )
        .expect("patch vertices");
    let root = displacement_root(&device, &vertices, SIDE);
    let stencil = displacement_pipeline(&device, "stencil");
    let forward = displacement_pipeline(&device, "forward");
    let mut stencil_ms = [0.0; 7];
    let mut forward_ms = [0.0; 7];
    let time = |pipeline| {
        dispatch_displacement(&device, pipeline, root.gpu(), SIDE)
            .filter(|&ms| ms > 0.0)
            .expect("exact GPU timestamp")
    };
    time(&stencil);
    time(&forward);
    for (stencil_ms, forward_ms) in stencil_ms.iter_mut().zip(&mut forward_ms) {
        *stencil_ms = time(&stencil);
        *forward_ms = time(&forward);
    }
    stencil_ms.sort_by(f64::total_cmp);
    forward_ms.sort_by(f64::total_cmp);
    #[allow(clippy::print_stdout)]
    {
        println!(
            "median GPU time: finite differences {:.3} ms, forward AD {:.3} ms",
            stencil_ms[stencil_ms.len() / 2],
            forward_ms[forward_ms.len() / 2]
        );
    }
}
