//! `pack_half` and `unpack_half` on the device, bit for bit against `half`, which the host and
//! the cook write and read halves with: they use integer operations alone, so the device's
//! denormal mode must not change a subnormal half. Fails if the validation layer reports
//! anything. The displacement checks compare two derivatives of a smooth patch.

use std::time::Duration;

use half::f16;
use orr_gpu::{
    Allocation, ComputePipeline, Device, DeviceDesc, GpuPtr, Hazards, MemoryKind, QueueKind,
    ShaderStage, SpecData, Stages,
};
use orr_math::DVec3;
use orr_shaders::bytemuck::Pod;
use shader_math::gpu::displacement;
use shader_math::gpu::halves::{MODULE, Root};
use shader_math::stats::Rng;

/// Every finite half's value; each midpoint between neighboring halves, where rounding ties to
/// even, with the f32s on either side of it, up to 65520 where rounding reaches infinity; f32
/// zeros, subnormals, infinities and NaNs with payloads; then random bit patterns.
fn inputs() -> Vec<f32> {
    let value = |c: u16| f64::from(f16::from_bits(c).to_f32());
    let mut out = Vec::new();
    for c in 0..0x7C00u16 {
        let next = if c == 0x7BFF { 65536.0 } else { value(c + 1) };
        let mid = ((value(c) + next) / 2.0) as f32;
        let b = mid.to_bits();
        for v in [
            value(c) as f32,
            mid,
            f32::from_bits(b - 1),
            f32::from_bits(b + 1),
        ] {
            out.extend([v, -v]);
        }
    }
    out.extend(
        [
            0x0000_0001u32,
            0x0000_1000,
            0x007F_FFFF,
            0x0080_0000,
            0x7F7F_FFFF,
            0x7F80_0000,
            0x7F80_0001,
            0x7F80_2000,
            0x7FC0_0000,
            0x7FFF_FFFF,
            0x7FA0_E000,
        ]
        .into_iter()
        .flat_map(|b| [f32::from_bits(b), f32::from_bits(b | 0x8000_0000)]),
    );
    let mut rng = Rng::new(7);
    out.extend((0..1 << 16).map(|_| f32::from_bits(rng.next_u32())));
    out
}

fn malloc<T: Pod>(device: &Device, kind: MemoryKind, count: usize, name: &str) -> Allocation<T> {
    device
        .gpu_malloc(kind, count as u64, name)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn half_helpers_match_the_host_bit_for_bit_on_the_device() {
    // Validation messages among the warnings.
    let _ = env_logger::Builder::new()
        .parse_filters("warn")
        .parse_default_env()
        .is_test(true)
        .try_init();
    let device = Device::new(&DeviceDesc {
        name: "shader_math",
        ..DeviceDesc::default()
    })
    .expect("Vulkan device");
    let stage = ShaderStage::new(&MODULE, "main", SpecData::default()).expect("halves stage");
    let pipeline = device
        .create_compute_pipeline(&stage, "halves")
        .expect("halves pipeline");

    let values = inputs();
    let mut inputs = malloc::<u32>(&device, MemoryKind::Upload, values.len(), "half inputs");
    for (dst, v) in inputs
        .as_mut_slice()
        .expect("mapped")
        .iter_mut()
        .zip(&values)
    {
        *dst = v.to_bits();
    }
    let packed = malloc::<u32>(&device, MemoryKind::Readback, values.len(), "packed halves");
    let decoded = malloc::<u32>(&device, MemoryKind::Readback, 1 << 16, "decoded halves");
    let mut root = malloc::<Root>(&device, MemoryKind::Upload, 1, "halves root");
    root.as_mut_slice().expect("mapped")[0] = Root {
        inputs: inputs.gpu(),
        packed: packed.gpu(),
        decoded: decoded.gpu(),
        count: values.len() as u32,
        _pad0: 0,
    };
    let queue = device.queue(QueueKind::Render).expect("render queue");
    let mut list = queue.command_list().expect("command list");
    let threads = values.len().max(1 << 16) as u32;
    list.dispatch(&pipeline, root.gpu(), [threads.div_ceil(64), 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    let point = queue.submit(vec![list], &[]).expect("submit");
    queue.wait(point, Duration::from_secs(60)).expect("halves");

    for (c, &got) in decoded.as_slice().expect("mapped").iter().enumerate() {
        let want = f16::from_bits(c as u16).to_f32().to_bits();
        assert_eq!(
            got, want,
            "unpack_half({c:#06x}): {got:#010x}, want {want:#010x}"
        );
    }
    for (&v, &got) in values.iter().zip(packed.as_slice().expect("mapped")) {
        let want = u32::from(f16::from_f32(v).to_bits());
        assert_eq!(
            got,
            want,
            "pack_half({:#010x}): {got:#06x}, want {want:#06x}",
            v.to_bits()
        );
    }
    assert_eq!(
        device.validation_messages(),
        0,
        "validation messages (see the log)"
    );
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
    let mut root = malloc::<displacement::Root>(device, MemoryKind::Upload, 1, "patch root");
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

#[test]
fn forward_displacement_derivatives_match_a_smooth_patch_including_its_edges() {
    const SIDE: u32 = 129;
    let _ = env_logger::Builder::new()
        .parse_filters("warn")
        .parse_default_env()
        .is_test(true)
        .try_init();
    let device = Device::new(&DeviceDesc {
        name: "displacement correctness",
        ..DeviceDesc::default()
    })
    .expect("Vulkan device");
    let vertices = malloc::<displacement::PatchVertex>(
        &device,
        MemoryKind::Readback,
        (SIDE * SIDE) as usize,
        "patch vertices",
    );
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

#[test]
#[ignore = "GPU timing, run without the validation layer"]
fn time_smooth_displacement_derivatives() {
    const SIDE: u32 = 1024;
    let device = Device::new(&DeviceDesc {
        name: "displacement cost",
        ..DeviceDesc::default()
    })
    .expect("Vulkan device");
    let vertices = malloc::<displacement::PatchVertex>(
        &device,
        MemoryKind::DeviceLocal,
        (SIDE * SIDE) as usize,
        "patch vertices",
    );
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
