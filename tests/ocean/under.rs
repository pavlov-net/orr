//! Where a mesh that lies in the water finds the waves, against the chart in f64.

use orr::gpu::{Hazards, MemoryKind, ShaderStage, SpecData, Stages};
use orr_math::{DVec2, DVec3, Vec2, Vec3};
use orr_scene::WorldPos;
use orr_scene::testing::{assert_clean, device};
use orr_terrain::Chart;
use orr_terrain::ocean::Ocean;
use tests::ocean::Rig;
use tests::ocean::kernels::under::{MODULE, Root, UnderGpu, WorldGpu};

#[test]
fn a_mesh_finds_the_chart_under_it() {
    // A lake 1.1 km up, hundreds of km from the chart's origin, on axes that are not the world's.
    let height = 1100.0;
    let up = DVec3::new(0.3, 0.9, -0.2).normalize();
    let chart = Chart {
        origin: up * height,
        up,
        x: up.any_orthonormal_vector(),
        radius: 6.36e6 + height,
    };
    let mut rig = Rig::new(&Ocean {
        chart,
        ..Ocean::default()
    });
    let eye = DVec2::new(310_000.0, -205_000.0);
    rig.ocean.follow(chart.world(eye, 60.0));
    let points: Vec<DVec2> = (0..64)
        .map(|i| {
            let out = 1.2f64.powi(i);
            DVec2::from_angle(2.4 * f64::from(i)) * out.min(30_000.0)
        })
        .collect();
    let mut upload = device()
        .gpu_malloc(MemoryKind::Upload, points.len() as u64, "points")
        .unwrap();
    for (slot, at) in upload.as_mut_slice().unwrap().iter_mut().zip(&points) {
        let p = WorldPos::new(chart.world(eye + *at, 0.0), 0);
        *slot = WorldGpu {
            cell: p.cell.to_array(),
            offset: p.offset.to_array(),
        };
    }
    let out = device()
        .gpu_malloc::<UnderGpu>(MemoryKind::Readback, points.len() as u64, "charts")
        .unwrap();
    let stage = ShaderStage::new(device(), &MODULE, "main", SpecData::default()).unwrap();
    let pipeline = device()
        .create_compute_pipeline(&stage, "chart under points")
        .unwrap();
    rig.frame_with(0.0, None, &mut |_, _| {}, &mut |cx, ocean| {
        // SAFETY: the address is the ocean's constants, which outlive the frame.
        let ocean = unsafe { orr::gpu::GpuPtr::from_address(ocean.data()) };
        let root = cx
            .put_root(&Root {
                ocean,
                points: upload.gpu().cast(),
                out: out.gpu(),
                count: points.len() as u32,
                _pad: 0,
            })
            .unwrap();
        cx.cmd.dispatch(&pipeline, root, [1, 1, 1]);
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    });
    for (at, u) in points.iter().zip(out.as_slice().unwrap()) {
        let error = (Vec2::from(u.at).as_dvec2() - *at).length();
        // f32 holds a coordinate to 2^-24 of itself, which a handful of operations round.
        let allowed = 1e-4 + at.length() * 1e-6;
        assert!(error < allowed, "{at}: {error} m off");
        for (got, want) in [u.along_x, u.up, u.along_z]
            .into_iter()
            .zip(chart.axes(eye + *at))
        {
            let error = (Vec3::from(got).as_dvec3() - want).length();
            assert!(error < 1e-6, "an axis at {at}: {got:?}, want {want}");
        }
    }
    assert_clean();
}
