//! What the surface shows from the beach to orbit against the sea state's own statistics: at
//! every footprint the slopes a read shows and the variance it reports as unresolved add up to
//! the spectrum's, the foam covers what the wind raises, and over a height map of the ground the
//! waves stand as high as the depth lets them.

use orr::gpu::{
    Format, Hazards, MemoryKind, ShaderStage, SpecData, Stages, TextureDesc, TextureMemory,
    TextureRegion, TextureUsage, ViewDesc,
};
use orr_math::{DVec2, Vec2};
use orr_ocean::{Cascade, Chart, Ground, Ocean, Spectrum};
use orr_scene::testing::{assert_clean, device};
use tests::ocean::Rig;
use tests::ocean::kernels::points::{MODULE, PointGpu, Root};

/// Points read per footprint.
const POINTS: u32 = 1 << 18;
/// m: from a pixel at the water's edge to one from orbit.
const FOOTPRINTS: [f32; 10] = [0.0, 0.02, 0.1, 0.4, 1.7, 6.0, 25.0, 90.0, 400.0, 5000.0];

/// Points spread evenly over a square `width` m wide about the viewer, by the R2 sequence.
fn spread(width: f64) -> Vec<[f32; 2]> {
    (0..POINTS)
        .map(|i| {
            let i = f64::from(i);
            let p = DVec2::new(i * 0.754_877_666_246_692_7, i * 0.569_840_290_998_053_2);
            ((p - p.floor() - 0.5) * width).as_vec2().to_array()
        })
        .collect()
}

/// The surface at `points` in `rig`'s next frame, for each of `footprints`.
fn read_points(rig: &mut Rig, points: &[[f32; 2]], footprints: &[f32]) -> Vec<Vec<PointGpu>> {
    let stage = ShaderStage::new(device(), &MODULE, "main", SpecData::default()).unwrap();
    let pipeline = device()
        .create_compute_pipeline(&stage, "ocean points")
        .unwrap();
    let count = points.len() as u64;
    let mut upload = device()
        .gpu_malloc(MemoryKind::Upload, count, "points")
        .unwrap();
    upload.as_mut_slice().unwrap().copy_from_slice(points);
    let out: Vec<_> = footprints
        .iter()
        .map(|_| {
            device()
                .gpu_malloc::<PointGpu>(MemoryKind::Readback, count, "samples")
                .unwrap()
        })
        .collect();
    rig.frame_with(0.0, None, &mut |_, _| {}, &mut |cx, ocean| {
        for (&footprint, out) in footprints.iter().zip(&out) {
            // SAFETY: the address is the ocean's constants, which outlive the frame.
            let ocean = unsafe { orr::gpu::GpuPtr::from_address(ocean.data()) };
            let root = cx
                .put_root(&Root {
                    ocean,
                    points: upload.gpu().cast(),
                    out: out.gpu(),
                    count: count as u32,
                    footprint,
                })
                .unwrap();
            cx.cmd
                .dispatch(&pipeline, root, [(count as u32).div_ceil(64), 1, 1]);
        }
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    });
    out.iter().map(|o| o.as_slice().unwrap().to_vec()).collect()
}

#[test]
fn slopes_and_foam_keep_the_seas_statistics_at_every_footprint() {
    let wind_direction = 0.7;
    let ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: 12.0,
            wind_direction,
            ..Spectrum::default()
        },
        chart: Chart::default(),
        ..Ocean::default()
    };
    let out = read_points(&mut Rig::new(&ocean), &spread(60_000.0), &FOOTPRINTS);

    let want = ocean.slope_variances().as_dvec2();
    let coverage = f64::from(ocean.whitecap_coverage());
    let along = Vec2::from_angle(wind_direction).as_dvec2();
    for (&footprint, out) in FOOTPRINTS.iter().zip(&out) {
        let (mut shown, mut dropped, mut foam) = (DVec2::ZERO, DVec2::ZERO, 0.0);
        for p in out {
            let s = Vec2::from(p.slope).as_dvec2();
            shown += DVec2::new(s.dot(along), s.perp_dot(along)).powf(2.0);
            dropped += Vec2::from(p.unresolved).as_dvec2();
            foam += f64::from(p.foam);
        }
        let n = f64::from(POINTS);
        let (shown, dropped, foam) = (shown / n, dropped / n, foam / n);
        let off = ((shown + dropped) / want - 1.0).abs().max_element();
        assert!(
            off < 0.03,
            "at {footprint} m: {shown} + {dropped}, want {want}"
        );
        assert!(
            (foam / coverage - 1.0).abs() < 0.1,
            "at {footprint} m: {foam} foam, want {coverage}"
        );
    }
    assert_clean();
}

#[test]
fn waves_over_shallow_ground_are_as_high_as_the_depth_lets_them() {
    const TILE: f32 = 40.0;
    const TEXELS: u32 = 64;
    const WIDTH: f64 = 6400.0;
    // One wavenumber, 2 pi / 20 m, holds the cascade, so its mean is that wave's.
    let k = std::f64::consts::TAU / 20.0;
    let mut ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: 8.0,
            depth: 6.0,
            ..Spectrum::default()
        },
        cascades: vec![Cascade {
            size: 32,
            tile: TILE,
            band: [0.98 * k as f32, 1.02 * k as f32],
        }],
        ..Ocean::default()
    };
    let points = spread(WIDTH);
    let whole = read_points(&mut Rig::new(&ocean), &points, &[0.0]).remove(0);

    // The ground slopes from 8 m deep at the west edge to 2 m above the water at the east.
    let desc = TextureDesc::d2(Format::R32Float, TEXELS, TEXELS, TextureUsage::SAMPLED);
    let texture = device()
        .create_texture(&desc, TextureMemory::Dedicated, "ground")
        .unwrap();
    let mut heights = device()
        .gpu_malloc::<f32>(MemoryKind::Upload, u64::from(TEXELS * TEXELS), "heights")
        .unwrap();
    for (i, h) in heights.as_mut_slice().unwrap().iter_mut().enumerate() {
        *h = 10.0 * ((i as u32 % TEXELS) as f32 + 0.5) / TEXELS as f32 - 8.0;
    }
    let slot = device().alloc_image_slot().unwrap();
    ocean.ground = Some(Ground {
        heights: device().write_sampled(slot, &texture, &ViewDesc::default()),
        center: DVec2::ZERO,
        width: WIDTH,
    });
    let mut rig = Rig::new(&ocean);
    rig.frame_with(0.0, None, &mut |_, _| {}, &mut |cx, _| {
        cx.cmd.discard(&texture);
        cx.cmd.copy_to_texture(
            &texture,
            &TextureRegion::whole_mip(&desc, 0),
            heights.gpu().cast(),
        );
        cx.cmd
            .barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    });
    let over = read_points(&mut rig, &points, &[0.0]).remove(0);

    // Kitaigorodskii's factor itself, which the TMA spectrum's fit keeps within 4%.
    let factor = |depth: f64| {
        let kh = k * depth;
        if depth <= 0.0 {
            0.0
        } else {
            kh.tanh().powi(2) / (1.0 + 2.0 * kh / (2.0 * kh).sinh())
        }
    };
    let highest = whole.iter().map(|p| p.height.abs()).fold(0.0, f32::max);
    assert!(highest > 0.01, "the sea is not flat");
    for ((at, a), b) in points.iter().zip(&whole).zip(&over) {
        let depth = 8.0 - 10.0 * (f64::from(at[0]) / WIDTH + 0.5);
        let want = f64::from(a.height) * (factor(depth) / factor(6.0)).sqrt();
        assert!(
            (f64::from(b.height) - want).abs() <= 0.05 * f64::from(highest),
            "{depth} m deep: {} m, want {want}",
            b.height
        );
        // Hardware filtering weighs texels in steps of 1/256, which moves the shore a little.
        if depth < -0.01 {
            assert_eq!((b.height, b.slope, b.unresolved), (0.0, [0.0; 2], [0.0; 2]));
        }
    }
    drop(rig);
    device().free_image_slot_after_submitted(slot);
    assert_clean();
}
