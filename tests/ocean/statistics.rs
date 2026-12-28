//! What the surface shows from the beach to orbit against the sea state's own statistics: at
//! every footprint the slopes a read shows and the variance it reports as unresolved add up to
//! the spectrum's, the foam covers what the wind raises, and over a land that slopes into the water
//! the waves stand as high as the depth lets them.

use orr::gpu::{Hazards, MemoryKind, ShaderStage, SpecData, Stages};
use orr_math::{DVec2, DVec3, Vec2};
use orr_scene::testing::{assert_clean, device};
use orr_shaders::bytemuck::{Pod, Zeroable};
use orr_terrain::Chart;
use orr_terrain::ground::LandData;
use orr_terrain::ocean::{Cascade, Ocean, Shore, Spectrum};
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

/// Ripples shorter than every wave that breaks leave the water whole, with no foam on it.
#[test]
fn ripples_alone_raise_no_foam() {
    let ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: 0.5,
            youth: 1.5,
            ..Spectrum::default()
        },
        ..Ocean::with_tiles(&[64.0, 8.0], 256)
    };
    let out = read_points(&mut Rig::new(&ocean), &spread(100.0), &[0.0, 0.4, 25.0]);
    let whole = |p: &PointGpu| p.foam == 0.0 && Vec2::from(p.slope).is_finite();
    let broken = out.iter().flatten().filter(|p| !whole(p)).count();
    assert_eq!(broken, 0, "points with foam or without a slope");
    assert_clean();
}

/// The record `SlopingLand` reads (`land/land.slang`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Slope {
    at: [f32; 2],
    height: f32,
    rise: f32,
}

impl LandData for Slope {
    const TYPE: &'static str = "SlopingLand";
}

/// The water asks the land how deep it is wherever the viewer and the origin of the land's space lie,
/// around a planet, near the viewer and miles off, and its waves stand as high as the depth lets them.
#[test]
fn waves_over_a_sloping_land_are_as_high_as_the_depth_lets_them() {
    const WIDTH: f64 = 6400.0;
    // One wavenumber, 2 pi / 20 m, holds the cascade, so its mean is that wave's.
    let k = std::f64::consts::TAU / 20.0;
    let chart = Chart {
        origin: DVec3::new(900.0, 30.0, -400.0),
        x: DVec3::new(0.6, 0.0, 0.8),
        ..Chart::sphere(DVec3::ZERO, 6.36e6)
    };
    let mut ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: 8.0,
            depth: 6.0,
            ..Spectrum::default()
        },
        cascades: vec![Cascade {
            size: 32,
            tile: 40.0,
            band: [0.98 * k as f32, 1.02 * k as f32],
        }],
        chart,
        ..Ocean::default()
    };
    let under = DVec2::new(-730.0, 1210.0);
    let eye = chart.world(under, 5.0);
    let points = spread(WIDTH);
    let mut rig = Rig::new(&ocean);
    rig.ocean.follow(eye);
    let whole = read_points(&mut rig, &points, &[0.0]).remove(0);
    drop(rig);

    // From 8 m under the water 3.2 km from the viewer against the chart's x to 2 m over it as far
    // along it. The water rests 20 m over the land's height 0.
    let level = 20.0;
    let depth = |x: f64| 8.0 - 10.0 * ((x - under.x) / WIDTH + 0.5);
    let origin = DVec3::new(-1216.0, 64.0, 2048.0);
    let mut land = device()
        .gpu_malloc::<Slope>(MemoryKind::Upload, 1, "slope")
        .unwrap();
    land.as_mut_slice().unwrap()[0] = Slope {
        at: [(origin.x - under.x) as f32, 0.0],
        height: (level - depth(under.x) - origin.y) as f32,
        rise: (10.0 / WIDTH) as f32,
    };
    ocean.shore = Some(Shore {
        level: level as f32,
        ..Shore::default()
    });
    let mut rig = Rig::new(&ocean);
    rig.ocean.follow(eye);
    rig.ocean.land(origin, land.gpu());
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
        let depth = depth(under.x + f64::from(at[0]));
        let want = f64::from(a.height) * (factor(depth) / factor(6.0)).sqrt();
        assert!(
            (f64::from(b.height) - want).abs() <= 0.05 * f64::from(highest),
            "{depth} m deep: {} m, want {want}",
            b.height
        );
        // Hardware filtering weighs heights in steps of 1/256, which moves the shore a little.
        if depth < -0.01 {
            assert_eq!((b.height, b.slope, b.unresolved), (0.0, [0.0; 2], [0.0; 2]));
        }
    }
    drop(rig);
    assert_clean();
}
