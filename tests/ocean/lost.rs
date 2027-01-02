//! The sea after frames that were recorded and never ran.

use orr_math::{DVec2, DVec3};
use orr_terrain::ocean::{Cascade, Ocean, OceanQueries, Shore, Spectrum};
use tests::gpu::{assert_clean, device, upload};
use tests::ocean::{Rig, read};

use super::statistics::Slope;

/// Lost frames leave the sea, its speed and its shore as if the next one had covered their time, and
/// give no answer to their queries.
#[test]
fn lost_frames_leave_no_trace() {
    let ocean = Ocean {
        spectrum: Spectrum {
            wind_speed: 8.0,
            depth: 6.0,
            ..Spectrum::default()
        },
        cascades: vec![Cascade {
            size: 32,
            tile: 40.0,
            band: [0.0, f32::INFINITY],
        }],
        shore: Some(Shore::default()),
        ..Ocean::default()
    };
    // From 5 m under the water 500 m west of the viewer to its surface as far east.
    let land = upload(
        &[Slope {
            at: [0.0; 2],
            height: -2.5,
            rise: 0.005,
        }],
        "slope",
    );
    let points: Vec<DVec2> = (0..64)
        .map(|i| DVec2::new(f64::from(i % 8), f64::from(i / 8)) * 90.0 - 315.0)
        .collect();
    let run = |frames: &[(f32, bool)]| {
        let mut rig = Rig::new(&ocean);
        let mut queries = OceanQueries::new(rig.pipelines, 64);
        for (i, &(dt, lose)) in frames.iter().enumerate() {
            rig.lose = lose;
            rig.ocean.land(DVec3::ZERO, land.gpu());
            rig.frame_with(dt, None, &mut |_, _| {}, &mut |cx, ocean| {
                queries
                    .record(device(), cx, ocean, i as u64, &points)
                    .unwrap();
            });
        }
        let samples: Vec<_> = queries
            .take(frames.len() as u64)
            .into_iter()
            .map(|q| {
                let of = q.samples.iter();
                let of = of.map(|s| (s.height, s.displacement, s.velocity));
                (q.time, of.collect::<Vec<_>>())
            })
            .collect();
        (read(rig.ocean.textures(0)[0], 0, 4), samples)
    };
    let (sea, samples) = run(&[(1.0, false), (1.0, false)]);
    assert!(samples[1].1.iter().any(|s| s.2 != [0.0; 3]), "a still sea");
    let (lossy_sea, lossy_samples) = run(&[
        (0.5, true),
        (0.5, false),
        (0.25, true),
        (0.25, true),
        (0.5, false),
    ]);
    assert!(sea == lossy_sea, "the waves show the lost frames");
    assert_eq!(samples, lossy_samples);
    assert_clean();
}
