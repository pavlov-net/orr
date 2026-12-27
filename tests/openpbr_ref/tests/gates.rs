//! The reference wrapper `orr_lighting.openpbr` (Slang, CPU) passes every harness gate: energy,
//! chi-square, reciprocity, and agreement with adobe/openpbr-bsdf's C++ within 1e-3.

use openpbr_ref::harness;
use openpbr_ref::materials::{VIEW_COSINES, grid, view};
use openpbr_ref::report::{Counts, RECIPROCITY, SAME_MODEL, evaluate};
use openpbr_ref::{Bsdf, Reference, SlangCpu};

/// The wrapper returns what adobe's C++ does call by call: eval and pdf in each direction, and for
/// each triple of random numbers the direction, lobe and weight. Rounding may put 1% of the draws
/// on the other side of a lobe's threshold.
#[test]
fn reference_wrapper_matches_the_reference_call_by_call() {
    const CALLS: usize = 400;
    let (mut s, mut r) = (SlangCpu::new(), Reference::new());
    for (i, m) in grid().iter().enumerate() {
        for (v, &mu) in VIEW_COSINES.iter().enumerate() {
            let (dir, seed) = (view(mu), (i * VIEW_COSINES.len() + v) as u64);
            let c = harness::compare(&mut s, &mut r, &m.inputs, dir, CALLS, seed);
            assert!(
                c.eval.max <= SAME_MODEL && c.pdf.max <= SAME_MODEL,
                "{}, mu {mu}: eval error {:.3e}, pdf error {:.3e}",
                m.name,
                c.eval.max,
                c.pdf.max
            );
            assert!(
                c.sample_mismatches * 100 <= c.samples,
                "{}, mu {mu}: {} of {} samples differ",
                m.name,
                c.sample_mismatches,
                c.samples
            );
            let [a, b] = [&mut s as &mut dyn Bsdf, &mut r].map(|bsdf| {
                harness::albedo(bsdf, &m.inputs, dir, CALLS, seed)
                    .total
                    .mean
            });
            assert!(
                (0..3).all(|c| (a[c] - b[c]).abs() <= 0.01 * b[c]),
                "{}, mu {mu}: albedo {a:?} against {b:?}",
                m.name
            );
        }
        if m.reciprocal {
            let error = harness::reciprocity(&mut s, &m.inputs, CALLS, i as u64);
            assert!(
                error <= RECIPROCITY,
                "{}: reciprocity error {error:.3e}",
                m.name
            );
        }
    }
}

#[test]
fn volume_and_emission_match_the_reference() {
    let (mut s, mut r) = (SlangCpu::new(), Reference::new());
    for m in grid() {
        let inputs = openpbr_ref::Inputs {
            emission_luminance: 100.0,
            transmission_depth: 0.5,
            transmission_scatter: [0.2, 0.3, 0.4],
            ..m.inputs
        };
        s.prepare(&inputs, [0.6, 0.0, 0.8]);
        r.prepare(&inputs, [0.6, 0.0, 0.8]);
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-3 * b.abs().max(1e-3);
        let (vs, vr) = (s.volume(), r.volume());
        let (es, er) = (s.emission(), r.emission());
        for c in 0..3 {
            assert!(
                close(vs.extinction[c], vr.extinction[c]),
                "{}: {vs:?} vs {vr:?}",
                m.name
            );
            assert!(
                close(vs.albedo[c], vr.albedo[c]),
                "{}: {vs:?} vs {vr:?}",
                m.name
            );
            assert!(close(es[c], er[c]), "{}: {es:?} vs {er:?}", m.name);
        }
        assert!(close(vs.anisotropy, vr.anisotropy), "{}", m.name);
    }
}

/// `bazelisk test //tests/openpbr_ref:gates_slow_test` runs these.
mod slow {
    use super::*;

    #[test]
    #[ignore = "slow"]
    fn reference_wrapper_passes_the_gates() {
        let results = evaluate(
            "orr_lighting.openpbr",
            SlangCpu::new,
            Reference::new,
            true,
            Counts::default(),
        );
        let failures = results.failures();
        assert!(
            failures.is_empty(),
            "{}\n\n{}",
            failures.join("\n"),
            results.markdown()
        );
    }
}
