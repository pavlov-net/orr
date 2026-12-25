//! Fitting the real-time BSDF's coefficients with derivatives from Slang's autodiff.

use lighting_math::{COEFFICIENTS, Fitting, RealTime, START, fitted_constants};
use openpbr_ref::fit::{Settings, fit};
use openpbr_ref::spec::Spec;

fn relative(a: f32, b: f32) -> f32 {
    (a - b).abs() / b.abs()
}

/// A target made by the same BSDF at known coefficients, inside the range where every one
/// moves the eval on the grid. The fit's residuals there are 0 in every direction, so a few
/// directions find it as well as many.
#[test]
fn recovers_known_coefficients() {
    let known = [0.3, 1.5, 0.6, 0.1, 0.4, 0.4, -0.2, 0.8, 0.4];
    let settings = Settings {
        directions: 10,
        ..Settings::default()
    };
    let fitted = fit(
        Fitting::collapsed,
        || RealTime::collapsed_with(known),
        &START,
        &settings,
    );
    for k in 0..COEFFICIENTS {
        assert!(
            relative(fitted.coefficients[k], known[k]) <= 1e-3,
            "{:?} against {known:?} after {} iterations",
            fitted.coefficients,
            fitted.iterations
        );
    }
}

/// `bazelisk test //tests/lighting_math:fit_slow_test` runs these.
mod slow {
    use super::*;

    /// Against the spec's reference: no material and view gets worse than the start, the same seeds
    /// give the same coefficients, and they are the ones in `bsdf.slang`.
    #[test]
    #[ignore = "slow"]
    fn the_source_holds_the_fit_to_the_reference() {
        let settings = Settings::default();
        let fitted = fit(Fitting::collapsed, Spec::new, &START, &settings);
        let worse = fitted.worse();
        assert!(worse.is_empty(), "{}", worse.join("\n"));
        assert!(fitted.cost < fitted.start_cost);
        let again = fit(Fitting::collapsed, Spec::new, &START, &settings);
        assert_eq!(fitted.coefficients, again.coefficients);
        let source = fitted_constants();
        assert!(
            (0..COEFFICIENTS).all(|k| relative(source[k], fitted.coefficients[k]) <= 1e-3),
            "bsdf.slang holds {source:?}, the fit gives {:?}; \
             `bazelisk run //tests/lighting_math:bsdf-fit` prints it",
            fitted.coefficients
        );
    }
}
