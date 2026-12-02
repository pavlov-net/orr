//! Runs the OpenPBR harness on orr_lighting's real-time BSDF (Slang, CPU) against
//! adobe/openpbr-bsdf's C++, with a thin film over a diffuse base layered as the OpenPBR spec says
//! (`openpbr_ref::film`), and writes the Markdown report to the path given, or to stdout.
//! Exits 1 if a gate fails.

use lighting_math::{RealTime, evaluate_against_spec};
use openpbr_ref::report::Counts;

fn main() {
    let results = evaluate_against_spec(
        "orr_lighting bsdf (Slang C++ target, array LUTs)",
        RealTime::new,
        Counts::default(),
    );
    let markdown = results.markdown();
    match std::env::args_os().nth(1) {
        Some(path) => std::fs::write(&path, markdown)
            .unwrap_or_else(|e| panic!("{}: {e}", path.to_string_lossy())),
        #[allow(clippy::print_stdout)]
        None => print!("{markdown}"),
    }
    std::process::exit(i32::from(!results.failures().is_empty()));
}
