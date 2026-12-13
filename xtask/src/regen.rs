//! Rewrites the committed generated sources from the tests that check them.

use std::process::ExitCode;

const HELP: &str = "\
Rewrites the committed generated sources from the tests that check them: each published
crate's copies of the workspace root's license files and of the THIRD_PARTY_LICENSES.md
sections that name its files, crates/orr_output/src/glare_tables.rs from the glare fit, and
crates/orr_lighting/src/subsurface_table.rs and subsurface_albedo_table.rs from the
subsurface solver and simulation, which take up to about a minute.

usage: cargo run -p xtask -- regen
";

/// What each checking test reads to write its file in place of comparing.
const VAR: &str = "ORR_REGEN";

/// The file each generator writes, from the workspace root, its package, the `cargo test` target
/// selection and the test's full name.
const GENERATORS: &[(&str, &str, &[&str], &str)] = &[
    // One of the copies the test writes, for each published crate.
    (
        "crates/orr/LICENSE-MIT",
        "xtask",
        &["--bin", "xtask"],
        "licenses::published_crates_carry_the_workspace_licenses",
    ),
    (
        "crates/orr_output/src/glare_tables.rs",
        "tests",
        &["--test", "output_cpu"],
        "glare::the_committed_glare_tables_match_the_fit",
    ),
    (
        "crates/orr_lighting/src/subsurface_table.rs",
        "openpbr_ref",
        &["--test", "subsurface_table"],
        "the_committed_table_matches_the_solver",
    ),
    (
        "crates/orr_lighting/src/subsurface_albedo_table.rs",
        "openpbr_ref",
        &["--test", "subsurface_albedo"],
        "the_committed_albedo_table_matches_the_simulation",
    ),
];

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    if !args.is_empty() {
        return if args.iter().any(|a| a == "--help" || a == "-h") {
            print!("{HELP}");
            ExitCode::SUCCESS
        } else {
            eprint!("{HELP}");
            ExitCode::from(2)
        };
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for (file, package, selection, test) in GENERATORS {
        let path = root.join(file);
        // Backdated, so the test's write shows on any file system's clock.
        let backdate = std::fs::File::options()
            .write(true)
            .open(&path)
            .and_then(|f| f.set_modified(std::time::SystemTime::UNIX_EPOCH));
        if let Err(e) = backdate {
            eprintln!("{file}: {e}");
            return ExitCode::from(2);
        }
        let status = crate::test::cargo()
            .args(["test", "--locked", "-p", package])
            .args(*selection)
            .args(["--", "--exact", "--include-ignored", test])
            .env(VAR, "1")
            .status();
        match status {
            // cargo passes when no test matches, so the file's write is what says it ran.
            Ok(s) if s.success() => {
                let after = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
                if after.is_none_or(|t| t == std::time::SystemTime::UNIX_EPOCH) {
                    eprintln!("{package} {test} passed without writing {file}");
                    return ExitCode::FAILURE;
                }
            }
            Ok(s) => {
                eprintln!("{package} {test}: {s}");
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("cargo: {e}");
                return ExitCode::from(2);
            }
        }
    }
    ExitCode::SUCCESS
}
