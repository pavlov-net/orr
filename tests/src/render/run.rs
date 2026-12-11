//! The render area's choice of playlist and the libtest-style lines its mains print.

use std::process::ExitCode;
use std::time::Instant;

use serde::Serialize;

/// The environment variable that, set to `1`, runs the complete playlist with its budget
/// instead of the quick ones. xtask's `--complete` sets it.
pub const COMPLETE_VAR: &str = "ORR_RENDER_COMPLETE";

/// Whether [`COMPLETE_VAR`] asks for the complete playlist.
pub fn complete() -> bool {
    std::env::var_os(COMPLETE_VAR).is_some_and(|v| v == "1")
}

/// A test's outcome, which the report's `results.json` writes as a verdict's status and reason.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "status", content = "reason")]
pub enum Outcome {
    #[serde(rename = "pass")]
    Ok,
    /// Passed, at a known difference, which it lists.
    #[serde(rename = "known")]
    Known(String),
    #[serde(rename = "fail")]
    Failed(String),
    /// Not assessed, and why.
    #[serde(rename = "not_assessed")]
    Ignored(String),
}

/// Prints each test's line as it ends and the summary at the end.
pub struct Tally {
    started: Instant,
    passed: u32,
    failed: Vec<String>,
    ignored: u32,
}

impl Default for Tally {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            passed: 0,
            failed: Vec::new(),
            ignored: 0,
        }
    }
}

impl Tally {
    #[allow(clippy::print_stdout)]
    pub fn list(name: &str) {
        println!("{name}: test");
    }

    pub fn add(&mut self, name: &str, outcome: &Outcome) {
        self.add_noted(name, outcome, &[]);
    }

    /// Counts and prints an outcome with `notes` indented under its line, in one write so that
    /// other threads' output can't come between them.
    #[allow(clippy::print_stdout)]
    pub fn add_noted(&mut self, name: &str, outcome: &Outcome, notes: &[String]) {
        // Every line of a reason or note sits under the test's, where readers of the log look.
        let indent = |t: &str| t.trim_end().replace('\n', "\n    ");
        let mut text = match outcome {
            Outcome::Ok => {
                self.passed += 1;
                format!("test {name} ... ok")
            }
            Outcome::Known(what) => {
                self.passed += 1;
                format!("test {name} ... ok, {}", indent(what))
            }
            Outcome::Failed(why) => {
                self.failed.push(name.to_owned());
                format!("test {name} ... FAILED\n    {}", indent(why))
            }
            Outcome::Ignored(why) => {
                self.ignored += 1;
                format!("test {name} ... ignored, {}", indent(why))
            }
        };
        for note in notes {
            text.push_str("\n    ");
            text.push_str(&indent(note));
        }
        println!("{text}");
    }

    /// Prints libtest's summary and returns the exit code it calls for.
    #[allow(clippy::print_stdout)]
    pub fn finish(&self) -> ExitCode {
        if !self.failed.is_empty() {
            println!("\nfailures:");
            for f in &self.failed {
                println!("    {f}");
            }
        }
        println!(
            "\ntest result: {}. {} passed; {} failed; {} ignored; 0 measured; 0 filtered out; \
             finished in {:.2}s",
            if self.failed.is_empty() {
                "ok"
            } else {
                "FAILED"
            },
            self.passed,
            self.failed.len(),
            self.ignored,
            self.started.elapsed().as_secs_f64()
        );
        if self.failed.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    }
}
