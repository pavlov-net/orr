//! The arguments the render area's mains take, as xtask passes them to every test target, and
//! the libtest-style lines its summary counts.

use std::process::ExitCode;
use std::time::Instant;

/// libtest options that take a value as the next argument.
const VALUED: &[&str] = &[
    "--test-threads",
    "--format",
    "--color",
    "--logfile",
    "--shuffle-seed",
    "-Z",
];

#[derive(Debug, Default)]
pub struct Args {
    pub filters: Vec<String>,
    pub skips: Vec<String>,
    pub exact: bool,
    pub list: bool,
    /// The complete playlist and budget, instead of the quick ones.
    pub complete: bool,
}

impl Args {
    pub fn from_env() -> Self {
        let mut a = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--exact" => a.exact = true,
                "--list" => a.list = true,
                "--complete" => a.complete = true,
                "--skip" => a.skips.extend(args.next()),
                s if s.starts_with("--skip=") => a.skips.push(s["--skip=".len()..].to_owned()),
                s if VALUED.contains(&s) => {
                    args.next();
                }
                s if s.starts_with('-') => {}
                _ => a.filters.push(arg),
            }
        }
        a
    }

    /// Whether the run takes the test `name`, by libtest's rules or by `picked`, which a
    /// scene's tags also satisfy.
    pub fn takes(&self, name: &str, picked: impl Fn(&str, bool) -> bool) -> bool {
        (self.filters.is_empty() || self.filters.iter().any(|f| picked(f, self.exact)))
            && !self.skips.iter().any(|s| {
                if self.exact {
                    name == s
                } else {
                    name.contains(s.as_str())
                }
            })
    }

    /// [`Self::takes`] for a test with no tags.
    pub fn takes_name(&self, name: &str) -> bool {
        self.takes(
            name,
            |f, exact| if exact { name == f } else { name.contains(f) },
        )
    }
}

/// A test's outcome.
#[derive(Clone, Debug)]
pub enum Outcome {
    Ok,
    /// Passed, at a known difference, which it lists.
    Known(String),
    Failed(String),
    /// Not assessed, and why.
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

    #[allow(clippy::print_stdout)]
    pub fn add(&mut self, name: &str, outcome: &Outcome) {
        match outcome {
            Outcome::Ok => {
                self.passed += 1;
                println!("test {name} ... ok");
            }
            Outcome::Known(what) => {
                self.passed += 1;
                println!("test {name} ... ok, {what}");
            }
            Outcome::Failed(why) => {
                self.failed.push(name.to_owned());
                println!("test {name} ... FAILED\n    {why}");
            }
            Outcome::Ignored(why) => {
                self.ignored += 1;
                println!("test {name} ... ignored, {why}");
            }
        }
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
