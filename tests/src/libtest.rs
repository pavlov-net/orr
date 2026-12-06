//! The libtest arguments that test targets without a harness take, as xtask and nextest pass
//! them: a name filter, `--exact`, `--skip`, `--list` and `--ignored` mean what they do under
//! libtest, and other options and their values are passed over.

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
    /// Only the ignored tests. These targets ignore none, so it takes none, and nextest's
    /// listing of the ignored tests finds none.
    pub ignored: bool,
    pub list: bool,
}

impl Args {
    pub fn from_env() -> Self {
        let mut a = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--exact" => a.exact = true,
                "--list" => a.list = true,
                "--ignored" => a.ignored = true,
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
    /// render scene's tags also satisfy.
    pub fn takes(&self, name: &str, picked: impl Fn(&str, bool) -> bool) -> bool {
        !self.ignored
            && (self.filters.is_empty() || self.filters.iter().any(|f| picked(f, self.exact)))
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
