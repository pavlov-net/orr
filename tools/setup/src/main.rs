//! `cargo run -p setup`: fetches what building orr needs into `.tools/`, and with `--dev` also
//! fetches the render test playlists and checks contributor CLI tools.

use std::process::ExitCode;

use setup::playlist;
use setup::{Pins, Set};

const HELP: &str = "\
Fetches what [workspace.metadata.setup] in the workspace's Cargo.toml pins into .tools/
(ORR_TOOLS overrides it): the Slang release and the repositories the build reads. What is
already there at its pin stays. Build scripts and tests never download: run this after cloning
and after a pin changes.

usage: cargo run -p setup -- [OPTIONS]

  --dev              also fetch the render test playlists and check that contributor tools
                     (prek, typos, cargo-nextest) are installed at their pinned versions
  --dlss             also what compiling orr_dlss against NGX needs: the DLSS SDK's headers
                     and link libraries (DLSS_SDK) and the Vulkan headers (VULKAN_SDK)
  --ntc              also LibNTC, for orr_cook's ntc feature
  --validation-data  also the reference data tests check orr's tables and importers against
  --complete-scenes  also every file of the complete playlist, which render_gpu's --complete
                     runs, not only its stages

SLANG_ASSET=glibc-2.28 fetches Slang's Linux build for glibc older than 2.34.

Exits 0 when everything is fetched (and, with --dev, every tool is new enough), 1 when a
checked tool isn't, and 2 when something can't be fetched.
";

#[derive(Default)]
struct Options {
    sets: Vec<Set>,
    complete_scenes: bool,
    dev: bool,
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "it is a command line tool"
)]
fn main() -> ExitCode {
    let mut options = Options::default();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--dev" => options.dev = true,
            "--dlss" => options.sets.push(Set::Dlss),
            "--ntc" => options.sets.push(Set::Ntc),
            "--validation-data" => options.sets.push(Set::Validation),
            "--complete-scenes" => options.complete_scenes = true,
            "--help" | "-h" => {
                print!("{HELP}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("setup: unknown argument {other}; --help lists them");
                return ExitCode::from(2);
            }
        }
    }
    match run(&options) {
        Ok(found) if !found.failed.is_empty() => {
            eprintln!("setup: couldn't fetch {}", found.failed.join(", "));
            ExitCode::from(2)
        }
        Ok(found) if !found.old_tools.is_empty() => {
            eprintln!(
                "setup: install or update contributor tools with:\n  cargo install --locked {}",
                found.old_tools.join(" ")
            );
            ExitCode::FAILURE
        }
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("setup: {e}");
            ExitCode::from(2)
        }
    }
}

/// What a run found wrong.
#[derive(Default)]
struct Found {
    old_tools: Vec<String>,
    failed: Vec<String>,
}

impl Found {
    /// Prints what fetching `what` did, keeping going past a failure so that one unreachable
    /// host doesn't hold back the rest.
    #[expect(clippy::print_stdout, reason = "it reports what it fetched")]
    fn report(&mut self, what: &str, fetched: setup::Result<bool>) {
        match fetched {
            Ok(true) => println!("{what}: fetched"),
            Ok(false) => println!("{what}: up to date"),
            Err(e) => {
                println!("{what} FAILED: {e}");
                self.failed.push(what.to_owned());
            }
        }
    }
}

#[expect(clippy::print_stdout, reason = "it reports what it fetched")]
fn run(options: &Options) -> setup::Result<Found> {
    let pins = Pins::load()?;
    let wanted = |set: Option<Set>| set.is_none_or(|s| options.sets.contains(&s));
    let mut found = Found::default();

    if options.dev {
        for (name, tool) in &pins.tools {
            match tool.check(name) {
                Ok(version) => println!("{name} {version}"),
                Err(e) => {
                    println!("{e}");
                    found
                        .old_tools
                        .push(tool.krate.as_deref().unwrap_or(name).to_owned());
                }
            }
        }
    }

    let slang = pins.slang.fetch();
    found.report(&format!("slang {}", pins.slang.version), slang);
    // Before the files, which may go into a checkout.
    for (name, git) in pins.git.iter().filter(|(_, g)| wanted(g.set)) {
        found.report(&format!("{name} {}", git.commit), git.fetch(name));
    }
    for (name, file) in pins
        .files
        .iter()
        .filter(|(_, f)| wanted(f.set) && f.for_host())
    {
        found.report(name, file.fetch());
    }
    if options.dev || options.complete_scenes {
        for (name, pin) in &pins.playlists {
            let files = playlist::needs(name, options.complete_scenes);
            found.report(&format!("playlist {name}"), pin.fetch(name, files));
        }
    }
    Ok(found)
}
