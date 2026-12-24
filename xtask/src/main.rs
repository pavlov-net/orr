//! Repository tasks, run as `cargo run -p xtask -- <task>`.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

mod bazel;
mod cargo;
mod clean;
mod compiles;
#[cfg(test)]
mod dependencies;
mod kernels;
#[cfg(test)]
mod licenses;
#[cfg(test)]
mod manifests;
#[cfg(test)]
mod pins;
mod regen;
mod slang_api;
mod slangd;
#[cfg(test)]
mod targets;

use std::env;
use std::process::{Command, ExitCode, Stdio};

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("clean") => clean::run(args.collect()),
        Some("compiles") => compiles::run(args.collect()),
        Some("kernels") => kernels::run(args.collect()),
        Some("regen") => regen::run(args.collect()),
        Some("slang-api") => slang_api::run(args.collect()),
        Some("slangd") => slangd::run(args.collect()),
        _ => {
            eprintln!(
                "usage: cargo run -p xtask -- clean|compiles|kernels|regen|slang-api|slangd [--help]"
            );
            ExitCode::from(2)
        }
    }
}

/// Prints a task's `text` where `args` ask for it, or as the error they are.
fn help(args: &[String], text: &str) -> ExitCode {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{text}");
        ExitCode::SUCCESS
    } else {
        eprint!("{text}");
        ExitCode::from(2)
    }
}

/// What `command`, called `name` in an error, prints.
fn stdout(command: &mut Command, name: &str) -> Result<Vec<u8>, String> {
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("{name}: {e}"))?;
    if output.status.success() {
        Ok(output.stdout)
    } else {
        Err(format!("{name}: {}", output.status))
    }
}
