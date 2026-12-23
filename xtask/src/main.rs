//! Repository tasks, run as `cargo run -p xtask -- <task>`.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

mod compiles;
#[cfg(test)]
mod dependencies;
mod kernels;
#[cfg(test)]
mod licenses;
mod load;
mod regen;
mod slang_api;
mod slangd;
mod test;
#[cfg(windows)]
mod windows_bindings;

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("test") => test::run(args.collect()),
        Some("kernels") => kernels::run(args.collect()),
        Some("regen") => regen::run(args.collect()),
        Some("slang-api") => slang_api::run(args.collect()),
        Some("slangd") => slangd::run(args.collect()),
        _ => {
            eprintln!("usage: cargo run -p xtask -- test|kernels|regen|slang-api|slangd [--help]");
            ExitCode::from(2)
        }
    }
}
