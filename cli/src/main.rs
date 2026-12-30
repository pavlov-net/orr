//! `orr`: renders a scene without a window, plays it in one, and cooks, checks and measures what
//! those take. Whatever the scene has plays: its clips, its physics and its moving instances.

mod args;
mod bench;
mod compare;
mod cook;
mod doctor;
mod look;
mod panel;
mod play;
mod probe;
mod render;
mod scene;
mod session;
mod view;

use std::error::Error;
use std::io::{self, ErrorKind, Write as _};
use std::process::ExitCode;

use args::{Cli, Command};
use clap::Parser as _;

type Result<T, E = Box<dyn Error>> = std::result::Result<T, E>;

/// Prints `text` as the command's result. Whoever reads it may stop early, as `head` does.
fn print(text: &str) -> Result<()> {
    match writeln!(io::stdout(), "{text}") {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(e.into()),
        _ => Ok(()),
    }
}

fn print_json(value: &serde_json::Value) -> Result<()> {
    print(&serde_json::to_string_pretty(value)?)
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    env_logger::Builder::new()
        // Not the libraries', whose names start with orr too.
        .parse_filters(if cli.quiet { "warn" } else { "warn,orr::=info" })
        .parse_default_env()
        .format_target(false)
        .init();
    let ran = match &cli.command {
        Command::Render(args) => render::render(args),
        Command::View(args) => view::view(args),
        Command::Info(args) => scene::info(args),
        Command::Cook(args) => cook::cook(args),
        Command::Verify(args) => cook::verify(args),
        Command::Probe(args) => probe::probe(args),
        Command::Compare(args) => compare::compare(args),
        Command::Bench(args) => bench::bench(args),
        Command::Doctor(args) => doctor::doctor(args),
    };
    match ran {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            // Nothing is left to do if this fails too.
            let _ = writeln!(io::stderr(), "orr: {e}");
            ExitCode::FAILURE
        }
    }
}
