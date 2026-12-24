//! Stands in for the C and C++ compiler, the assembler and the archiver of the platforms the docs
//! show, which build scripts of the crates' dependencies run. Documenting links nothing, so their
//! outputs only have to exist.

use std::{env, fs, io, process};

/// An archive with nothing in it. rustc reads the archives, and nothing reads the objects.
const EMPTY: &str = "!<arch>\n";

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    // cc asks which compiler this is by having it preprocess a file.
    if args.iter().any(|a| a == "-E") {
        println!("\"clang\"");
        return Ok(());
    }
    // It tells clang-cl from clang by whether it takes this.
    if args.iter().any(|a| a == "-?") {
        process::exit(1);
    }
    let joined = ["-Fo", "/Fo", "-out:", "/OUT:"];
    let mut previous = "";
    for arg in &args {
        let output = if previous == "-o" || previous.starts_with("cq") {
            Some(arg.as_str())
        } else {
            joined.iter().find_map(|flag| arg.strip_prefix(flag))
        };
        if let Some(output) = output {
            fs::write(output, EMPTY)?;
        }
        previous = arg;
    }
    Ok(())
}
