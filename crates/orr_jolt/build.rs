//! Compiles the crate's kernels, and Jolt's for hair.

use std::env;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Build, Error, Lint};

fn main() {
    let src = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("src");
    if let Err(e) = hair(&src.join("hair")) {
        panic!("{e}");
    }
    if let Err(e) = Build::new().and_then(|b| b.kernels(&src).dep("orr").compile()) {
        panic!("{e}");
    }
}

/// Compiles Jolt's hair shaders, each through a generated kernel that gives it its buffers by
/// address, and writes a list of them with the names of their buffers.
fn hair(include: &Path) -> Result<(), Error> {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("hair");
    let jolt = PathBuf::from(env::var_os("DEP_JOLT_RS_SHADERS").unwrap());
    println!("cargo::rerun-if-changed={}", jolt.display());
    let kernels = out.join("kernels");
    fs::create_dir_all(&kernels).unwrap();
    let read = |name: &str| fs::read_to_string(jolt.join(name)).unwrap();

    // The members of each constant buffer, which the shaders read as globals.
    let mut constants = Vec::new();
    let mut members = String::new();
    for line in read("HairStructs.h").lines() {
        match call(line) {
            Some(("JPH_SHADER_CONSTANTS_BEGIN", args)) => constants.push(args),
            Some(("JPH_SHADER_CONSTANTS_MEMBER", args)) => {
                let buffer = &constants.last().unwrap()[1];
                writeln!(members, "#define c{0} bound().{buffer}->c{0}", args[1]).unwrap();
            }
            _ => {}
        }
    }

    let mut names = fs::read_dir(&jolt)
        .unwrap()
        .filter_map(|e| {
            let name = e.unwrap().file_name().into_string().unwrap();
            Some(name.strip_suffix("Bindings.h")?.to_owned())
        })
        .filter(|name| name.starts_with("Hair"))
        .collect::<Vec<_>>();
    names.sort();
    let mut shaders = String::from("&[");
    for name in names {
        let mut bound = constants.iter().map(|c| c[1].clone()).collect::<Vec<_>>();
        for (kind, mut args) in read(&format!("{name}Bindings.h")).lines().filter_map(call) {
            if kind.starts_with("JPH_SHADER_BIND_")
                && !kind.ends_with("_BEGIN")
                && !kind.ends_with("_END")
            {
                bound.push(args.pop().unwrap());
            }
        }
        let mut kernel = String::from("#include \"orr_root.h\"\n#include \"jolt.h\"\n");
        let shader = format!("{name}.hlsl");
        if read(&shader).contains("JPH_AtomicAdd") {
            kernel += "#define JPH_int4 Words\n";
        }
        kernel += "#define JPH_SHADER_BIND_BEGIN(name) struct Root {";
        for c in &constants {
            write!(kernel, " {}* {};", c[0], c[1]).unwrap();
        }
        let pad = if bound.len() % 2 == 1 {
            "uint64_t _pad; "
        } else {
            ""
        };
        // Jolt has variables with the root's name.
        write!(kernel, "\n#define JPH_SHADER_BIND_END(name) {pad}}}; ").unwrap();
        kernel += "ORR_ROOT(Root); Root bound() { return root; }\n";
        kernel += &members;
        for b in &bound[constants.len()..] {
            writeln!(kernel, "#define {b} bound().p{b}").unwrap();
        }
        // `Build` takes a file for a kernel if it has an entry point, so this can't be in jolt.h.
        kernel += "#undef JPH_SHADER_FUNCTION_BEGIN\n";
        kernel += "#define JPH_SHADER_FUNCTION_BEGIN(type, name, x, y, z) ";
        kernel += "[shader(\"compute\")] [numthreads(x, y, z)] type name(\n";
        writeln!(kernel, "#include \"{shader}\"").unwrap();
        write_new(&kernels.join(format!("{name}.slang")), &kernel);
        write!(shaders, "({name:?}, &{bound:?}), ").unwrap();
    }
    write_new(&out.join("shaders.rs"), &(shaders + "]"));
    Build::new()?
        .kernels(&kernels)
        .prefix("jolt_hair")
        .include(include)
        .include(&jolt)
        .allow(Lint::Ownership)
        .out_dir(out.join("out"))
        .compile()?;
    Ok(())
}

/// Leaves a file as old as it is if it has these contents already, since cargo runs this again
/// whenever a kernel is newer than the last run.
fn write_new(path: &Path, contents: &str) {
    if !fs::read(path).is_ok_and(|old| old == contents.as_bytes()) {
        fs::write(path, contents).unwrap();
    }
}

/// The macro that a line of one of Jolt's headers starts with, and its arguments.
fn call(line: &str) -> Option<(&str, Vec<String>)> {
    let (name, rest) = line.trim().split_once('(')?;
    let args = rest.split_once(')')?.0.split(',');
    Some((name, args.map(|a| a.trim().to_owned()).collect()))
}
