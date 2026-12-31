//! `spirv`: writes the SPIR-V of a crate's modules to files, for tools that read it.

use std::path::Path;
use std::process::ExitCode;
use std::{fs, thread};

use orr_shaders::Variant;
use orr_shaders::build::Manifest;

const HELP: &str = "\
Compiles modules of a crate's kernels from their sources as they are now, and writes the SPIR-V
of each to DIR, as path.plain.spv for path/plain.

usage: cargo run -p xtask -- spirv PACKAGE DIR MODULE...

  PACKAGE  the crate to check, such as orr_lighting, whose build script or a dependency's lists
           the modules
  MODULE   a module by name, such as path/plain, which only one of those crates may have

Compiles the variant a device asks for (Variant::requested), which the ORR_SHADER_ variables
override. Reads and fills the kernel store the tests and examples share: ORR_KERNEL_STORE, else
orr/kernels in your cache directory.
";

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    match args.as_slice() {
        [package, dir, modules @ ..]
            if !modules.is_empty() && !args.iter().any(|a| a.starts_with('-')) =>
        {
            match write(package, Path::new(dir), modules) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => crate::help(&args, HELP),
    }
}

fn write(package: &str, dir: &Path, modules: &[String]) -> Result<(), String> {
    let variant = Variant::requested().map_err(|e| e.to_string())?;
    let manifests = crate::kernels::check(&["-p".to_owned(), package.to_owned()])?
        .iter()
        .map(|m| Manifest::read(m).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let store = test_util::dirs::store("ORR_KERNEL_STORE", "kernels");
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    thread::scope(|s| {
        let compiles: Vec<_> = modules
            .iter()
            .map(|name| s.spawn(|| write_module(&manifests, name, variant, &store, dir)))
            .collect();
        compiles
            .into_iter()
            .try_for_each(|c| c.join().expect("a module's thread"))
    })
}

/// Writes the SPIR-V of `variant` of the module called `name`, which one of `manifests` lists.
fn write_module(
    manifests: &[Manifest],
    name: &str,
    variant: Variant,
    store: &Path,
    dir: &Path,
) -> Result<(), String> {
    let found: Vec<_> = manifests
        .iter()
        .flat_map(|manifest| manifest.modules().iter().map(move |m| (manifest, m)))
        .filter(|(_, module)| module.name() == name)
        .collect();
    let (manifest, module) = match found[..] {
        [found] => found,
        [] => return Err(format!("no module is called {name}")),
        _ => return Err(format!("more than one crate has a module called {name}")),
    };
    let code = manifest
        .code(store, module, variant)
        .map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = code.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let path = dir.join(format!("{}.spv", name.replace('/', ".")));
    fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}
