//! The abi kernels' SPIR-V: asserts abort only where linked, and every module validates.

use std::path::Path;
use std::process::Command;

use orr_shaders::build::{Manifest, real_path};
use orr_shaders::{DebugInfo, Variant};
use tests::shaders::abi::{asserts, kernels};

const OP_ABORT: u32 = 5121;

fn aborts(spirv: &[u32]) -> bool {
    let mut at = 5;
    while let Some(&first) = spirv.get(at) {
        if first & 0xffff == OP_ABORT {
            return true;
        }
        at += (first >> 16).max(1) as usize;
    }
    false
}

const PLAIN: Variant = Variant::PLAIN;

#[test]
fn asserts_abort_only_when_linked() {
    let module = &asserts::null_tlas::MODULE;
    let with = Variant {
        asserts: true,
        ..PLAIN
    };
    assert!(aborts(&module.whole_code(with).unwrap().spirv));
    assert!(!aborts(&module.whole_code(PLAIN).unwrap().spirv));
}

/// Every module's code with micromaps and cooperative vectors, the abi kernels' without asserts
/// and the assert kernels' with them, validates under `spirv-val` from `ORR_SPIRV_TOOLS` (v2026.4
/// or newer knows the micromap execution mode).
#[test]
#[allow(clippy::print_stderr)]
fn modules_validate() {
    let Some(tools) = std::env::var_os("ORR_SPIRV_TOOLS") else {
        eprintln!("ORR_SPIRV_TOOLS unset; spirv-val not run");
        return;
    };
    let val = Path::new(&tools).join(format!("spirv-val{}", std::env::consts::EXE_SUFFIX));
    let scratch = test_util::dirs::scratch().join("abi-validate");
    std::fs::create_dir_all(&scratch).unwrap();
    let all = Variant {
        micromaps: true,
        cooperative_vectors: true,
        ..PLAIN
    };
    let mut checked = 0;
    for (dir, module, variant) in [
        ("abi", &kernels::alpha::MODULE, all),
        (
            "abi-asserts",
            &asserts::forced::MODULE,
            Variant {
                asserts: true,
                debug: DebugInfo::Separate,
                ..all
            },
        ),
    ] {
        let manifest = Manifest::read(&real_path(Path::new(module.manifest)))
            .unwrap_or_else(|e| panic!("{e}"));
        for module in manifest.modules() {
            let code = manifest
                .compile(module, variant)
                .unwrap_or_else(|e| panic!("{e}"));
            let path = scratch.join(format!("{dir}.{}.spv", module.name().replace('/', ".")));
            std::fs::write(&path, bytemuck::cast_slice::<u32, u8>(&code.spirv)).unwrap();
            let run = Command::new(&val)
                .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
                .arg(&path)
                .output()
                .unwrap_or_else(|e| panic!("{}: {e}", val.display()));
            assert!(
                run.status.success(),
                "spirv-val rejected {} with {variant}:\n{}{}",
                module.name(),
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
            checked += 1;
        }
    }
    assert!(checked >= 4, "{checked} modules found");
}
