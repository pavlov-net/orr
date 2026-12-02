//! The abi kernels' SPIR-V: asserts abort only where linked, and every module validates.

use std::path::Path;
use std::process::Command;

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

#[test]
fn asserts_abort_only_when_linked() {
    assert!(aborts(asserts::null_tlas::MODULE.spirv));
    assert!(!aborts(kernels::alpha::MODULE.spirv));
}

/// Every module validates under `spirv-val` from `ORR_SPIRV_TOOLS` (v2026.4 or newer
/// knows the micromap execution mode).
#[test]
#[allow(clippy::print_stderr)]
fn modules_validate() {
    let Some(tools) = std::env::var_os("ORR_SPIRV_TOOLS") else {
        eprintln!("ORR_SPIRV_TOOLS unset; spirv-val not run");
        return;
    };
    let val = Path::new(&tools).join(format!("spirv-val{}", std::env::consts::EXE_SUFFIX));
    let out = Path::new(env!("OUT_DIR")).join("shaders");
    let mut checked = 0;
    for dir in [out.join("abi"), out.join("abi-asserts")] {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.to_string_lossy();
            if !name.ends_with(".spv") || name.ends_with(".dbg.spv") {
                continue;
            }
            let run = Command::new(&val)
                .args(["--target-env", "vulkan1.4", "--scalar-block-layout"])
                .arg(&path)
                .output()
                .unwrap_or_else(|e| panic!("{}: {e}", val.display()));
            assert!(
                run.status.success(),
                "spirv-val rejected {}:\n{}{}",
                path.display(),
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
            checked += 1;
        }
    }
    assert!(checked >= 4, "{checked} modules found");
}
