//! The output area's kernels against orr_output's shader roots, and orr_output's Slang math:
//! for the CPU through `math/slang/output.slang`, and for SPIR-V through `math/gpu/output.slang`,
//! with Polyphony's GT7 sample linked as the reference. `GT7_SAMPLE` names the sample's
//! directory, else `.tools/display/gt7` in the nearest directory above the package that has it
//! (where `tools/fetch-slang.sh` puts it). Sets `cfg(dlss)` when orr_output has DLSS.

use std::env;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Build, CpuLibrary, Error};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    println!("cargo::rustc-check-cfg=cfg(dlss)");
    if env::var_os("DEP_ORR_OUTPUT_DLSS").is_some() {
        println!("cargo::rustc-cfg=dlss");
    }
    Build::new()?
        .kernels(dir.join("kernels"))
        .prefix("output")
        .out_dir(out)
        .dep("orr_output")
        .compile()?;
    // Where orr_output built the FFT glare's kernel, which the glare tests read as the GPU does.
    println!(
        "cargo::rustc-env=ORR_GLARE_FFT={}",
        env::var("DEP_ORR_OUTPUT_GLARE_FFT").unwrap()
    );

    let math = dir.join("math");
    let output_src = dir.join("../../crates/orr_output/src");
    CpuLibrary::new()?
        .source(math.join("slang/output.slang"))
        .include_as("orr_output", &output_src)
        .out_dir(out.join("math"))
        .compile("output_math")?;
    Build::new()?
        .kernels(math.join("gpu"))
        .prefix("output_math")
        .out_dir(out.join("math"))
        .include_as("orr_output", &output_src)
        .extern_type("Gt7Curve", "orr_output::Gt7Curve")
        .compile()?;

    println!("cargo::rerun-if-env-changed=GT7_SAMPLE");
    let reference = math.join("cpp/gt7_reference.cpp");
    println!("cargo::rerun-if-changed={}", reference.display());
    let sample = env::var_os("GT7_SAMPLE")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            dir.ancestors()
                .map(|d| d.join(".tools/display/gt7"))
                .find(|d| d.join("gt7_tone_mapping.cpp").is_file())
        })
        .unwrap_or_else(|| {
            panic!(
                "GT7 sample not found: run tools/fetch-slang.sh, or set GT7_SAMPLE to the \
                 directory holding gt7_tone_mapping.cpp"
            )
        });
    println!(
        "cargo::rerun-if-changed={}",
        sample.join("gt7_tone_mapping.cpp").display()
    );
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .warnings(false)
        .file(reference)
        .include(&sample)
        .compile("gt7_reference");
    Ok(())
}
