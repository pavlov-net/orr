//! The output area's kernels against orr_output's shader roots, and orr_output's Slang math:
//! for the CPU through `math/slang/output.slang`, and for SPIR-V through `math/gpu/output.slang`,
//! with Polyphony's GT7 sample linked as the reference. `GT7_SAMPLE` names the sample's
//! directory, else `display/gt7` where `tools/fetch-slang.sh` puts it ([`fetched`]). Sets
//! `cfg(dlss)` when orr_output has DLSS.

use std::env;
use std::path::Path;

use orr_shaders::build::{Build, CpuLibrary, Error, fetched};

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
    let glare_fft = "DEP_ORR_OUTPUT_GLARE_FFT";
    let glare_fft = env::var(glare_fft).map_err(|_| Error::NoDep {
        var: glare_fft.to_owned(),
    })?;
    println!("cargo::rustc-env=ORR_GLARE_FFT={glare_fft}");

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

    let reference = math.join("cpp/gt7_reference.cpp");
    println!("cargo::rerun-if-changed={}", reference.display());
    let sample = fetched("GT7_SAMPLE", "display/gt7")?;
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
