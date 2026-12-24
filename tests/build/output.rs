//! The output area's kernels against orr_output's shader roots, and orr_output's Slang math:
//! for the CPU through `math/slang/output.slang`, and for SPIR-V through `math/gpu/output.slang`,
//! with Polyphony's GT7 sample (`math/cpp/gt7_tone_mapping.cpp`) linked as the reference.

use std::env;
use std::path::Path;

use orr_shaders::build::{Build, CpuLibrary, Error};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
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
    CpuLibrary::new()?
        .source(math.join("slang/output.slang"))
        .dep("orr_output")
        .out_dir(out.join("math"))
        .compile("output_math")?;
    Build::new()?
        .kernels(math.join("gpu"))
        .prefix("output_math")
        .out_dir(out.join("math"))
        .dep("orr_output")
        .compile()?;

    let cpp = math.join("cpp");
    println!("cargo::rerun-if-changed={}", cpp.display());
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .warnings(false)
        .file(cpp.join("gt7_reference.cpp"))
        .compile("gt7_reference");
    Ok(())
}
