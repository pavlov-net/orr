//! The shaders area's three kernel sets.
//!
//! `abi`: the kernels under `abi/kernels` without asserts and those under `abi/asserts` with
//! asserts linked and their debug info in sidecars.
//!
//! `corpus`: the probe corpus. It probes compiler behavior, so it uses the tokens and layouts
//! the lints and the MSL check keep out of real kernels.
//!
//! `link`: the renderer fixture built as a renderer crate would, then three consumer builds
//! against it: one linking every point, one linking nothing, and one against a copy of the
//! renderer whose resolve root has an extra field. The CPU library calls the same linked types.
//! Two more consumer builds link into orr's own kernels: one against orr as it is, one against a
//! copy of orr_lighting's environment bake and library files whose bake root has an extra
//! field. A large layered ground surface links into orr's kernels alone, for its stages' sizes.
//! The renderer is linked once more with copies of the consumer modules in the output
//! directory, which the hot reload tests edit.

use std::env;
use std::fs;
use std::path::Path;

use orr_shaders::build::{Build, CpuLibrary, DebugInfo, Error, LinkPoint, Lint, Output};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    abi(&dir.join("abi"), out)?;
    corpus(&dir.join("corpus"), &out.join("corpus"))?;
    link(&dir.join("link"), &out.join("link"))
}

fn abi(dir: &Path, out: &Path) -> Result<(), Error> {
    Build::new()?
        .kernels(dir.join("kernels"))
        .prefix("shaders_abi")
        .out_dir(out.join("abi"))
        .fp_precise(true)
        .asserts(false)
        .compile()?;
    Build::new()?
        .kernels(dir.join("asserts"))
        .prefix("shaders_abi")
        .out_dir(out.join("abi-asserts"))
        .asserts(true)
        .debug_info(DebugInfo::Separate)
        .compile()?;
    Ok(())
}

fn corpus(dir: &Path, out: &Path) -> Result<(), Error> {
    Build::new()?
        .kernels(dir)
        .prefix("shaders_corpus")
        .out_dir(out)
        .allow(Lint::HeapTokens)
        .allow(Lint::RayQuery)
        .allow(Lint::Pipeline)
        .allow(Lint::CoopVec)
        .allow(Lint::ImplicitPadding)
        .allow(Lint::RootLayout)
        .metal_check(false)
        .extern_type("Material", "crate::shaders::corpus::Material")
        .compile()?;
    Ok(())
}

/// Three surfaces: two that replace the standard one, one with its own `coverage` and one
/// without, and one that adjusts it; a displacement, an environment and a medium.
const LINKS: [(LinkPoint, &str, &str, &str); 6] = [
    (
        LinkPoint::Surface,
        "ground",
        "shaders/link/consumer/ground.slang",
        "GroundBlend",
    ),
    (
        LinkPoint::Surface,
        "grass",
        "shaders/link/consumer/grass.slang",
        "Grass",
    ),
    (
        LinkPoint::Surface,
        "moss",
        "shaders/link/consumer/moss.slang",
        "Moss",
    ),
    (
        LinkPoint::Displacement,
        "waves",
        "shaders/link/consumer/waves.slang",
        "Waves",
    ),
    (
        LinkPoint::Environment,
        "dome",
        "shaders/link/consumer/dome.slang",
        "Dome",
    ),
    (
        LinkPoint::Medium,
        "air",
        "shaders/link/consumer/air.slang",
        "Air",
    ),
];

/// A large surface linked into orr's own kernels.
const ORR_SURFACE: [(LinkPoint, &str, &str, &str); 1] = [(
    LinkPoint::Surface,
    "strata",
    "shaders/link/consumer/strata.slang",
    "Strata",
)];

/// The points orr's own kernels declare.
const ORR_LINKS: [(LinkPoint, &str, &str, &str); 2] = [
    (
        LinkPoint::Environment,
        "dome",
        "shaders/link/consumer/dome.slang",
        "Dome",
    ),
    (
        LinkPoint::Medium,
        "air",
        "shaders/link/consumer/air.slang",
        "Air",
    ),
];

fn renderer(src: &Path, out: &Path) -> Result<Output, Error> {
    Build::new()?
        .kernels(src)
        .prefix("shaders_link")
        .include(src)
        .out_dir(out)
        .compile()
}

fn consumer(
    roots: &str,
    link_points: &str,
    out: &Path,
    links: &[(LinkPoint, &str, &str, &str)],
) -> Result<Output, Error> {
    links
        .iter()
        .fold(
            Build::new()?
                .roots(roots)
                .link_points(link_points)
                .out_dir(out),
            |b, (point, name, module, ty)| b.link(*point, name, module, ty),
        )
        .compile()
}

fn fixture_consumer(renderer: &Output, out: &Path, link: bool) -> Result<Output, Error> {
    let links: &[_] = if link { &LINKS } else { &[] };
    consumer(
        &renderer.shader_dirs,
        &renderer.link_points.display().to_string(),
        out,
        links,
    )
}

/// Builds a copy of orr_lighting's environment bake kernel and library files, with one more
/// field in the bake root.
fn edited_orr(roots: &str, src: &Path, out: &Path) -> Result<Output, Error> {
    let (lighting, others): (Vec<&str>, Vec<&str>) = roots
        .split(';')
        .partition(|r| r.starts_with("orr_lighting="));
    let [lighting] = lighting[..] else {
        panic!("one orr root is orr_lighting's: {roots}");
    };
    let lighting = lighting
        .strip_prefix("orr_lighting=")
        .expect("just matched");
    copy_slang(Path::new(lighting), src, &|name, text| {
        if name == "environment.slang" {
            let edited = text.replace(
                "public float4 focus;",
                "public float4 focus;
    public float4 tint;",
            );
            assert_ne!(edited, text, "BakeRoot moved");
            Some(edited)
        } else {
            (name == "bake.slang" || !text.contains("[shader(")).then_some(text)
        }
    });
    let scene = env::var("DEP_ORR_TYPES").expect("orr's type map");
    Build::new()?
        .kernels(src)
        .prefix("orr_lighting")
        .roots(&others.join(";"))
        .types(&scene)
        .out_dir(out)
        .compile()
}

/// Copies every `.slang` file under `src` to `dst` through `edit`, writing only what changed
/// and removing what `src` no longer has and what `edit` drops.
fn copy_slang(src: &Path, dst: &Path, edit: &dyn Fn(&str, String) -> Option<String>) {
    for entry in fs::read_dir(dst).into_iter().flatten() {
        let path = entry.expect("the copied root").path();
        if !src.join(path.file_name().expect("a file")).exists() {
            if path.is_dir() {
                fs::remove_dir_all(&path).expect("the copied root");
            } else {
                fs::remove_file(&path).expect("the copied root");
            }
        }
    }
    for entry in fs::read_dir(src).expect("a shader root") {
        let path = entry.expect("a shader root").path();
        let name = path
            .file_name()
            .expect("a file")
            .to_string_lossy()
            .into_owned();
        let target = dst.join(&name);
        if path.is_dir() {
            copy_slang(&path, &target, edit);
        } else if name.ends_with(".slang") {
            let Some(text) = edit(&name, fs::read_to_string(&path).expect("a shader file")) else {
                if target.exists() {
                    fs::remove_file(&target).expect("the copied root");
                }
                continue;
            };
            fs::create_dir_all(dst).expect("the copied root");
            if fs::read_to_string(&target).ok().as_deref() != Some(text.as_str()) {
                fs::write(&target, text).expect("the copied root");
            }
        }
    }
}

fn link(dir: &Path, out: &Path) -> Result<(), Error> {
    let src = dir.join("renderer");
    let edited_src = out.join("edited-renderer-src");
    copy_slang(&src, &edited_src, &|name, text| {
        Some(if name == "resolve.slang" {
            text.replace(
                "uint pad2;",
                "uint pad2;
    float4 tint;",
            )
        } else {
            text
        })
    });
    println!("cargo::rerun-if-changed={}", dir.join("consumer").display());

    let orr_roots = env::var("DEP_ORR_SHADER_DIRS").expect("orr's shader roots");
    let orr_points = env::var("DEP_ORR_LINK_POINTS").expect("orr's link points");

    let hot_consumer = out.join("hot-consumer");
    copy_slang(&dir.join("consumer"), &hot_consumer, &|_, text| Some(text));
    let hot_modules: Vec<String> = LINKS
        .iter()
        .map(|(_, _, module, _)| {
            let file = Path::new(module).file_name().expect("a module file");
            hot_consumer.join(file).display().to_string()
        })
        .collect();
    let hot_links: Vec<_> = LINKS
        .iter()
        .zip(&hot_modules)
        .map(|((point, name, _, ty), module)| (*point, *name, module.as_str(), *ty))
        .collect();

    let r = renderer(&src, &out.join("renderer"))?;
    consumer(
        &r.shader_dirs,
        &r.link_points.display().to_string(),
        &out.join("hot-linked"),
        &hot_links,
    )?;
    fixture_consumer(&r, &out.join("linked"), true)?;
    fixture_consumer(&r, &out.join("unlinked"), false)?;
    let edited = renderer(&edited_src, &out.join("edited-renderer"))?;
    fixture_consumer(&edited, &out.join("edited"), true)?;
    consumer(&orr_roots, &orr_points, &out.join("orr"), &ORR_LINKS)?;
    consumer(
        &orr_roots,
        &orr_points,
        &out.join("orr-strata"),
        &ORR_SURFACE,
    )?;
    let edited = edited_orr(
        &orr_roots,
        &out.join("edited-orr-src"),
        &out.join("edited-orr-renderer"),
    )?;
    consumer(
        &edited.shader_dirs,
        &edited.link_points.display().to_string(),
        &out.join("edited-orr"),
        &ORR_LINKS[..1],
    )?;
    LINKS
        .iter()
        .fold(
            CpuLibrary::new()?
                .source(dir.join("cpu/calls.slang"))
                .include(&src)
                .out_dir(out),
            |b, (point, name, module, ty)| b.link(*point, name, module, ty),
        )
        .compile("shaders_link_cpu")
}
