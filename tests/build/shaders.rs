//! The shaders area's three kernel sets.
//!
//! `abi`: the kernels under `abi/kernels`, and those under `abi/asserts`, which the tests run
//! with asserts linked.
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

use orr_shaders::build::{Build, CpuLibrary, Error, LinkPoint, Lint, Output};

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
        .compile()?;
    Build::new()?
        .kernels(dir.join("asserts"))
        .prefix("shaders_abi")
        .out_dir(out.join("abi-asserts"))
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

/// A link point, the name linked there, the module (a file of a consumer directory, by its name there) and the
/// Slang type.
type Link = (LinkPoint, &'static str, &'static str, &'static str);

/// Three surfaces: two that replace the standard one, one with its own `coverage` and one
/// without, and one that adjusts it; a displacement, an environment and a medium.
const LINKS: [Link; 6] = [
    (LinkPoint::Surface, "ground", "ground", "GroundBlend"),
    (LinkPoint::Surface, "grass", "grass", "Grass"),
    (LinkPoint::Surface, "moss", "moss", "Moss"),
    (LinkPoint::Displacement, "waves", "waves", "Waves"),
    (LinkPoint::Environment, "dome", "dome", "Dome"),
    (LinkPoint::Medium, "air", "air", "Air"),
];

/// A large surface linked into orr's own kernels.
const ORR_SURFACE: [Link; 1] = [(LinkPoint::Surface, "strata", "strata", "Strata")];

/// The points orr's own kernels declare.
const ORR_LINKS: [Link; 2] = [
    (LinkPoint::Environment, "dome", "dome", "Dome"),
    (LinkPoint::Medium, "air", "air", "Air"),
];

fn renderer(src: &Path, out: &Path) -> Result<Output, Error> {
    Build::new()?
        .kernels(src)
        .prefix("shaders_link")
        .include(src)
        .out_dir(out)
        .compile()
}

/// A build that links `links`, whose modules are in `modules`, into the kernels of `link_points`.
fn consumer(
    roots: &str,
    link_points: &str,
    out: &Path,
    modules: &Path,
    links: &[Link],
) -> Result<Output, Error> {
    links
        .iter()
        .fold(
            Build::new()?
                .roots(roots)
                .include(modules)
                .link_points(link_points)
                .out_dir(out),
            |b, (point, name, module, ty)| b.link(*point, name, module, ty),
        )
        .compile()
}

fn fixture_consumer(
    renderer: &Output,
    out: &Path,
    modules: &Path,
    links: &[Link],
) -> Result<Output, Error> {
    consumer(
        &renderer.shader_dirs,
        &renderer.link_points.display().to_string(),
        out,
        modules,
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
                "    float4 focus;\n}",
                "    float4 focus;\n    float4 tint;\n}",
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

    let consumer_dir = dir.join("consumer");
    let hot_consumer = out.join("hot-consumer");
    copy_slang(&consumer_dir, &hot_consumer, &|_, text| Some(text));

    let r = renderer(&src, &out.join("renderer"))?;
    consumer(
        &r.shader_dirs,
        &r.link_points.display().to_string(),
        &out.join("hot-linked"),
        &hot_consumer,
        &LINKS,
    )?;
    fixture_consumer(&r, &out.join("linked"), &consumer_dir, &LINKS)?;
    fixture_consumer(&r, &out.join("unlinked"), &consumer_dir, &[])?;
    let edited = renderer(&edited_src, &out.join("edited-renderer"))?;
    fixture_consumer(&edited, &out.join("edited"), &consumer_dir, &LINKS)?;
    consumer(
        &orr_roots,
        &orr_points,
        &out.join("orr"),
        &consumer_dir,
        &ORR_LINKS,
    )?;
    consumer(
        &orr_roots,
        &orr_points,
        &out.join("orr-strata"),
        &consumer_dir,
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
        &consumer_dir,
        &ORR_LINKS[..1],
    )?;
    LINKS
        .iter()
        .fold(
            CpuLibrary::new()?
                .source(dir.join("cpu/calls.slang"))
                .include(&src)
                .include(&consumer_dir)
                .out_dir(out),
            |b, (point, name, module, ty)| b.link(*point, name, module, ty),
        )
        .compile("shaders_link_cpu")
}
