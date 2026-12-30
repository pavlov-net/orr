//! Cooks source files, and checks what was cooked.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use orr::pack::{Archive, AssetId, Class, Target, names};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, Cooked, GltfSettings, Manifest, Source, Subdivision,
    UsdSettings,
};
use orr_examples::entries;
use test_util::dirs::{STORE_BYTES, store};

use crate::args::{Cook, Usd, Verify};
use crate::{Result, print};

fn has_extension(path: &Path, any: &[&str]) -> bool {
    let extension = path.extension().unwrap_or_default();
    any.iter().any(|e| extension.eq_ignore_ascii_case(e))
}

pub(crate) fn is_pack(path: &Path) -> bool {
    has_extension(path, &["orr"])
}

/// Where cooked entries stay, for the next cook of the same scene.
pub(crate) fn cache() -> PathBuf {
    store("ORR_COOK_STORE", "cooked")
}

fn options() -> CookOptions {
    CookOptions {
        cache: Some(cache()),
        cache_cap: Some(STORE_BYTES),
        ..CookOptions::default()
    }
}

/// Cooks the scene in `path` into a pack, as the asset `name`.
pub(crate) fn scene_in_memory(
    path: &Path,
    name: &str,
    usd: &Usd,
    strict: bool,
) -> Result<Arc<[u8]>> {
    let mut cooked = scene(path, name, usd, &Target::Memory, &options())?;
    warn(&cooked, strict)?;
    Ok(cooked.memory.pop().ok_or("the cook wrote no pack")?)
}

/// Cooks one asset into a pack.
pub(crate) fn one(name: &str, source: Source) -> Result<Arc<[u8]>> {
    let mut cooked = asset(name, source, &Target::Memory, &options())?;
    warn(&cooked, false)?;
    Ok(cooked.memory.pop().ok_or("the cook wrote no pack")?)
}

fn asset(
    name: &str,
    source: Source,
    target: &Target,
    options: &CookOptions,
) -> Result<Cooked, orr_cook::Error> {
    let asset = AssetSpec {
        name: name.into(),
        source,
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(target.clone(), vec![asset])],
    };
    orr_cook::cook(&manifest, options)
}

/// Cooks the scene in `path`. Subdivision surfaces cook as cages unless `usd` says otherwise, or
/// something moves them that the renderer cuts no cages of.
fn scene(
    path: &Path,
    name: &str,
    usd: &Usd,
    target: &Target,
    options: &CookOptions,
) -> Result<Cooked> {
    let failed = |e: orr_cook::Error| format!("cooking {}: {e}", path.display());
    if has_extension(path, &["gltf", "glb"]) {
        if usd.given() {
            return Err("--variant, --subdivision and --stage-time are for USD stages".into());
        }
        let source = Source::Gltf {
            path: path.to_owned(),
            settings: GltfSettings::default(),
        };
        return Ok(asset(name, source, target, options).map_err(failed)?);
    }
    if !has_extension(path, &["usd", "usda", "usdc", "usdz"]) {
        let path = path.display();
        return Err(format!(
            "{path}: orr reads .usd, .usda, .usdc, .usdz, .gltf, .glb and .orr files"
        )
        .into());
    }
    let cook = |subdivision| {
        let source = Source::Usd {
            path: path.to_owned(),
            settings: UsdSettings {
                variants: usd.variants.clone(),
                time: usd.stage_time,
                subdivision,
                ..UsdSettings::default()
            },
        };
        asset(name, source, target, options).map_err(failed)
    };
    if let Some(surface) = usd.subdivision {
        return Ok(cook(surface.into())?);
    }
    let cooked = cook(Subdivision::Cage)?;
    let archive = match (target, cooked.memory.first()) {
        (_, Some(pack)) => Archive::from_memory(Arc::clone(pack))?,
        (Target::File(file), None) => Archive::open(file)?,
        (Target::Memory, None) => return Err("the cook wrote no pack".into()),
    };
    let own = AssetId::from_name(&names::ModelName::WHOLE.subd(name));
    let others = entries(&archive, Class::Subd).any(|e| e.id != own);
    drop(archive);
    if !others {
        return Ok(cooked);
    }
    log::info!("some subdivision surfaces move, so they cook as refined meshes");
    Ok(cook(Subdivision::Refined)?)
}

/// Logs what a cook warned of, or fails for it if `strict`.
fn warn(cooked: &Cooked, strict: bool) -> Result<()> {
    let mut warnings = Vec::new();
    for asset in &cooked.report.assets {
        warnings.extend(&asset.warnings);
        warnings.extend(asset.entries.iter().flat_map(|e| &e.warnings));
    }
    for warning in &warnings {
        log::warn!("{warning}");
    }
    match warnings.len() {
        n if strict && n > 0 => Err(format!("the cook gave {n} warnings").into()),
        _ => Ok(()),
    }
}

pub(crate) fn cook(args: &Cook) -> Result<()> {
    let options = CookOptions {
        jobs: args.jobs.unwrap_or(0),
        quality: args.quality.into(),
        ..options()
    };
    let cooked = if has_extension(&args.file, &["toml"]) {
        if args.out.is_some() || args.usd.given() {
            return Err("a manifest says itself what to cook, and into which files".into());
        }
        orr_cook::cook(&Manifest::load(&args.file)?, &options)?
    } else {
        let out = (args.out.clone()).unwrap_or_else(|| args.file.with_extension("orr"));
        if !is_pack(&out) {
            return Err(format!("{}: a cooked scene is an .orr file", out.display()).into());
        }
        if is_pack(&args.file) {
            return Err(format!("{} is cooked already", args.file.display()).into());
        }
        let name = args.file.file_stem().unwrap_or_default().to_string_lossy();
        scene(&args.file, &name, &args.usd, &Target::File(out), &options)?
    };
    warn(&cooked, args.strict)?;
    let mut lines = Vec::new();
    for archive in &cooked.report.archives {
        let output = archive
            .output
            .as_deref()
            .unwrap_or_else(|| Path::new("memory"));
        lines.push(format!(
            "{}: {} entries, {:.1} MB{}",
            output.display(),
            archive.entries,
            archive.bytes as f64 * 1e-6,
            if archive.written { "" } else { ", unchanged" }
        ));
    }
    print(&lines.join("\n"))
}

pub(crate) fn verify(args: &Verify) -> Result<()> {
    let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", args.file.display());
    let archive = Archive::open(&args.file).map_err(|e| failed(&e))?;
    let mut damaged = 0;
    for entry in archive.entries() {
        if let Err(e) = archive.verify(entry) {
            print(&format!("{}: {e}", archive.name(entry)))?;
            damaged += 1;
        }
    }
    let count = archive.entries().len();
    if damaged > 0 {
        return Err(failed(&format!("{damaged} of {count} entries are damaged")).into());
    }
    print(&format!("{count} entries, all whole"))
}
