//! Cooks source files, and checks what was cooked.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use orr::pack::names::ModelName;
use orr::pack::{Archive, Class, Target};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, Cooked, Error, GltfSettings, Manifest, Source,
    Subdivision, UsdSettings,
};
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
    pack(scene(path, name, usd, &Target::Memory, &options())?, strict)
}

/// Cooks one asset into a pack.
pub(crate) fn one(name: &str, source: Source) -> Result<Arc<[u8]>> {
    pack(asset(name, source, &Target::Memory, &options())?, false)
}

fn pack(mut cooked: Cooked, strict: bool) -> Result<Arc<[u8]>> {
    warn(&cooked, strict)?;
    Ok(cooked.memory.pop().ok_or("the cook wrote no pack")?)
}

fn asset(
    name: &str,
    source: Source,
    target: &Target,
    options: &CookOptions,
) -> Result<Cooked, Error> {
    let asset = AssetSpec {
        name: name.into(),
        source,
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(target.clone(), vec![asset])],
    };
    orr_cook::cook(&manifest, options)
}

/// Cooks the scene in `path`. Subdivision surfaces cook as cages unless `usd` says otherwise, one
/// has no cage, or something moves them that the renderer cuts no cages of.
fn scene(
    path: &Path,
    name: &str,
    usd: &Usd,
    target: &Target,
    options: &CookOptions,
) -> Result<Cooked> {
    let failed = |e| format!("cooking {}: {e}", path.display());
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
    let cook = |subdivision, target| {
        let source = Source::Usd {
            path: path.to_owned(),
            settings: UsdSettings {
                variants: usd.variants.clone(),
                time: usd.stage_time,
                subdivision,
                ..UsdSettings::default()
            },
        };
        asset(name, source, target, options)
    };
    if let Some(surface) = usd.subdivision {
        return Ok(cook(surface.into(), target).map_err(failed)?);
    }
    let refined = |why: &str| {
        log::info!("{why}, so all cook as refined meshes, which can take minutes");
        cook(Subdivision::Refined, target).map_err(failed)
    };
    // In memory first, so that a file only ever gets what is settled on. The cache keeps the entries.
    let trial = match cook(Subdivision::Cage, &Target::Memory) {
        Ok(trial) => trial,
        // A surface may have no cage, which can still be refined.
        Err(e @ (Error::Import { .. } | Error::Mesh { .. })) => {
            return Ok(refined(&format!("subdivision cages failed to cook ({e})"))?);
        }
        Err(e) => return Err(failed(e).into()),
    };
    let own = ModelName::WHOLE.subd(name);
    let mut entries = trial.report.assets.iter().flat_map(|a| &a.entries);
    if entries.any(|e| e.class == Class::Subd.name() && e.name != own) {
        drop(trial);
        return Ok(refined("some subdivision surfaces move or repeat")?);
    }
    match target {
        Target::Memory => Ok(trial),
        Target::File(_) => {
            drop(trial);
            Ok(cook(Subdivision::Cage, target).map_err(failed)?)
        }
    }
}

/// Logs what a cook warned of, or fails for it if `strict`.
fn warn(cooked: &Cooked, strict: bool) -> Result<()> {
    let mut count = 0;
    for asset in &cooked.report.assets {
        let own = asset.warnings.iter().map(|w| (&asset.name, w));
        let entries = asset.entries.iter();
        let entries = entries.flat_map(|e| e.warnings.iter().map(move |w| (&e.name, w)));
        for (name, warning) in own.chain(entries) {
            log::warn!("{name}: {warning}");
            count += 1;
        }
    }
    match count {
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
    let manifest;
    let out;
    let cook: &dyn Fn(bool) -> Result<Cooked> = if has_extension(&args.file, &["toml"]) {
        if args.out.is_some() || args.usd.given() {
            return Err("a manifest says itself what to cook, and into which files".into());
        }
        manifest = Manifest::load(&args.file)?;
        &|in_memory| {
            let mut manifest = manifest.clone();
            if in_memory {
                for archive in &mut manifest.archives {
                    archive.output = Target::Memory;
                }
            }
            Ok(orr_cook::cook(&manifest, &options)?)
        }
    } else {
        out = (args.out.clone()).unwrap_or_else(|| args.file.with_extension("orr"));
        if !is_pack(&out) {
            return Err(format!("{}: a cooked scene is an .orr file", out.display()).into());
        }
        if is_pack(&args.file) {
            return Err(format!("{} is cooked already", args.file.display()).into());
        }
        &|in_memory| {
            let name = args.file.file_stem().unwrap_or_default().to_string_lossy();
            let target = match in_memory {
                true => Target::Memory,
                false => Target::File(out.clone()),
            };
            scene(&args.file, &name, &args.usd, &target, &options)
        }
    };
    if args.strict {
        // Before any file changes.
        warn(&cook(true)?, true)?;
    }
    let cooked = cook(false)?;
    warn(&cooked, false)?;
    let mut lines = Vec::new();
    for archive in &cooked.report.archives {
        let output =
            (archive.output.as_deref()).map_or_else(|| "memory".into(), Path::to_string_lossy);
        let (entries, mb) = (archive.entries, archive.bytes as f64 * 1e-6);
        let unchanged = if archive.written { "" } else { ", unchanged" };
        lines.push(format!(
            "{output}: {entries} entries, {mb:.1} MB{unchanged}"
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
