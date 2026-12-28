//! The archives the pack's assets cook into: the ground with what covers it, its materials, each
//! species of plants, and the props. One that would come out the same stays as it is, and the others
//! cook together, so that none waits for the largest plant of another.

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use orr::pack::{Archive, AssetId, Class, Target};
use orr_cook::{ArchiveSpec, AssetSpec, CookOptions, Manifest, Source};
use orr_examples::fetch::TempDir;
use orr_examples::read_blob;
use rayon::prelude::*;

use crate::config::{Config, SIZES};
use crate::cover::{self, Cover};
use crate::ground::{self, Ground};
use crate::plants::{self, Layout};
use crate::props;

/// Raised whenever the same files are to cook to something else.
const RECIPE: u32 = 5;
const STAMP: &str = "stamp";
const COVER: &str = "cover";
const HEIGHTS: &str = "heights";

/// The archives, by path.
pub(crate) struct Pack {
    /// What the ground is made of.
    pub(crate) soils: PathBuf,
    /// Each archive of plants, with its name among [`plants::groups`].
    pub(crate) species: Vec<(String, PathBuf)>,
    pub(crate) props: PathBuf,
}

/// What tells what `files` cook to by this recipe and this build of the cook from anything else.
fn stamp(files: impl IntoIterator<Item = PathBuf>, of: u64) -> u64 {
    let mut h = DefaultHasher::new();
    (orr_cook::version().0, RECIPE, of).hash(&mut h);
    for file in files {
        let about = std::fs::metadata(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let changed = about.modified().expect("a file's time");
        (file, about.len(), changed).hash(&mut h);
    }
    h.finish()
}

fn user(name: &str, bytes: Vec<u8>) -> AssetSpec {
    AssetSpec {
        name: name.into(),
        source: Source::User {
            class: Class::USER_FIRST,
            schema: 0,
            version: 0,
            bytes,
        },
    }
}

/// Entry `name` of `archive`, one of [`user`]'s.
fn blob(archive: &Archive, name: &str) -> Option<Vec<u8>> {
    let entry = archive.find(AssetId::from_name(name))?;
    Some(read_blob(archive, entry, 0))
}

/// Whether the archive at `path` is one of `stamp`.
fn fresh(path: &Path, stamp: u64) -> bool {
    Archive::open(path).is_ok_and(|a| blob(&a, STAMP).as_deref() == Some(&stamp.to_le_bytes()))
}

/// `assets` as the archive at `path`, unless it holds them already.
fn due(path: &Path, stamp: u64, assets: impl FnOnce() -> Vec<AssetSpec>) -> Option<ArchiveSpec> {
    if fresh(path, stamp) {
        return None;
    }
    let mut assets = assets();
    assets.push(user(STAMP, stamp.to_le_bytes().to_vec()));
    Some(ArchiveSpec {
        cell_log2: plants::CELL_LOG2,
        ..ArchiveSpec::new(Target::File(path.to_owned()), assets)
    })
}

/// Cooks `archives`. The directory `done` holds what is finished of them until all are whole, so
/// that a cook cut short goes on from there.
fn cook(archives: Vec<ArchiveSpec>, done: &Path) {
    if archives.is_empty() {
        return;
    }
    log::info!("cooking {} archives", archives.len());
    let options = CookOptions {
        cache: Some(done.to_owned()),
        ..CookOptions::default()
    };
    orr_cook::cook(&Manifest { archives }, &options)
        .unwrap_or_else(|e| panic!("cooking the pack: {e}"));
    if let Err(e) = std::fs::remove_dir_all(done) {
        log::warn!("could not remove {}: {e}", done.display());
    }
}

/// The files of the directories that `models` lie in: they and the textures and buffers they name.
fn beside<'a>(models: impl Iterator<Item = &'a PathBuf>) -> impl Iterator<Item = PathBuf> {
    let dirs: BTreeSet<&Path> = models
        .map(|m| m.parent().expect("a model's directory"))
        .collect();
    dirs.into_iter().flat_map(|dir| {
        let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let files = entries.map(|e| e.expect("a directory entry").path());
        files.collect::<BTreeSet<PathBuf>>()
    })
}

/// Cooks what of the pack `path` and the archives beside it don't hold yet, and reads the ground
/// and what covers it.
pub(crate) fn ensure(config: &Config, path: &Path) -> (Pack, Ground, Cover) {
    let maps = config.densities.iter().chain([&config.heights]);
    let maps = maps.chain(config.attributes.iter().map(|a| &a.0)).cloned();
    let settings = config.dir.join("nvidia_forest.nvforest");
    let ground_stamp = stamp(maps.chain([settings]), 0);
    let covered = due(path, ground_stamp, || {
        let heights = cover::heights(config);
        let cover = Cover::read(config, &heights);
        let ground = Ground::new(config.size, &heights);
        vec![
            user(HEIGHTS, ground.bytes().to_vec()),
            user(COVER, cover.bytes().to_vec()),
        ]
    });
    let done = path.with_extension("cooking");
    cook(covered.into_iter().collect(), &done);
    let archive = Archive::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let read = |name: &str| blob(&archive, name).unwrap_or_else(|| panic!("no {name} in the pack"));
    let ground = Ground::from_bytes(config.size, &read(HEIGHTS));
    let cover = Cover::from_bytes(config.size, &read(COVER));

    let stem = path
        .file_stem()
        .expect("a pack's file name")
        .to_string_lossy();
    let named = |part: &str| path.with_file_name(format!("{stem}.{part}.orr"));
    let layout = LazyLock::new(|| Layout::new(config, &cover, &ground));
    let sizes = config.biome.join(SIZES);
    let groups = plants::groups(config);
    let (species, mut stale): (Vec<_>, Vec<_>) = (groups.into_par_iter())
        .map(|(name, plants)| {
            let path = named(&name);
            let files = plants.iter().map(|&(s, i)| &config.plants[s as usize][i]);
            let stamp = stamp(beside(files).chain([sizes.clone()]), ground_stamp);
            let archive = due(&path, stamp, || plants::assets(config, &plants, &layout));
            ((name, path), archive)
        })
        .unzip();
    drop(layout);
    let soils = named("soils");
    let made = TempDir::new("orr-nvidia-forest-soils");
    stale.push(due(
        &soils,
        stamp(ground::files(config), ground::RECIPE),
        || ground::assets(config, &made.0, user),
    ));
    let props = named("props");
    let models = config.scatter.iter().flat_map(|(_, s)| s);
    let files = beside(models.map(|s| &s.path));
    let manifest = config.scatter_dir.join("scatter_manifest.json");
    stale.push(due(
        &props,
        stamp(files.chain([manifest]), props::RECIPE),
        || props::assets(config),
    ));
    cook(stale.into_iter().flatten().collect(), &done);
    let pack = Pack {
        soils,
        species,
        props,
    };
    (pack, ground, cover)
}
