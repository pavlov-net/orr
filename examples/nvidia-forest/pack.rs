//! The archives the pack's assets cook into: the ground with what covers it, its materials, each
//! species of plants, and the props. Each cooks alone, so the cook holds one at a time, and one that
//! would come out the same stays as it is.

use std::cell::LazyCell;
use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use orr::pack::{Archive, AssetId, Class, Target};
use orr_cook::{ArchiveSpec, AssetSpec, CookOptions, Manifest, Source};
use orr_examples::fetch::TempDir;
use orr_examples::read_blob;

use crate::config::{Config, SIZES};
use crate::cover::{self, Cover};
use crate::ground::{self, Ground};
use crate::plants::{self, Layout};
use crate::props;

/// Raised whenever the same files are to cook to something else.
const RECIPE: u32 = 4;
const STAMP: &str = "stamp";
const COVER: &str = "cover";
const HEIGHTS: &str = "heights";
/// Of the working set orr's cook plans its jobs by.
const WORKING_SET: u64 = 8 << 30;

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

/// Cooks `assets` to `path`, unless it holds them already.
fn cook(path: &Path, stamp: u64, assets: impl FnOnce() -> Vec<AssetSpec>) {
    if fresh(path, stamp) {
        return;
    }
    let mut assets = assets();
    assets.push(user(STAMP, stamp.to_le_bytes().to_vec()));
    write(path, assets);
}

/// Cooks to `path` what of `assets` the archive there does not hold as they are.
fn write(path: &Path, assets: Vec<AssetSpec>) {
    let started = Instant::now();
    log::info!("cooking {}", path.display());
    let manifest = Manifest {
        archives: vec![ArchiveSpec {
            cell_log2: plants::CELL_LOG2,
            ..ArchiveSpec::new(Target::File(path.to_owned()), assets)
        }],
    };
    let options = CookOptions {
        working_set: WORKING_SET,
        ..CookOptions::default()
    };
    orr_cook::cook(&manifest, &options)
        .unwrap_or_else(|e| panic!("cooking {}: {e}", path.display()));
    let size = std::fs::metadata(path).map_or(0, |m| m.len());
    log::info!(
        "cooked {}: {:.0} s, {:.0} MiB",
        path.display(),
        started.elapsed().as_secs_f64(),
        size as f64 / f64::from(1 << 20)
    );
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
    cook(path, ground_stamp, || {
        let heights = cover::heights(config);
        let cover = Cover::read(config, &heights);
        let ground = Ground::new(config.size, &heights);
        vec![
            user(HEIGHTS, ground.bytes().to_vec()),
            user(COVER, cover.bytes().to_vec()),
        ]
    });
    let archive = Archive::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let read = |name: &str| blob(&archive, name).unwrap_or_else(|| panic!("no {name} in the pack"));
    let ground = Ground::from_bytes(config.size, &read(HEIGHTS));
    let cover = Cover::from_bytes(config.size, &read(COVER));

    let stem = path
        .file_stem()
        .expect("a pack's file name")
        .to_string_lossy();
    let named = |part: &str| path.with_file_name(format!("{stem}.{part}.orr"));
    let layout = LazyCell::new(|| Layout::new(config, &cover, &ground));
    let sizes = config.biome.join(SIZES);
    let species = plants::groups(config).into_iter().map(|(name, plants)| {
        let path = named(&name);
        let files = plants.iter().map(|&(s, i)| &config.plants[s as usize][i]);
        let stamp = stamp(beside(files).chain([sizes.clone()]), ground_stamp);
        cook(&path, stamp, || plants::assets(config, &plants, &layout));
        (name, path)
    });
    let species = species.collect();
    let soils = named("soils");
    let made = TempDir::new("orr-nvidia-forest-soils");
    cook(&soils, stamp(ground::files(config), ground::RECIPE), || {
        ground::assets(config, &made.0, user)
    });
    let props = named("props");
    let models = config.scatter.iter().flat_map(|(_, s)| s);
    let files = beside(models.map(|s| &s.path));
    let manifest = config.scatter_dir.join("scatter_manifest.json");
    cook(
        &props,
        stamp(files.chain([manifest]), props::RECIPE),
        || props::assets(config),
    );
    let pack = Pack {
        soils,
        species,
        props,
    };
    (pack, ground, cover)
}
