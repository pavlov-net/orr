//! The archives the pack's assets cook into: the ground with what covers it, its materials, the
//! grass, each species of plants, and the props. Each cooks alone, so the cook holds one at a time,
//! and one whose files are unchanged stays as it is.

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
const RECIPE: u32 = 3;
const STAMP: &str = "stamp";
const COVER: &str = "cover";
const HEIGHTS: &str = "heights";
/// Of the working set orr's cook plans its jobs by.
const WORKING_SET: u64 = 8 << 30;

/// The archives, by path.
pub(crate) struct Pack {
    /// What the ground is made of.
    pub(crate) soils: PathBuf,
    /// What grows on it by itself.
    pub(crate) grass: PathBuf,
    /// Each archive of plants, with its name among [`plants::groups`].
    pub(crate) species: Vec<(String, PathBuf)>,
    pub(crate) props: PathBuf,
}

/// What tells `files` and the recipe from others.
fn stamp(files: impl IntoIterator<Item = PathBuf>, of: u64) -> u64 {
    let mut h = DefaultHasher::new();
    (RECIPE, of).hash(&mut h);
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

/// Whether the archive at `path` is one of `stamp` that this build reads.
fn fresh(path: &Path, stamp: u64) -> bool {
    Archive::open(path).is_ok_and(|a| {
        let known = |e: &orr::pack::Entry| {
            Class::from_u16(e.class).is_none_or(|c| c.schema() == Some(e.schema))
        };
        a.entries().iter().all(known) && blob(&a, STAMP).as_deref() == Some(&stamp.to_le_bytes())
    })
}

/// Cooks `assets` to `path`, unless it holds them already.
fn cook(path: &Path, stamp: u64, assets: impl FnOnce() -> Vec<AssetSpec>) {
    if fresh(path, stamp) {
        return;
    }
    let started = Instant::now();
    log::info!("cooking {}", path.display());
    let mut assets = assets();
    assets.push(user(STAMP, stamp.to_le_bytes().to_vec()));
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

/// The files of the directory `file` lies in: a model with the textures and buffers it names.
fn beside(file: &Path) -> Vec<PathBuf> {
    let dir = file.parent().expect("a model's directory");
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut files: Vec<PathBuf> = entries
        .map(|e| e.expect("a directory entry").path())
        .collect();
    files.sort_unstable();
    files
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
    let layout = Layout::new(config, &cover, &ground);
    let sizes = config.biome.join(SIZES);
    let species = plants::groups(config).into_iter().map(|(name, plants)| {
        let path = named(&name);
        let files = beside(&plants[0].1).into_iter().chain([sizes.clone()]);
        let stamp = stamp(files, ground_stamp);
        cook(&path, stamp, || plants::assets(config, &plants, &layout));
        (name, path)
    });
    let species = species.collect();
    let soils = named("soils");
    let made = TempDir::new("orr-nvidia-forest-soils");
    cook(&soils, stamp(ground::files(config), ground::RECIPE), || {
        ground::assets(config, &made.0, user)
    });
    let grass = named("grass");
    cook(&grass, stamp([], 0), ground::grass_assets);
    let props = named("props");
    let mut folders: Vec<Vec<PathBuf>> = (config.scatter.iter().flat_map(|(_, s)| s))
        .map(|s| beside(&s.path))
        .collect();
    folders.sort_unstable();
    folders.dedup();
    let files = folders.into_iter().flatten();
    let manifest = config.scatter_dir.join("scatter_manifest.json");
    cook(&props, stamp(files.chain([manifest]), 0), || {
        props::assets(config)
    });
    let pack = Pack {
        soils,
        grass,
        species,
        props,
    };
    (pack, ground, cover)
}
