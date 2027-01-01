//! Manifests in TOML.
//!
//! ```toml
//! [[archive]]
//! output = "out/props.orr"      # relative paths are relative to the manifest
//!
//! [[archive.asset]]
//! name = "props/rock"
//! gltf = { path = "rock.glb", settings = { mesh = { position_step_log2 = -10 } } }
//!
//! [[archive.asset]]
//! name = "sky"
//! texture = { path = "sky.exr", settings = { usage = { environment = { max_lights = 4 } } } }
//! ```
//!
//! ```toml
//! [[archive.asset]]
//! name = "terrain"
//! raster = { world_min = [-8192.0, -8192.0], world_size = 16384.0, layer = [
//!     { name = "height", input = { whole = { path = "height.r32", tile_size = 512 } } },
//!     { name = "surface", reduction = "nearest",
//!       input = { tiles = { root = "surface", pattern = "{lod}/*/0_{lod}_{x}_{y}.tif" } } },
//! ] }
//! ```
//!
//! ```toml
//! [[archive.asset]]
//! name = "smoke"
//! volume = { input = { vdb = { path = "smoke.vdb" } }, settings = { grids = [
//!     { name = "density", format = "r8" },
//! ] } }
//! ```
//!
//! Each asset names exactly one source: `gltf`, `usd`, `materialx`, `texture`, `instances`,
//! `raster`, `volume`, `material` or `user`, with the fields of the matching [`Source`] variant
//! (`Source::Mesh` and `Source::MakeMesh` are for library callers). Settings fields left out take
//! their defaults.

use std::path::{Path, PathBuf};

use orr_pack::Target;
use serde::{Deserialize, Deserializer};

use crate::{ArchiveSpec, Error, Manifest, RasterInput, Result, Source, VolumeInput};

impl Manifest {
    /// Reads a TOML manifest; relative paths in it are resolved against its directory.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Read {
            path: path.to_owned(),
            source,
        })?;
        let mut m: Self = toml::from_str(&text).map_err(|e| Error::Manifest {
            path: path.to_owned(),
            message: e.to_string(),
        })?;
        let dir = path.parent().unwrap_or_else(|| Path::new(""));
        let resolve = |p: &mut PathBuf| {
            if p.is_relative() {
                *p = dir.join(&*p);
            }
        };
        for a in &mut m.archives {
            if let Target::File(p) = &mut a.output {
                resolve(p);
            }
            for asset in &mut a.assets {
                match &mut asset.source {
                    Source::Gltf { path, .. }
                    | Source::Usd { path, .. }
                    | Source::MaterialX { path, .. }
                    | Source::Texture { path, .. }
                    | Source::Sound { path }
                    | Source::Volume {
                        input: VolumeInput::Vdb { path },
                        ..
                    } => resolve(path),
                    Source::Raster(set) => {
                        for l in &mut set.layers {
                            match &mut l.input {
                                RasterInput::Whole { path, .. } => resolve(path),
                                RasterInput::Tiles { root, .. } => resolve(root),
                            }
                        }
                    }
                    Source::Instances(_)
                    | Source::Volume { .. }
                    | Source::User { .. }
                    | Source::Mesh { .. }
                    | Source::MakeMesh { .. }
                    | Source::Subd { .. }
                    | Source::Material(_) => {}
                }
            }
        }
        Ok(m)
    }
}

pub(crate) fn file_target<'de, D: Deserializer<'de>>(d: D) -> Result<Target, D::Error> {
    PathBuf::deserialize(d).map(Target::File)
}

pub(crate) fn default_cell_log2() -> u8 {
    ArchiveSpec::DEFAULT_CELL_LOG2
}
