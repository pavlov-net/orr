//! A scene: a stage a playlist lists, whose root layer's header holds an `orr` dictionary in its
//! `customLayerData`, which says how to render and judge it.
//!
//! ```usda
//! customLayerData = {
//!     dictionary orr = {
//!         string id = "S05"
//!         string[] tags = ["quick", "lights"]
//!         int[] extent = [256, 256]
//!         dictionary render = { int spp = 16384  int replicas = 2 }
//!         dictionary regions = {
//!             dictionary near = { int[] rect = [124, 182, 132, 190]  double[] expect = [0.44] }
//!             dictionary dark_skin = {
//!                 int[] rect = [52, 32, 68, 48]  double[] expect = [17.1, 8.4, 5.8]
//!                 double white = 100
//!             }
//!         }
//!         dictionary gates = {
//!             dictionary real_time = { double flip_p99 = 0.2  string reason = "..." }
//!         }
//!     }
//! }
//! ```
//!
//! The oracle is `furnace`, the radiance every pixel reads, where the header has one, and otherwise
//! the renders the playlist lists with the scene. Which renderer made them, and with what settings,
//! is orr_assets' business: orr reads only the renders and their sidecar (here, the `render`
//! dictionary is one it ignores). A scene with renders may be a temporal `shot`
//! ([`super::shot`]), rendered at each state it lists. `regions` are closed forms: an `expect` of one value for every channel or
//! three in linear Rec.709. A region with a `white`, in cd/m2, is a color judged by CIE76
//! against D65 at that luminance. `gates` overrides a mode's thresholds, with the reason.
//! `min_frames` is the least frames each of reference mode's means takes, for a scene whose noise
//! fewer leave too high to judge it. `uv1` names the mesh primvar the scene's materials read as uv
//! set 1. Keys orr doesn't read are left to orr_assets.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::gates::{BLURRED, REAL_TIME, REFERENCE, Thresholds};
use super::playlist::{Entry, Playlist};
use super::shot::Shot;

/// The `orr` dictionary of a scene's header.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "RawHeader")]
pub struct Header {
    /// The design's scene id, such as `S05`, which several scenes may share.
    pub id: String,
    /// orr_assets puts a scene in a playlist by its tags; a test filter can name one.
    pub tags: Vec<String>,
    /// Pixels; the camera's film back has the same aspect.
    pub extent: [u32; 2],
    pub oracle: Oracle,
    pub regions: BTreeMap<String, Region>,
    pub gates: Gates,
    /// Each of reference mode's means takes these frames at least, whatever the run's budget; 0
    /// without one.
    pub min_frames: u32,
    pub shot: Option<Shot>,
    /// The mesh primvar of uv set 1, which MaterialX nodes read at `index` 1; without it meshes
    /// carry one uv set.
    pub uv1: Option<String>,
}

/// What a scene's reference mode is judged against.
#[derive(Clone, Copy, Debug)]
pub enum Oracle {
    /// The renders the playlist lists with it.
    Rendered,
    /// The radiance every pixel reads, in cd/m2.
    Furnace(f64),
}

/// The header as written.
#[derive(Deserialize)]
struct RawHeader {
    id: String,
    tags: Vec<String>,
    extent: [u32; 2],
    furnace: Option<f64>,
    shot: Option<Shot>,
    #[serde(default)]
    regions: BTreeMap<String, RawRegion>,
    #[serde(default)]
    gates: Gates,
    #[serde(default)]
    min_frames: u32,
    uv1: Option<String>,
}

#[derive(Deserialize)]
struct RawRegion {
    rect: [u32; 4],
    expect: Vec<f64>,
    white: Option<f64>,
}

impl TryFrom<RawHeader> for Header {
    type Error = String;

    fn try_from(raw: RawHeader) -> Result<Self, String> {
        let [w, h] = raw.extent;
        if w == 0 || h == 0 {
            return Err(format!("extent {w}x{h} is empty"));
        }
        let oracle = match raw.furnace {
            None => Oracle::Rendered,
            Some(f) if f > f64::from(f32::EPSILON) && f <= f64::from(f32::MAX) => {
                Oracle::Furnace(f)
            }
            Some(f) => return Err(format!("furnace radiance {f} isn't a positive f32")),
        };
        if raw.shot.is_some() {
            if !matches!(oracle, Oracle::Rendered) {
                return Err("a shot is judged against renders of its states, not a furnace".into());
            }
            if !raw.regions.is_empty()
                || raw.gates.reference.is_some()
                || raw.gates.real_time.is_some()
                || raw.min_frames > 0
            {
                return Err(
                    "a shot is judged by its shot dictionary, not regions, mode gates or min_frames"
                        .into(),
                );
            }
        }
        let mut regions = BTreeMap::new();
        for (name, r) in raw.regions {
            let [x0, y0, x1, y1] = r.rect;
            if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h {
                return Err(format!(
                    "region {name} has rect {:?}, which is empty or leaves the {w}x{h} image",
                    r.rect
                ));
            }
            let expect = match r.expect.as_slice() {
                [v] => [*v; 3],
                [red, green, blue] => [*red, *green, *blue],
                _ => return Err(format!("region {name}'s expect needs one value or three")),
            };
            if !expect.iter().all(|v| v.is_finite()) {
                return Err(format!("region {name}'s expect {expect:?} isn't finite"));
            }
            if let Some(w) = r.white
                && !(w.is_finite() && w > 0.0)
            {
                return Err(format!("region {name}'s white {w} isn't positive"));
            }
            regions.insert(
                name,
                Region {
                    rect: r.rect,
                    expect,
                    white: r.white,
                },
            );
        }
        for (mode, o) in [
            ("reference", &raw.gates.reference),
            ("real_time", &raw.gates.real_time),
        ] {
            let Some(o) = o else { continue };
            if o.reason.trim().is_empty() {
                return Err(format!("the {mode} gates override needs a reason"));
            }
            for (field, t) in [
                ("flip_p99", o.flip_p99),
                ("region_tolerance", o.region_tolerance),
                ("delta_e", o.delta_e),
            ] {
                // A NaN threshold would pass every comparison.
                if let Some(t) = t
                    && !(t.is_finite() && t > 0.0)
                {
                    return Err(format!("{mode} {field} {t} isn't positive"));
                }
            }
        }
        Ok(Self {
            id: raw.id,
            tags: raw.tags,
            extent: raw.extent,
            oracle,
            regions,
            gates: raw.gates,
            min_frames: raw.min_frames,
            shot: raw.shot,
            uv1: raw.uv1,
        })
    }
}

/// A rectangle of the image with a closed-form mean, in pixels from the top left, half-open.
#[derive(Clone, Debug)]
pub struct Region {
    pub rect: [u32; 4],
    /// cd/m2 in linear Rec.709, the rendering space USD assumes; written as one value for every
    /// channel, or three.
    pub expect: [f64; 3],
    /// A color's white in cd/m2, which makes the region a CIE76 gate.
    pub white: Option<f64>,
}

/// Overrides of a mode's thresholds.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Gates {
    pub reference: Option<Override>,
    pub real_time: Option<Override>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Override {
    pub flip_p99: Option<f64>,
    pub region_tolerance: Option<f64>,
    pub delta_e: Option<f64>,
    /// Why the scene needs it.
    pub reason: String,
}

impl Gates {
    /// Reference mode's thresholds and real time's: orr's, for real time that depth of field blurs or
    /// not, with the scene's overrides.
    pub fn thresholds(&self, blurred: bool) -> [Thresholds; 2] {
        let apply = |defaults: Thresholds, o: &Option<Override>| match o {
            Some(o) => {
                let region_tolerance = o.region_tolerance.unwrap_or(defaults.region_tolerance);
                Thresholds {
                    flip_p99: o.flip_p99.unwrap_or(defaults.flip_p99),
                    region_tolerance,
                    // An error a tile may have, its patches may.
                    patch_tolerance: defaults.patch_tolerance.max(region_tolerance),
                    delta_e: o.delta_e.unwrap_or(defaults.delta_e),
                }
            }
            None => defaults,
        };
        [
            apply(REFERENCE, &self.reference),
            apply(if blurred { BLURRED } else { REAL_TIME }, &self.real_time),
        ]
    }
}

/// A scene: its header and where its files are.
#[derive(Clone, Debug)]
pub struct Scene {
    /// The playlist's name for it, such as `lights/rect`.
    pub path: String,
    /// The stage.
    pub file: PathBuf,
    /// Its renders, in replica order.
    pub replicas: Vec<PathBuf>,
    /// The record the script that rendered them keeps.
    pub sidecar: Option<PathBuf>,
    /// The root layer's `doc` metadata, if any.
    pub doc: Option<String>,
    pub header: Header,
}

impl Scene {
    /// The test name: the scene's id and path, so a filter can name either.
    pub fn name(&self) -> String {
        format!("{} {}", self.header.id, self.path)
    }

    /// Whether test-name filter `f` picks the scene: a substring of its name or one of its
    /// tags.
    pub fn picked_by(&self, f: &str, exact: bool) -> bool {
        if exact {
            self.name() == f
        } else {
            self.name().contains(f) || self.header.tags.iter().any(|t| t == f)
        }
    }

    /// Playlist entry `entry`, its paths relative to `root`.
    fn load(entry: &Entry, root: &Path) -> Result<Self, String> {
        let file = root.join(&entry.stage);
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
        let layer = openusd::sdf::Layer::open(file.to_string_lossy()).map_err(|e| fail(&e))?;
        let data = layer
            .data()
            .try_field(&openusd::sdf::Path::abs_root(), "customLayerData")
            .map_err(|e| fail(&e))?
            .ok_or_else(|| fail(&"its header has no customLayerData"))?;
        let json = serde_json::to_value(&*data).map_err(|e| fail(&e))?;
        let orr = json
            .get("orr")
            .ok_or_else(|| fail(&"its header has no orr dictionary"))?;
        let header: Header = serde_json::from_value(orr.clone()).map_err(|e| fail(&e))?;
        let rate = layer.time_codes_per_second();
        if header.shot.is_some() && rate != super::shot::RATE {
            return Err(fail(&format!(
                "a shot's stage runs at {} time codes a second, and this one at {rate}",
                super::shot::RATE
            )));
        }
        let doc = layer
            .data()
            .try_field(&openusd::sdf::Path::abs_root(), "documentation")
            .map_err(|e| fail(&e))?
            .and_then(|v| serde_json::to_value(&*v).ok())
            .and_then(|v| v.as_str().map(|s| s.trim().to_owned()))
            .filter(|s| !s.is_empty());
        Ok(Self {
            path: entry.name.clone(),
            replicas: entry.replicas.iter().map(|r| root.join(r)).collect(),
            sidecar: entry.sidecar.as_ref().map(|s| root.join(s)),
            file,
            doc,
            header,
        })
    }
}

/// A scene whose header fails to load, by its name.
#[derive(Clone, Debug)]
pub struct Broken {
    pub path: String,
    pub error: String,
}

/// Scenes, and those whose header fails to load.
pub type Loaded = (Vec<Scene>, Vec<Broken>);

/// The scenes of `playlist`, its paths relative to `root`, with those whose header fails to load.
pub fn load(playlist: &Playlist, root: &Path) -> Loaded {
    let (mut scenes, mut broken) = (Vec::new(), Vec::new());
    for entry in &playlist.scenes {
        match Scene::load(entry, root) {
            Ok(s) => scenes.push(s),
            Err(error) => broken.push(Broken {
                path: entry.name.clone(),
                error,
            }),
        }
    }
    (scenes, broken)
}
