//! A scene: a `.usda` under `scenes/` whose root layer's header holds an `orr` dictionary in its
//! `customLayerData`, which says how to render and judge it.
//!
//! ```usda
//! customLayerData = {
//!     dictionary orr = {
//!         string id = "S05"
//!         string[] tags = ["quick", "lights"]
//!         int[] extent = [256, 256]
//!         dictionary karma = { int spp = 16384  int replicas = 2 }
//!         dictionary regions = {
//!             dictionary near = { int[] rect = [124, 182, 132, 190]  double[] expect = [0.44] }
//!         }
//!         dictionary gates = {
//!             dictionary real_time = { double flip_p99 = 0.2  string reason = "..." }
//!         }
//!     }
//! }
//! ```
//!
//! The oracle is `karma`, whose renders are the scene's references, or `furnace`, the radiance
//! every pixel reads. `regions` are closed forms: an `expect` of one value for every channel or
//! three in linear Rec.709. `gates` overrides a mode's thresholds, with the reason. Keys orr
//! doesn't read are left to orr_assets.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::gates::{REAL_TIME, REFERENCE, Thresholds};

/// The `orr` dictionary of a scene's header.
#[derive(Clone, Debug, Deserialize)]
#[serde(try_from = "RawHeader")]
pub struct Header {
    /// The design's scene id, such as `S05`, which several scenes may share.
    pub id: String,
    /// `quick` puts the scene in the quick run; every scene is in the complete one.
    pub tags: Vec<String>,
    /// Pixels; the camera's film back has the same aspect.
    pub extent: [u32; 2],
    pub oracle: Oracle,
    pub regions: BTreeMap<String, Region>,
    pub gates: Gates,
}

/// What a scene's reference mode is judged against.
#[derive(Clone, Copy, Debug)]
pub enum Oracle {
    /// The Karma renders in `<name>.ref/`.
    Karma,
    /// The radiance every pixel reads, in cd/m2.
    Furnace(f64),
}

/// The header as written, with its oracle as two keys of which one is present.
#[derive(Deserialize)]
struct RawHeader {
    id: String,
    tags: Vec<String>,
    extent: [u32; 2],
    karma: Option<serde::de::IgnoredAny>,
    furnace: Option<f64>,
    #[serde(default)]
    regions: BTreeMap<String, RawRegion>,
    #[serde(default)]
    gates: Gates,
}

#[derive(Deserialize)]
struct RawRegion {
    rect: [u32; 4],
    expect: Vec<f64>,
}

impl TryFrom<RawHeader> for Header {
    type Error = String;

    fn try_from(h: RawHeader) -> Result<Self, String> {
        let oracle = match (h.karma, h.furnace) {
            (Some(_), None) => Oracle::Karma,
            (None, Some(f)) if f > f64::from(f32::EPSILON) && f <= f64::from(f32::MAX) => {
                Oracle::Furnace(f)
            }
            (None, Some(f)) => return Err(format!("furnace radiance {f} isn't a positive f32")),
            _ => return Err("the header needs one oracle: karma or furnace".into()),
        };
        let regions = h
            .regions
            .into_iter()
            .map(|(name, r)| {
                let expect = match r.expect.as_slice() {
                    [v] => [*v; 3],
                    [r, g, b] => [*r, *g, *b],
                    _ => return Err(format!("region {name}'s expect needs one value or three")),
                };
                Ok((
                    name,
                    Region {
                        rect: r.rect,
                        expect,
                    },
                ))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            id: h.id,
            tags: h.tags,
            extent: h.extent,
            oracle,
            regions,
            gates: h.gates,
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
    /// Why the scene needs it.
    pub reason: String,
}

impl Gates {
    /// Reference mode's thresholds and real time's: orr's, with the scene's overrides.
    pub fn thresholds(&self) -> [Thresholds; 2] {
        let apply = |defaults: Thresholds, o: &Option<Override>| match o {
            Some(o) => Thresholds {
                flip_p99: o.flip_p99.unwrap_or(defaults.flip_p99),
                region_tolerance: o.region_tolerance.unwrap_or(defaults.region_tolerance),
            },
            None => defaults,
        };
        [
            apply(REFERENCE, &self.reference),
            apply(REAL_TIME, &self.real_time),
        ]
    }
}

/// A scene: its header and where its stage is.
#[derive(Clone, Debug)]
pub struct Scene {
    /// Its path under `scenes/`, without the extension, such as `lights/rect`.
    pub path: String,
    /// The stage.
    pub file: PathBuf,
    pub header: Header,
}

impl Scene {
    /// The test name: the scene's id and path, so a filter can name either.
    pub fn name(&self) -> String {
        format!("{} {}", self.header.id, self.path)
    }

    /// The directory of the scene's reference renders: `<name>.ref` beside the stage.
    pub fn reference_dir(&self) -> PathBuf {
        self.file.with_extension("ref")
    }

    pub fn quick(&self) -> bool {
        self.header.tags.iter().any(|t| t == "quick")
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

    /// The scene at `file`, `path` under `scenes/`; `None` when its header has no `orr`.
    fn load(path: String, file: PathBuf) -> Result<Option<Self>, String> {
        let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", file.display());
        let layer = openusd::sdf::Layer::open(file.to_string_lossy()).map_err(|e| fail(&e))?;
        let data = layer
            .data()
            .try_field(&openusd::sdf::Path::abs_root(), "customLayerData")
            .map_err(|e| fail(&e))?;
        let Some(data) = data else {
            return Ok(None);
        };
        let json = serde_json::to_value(&*data).map_err(|e| fail(&e))?;
        let Some(orr) = json.get("orr") else {
            return Ok(None);
        };
        let header: Header = serde_json::from_value(orr.clone()).map_err(|e| fail(&e))?;
        let scene = Self { path, file, header };
        scene
            .check()
            .map_err(|e| format!("{}: {e}", scene.file.display()))?;
        Ok(Some(scene))
    }

    /// What a header can say wrong that its parse doesn't catch.
    fn check(&self) -> Result<(), String> {
        let header = &self.header;
        let [w, h] = header.extent;
        if w == 0 || h == 0 {
            return Err(format!("extent {w}x{h} is empty"));
        }
        for (name, r) in &header.regions {
            let [x0, y0, x1, y1] = r.rect;
            if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h {
                return Err(format!(
                    "region {name} has rect {:?}, which is empty or leaves the {w}x{h} image",
                    r.rect
                ));
            }
            if !r.expect.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "region {name}'s expect {:?} isn't finite",
                    r.expect
                ));
            }
        }
        for (mode, o) in [
            ("reference", &header.gates.reference),
            ("real_time", &header.gates.real_time),
        ] {
            let Some(o) = o else { continue };
            if o.reason.trim().is_empty() {
                return Err(format!("the {mode} gates override needs a reason"));
            }
            for (field, t) in [
                ("flip_p99", o.flip_p99),
                ("region_tolerance", o.region_tolerance),
            ] {
                // A NaN threshold would pass every comparison.
                if let Some(t) = t
                    && !(t.is_finite() && t > 0.0)
                {
                    return Err(format!("{mode} {field} {t} isn't positive"));
                }
            }
        }
        Ok(())
    }
}

/// A stage under `scenes/` whose header fails to load, by its path there.
#[derive(Clone, Debug)]
pub struct Broken {
    pub path: String,
    pub error: String,
}

/// Scenes, and the stages whose header fails to load.
pub type Loaded = (Vec<Scene>, Vec<Broken>);

/// Every scene under `root/scenes/`: each `.usda` there whose header holds `orr`, named by its
/// path below `scenes/`, sorted, with the stages whose header fails to load.
pub fn scenes_in(root: &Path) -> Result<Loaded, String> {
    let base = root.join("scenes");
    let mut files = Vec::new();
    let mut dirs = vec![base.clone()];
    while let Some(dir) = dirs.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
            if path.is_dir() {
                // A scene's references are no scenes.
                if path.extension().is_none_or(|e| e != "ref") {
                    dirs.push(path);
                }
            } else if path.extension().is_some_and(|e| e == "usda") {
                files.push(path);
            }
        }
    }
    files.sort();
    let (mut scenes, mut broken) = (Vec::new(), Vec::new());
    for file in files {
        let path = file
            .with_extension("")
            .strip_prefix(&base)
            .expect("found under the base")
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        match Scene::load(path.clone(), file) {
            Ok(Some(s)) => scenes.push(s),
            Ok(None) => {}
            Err(error) => broken.push(Broken { path, error }),
        }
    }
    Ok((scenes, broken))
}
