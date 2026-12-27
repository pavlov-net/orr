//! What the pack's configuration, `nvidia_forest.nvforest`, says: JSON, whose paths are relative
//! to the pack's directory.

use std::path::{Path, PathBuf};

use orr::math::Vec3;
use orr_examples::fly::Camera;
use serde_json::Value;

use crate::cover::{Kind, Mask};
use crate::plants::Size;

/// Plants per hectare at most, by [`Size`], where the configuration names none.
const PLANTS_PER_HECTARE: [f64; 4] = [40_000.0, 3000.0, 1500.0, 500.0];

/// The file that sorts the plants by [`Size`], in their directory.
pub(crate) const SIZES: &str = "plant_categorization.json";

pub(crate) struct Config {
    /// The pack's directory.
    pub(crate) dir: PathBuf,
    pub(crate) camera: Camera,
    pub(crate) near: f32,
    /// Hours, local solar time.
    time: f64,
    /// Of the year, from 1.
    day: f64,
    /// m/s
    pub(crate) wind: f32,
    /// The specular roughness of leaves, which the sample takes from the configuration and not
    /// from their maps, 0.15 at least.
    pub(crate) leaf_roughness: f32,
    /// m, the terrain's edge along x and z.
    pub(crate) size: f64,
    /// Heights, m, from an origin of their own.
    pub(crate) heights: PathBuf,
    pub(crate) albedo: PathBuf,
    /// Attribute masks and what each of their channels marks.
    pub(crate) attributes: Vec<(PathBuf, [Option<Mask>; 3])>,
    /// Where high, medium and low vegetation grows, and how densely.
    pub(crate) densities: [PathBuf; 3],
    /// By [`Size`].
    pub(crate) plants_per_hectare: [f64; 4],
    /// The directory of the plants, a species to a directory.
    pub(crate) biome: PathBuf,
    /// The plants, by [`Size`].
    pub(crate) plants: [Vec<PathBuf>; 4],
    /// The directory of the props.
    pub(crate) scatter_dir: PathBuf,
    /// The props that lie on each kind of ground.
    pub(crate) scatter: Vec<(Kind, Vec<Scattered>)>,
    /// m, how far from the camera the foliage among the props reaches at most.
    pub(crate) scatter_radius: f64,
}

/// A prop of the scatter manifest.
pub(crate) struct Scattered {
    pub(crate) path: PathBuf,
    pub(crate) weight: f64,
    pub(crate) scale: f64,
    pub(crate) foliage: bool,
    /// Stands on cliffs alone.
    pub(crate) cliff: bool,
    /// Lies on wet ground alone.
    pub(crate) wet: bool,
}

fn json(path: &Path) -> Value {
    let text = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn number(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap_or_else(|| panic!("no number {key}"))
}

/// `base` joined with `v`'s path, which may be written with backslashes.
fn path(base: &Path, v: &Value) -> PathBuf {
    let text = v.as_str().unwrap_or_else(|| panic!("no path in {v}"));
    base.join(text.replace('\\', "/"))
}

fn vec3(v: &Value) -> Vec3 {
    let c = |i: usize| v[i].as_f64().expect("a vector") as f32;
    Vec3::new(c(0), c(1), c(2))
}

impl Config {
    pub(crate) fn read(dir: &Path) -> Self {
        let c = json(&dir.join("nvidia_forest.nvforest"));
        let (camera, sky) = (&c["camera"], &c["environment"]);
        let maps = &c["terrain"]["geometry"]["maps"];
        let size = number(&c["terrain"]["geometry"], "terrainsizex");
        assert_eq!(maps["height"]["format"], "exr", "the height map's format");
        assert_eq!(
            size,
            number(&c["terrain"]["geometry"], "terrainsizey"),
            "the terrain is square"
        );
        let attributes = maps["attributes"].as_array().expect("attribute maps");
        let attributes = attributes.iter().map(|a| {
            let marks = ["r", "g", "b"].map(|c| a["channels"][c].as_str().map(Mask::named));
            (path(dir, &a["file"]), marks)
        });

        let biome = path(dir, &c["biome"]);
        let sizes = &json(&biome.join(SIZES))["plant_categories"];
        let plants = Size::ALL.map(|s| {
            let files = sizes[s.name()].as_array().expect("a plant category");
            files.iter().map(|f| path(&biome, f)).collect()
        });
        let per_hectare = Size::ALL.map(|s| {
            c[s.per_hectare()]
                .as_f64()
                .unwrap_or(PLANTS_PER_HECTARE[s as usize])
        });

        let scatter_dir = path(dir, &c["scatter"]);
        let manifest = json(&scatter_dir.join("scatter_manifest.json"));
        let mut scatter = Vec::new();
        for (kind, set) in manifest.as_object().expect("the scatter manifest") {
            assert_eq!(number(set, "densityMultiplier"), 1.0, "{kind}'s density");
            let mut entries = Vec::new();
            for (variant, list) in set["variants"].as_object().expect("scatter variants") {
                for e in list.as_array().expect("scattered models") {
                    entries.push(Scattered {
                        path: path(&scatter_dir, &e["path"]),
                        weight: number(e, "weight"),
                        scale: e["scale"].as_f64().unwrap_or(1.0),
                        foliage: e["foliage"] == true,
                        cliff: e["cliff"] == true,
                        wet: match variant.as_str() {
                            "default" => false,
                            "wet" => true,
                            v => panic!("{kind}'s scatter variant {v}"),
                        },
                    });
                }
            }
            scatter.push((Kind::named(kind), entries));
        }

        Self {
            dir: dir.to_owned(),
            camera: Camera::looking(
                "config",
                vec3(&camera["eye"]),
                vec3(&camera["ctr"]),
                number(camera, "fov") as f32,
            ),
            near: camera["clip"][0].as_f64().expect("the near plane") as f32,
            time: number(sky, "timeOfDay"),
            day: number(sky, "dayOfYear"),
            wind: number(&c["animation"], "windStrength") as f32,
            leaf_roughness: (1.0 - number(&c["rendering"], "leafSpecularity") as f32).max(0.15),
            size,
            heights: path(dir, &maps["height"]["file"]),
            albedo: path(dir, &maps["albedo"]),
            attributes: attributes.collect(),
            densities: ["high", "medium", "low"]
                .map(|v| path(dir, &maps[format!("{v}VegetationDensityMap")])),
            plants_per_hectare: per_hectare,
            biome,
            plants,
            scatter_dir,
            scatter,
            scatter_radius: number(&c, "scatterRadius"),
        }
    }

    /// Toward the sun at the configured hour, at 45 degrees north with north along +z and east
    /// along +x, by the FAO's fit of the declination over the year, as the sample places it.
    pub(crate) fn toward_sun(&self) -> Vec3 {
        let latitude = 45f64.to_radians();
        let year = std::f64::consts::TAU * (self.day - 1.0) / 365.0;
        let declination = 0.409 * (year - 1.39).sin();
        let hour = (self.time - 12.0) / 12.0 * std::f64::consts::PI;
        let up =
            latitude.sin() * declination.sin() + latitude.cos() * declination.cos() * hour.cos();
        let north = (declination.sin() - latitude.sin() * up) / latitude.cos();
        let east = -declination.cos() * hour.sin();
        Vec3::new(east as f32, up as f32, north as f32)
    }
}
