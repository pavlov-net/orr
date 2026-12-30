//! Shots of [`region`](crate::region)s by name: `shots/NAME.json` is what a shot changes of its
//! region, as a JSON merge patch (RFC 7396) of the region's file, and how it is graded and cut.
//! What every shot changes unless it says otherwise, such as the clouds, is in
//! `shots/defaults/changes.json`.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Map, Value};

/// A shot's file.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    about: String,
    /// The shot this one starts from, instead of from the defaults.
    #[serde(default)]
    like: Option<String>,
    #[serde(default)]
    region: Option<String>,
    #[serde(default)]
    grade: Option<String>,
    #[serde(default)]
    frames: Option<[u64; 2]>,
    #[serde(default)]
    fade: Option<[f64; 2]>,
    #[serde(default)]
    changes: Map<String, Value>,
}

/// A shot of a region.
pub struct Shot {
    pub name: String,
    /// What it shows.
    pub about: String,
    /// Its region's directory among the regions.
    pub region: String,
    /// The grade file it is seen through ([`GradeFile`](crate::grade::GradeFile)).
    pub grade: Option<PathBuf>,
    /// The first frame of its flight that its film shows, and the one it stops before: all of them
    /// without it.
    pub frames: Option<[u64; 2]>,
    /// How long its film fades in from black and out to it, s.
    pub fade: Option<[f64; 2]>,
    /// What it changes of the region's file.
    pub changes: Value,
    /// The files it was read from.
    pub files: Vec<PathBuf>,
}

/// The examples' folder.
fn root() -> PathBuf {
    // Bazel's CARGO_MANIFEST_DIR is relative.
    let root = test_util::dirs::workspace().unwrap_or_default();
    root.join(env!("CARGO_MANIFEST_DIR"))
}

/// Changes `value` as the merge patch `changes` says.
pub fn merge(value: &mut Value, changes: &Value) {
    let Value::Object(changes) = changes else {
        value.clone_from(changes);
        return;
    };
    if !value.is_object() {
        *value = Value::Object(Map::new());
    }
    let fields = value.as_object_mut().expect("an object");
    for (name, change) in changes {
        if change.is_null() {
            fields.remove(name);
        } else {
            merge(fields.entry(name).or_insert(Value::Null), change);
        }
    }
}

impl Shot {
    /// The shot `name`.
    pub fn read(name: &str) -> Result<Self, String> {
        Self::read_in(&root(), name)
    }

    fn read_in(root: &Path, name: &str) -> Result<Self, String> {
        let path = root.join("shots").join(format!("{name}.json"));
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let text = std::fs::read(&path).map_err(|e| at(&e))?;
        let file: File = serde_json::from_slice(&text).map_err(|e| at(&e))?;
        let base = match &file.like {
            Some(like) if like == name => return Err(at(&"it is like itself")),
            Some(like) => Some(Self::read_in(root, like)?),
            None => None,
        };
        let (mut changes, mut files);
        let (mut region, mut grade, mut frames, mut fade) = (None, None, None, None);
        if let Some(base) = base {
            (changes, files) = (base.changes, base.files);
            (region, grade) = (Some(base.region), base.grade);
            (frames, fade) = (base.frames, base.fade);
        } else {
            let path = root.join("shots/defaults/changes.json");
            let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
            let text = std::fs::read(&path).map_err(|e| at(&e))?;
            changes = serde_json::from_slice(&text).map_err(|e| at(&e))?;
            files = vec![path];
        }
        merge(&mut changes, &Value::Object(file.changes));
        files.push(path.clone());
        let named = |name: String| root.join("grades").join(format!("{name}.grade"));
        Ok(Self {
            name: name.to_owned(),
            about: file.about,
            region: file.region.or(region).ok_or_else(|| at(&"no region"))?,
            grade: file.grade.map(named).or(grade),
            frames: file.frames.or(frames),
            fade: file.fade.or(fade),
            changes,
            files,
        })
    }

    /// Whether it is a flight, not a still view.
    pub fn flies(&self) -> bool {
        self.changes.get("flight").is_some()
    }

    /// Where its region is: among the regions in the directory `ORR_REGIONS` names.
    pub fn region_dir(&self) -> Result<PathBuf, String> {
        let regions = std::env::var_os("ORR_REGIONS").ok_or_else(|| {
            format!(
                "{} is of the region {}: give its directory by --region, or the one it is in by \
                 ORR_REGIONS",
                self.name, self.region
            )
        })?;
        Ok(PathBuf::from(regions).join(&self.region))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::grade;
    use crate::region::Description;

    /// Every shot changes a region into one that reads, with something to show, through a grade that
    /// reads.
    #[test]
    fn every_shot_reads() {
        let root = root();
        let mut shots = 0;
        for file in std::fs::read_dir(root.join("shots")).expect("the shots") {
            let path = file.expect("a file").path();
            if path.extension().is_none_or(|e| e != "json") {
                continue;
            }
            let name = path.file_stem().expect("a name").to_str().expect("a name");
            let shot = Shot::read_in(&root, name).unwrap_or_else(|e| panic!("{e}"));
            let mut region = json!({
                "projection": {
                    "meridian": 0.0, "scale": 1.0, "false_east": 0.0, "false_north": 0.0
                },
                "anchor": [0.0, 0.0], "corner": [0.0, 0.0], "root": 0,
                "heights": [], "colors": [], "holes": [], "views": []
            });
            merge(&mut region, &shot.changes);
            let region: Description =
                serde_json::from_value(region).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(region.flight.is_some(), shot.flies(), "{name}");
            assert!(shot.flies() || !region.views.is_empty(), "{name}");
            if let Some(grade) = &shot.grade {
                grade::check(grade).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            shots += 1;
        }
        assert!(shots > 0);
    }
}
