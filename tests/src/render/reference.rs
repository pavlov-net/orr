//! A scene's oracle renders: the replicas and sidecar in `<name>.ref/` beside its stage.

use serde::Deserialize;

use super::image::Image;
use super::scene::Scene;

/// What the oracle script records beside its renders. Fields this harness doesn't read are
/// left to the record.
#[derive(Clone, Debug, Deserialize)]
pub struct Sidecar {
    /// One per replica, in replica order.
    pub seeds: Vec<u64>,
}

/// A scene's oracle replicas, `0.exr`, `1.exr` and on, in Rec.2020.
pub struct Reference {
    pub replicas: Vec<Image>,
}

/// Why a scene's reference can't be used.
pub enum Missing {
    /// It has no `.ref` directory.
    Absent,
    /// It is there but broken.
    Broken(String),
}

impl Reference {
    pub fn load(scene: &Scene) -> Result<Self, Missing> {
        let dir = scene.reference_dir();
        if !dir.is_dir() {
            return Err(Missing::Absent);
        }
        let broken = |e: String| Missing::Broken(e);
        let file = dir.join("sidecar.json");
        let text = std::fs::read_to_string(&file)
            .map_err(|e| broken(format!("{}: {e}", file.display())))?;
        let sidecar: Sidecar =
            serde_json::from_str(&text).map_err(|e| broken(format!("{}: {e}", file.display())))?;
        let mut replicas = Vec::new();
        loop {
            let path = dir.join(format!("{}.exr", replicas.len()));
            if !path.exists() {
                break;
            }
            replicas.push(Image::read_exr(&path).map_err(broken)?);
        }
        let extent = scene.header.extent;
        // The mean's noise comes from two equal halves, the even replicas and the odd.
        if replicas.len() < 2 || replicas.len() % 2 != 0 {
            return Err(broken(format!(
                "{} has {} replicas; its noise needs an even count, two at least",
                dir.display(),
                replicas.len()
            )));
        }
        if sidecar.seeds.len() != replicas.len() {
            return Err(broken(format!(
                "{} lists {} seeds for {} replicas",
                file.display(),
                sidecar.seeds.len(),
                replicas.len()
            )));
        }
        let mut seeds = sidecar.seeds.clone();
        seeds.sort_unstable();
        seeds.dedup();
        if seeds.len() != sidecar.seeds.len() {
            return Err(broken(format!("{} repeats a seed", file.display())));
        }
        for (i, r) in replicas.iter().enumerate() {
            if r.size != extent {
                return Err(broken(format!(
                    "replica {i} is {:?}, the manifest's extent {extent:?}",
                    r.size
                )));
            }
            if !r.finite() {
                return Err(broken(format!("replica {i} has a pixel that isn't finite")));
            }
        }
        Ok(Self { replicas })
    }

    /// The replicas' mean.
    pub fn mean(&self) -> Image {
        Image::mean(&self.replicas.iter().collect::<Vec<_>>())
    }
}
