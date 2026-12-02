//! A scene's oracle renders: the replicas and sidecar its playlist lists.

use std::collections::BTreeSet;

use serde::Deserialize;

use super::image::Image;
use super::scene::Scene;

/// What the oracle script records beside its renders. Fields this harness doesn't read are
/// left to the record.
#[derive(Debug, Deserialize)]
pub struct Sidecar {
    /// One per replica, in replica order.
    pub seeds: Vec<u64>,
}

/// A scene's oracle replicas, in Rec.2020.
pub struct Reference {
    pub replicas: Vec<Image>,
}

/// Why a scene's reference can't be used.
pub enum Missing {
    /// Its playlist lists no renders.
    Absent,
    /// It is there but broken.
    Broken(String),
}

impl Reference {
    pub fn load(scene: &Scene) -> Result<Self, Missing> {
        let (file, paths) = match (&scene.sidecar, scene.replicas.as_slice()) {
            (None, []) => return Err(Missing::Absent),
            (Some(file), paths) if !paths.is_empty() => (file, paths),
            _ => {
                return Err(Missing::Broken(
                    "the playlist lists replicas without a sidecar, or a sidecar alone".into(),
                ));
            }
        };
        let broken = Missing::Broken;
        let text = std::fs::read_to_string(file)
            .map_err(|e| broken(format!("{}: {e}", file.display())))?;
        let sidecar: Sidecar =
            serde_json::from_str(&text).map_err(|e| broken(format!("{}: {e}", file.display())))?;
        let replicas = paths
            .iter()
            .map(|p| Image::read_exr(p))
            .collect::<Result<Vec<_>, _>>()
            .map_err(broken)?;
        let extent = scene.header.extent;
        // The mean's noise comes from two equal halves, the even replicas and the odd.
        if replicas.len() < 2 || replicas.len() % 2 != 0 {
            return Err(broken(format!(
                "the playlist lists {} replicas with {}; the noise needs an even count, two at \
                 least",
                replicas.len(),
                file.display()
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
        let seeds: BTreeSet<_> = sidecar.seeds.iter().collect();
        if seeds.len() != sidecar.seeds.len() {
            return Err(broken(format!("{} repeats a seed", file.display())));
        }
        for (i, r) in replicas.iter().enumerate() {
            if r.size != extent {
                return Err(broken(format!(
                    "replica {i} is {:?}, the header's extent {extent:?}",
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
