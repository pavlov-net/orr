//! A scene's oracle renders: the replicas and sidecar its playlist lists.

use std::collections::BTreeSet;

use serde::Deserialize;

use super::image::Image;
use super::scene::Scene;

/// What the oracle script records beside its renders. Fields this harness doesn't read are
/// left to the record.
#[derive(Debug, Deserialize)]
pub struct Sidecar {
    /// The renderer's name, for the report.
    pub renderer: Option<String>,
    /// One per replica, in replica order; a shot's states each take them all.
    pub seeds: Vec<u64>,
    /// A shot's states, in the order of their replicas.
    #[serde(default)]
    pub states: Vec<SidecarState>,
}

#[derive(Debug, Deserialize)]
pub struct SidecarState {
    /// The shot's frame it renders.
    pub frame: u32,
}

/// A scene's oracle replicas, in Rec.2020: a shot's state after state.
pub struct Reference {
    /// The renderer that made them, as its sidecar names it.
    pub renderer: Option<String>,
    pub replicas: Vec<Image>,
    /// A shot's states' frames, each holding as many of the replicas as there are seeds.
    pub states: Vec<u32>,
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
        // A still scene's replicas are a file each; a shot's are the parts of one, in state
        // order, named `f<frame>.<k>`.
        let mut parts = Vec::new();
        for p in paths {
            let read = Image::read_exr_parts(p).map_err(broken)?;
            if scene.header.shot.is_none() && read.len() != 1 {
                return Err(broken(format!(
                    "{} has {} parts, not 1",
                    p.display(),
                    read.len()
                )));
            }
            parts.extend(read);
        }
        let extent = scene.header.extent;
        // The mean's noise comes from two equal halves, the even replicas and the odd.
        let (seeds, states) = (sidecar.seeds.len(), sidecar.states.len().max(1));
        if seeds < 2 || !seeds.is_multiple_of(2) || seeds * states != parts.len() {
            return Err(broken(format!(
                "{} lists {seeds} seeds for {states} states and {} replicas; the noise needs \
                 an even count of seeds, two at least, for each state",
                file.display(),
                parts.len()
            )));
        }
        let frames: Vec<u32> = sidecar.states.iter().map(|s| s.frame).collect();
        if scene.header.shot.is_some() {
            let want = frames
                .iter()
                .flat_map(|f| (0..seeds).map(move |k| format!("f{f}.{k}")));
            if let Some((i, (name, want))) = parts
                .iter()
                .map(|(name, _)| name)
                .zip(want)
                .enumerate()
                .find(|(_, (name, want))| **name != *want)
            {
                return Err(broken(format!(
                    "replica {i} is part {name:?}, not {want:?}"
                )));
            }
        }
        let replicas: Vec<Image> = parts.into_iter().map(|(_, image)| image).collect();
        let listed = scene.header.shot.as_ref().map(|s| &s.references);
        if listed.is_some_and(|l| *l != frames) || (listed.is_none() && !frames.is_empty()) {
            return Err(broken(format!(
                "{} has states at frames {frames:?}, the header {listed:?}",
                file.display()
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
        Ok(Self {
            renderer: sidecar.renderer,
            replicas,
            states: frames,
        })
    }

    /// The replicas' mean.
    pub fn mean(&self) -> Image {
        Image::mean(&self.replicas.iter().collect::<Vec<_>>())
    }

    /// Each state's halves: the means of its even replicas and its odd.
    pub fn state_halves(&self) -> Vec<[Image; 2]> {
        let n = self.replicas.len() / self.states.len().max(1);
        self.replicas
            .chunks_exact(n)
            .map(|state| {
                let half = |k| {
                    let r: Vec<&Image> = state.iter().skip(k).step_by(2).collect();
                    Image::mean(&r)
                };
                [half(0), half(1)]
            })
            .collect()
    }
}
