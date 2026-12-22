//! Plant families: foliage models of one archive whose copies place the same source geometry,
//! baked together as van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage"
//! (HPG 2026) §7 optimizes the "families of plant models" that reference common meshes, after
//! NVIDIA's sample (`plant_lod_bake.cpp`: `groupPlantsBySharedGeometry`, `createInstancesLods`;
//! vk_forest_ray_tracing, Apache 2.0). A source geometry the family shares is one shape, its
//! levels shrunk by the largest scale any copy of it takes; the family's cards models take one
//! LOD 1 error, the one whose levels make the bytes of every model of the family least, and price
//! and simplify a shared source for every copy of it in the family.

use std::sync::{Arc, Mutex, OnceLock};

use crate::MeshSettings;
use crate::mesh::{Prepared, Rig};

/// What of a foliage mesh's settings cooks the source geometry its copies place, which the
/// models sharing it agree on: all but the planting and the plant's own stiffness.
pub(crate) fn settings(s: &MeshSettings) -> String {
    let mut s = s.clone();
    if let Some(f) = &mut s.foliage {
        f.density = None;
        f.size = Default::default();
        f.branch_rigidity = None;
        f.leaf_rigidity = None;
    }
    format!("{s:?}")
}

/// A model of a family whose cards models search their error together.
pub(crate) struct Member {
    pub(crate) mesh: Arc<Prepared>,
    /// Foliage settings with a density.
    pub(crate) settings: MeshSettings,
    pub(crate) rig: Option<Rig>,
}

/// A family's search for its cards models' error, run once by whichever of their cooks comes
/// first, which then lets its models go.
pub(crate) struct Solve {
    members: Mutex<Vec<Member>>,
    error: OnceLock<Result<f64, String>>,
}

impl Solve {
    pub(crate) fn new(members: Vec<Member>) -> Self {
        Self {
            members: Mutex::new(members),
            error: OnceLock::new(),
        }
    }

    /// The family's error ([`super::family_error`]).
    pub(crate) fn error(&self) -> Result<f64, String> {
        self.error
            .get_or_init(|| {
                // Held through the search, so that one that panics fails the others.
                let mut members = self.members.lock().expect("no search panicked");
                let error = super::family_error(&members);
                members.clear();
                error
            })
            .clone()
    }
}
