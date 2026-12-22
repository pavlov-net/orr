//! Plant families: foliage models of one archive whose copies place the same source geometry,
//! baked together as van Antwerpen et al., "Real-time Path Tracing of Massive Dynamic Foliage"
//! (HPG 2026) §7 optimizes the "families of plant models" that reference common meshes, after
//! NVIDIA's sample (`plant_lod_bake.cpp`: `groupPlantsBySharedGeometry`, `createInstancesLods`;
//! vk_forest_ray_tracing, Apache 2.0). A source geometry the family shares is one shape, its
//! levels shrunk by the largest scale any copy of it takes; the family's cards models take one
//! LOD 1 error, the one whose levels make the bytes of every model of the family least, unless
//! their settings name it, and price and simplify a shared source for every copy of it in the
//! family, whose copies share its cards in every model or in none.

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

/// A model of a family whose cards models are chosen together.
pub(crate) struct Member {
    pub(crate) mesh: Arc<Prepared>,
    /// Foliage settings with far forms.
    pub(crate) settings: MeshSettings,
    pub(crate) rig: Option<Rig>,
}

/// What the cards models of a family take.
pub(crate) struct Choice {
    /// Their first part level error, meters.
    pub(crate) error: f64,
    /// Per model per source of its plan, whether the source's copies share its cards
    /// ([`super::carded::choose`]).
    pub(crate) shared: Vec<Vec<bool>>,
}

/// The choice for a family's cards models, made once by whichever of their cooks comes first,
/// which then lets its models go.
pub(crate) struct Solve {
    members: Mutex<Vec<Member>>,
    choice: OnceLock<Result<Choice, String>>,
}

impl Solve {
    pub(crate) fn new(members: Vec<Member>) -> Self {
        Self {
            members: Mutex::new(members),
            choice: OnceLock::new(),
        }
    }

    /// The family's choice ([`super::family_choice`]).
    pub(crate) fn choice(&self) -> Result<&Choice, String> {
        let made = self.choice.get_or_init(|| {
            // Held through the search, so that one that panics fails the others.
            let mut members = self.members.lock().expect("no search panicked");
            let choice = super::family_choice(&members);
            members.clear();
            choice
        });
        made.as_ref().map_err(Clone::clone)
    }
}
