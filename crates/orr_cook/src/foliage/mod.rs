//! Foliage levels of detail after van Antwerpen et al., "Real-time Path Tracing of Massive
//! Dynamic Foliage" (HPG 2026), and NVIDIA's vk_forest_ray_tracing sample (Apache 2.0).

pub(crate) mod aggregate;
pub(crate) mod bake;
mod bvh;
pub(crate) mod carded;
pub(crate) mod cards;
pub(crate) mod levels;
mod math;
pub(crate) mod motion;
pub(crate) mod simplify;

use std::sync::LazyLock;

use orr_math::DVec3;
use orr_pack::mesh::{JointMotion, JointRest, MotionLevel};
use orr_pack::skeleton::NO_PARENT;
use serde::Deserialize;

use self::carded::{CardMap, Foliage, Form};
use self::levels::{Budgets, Record, View};
use self::motion::{
    Amplitudes, Rigidity, Schedule, WIND_INFLUENCE, Weighed, amplitudes, refit, schedule, shape,
    survivors,
};
use crate::mesh::MeshData;
use crate::mesh::maps::Opacity;

/// How a model's foliage sections (alpha-tested or double-sided, dielectric ones aside)
/// simplify and stand in from afar. Simplification keeps every leaf, needle and twig whole: a
/// vertex whose collapse would cost more than [`margin`](Self::margin) of the error at which its
/// feature vanishes stays, so levels wash out bumps but never thin the canopy.
///
/// Far off, the model's cards model and then its proxy stand in. Their errors and the part
/// levels of a model whose joints sway are NVIDIA's sample's choice: those that make a field of
/// copies planted [`density`](Self::density) per square meter take the fewest bytes, at the pixel
/// budgets below on a 1080-row view with a 60° vertical field of view.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FoliageSettings {
    /// Fraction of a feature's vanishing error up to which collapses into it are free. The
    /// paper describes 95% of a vertex's threshold; NVIDIA's sample keeps 3%.
    pub margin: f32,
    /// Copies planted per square meter. With it or [`cards_error`](Self::cards_error) the model
    /// gets its far forms; without either, only its simplification keeps its foliage.
    pub density: Option<f32>,
    /// Object-space error of the cards model, meters, in place of the search by
    /// [`density`](Self::density): the mesh simplifies to it and its leaves become cards about
    /// five times its size.
    pub cards_error: Option<f32>,
    /// Pixels of geometric error a level may show.
    pub geometry_pixels: f32,
    /// Pixels of swing a part level may lose by merging joints.
    pub motion_pixels: f32,
    /// Pixels of swing copies may lose standing still, which with the proxy's error sets where
    /// an instance page's aggregate stands in for them.
    pub still_pixels: f32,
    /// The plant's size class, which sets its stiffness and how its copies group far off, as
    /// the sample's plant types do.
    pub size: FoliageSize,
    /// Stiffness of branches, 0 to 1, in place of the size class's: a stiffness halves the
    /// amplitude at most.
    pub branch_rigidity: Option<f32>,
    /// Stiffness of leaves, the joints that end a chain, likewise.
    pub leaf_rigidity: Option<f32>,
}

/// A foliage model's size class, the sample's plant type (`PlantType`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoliageSize {
    /// Grass, ferns and other cover close to the ground.
    GroundCover,
    /// Shrubs and saplings.
    Small,
    /// Small trees and large bushes; the sample animates an unknown type as this.
    #[default]
    Medium,
    /// Trees.
    Large,
}

impl FoliageSize {
    /// Leaf and branch stiffness, the sample's `getAnimationProperties`.
    fn rigidity(self) -> (f32, f32) {
        match self {
            Self::GroundCover => (0.5, 0.7),
            Self::Small => (0.3, 0.5),
            Self::Medium | Self::Large => (0.4, 0.6),
        }
    }
}

impl Default for FoliageSettings {
    fn default() -> Self {
        Self {
            margin: 0.03,
            density: None,
            cards_error: None,
            geometry_pixels: 1.0,
            motion_pixels: 4.5,
            still_pixels: 2.5,
            size: FoliageSize::Medium,
            branch_rigidity: None,
            leaf_rigidity: None,
        }
    }
}

impl FoliageSettings {
    /// Whether the model gets its cards model and proxy.
    pub(crate) fn far(&self) -> bool {
        self.density.is_some() || self.cards_error.is_some()
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        if !(self.margin > 0.0 && self.margin <= 1.0) {
            return Err(format!("foliage margin {} is not in (0, 1]", self.margin));
        }
        for (name, v) in [("density", self.density), ("cards_error", self.cards_error)] {
            if let Some(v) = v
                && !(v > 0.0 && v.is_finite())
            {
                return Err(format!("foliage {name} {v} is not positive"));
            }
        }
        for (name, v) in [
            ("geometry_pixels", self.geometry_pixels),
            ("motion_pixels", self.motion_pixels),
            ("still_pixels", self.still_pixels),
        ] {
            if !(v > 0.0 && v.is_finite()) {
                return Err(format!("foliage {name} {v} is not positive"));
            }
        }
        for (name, v) in [
            ("branch_rigidity", self.branch_rigidity),
            ("leaf_rigidity", self.leaf_rigidity),
        ] {
            if let Some(v) = v
                && !(0.0..=1.0).contains(&v)
            {
                return Err(format!("foliage {name} {v} is not in [0, 1]"));
            }
        }
        Ok(())
    }
}

/// The skeleton a foliage model's parts follow: per joint its parent and its rest position in
/// the mesh's space.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rig {
    pub(crate) parents: Vec<u16>,
    pub(crate) pivots: Vec<[f32; 3]>,
}

impl Rig {
    /// The rig of `info`, whose inverse binds take the mesh's space to each joint's. A skeleton
    /// of rigid parts starts with its still joint, at the model's origin, which stands for the
    /// root bone NVIDIA's sample puts there (`importXmlBones`): the other roots hang from it, so
    /// the whole plant sways about its origin as well as about each trunk's pivot.
    pub(crate) fn of(info: &orr_pack::skeleton::SkeletonInfo) -> Self {
        let mut parents = info.parents.clone();
        if parents.first() == Some(&NO_PARENT) {
            parents[1..]
                .iter_mut()
                .filter(|p| **p == NO_PARENT)
                .for_each(|p| *p = 0);
        }
        Self {
            parents,
            pivots: info
                .inverse_binds
                .iter()
                .map(|ib| ib.inverse().translation.to_array())
                .collect(),
        }
    }
}

/// A far form to cook: its mesh, its cards' micromaps, the error it stands in at and its parts'
/// motion.
pub(crate) struct Far {
    pub(crate) mesh: MeshData,
    pub(crate) cards: Vec<CardMap>,
    pub(crate) error: f32,
    pub(crate) motion: Motion,
}

/// The motion tables of a model whose rig sways its rigid parts
/// ([`MeshHeader::motion_levels`](orr_pack::mesh::MeshHeader::motion_levels)); empty for others.
#[derive(Default)]
pub(crate) struct Motion {
    pub(crate) levels: Vec<MotionLevel>,
    pub(crate) joints: Vec<JointMotion>,
    pub(crate) survivors: Vec<u16>,
    /// [`MeshHeader::still_arc`](orr_pack::mesh::MeshHeader::still_arc).
    pub(crate) still_arc: f32,
    pub(crate) rest: Vec<JointRest>,
    /// [`MeshHeader::deepest_joint`](orr_pack::mesh::MeshHeader::deepest_joint).
    pub(crate) deepest: u32,
    /// [`MeshHeader::aggregate_reach`](orr_pack::mesh::MeshHeader::aggregate_reach).
    pub(crate) aggregate_reach: f32,
}

/// An arc in the pack's f32, the largest for one no copy reaches.
fn arc(a: f64) -> f32 {
    a.min(f64::from(f32::MAX)) as f32
}

impl FoliageSettings {
    fn rigidity(&self) -> Rigidity {
        let (leaf, branch) = self.size.rigidity();
        Rigidity {
            branch: f64::from(self.branch_rigidity.unwrap_or(branch)),
            leaf: f64::from(self.leaf_rigidity.unwrap_or(leaf)),
        }
    }

    fn budgets(&self) -> Budgets {
        Budgets {
            view: REFERENCE_VIEW,
            geometry: f64::from(self.geometry_pixels),
            motion: f64::from(self.motion_pixels),
        }
    }
}

/// The view the pixel budgets are counted on, the sample's: 1080 rows over 60°.
const REFERENCE_VIEW: View = View {
    height: 1080.0,
    fov: std::f64::consts::FRAC_PI_3,
};

/// The far end of each joint's shaft in the skeleton a level keeps, `survivors` per joint
/// ([`motion::survivors`]), as NVIDIA's sample finds it per LOD (`computeBoneShaftEnds`): the mean
/// pivot of the kept joints whose nearest kept ancestor it is, or without any, its pivot continued
/// as far again from its nearest kept ancestor's, or without one, its pivot; zero for a joint
/// the level merges, which does not move.
fn shaft_ends(parents: &[u16], pivots: &[DVec3], survivors: &[u16]) -> Vec<DVec3> {
    let kept_parent = |j: usize| {
        let p = parents[j];
        (p != NO_PARENT).then(|| usize::from(survivors[usize::from(p)]))
    };
    let mut sum = vec![(DVec3::ZERO, 0u32); parents.len()];
    for c in 0..parents.len() {
        if usize::from(survivors[c]) == c
            && let Some(p) = kept_parent(c)
        {
            sum[p].0 += pivots[c];
            sum[p].1 += 1;
        }
    }
    (0..parents.len())
        .map(|j| match (sum[j], kept_parent(j)) {
            _ if usize::from(survivors[j]) != j => DVec3::ZERO,
            ((total, n), _) if n > 0 => total / f64::from(n),
            (_, Some(p)) => 2.0 * pivots[j] - pivots[p],
            _ => pivots[j],
        })
        .collect()
}

/// How a foliage model's parts sway and merge: its skeleton, or one still joint without one,
/// the joints' amplitudes, the merge schedule and its records.
struct Swaying<'r> {
    rig: Option<&'r Rig>,
    parents: &'r [u16],
    pivots: Vec<DVec3>,
    base: Vec<Amplitudes>,
    schedule: Schedule,
    records: Vec<Record>,
}

/// The skeleton of a model without one: a single joint that never moves.
static STILL: LazyLock<Rig> = LazyLock::new(|| Rig {
    parents: vec![NO_PARENT],
    pivots: vec![[0.0; 3]],
});

impl<'r> Swaying<'r> {
    /// The motion of `m`'s parts, which follow `rig` where `m` has rigid parts.
    fn new(m: &MeshData, settings: &FoliageSettings, rig: Option<&'r Rig>) -> Result<Self, String> {
        let rig = rig.filter(|_| m.parts.is_some());
        let r = rig.unwrap_or(&STILL);
        let pivots: Vec<DVec3> = r
            .pivots
            .iter()
            .map(|p| DVec3::from(p.map(f64::from)))
            .collect();
        let base = match rig {
            Some(r) => amplitudes(&r.parents, settings.rigidity()),
            None => vec![Amplitudes::default()],
        };
        let (elements, parts) = carded::elements(m, rig.map(|r| r.parents.len()))?;
        let schedule = schedule(&r.parents, &pivots, &elements, &base, WIND_INFLUENCE);
        let records = levels::records(parts as u32, &schedule);
        Ok(Self {
            rig,
            parents: &r.parents,
            pivots,
            base,
            schedule,
            records,
        })
    }

    /// The record of the last merge, from whose arc the proxy stands in.
    fn last(&self) -> usize {
        self.records.len() - 2
    }

    /// The tables with these levels, each `(arc, amplitudes, survivors)`, where the model sways.
    fn motion(&self, levels: impl IntoIterator<Item = (f64, Vec<Amplitudes>, Vec<u16>)>) -> Motion {
        let mut out = Motion::default();
        if self.rig.is_some() {
            for (error, a, survivors) in levels {
                out.levels.push(MotionLevel { error: arc(error) });
                let ends = shaft_ends(self.parents, &self.pivots, &survivors);
                out.joints
                    .extend(a.iter().zip(ends).map(|(a, end)| JointMotion {
                        lean: a.lean as f32,
                        sway: a.sway as f32,
                        sway_still: a.sway_still as f32,
                        end: end.as_vec3().to_array(),
                    }));
                out.survivors.extend(survivors);
            }
            out.still_arc = arc(self.schedule.frozen_arc);
        }
        if !out.survivors.is_empty() {
            let (depth, leaf) = shape(self.parents);
            out.deepest = depth.iter().copied().max().unwrap_or(0).min(255);
            out.rest = (0..self.parents.len())
                .map(|j| JointRest {
                    pivot: self.pivots[j].as_vec3().to_array(),
                    parent: self.parents[j],
                    depth: depth[j].min(255) as u8,
                    flags: if leaf[j] { JointRest::LEAF } else { 0 },
                })
                .collect();
        }
        out
    }
}

/// The motion of the source model of `m`: one level, every joint its own at its amplitudes.
pub(crate) fn motion(
    m: &MeshData,
    settings: &FoliageSettings,
    rig: Option<&Rig>,
) -> Result<Motion, String> {
    let w = Swaying::new(m, settings, rig)?;
    let own = (0..w.parents.len() as u16).collect();
    Ok(w.motion([(0.0, w.base.clone(), own)]))
}

/// `m`'s far form `form`. The cards' error and the cards model's part levels are those NVIDIA's
/// level search picks for the settings' density, unless the settings name the error; without a
/// density the cards keep every joint. A cards model of a rigged model with no part levels is
/// one the search leaves out: its source stands in until the proxy does.
pub(crate) fn far(
    m: &MeshData,
    opacity: &[Option<&Opacity>],
    form: Form,
    settings: &FoliageSettings,
    rig: Option<&Rig>,
) -> Result<Far, String> {
    let w = Swaying::new(m, settings, rig)?;
    let f = Foliage::new(m, settings.margin, w.rig.is_some())?;
    let budgets = settings.budgets();
    let record_errors: Vec<f32> = w
        .records
        .iter()
        .map(|r| budgets.motion_error(r.arc) as f32)
        .collect();
    let solve = |e: f32, density: f32| {
        let census = f.census(e, &record_errors);
        levels::solve(
            w.parents,
            &w.schedule,
            &w.records,
            &census,
            f64::from(density),
            &budgets,
        )
    };
    let (error, chosen) = match (form, settings.cards_error, settings.density) {
        (Form::Proxy, ..) => (f.proxy_error() as f32, Vec::new()),
        (Form::Cards, Some(e), None) => (e, vec![0, 1, w.last()]),
        (Form::Cards, Some(e), Some(d)) => (e, solve(e, d).records),
        (Form::Cards, None, Some(d)) => {
            let e = levels::search(f.proxy_error(), |e| solve(e as f32, d).bytes) as f32;
            (e, solve(e, d).records)
        }
        (Form::Cards, None, None) => {
            return Err("a far form needs a foliage density or cards_error".into());
        }
    };
    let whole_error = chosen.get(1).map_or(0.0, |&k| record_errors[k]);
    let (mesh, cards) = f.far(opacity, form, error, whole_error);
    let weighed = f.weighed();
    let parts: Vec<Weighed<'_>> = weighed
        .iter()
        .map(|(joint, area, points)| Weighed {
            joint: *joint,
            area: *area,
            points,
        })
        .collect();
    // A record's level: its survivors at amplitudes refit to the source's motion.
    let level = |k: usize| {
        let at = w.records[k];
        let survivors = survivors(w.parents, &w.schedule, at.merges);
        let a = match at.merges {
            0 => w.base.clone(),
            _ => refit(w.parents, &w.pivots, &w.base, &survivors, &parts),
        };
        (at.arc, a, survivors)
    };
    let motion = match form {
        Form::Cards => w.motion(chosen[1..chosen.len() - 1].iter().map(|&k| level(k))),
        // The proxy sways by its roots alone, as the sample's last level moves by bone 0.
        Form::Proxy => {
            let mut motion = w.motion([level(w.last())]);
            // The sample's groups gather medium and large plants; smaller ones stamp.
            if settings.size >= FoliageSize::Medium {
                motion.aggregate_reach = (error / settings.geometry_pixels)
                    .max(motion.still_arc / settings.still_pixels);
            }
            motion
        }
    };
    Ok(Far {
        mesh,
        cards,
        error,
        motion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_hang_from_the_still_joint() {
        use orr_math::{Affine3, Vec3};
        use orr_pack::skeleton::{SkeletonInfo, Trs};
        // The still joint, two trunks and a branch up the first.
        let at = [Vec3::ZERO, Vec3::X, -Vec3::X, Vec3::new(1.0, 2.0, 0.0)];
        let info = SkeletonInfo {
            root: Affine3::IDENTITY,
            origin: DVec3::ZERO,
            parents: vec![NO_PARENT, NO_PARENT, NO_PARENT, 1],
            rest: vec![Trs::IDENTITY; 4],
            inverse_binds: at.iter().map(|&p| Affine3::from_translation(-p)).collect(),
            names: vec![String::new(); 4],
        };
        let rig = Rig::of(&info);
        assert_eq!(rig.parents, [NO_PARENT, 0, 0, 1]);
        assert_eq!(rig.pivots, at.map(|p| p.to_array()));
        let (depth, _) = shape(&rig.parents);
        assert_eq!(depth, [0, 1, 1, 2]);
    }

    #[test]
    fn shaft_ends_follow_the_joints_a_level_keeps() {
        // A root, a branch up it with two twigs.
        let parents = [NO_PARENT, 0, 1, 1];
        let p = [
            DVec3::ZERO,
            DVec3::Y,
            DVec3::new(1.0, 2.0, 0.0),
            DVec3::new(-1.0, 2.0, 0.0),
        ];
        let all = shaft_ends(&parents, &p, &[0, 1, 2, 3]);
        assert_eq!(
            all,
            [
                p[1],
                (p[2] + p[3]) / 2.0,
                2.0 * p[2] - p[1],
                2.0 * p[3] - p[1]
            ]
        );
        // The branch merged into the root: the twigs hang off the root.
        let merged = shaft_ends(&parents, &p, &[0, 0, 2, 3]);
        assert_eq!(merged[0], (p[2] + p[3]) / 2.0);
        assert_eq!(merged[1], DVec3::ZERO);
        assert_eq!(merged[2], 2.0 * p[2] - p[0]);
    }
}
