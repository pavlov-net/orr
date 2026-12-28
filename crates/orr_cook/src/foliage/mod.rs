//! Foliage levels of detail after van Antwerpen et al., "Real-time Path Tracing of Massive
//! Dynamic Foliage" (HPG 2026), and NVIDIA's vk_forest_ray_tracing sample (Apache 2.0).

pub(crate) mod aggregate;
pub(crate) mod bake;
pub(crate) mod carded;
pub(crate) mod cards;
pub(crate) mod family;
pub(crate) mod levels;
pub(crate) mod math;
pub(crate) mod motion;
pub(crate) mod simplify;

use std::sync::LazyLock;

use orr_math::DVec3;
use orr_pack::mesh::{JointMotion, JointRest, MotionLevel};
use orr_pack::skeleton::NO_PARENT;
use serde::Deserialize;

use self::carded::{Cards, Foliage, Form, Lod};
use self::family::{Choice, Member, Solve};
use self::levels::{Budgets, Record, View};
use self::motion::{
    Amplitudes, Element, Rigidity, Schedule, WIND_INFLUENCE, amplitudes, refit, schedule, shape,
    survivors,
};
use crate::MeshSettings;
use crate::mesh::copies::Plan;
use crate::mesh::maps::Opacity;
use crate::mesh::{MeshData, Prepared};
use crate::par::prelude::*;

/// How a model's foliage sections (alpha-tested or double-sided, dielectric ones aside)
/// simplify and stand in from afar, after van Antwerpen et al., "Real-time Path Tracing of
/// Massive Dynamic Foliage" (HPG 2026). Simplification keeps every leaf, needle and twig whole
/// at every error: a contraction that does not stay [`margin`](Self::margin) below the error at
/// which the smallest feature it touches collapses is skipped, so levels wash out bumps but never
/// thin the canopy.
///
/// Far off, the model's cards model and then its proxy stand in. The cards model's error and the
/// part levels of a model whose joints sway are those that make a field of copies planted
/// [`density`](Self::density) per square meter take the fewest bytes, at the pixel budgets below
/// on a 1080-row view with a 60° vertical field of view. The cards model is the model with its
/// joints merged up to its first part level's error `ε`, its triangles simplified to
/// `ε·geometry_pixels/motion_pixels` and the chunks that pay for it replaced by cards within
/// `ε·card_pixels/motion_pixels`, so that all three show their budgets from the same distance.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FoliageSettings {
    /// How far below the squared error at which a feature collapses contractions into it stay,
    /// as a share of it: the paper's safe margin, 95%, under which they reach at most 5% of it.
    pub margin: f32,
    /// Copies of the model the scene plants per square meter, which the levels' byte estimate
    /// counts in view. With it or [`cards_error`](Self::cards_error) the model gets its far forms;
    /// without either, only its simplification keeps its foliage.
    pub density: Option<f32>,
    /// Geometric error of the cards model, meters, in place of the search by
    /// [`density`](Self::density). Without a density the cards model keeps every joint.
    pub cards_error: Option<f32>,
    /// Pixels of geometric error a level may show.
    pub geometry_pixels: f32,
    /// Pixels of swing a part level may lose by merging joints, which also sets where copies
    /// stop swaying and where an instance page's aggregate stands in for them.
    pub motion_pixels: f32,
    /// Pixels by which a card may stand off the triangles it replaces.
    pub card_pixels: f32,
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
            margin: 0.95,
            density: None,
            cards_error: None,
            geometry_pixels: 1.0,
            motion_pixels: 4.5,
            card_pixels: 4.5,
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
        if !(0.0..=1.0).contains(&self.margin) {
            return Err(format!("foliage margin {} is not in [0, 1]", self.margin));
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
            ("card_pixels", self.card_pixels),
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
        let origin = |ib: &orr_math::Affine3| ib.inverse().translation.to_array();
        Self::new(
            info.parents.clone(),
            info.inverse_binds.iter().map(origin).collect(),
        )
    }

    /// The rig of joints with these parents and rest positions, rooted as [`Self::of`] says.
    pub(crate) fn new(mut parents: Vec<u16>, pivots: Vec<[f32; 3]>) -> Self {
        if parents.first() == Some(&NO_PARENT) {
            parents[1..]
                .iter_mut()
                .filter(|p| **p == NO_PARENT)
                .for_each(|p| *p = 0);
        }
        Self { parents, pivots }
    }
}

/// A far form to cook: its mesh, its cards, the error it stands in at and its parts' motion.
pub(crate) struct Far {
    pub(crate) mesh: MeshData,
    pub(crate) cards: Cards,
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
    elements: Vec<Element>,
    schedule: Schedule,
    records: Vec<Record>,
}

/// The skeleton of a model without one: a single joint that never moves.
static STILL: LazyLock<Rig> = LazyLock::new(|| Rig {
    parents: vec![NO_PARENT],
    pivots: vec![[0.0; 3]],
});

impl<'r> Swaying<'r> {
    /// The motion of `m`'s parts as `plan` splits them, which follow `rig` where `m` has rigid
    /// parts; its source's cook instances `instanced` elements.
    fn new(
        m: &MeshData,
        plan: &Plan,
        settings: &FoliageSettings,
        rig: Option<&'r Rig>,
        instanced: usize,
    ) -> Result<Self, String> {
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
        let (elements, parts) = carded::elements(m, plan, rig.map(|r| r.parents.len()))?;
        let schedule = schedule(&r.parents, &pivots, &elements, &base, WIND_INFLUENCE);
        // The source's copies each trace its rigid parts and its instanced elements.
        let records = levels::records((parts + instanced) as u32, &schedule);
        Ok(Self {
            rig,
            parents: &r.parents,
            pivots,
            base,
            elements,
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

/// The motion of the source model of `p`: one level, every joint its own at its amplitudes; none
/// without a rig its parts follow.
pub(crate) fn motion(
    p: &Prepared,
    settings: &FoliageSettings,
    rig: Option<&Rig>,
) -> Result<Motion, String> {
    let (m, plan) = (&p.mesh, &p.plan);
    if rig.is_none() || m.parts.is_none() {
        return Ok(Motion::default());
    }
    let w = Swaying::new(m, plan, settings, rig, 0)?;
    let own = (0..w.parents.len() as u16).collect();
    Ok(w.motion([(0.0, w.base.clone(), own)]))
}

/// A foliage model ready to take its far forms: its parts' motion, and its parts and copies with
/// their contraction sequences.
struct Carding<'a> {
    w: Swaying<'a>,
    f: Foliage<'a>,
    settings: &'a FoliageSettings,
}

impl<'a> Carding<'a> {
    /// `p`, whose source cooks with settings `s`.
    fn new(p: &'a Prepared, s: &'a MeshSettings, rig: Option<&'a Rig>) -> Result<Self, String> {
        let (m, plan) = (&p.mesh, &p.plan);
        let settings = s.foliage.as_ref().expect("a far form is a foliage mesh's");
        // The source's cook instances the copies in its elements.
        let instanced = if crate::mesh::places(m, &s.lod) {
            plan.copies.len()
        } else {
            0
        };
        let w = Swaying::new(m, plan, settings, rig, instanced)?;
        let f = Foliage::new(
            m,
            plan,
            settings.margin,
            w.rig.is_some(),
            &w.elements,
            s.cluster_cards(),
        )?;
        Ok(Self { w, f, settings })
    }

    fn pixels(&self) -> [f64; 3] {
        let s = self.settings;
        [s.geometry_pixels, s.motion_pixels, s.card_pixels].map(f64::from)
    }

    /// The cards model at first part level error `e`: its triangles simplified to the geometric
    /// error and its cards within the card error that show as much as `e`'s swing (λg and λo).
    fn lod(&self, e: f64) -> Lod {
        let [geometry, motion, card] = self.pixels();
        Lod {
            geometry: (e * geometry / motion) as f32,
            bound: e * card / motion,
            pixels: card,
        }
    }

    /// The geometric error that shows as much as the proxy's cards stand off.
    fn proxy_error(&self) -> f64 {
        let [geometry, _, card] = self.pixels();
        self.f.proxy_bound() * geometry / card
    }

    /// The coarsest first part level error: at the proxy's own error one chunk is as coarse as
    /// the proxy.
    fn coarsest(&self) -> f64 {
        let [_, motion, card] = self.pixels();
        self.f.proxy_bound() * motion / card
    }

    /// The levels of the cards model `cards` for copies planted `density` per square meter.
    fn solve(&self, cards: &levels::Cards, density: f32) -> levels::Plan {
        let w = &self.w;
        levels::solve(
            w.parents,
            &w.schedule,
            &w.records,
            cards,
            self.proxy_error(),
            f64::from(density),
            &self.settings.budgets(),
        )
    }

    /// The bytes of the cards model `cards`: its levels' for the settings' density, or without
    /// one, what it holds whatever its levels.
    fn bytes(&self, cards: &levels::Cards) -> f64 {
        match self.settings.density {
            Some(d) => self.solve(cards, d).bytes,
            None => cards.bytes(),
        }
    }
}

/// What the cards models of `models`, whose settings agree on all that turns an error into a
/// [`Lod`], take: the first part level error their settings name, or the one that makes the bytes
/// of all of them least, each model's copies planted at its own density, searched as one model's
/// is from the coarsest any of them can take (the sample's `searchOptimalSmallWorldError` over
/// the family's plants); and there, whichever way makes their bytes least for each source.
fn choice(models: &[Carding<'_>]) -> Choice {
    let foliage: Vec<&Foliage<'_>> = models.iter().map(|c| &c.f).collect();
    let at = |e: f64| {
        let bytes = |i: usize, cards: &levels::Cards| models[i].bytes(cards);
        carded::choose(&foliage, &models[0].lod(e), bytes)
    };
    let error = match models[0].settings.cards_error {
        Some(e) => {
            let [geometry, motion, _] = models[0].pixels();
            f64::from(e) * motion / geometry
        }
        None => {
            let hi = models.iter().map(Carding::coarsest).fold(0.0, f64::max);
            levels::search(hi, |e| at(e).0)
        }
    };
    Choice {
        error,
        shared: at(error).1,
    }
}

/// The [`choice`] for the cards models of a family.
pub(crate) fn family_choice(members: &[Member]) -> Result<Choice, String> {
    let models: Vec<Carding<'_>> = (members.par_iter())
        .map(|m| Carding::new(&m.mesh, &m.settings, m.rig.as_ref()))
        .collect::<Result<_, String>>()?;
    Ok(choice(&models))
}

/// The far form `form` of `p`, whose source cooks with settings `s`. The cards model's error and
/// part levels are those the level search picks for the settings' density, unless the settings name
/// the error; without a density the cards keep every joint. Where the search picks no part level,
/// the proxy stands in for the cards model, which is then the proxy over again. A cards model of a
/// `family` takes the family's choice for it, by its index there.
pub(crate) fn far(
    p: &Prepared,
    opacity: &[Option<&Opacity>],
    form: Form,
    s: &MeshSettings,
    rig: Option<&Rig>,
    family: Option<(&Solve, usize)>,
) -> Result<Far, String> {
    let c = Carding::new(p, s, rig)?;
    let (w, f, settings) = (&c.w, &c.f, c.settings);
    // A record's level: its survivors at amplitudes refit to the source's motion.
    let level = |k: usize| {
        let at = w.records[k];
        let survivors = survivors(w.parents, &w.schedule, at.merges);
        let a = refit(w.parents, &w.pivots, &w.base, &survivors, &w.elements);
        (at.arc, a, survivors)
    };
    let proxy = || {
        let (mesh, cards) = f.proxy(opacity, f64::from(settings.card_pixels));
        // The proxy sways by its roots alone, as the sample's last level moves by bone 0.
        let motion = w.motion([level(w.last())]);
        Far {
            mesh,
            cards,
            error: c.proxy_error() as f32,
            motion,
        }
    };
    if form == Form::Proxy {
        let mut far = proxy();
        // The sample's groups gather medium and large plants; smaller ones stamp. A page's
        // aggregate stands in where the proxy does and its copies stop swaying.
        if settings.size >= FoliageSize::Medium {
            let swing = far.motion.levels.first().map_or(0.0, |l| l.error);
            far.motion.aggregate_reach = (far.error / settings.geometry_pixels)
                .max(swing.max(far.motion.still_arc) / settings.motion_pixels);
        }
        return Ok(far);
    }
    if !settings.far() {
        return Err("a far form needs a foliage density or cards_error".into());
    }
    let own;
    let (e, shared) = match family {
        Some((family, at)) => {
            let choice = family.choice()?;
            (choice.error, &choice.shared[at])
        }
        None => {
            own = choice(std::slice::from_ref(&c));
            (own.error, &own.shared[0])
        }
    };
    let lod = c.lod(e);
    let pieces = f.at(&lod, shared);
    let census = f.census(&lod, &pieces);
    let chosen = match settings.density {
        Some(d) => c.solve(&census, d).records,
        None => vec![0, 1, w.last()],
    };
    if chosen.len() == 2 {
        return Ok(proxy());
    }
    let (mesh, cards) = f.cards(opacity, &pieces);
    Ok(Far {
        mesh,
        cards,
        error: census.error as f32,
        motion: w.motion(chosen[1..chosen.len() - 1].iter().map(|&k| level(k))),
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
