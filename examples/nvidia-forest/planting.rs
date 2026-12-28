//! Copies of models planted in patches around the camera, which come and go as it moves.

use std::collections::BTreeMap;

use orr::math::{Affine3, DVec3, Vec3};
use orr::pack::model::ModelInfo;
use orr::pack::names::{Derived, ModelName};
use orr::pack::{Archive, AssetId};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstanceRange, InstancesDesc, ModelId, MountId,
    PixelSwitch, Pose, Swaying, TransformGroupDesc, TransformGroupId,
};
use orr::{Renderer, SceneWriter};
use orr_examples::entry_head;
use rayon::prelude::*;

/// The least and the greatest corner of the box around the model `name` in `archive`.
pub(crate) fn bounds(archive: &Archive, name: &str) -> [Vec3; 2] {
    let head = entry_head(archive, AssetId::from_name(name));
    let head = head.unwrap_or_else(|| panic!("no model {name} in the pack"));
    let bounds = ModelInfo::parse(&head).expect("model").header.bounds;
    [bounds.min, bounds.max].map(Vec3::from)
}

/// The model `name` of `mount`.
pub(crate) fn model(renderer: &Renderer, mount: MountId, name: &str) -> ModelId {
    renderer
        .model(mount, AssetId::from_name(name))
        .unwrap_or_else(|e| panic!("model {name}: {e}"))
}

/// The foliage model `name` of `mount`, which gives way to its cards and its proxy as it shrinks
/// on screen, and its cards.
pub(crate) fn foliage(renderer: &mut Renderer, mount: MountId, name: &str) -> [ModelId; 2] {
    let whole = model(renderer, mount, name);
    let far = [Derived::Cards, Derived::Proxy]
        .map(|d| model(renderer, mount, &ModelName::WHOLE.with(d).entry(name)));
    renderer
        .set_pixel_chain(whole, &far, PixelSwitch::default())
        .unwrap_or_else(|e| panic!("{name}'s chain: {e}"));
    [whole, far[0]]
}

/// Bits that differ between any two (`x`, `z`, `salt`), the same every time.
pub(crate) fn bits(x: i32, z: i32, salt: u32) -> u64 {
    let mut v = u64::from(x as u32) << 32 | u64::from(z as u32);
    v = v.wrapping_add(u64::from(salt).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    for m in [0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb] {
        v = (v ^ (v >> 30)).wrapping_mul(m);
        v ^= v >> 27;
    }
    v ^ (v >> 31)
}

/// A copy of a model.
#[derive(Clone, Copy)]
pub(crate) struct Copy {
    pub(crate) model: ModelId,
    /// Transforms in its pose block.
    pub(crate) block: u32,
    /// From its patch's anchor.
    pub(crate) at: Affine3,
}

/// The copies of a patch.
struct Patch<S> {
    stage: S,
    ranges: Vec<InstanceRange>,
    groups: Vec<TransformGroupId>,
    swaying: Vec<Swaying>,
}

/// Square patches of ground around the camera, each at a stage `S` that its place gives it.
pub(crate) struct Lattice<S> {
    /// m
    edge: f64,
    patches: BTreeMap<[i32; 2], Patch<S>>,
}

/// m from an eye `above` m over the ground to the nearest point of the square of edge `edge` and
/// index `at`, level with the ground under the eye.
pub(crate) fn distance(eye: DVec3, above: f64, edge: f64, at: [i32; 2]) -> f64 {
    let gap = |e: f64, i: i32| {
        let low = f64::from(i) * edge;
        (low - e).max(e - low - edge).max(0.0)
    };
    DVec3::new(gap(eye.x, at[0]), above.max(0.0), gap(eye.z, at[1])).length()
}

impl<S: PartialEq + Send + Sync> Lattice<S> {
    pub(crate) fn new(edge: f64) -> Self {
        Self {
            edge,
            patches: BTreeMap::new(),
        }
    }

    /// Brings the patches within `reach` m of `center` to the stage that `stage` gives their
    /// index, those it gives none taken away: `grow` gives a patch's anchor and copies, and `sway`
    /// how far from the camera they sway, if they do. Plants at most `most` patches, the nearest
    /// first, and keeps the others as they are until their turn. Returns whether anything changed.
    pub(crate) fn update(
        &mut self,
        w: &mut SceneWriter<'_>,
        (center, reach): ([f64; 2], f64),
        most: usize,
        stage: impl Fn([i32; 2]) -> Option<S>,
        grow: impl Fn([i32; 2], &S) -> (DVec3, Vec<Copy>) + Sync,
        sway: impl Fn(&S) -> Option<f32>,
    ) -> bool {
        let gone: Vec<[i32; 2]> = (self.patches.keys().copied())
            .filter(|&at| stage(at).is_none())
            .collect();
        let mut changed = !gone.is_empty();
        for at in gone {
            if let Some(p) = self.patches.remove(&at) {
                p.clear(w);
            }
        }
        let [[x0, x1], [z0, z1]] =
            center.map(|c| [c - reach, c + reach].map(|v| (v / self.edge).floor() as i32));
        let mut due: Vec<([i32; 2], S)> = (z0..=z1)
            .flat_map(|z| (x0..=x1).map(move |x| [x, z]))
            .filter_map(|at| Some((at, stage(at)?)))
            .filter(|(at, s)| self.patches.get(at).is_none_or(|p| p.stage != *s))
            .collect();
        if due.len() > most {
            let middle = center.map(|c| (c / self.edge).floor() as i32);
            let far = |at: [i32; 2]| (at[0] - middle[0]).pow(2) + (at[1] - middle[1]).pow(2);
            due.sort_unstable_by_key(|d| far(d.0));
            due.truncate(most);
        }
        changed |= !due.is_empty();
        let grown: Vec<_> = due.par_iter().map(|(at, s)| grow(*at, s)).collect();
        for ((at, stage), (anchor, copies)) in due.into_iter().zip(grown) {
            if let Some(p) = self.patches.remove(&at) {
                p.clear(w);
            }
            let sway = sway(&stage);
            self.patches
                .insert(at, Patch::plant(w, stage, anchor, copies, sway));
        }
        changed
    }

    /// Whether the patch of index `at` is planted.
    pub(crate) fn stands(&self, at: [i32; 2]) -> bool {
        self.patches.contains_key(&at)
    }

    /// The copies that sway.
    pub(crate) fn swaying(&self) -> impl Iterator<Item = Swaying> {
        self.patches
            .values()
            .flat_map(|p| p.swaying.iter().copied())
    }

    pub(crate) fn copies(&self) -> u32 {
        let ranges = self.patches.values().flat_map(|p| &p.ranges);
        ranges.map(|r| r.count).sum()
    }
}

impl<S> Patch<S> {
    fn plant(
        w: &mut SceneWriter<'_>,
        stage: S,
        anchor: DVec3,
        mut copies: Vec<Copy>,
        sway: Option<f32>,
    ) -> Self {
        let mut patch = Self {
            stage,
            ranges: Vec::new(),
            groups: Vec::new(),
            swaying: Vec::new(),
        };
        copies.sort_by_key(|c| c.model.0);
        let mut group = |w: &mut SceneWriter<'_>, count: usize, writer, kind| {
            let desc = TransformGroupDesc {
                count: count as u32,
                writer,
                kind,
                anchor,
            };
            let group = w.create_transform_group(&desc).expect("a transform group");
            patch.groups.push(group);
            group
        };
        // A copy's pose block goes by its place in its transform group, so models that sway take a
        // group each.
        let blocks: Vec<&[Copy]> = match (sway, copies.is_empty()) {
            (_, true) => Vec::new(),
            (Some(_), _) => copies.chunk_by(|a, b| a.model == b.model).collect(),
            (None, _) => vec![&copies],
        };
        for block in blocks {
            let count = block.len() as u32;
            let transforms = group(w, block.len(), GroupWriter::Cpu, GroupKind::Placements);
            let rows = w.transforms(transforms, 0, count).expect("transforms");
            for (row, copy) in rows.iter_mut().zip(block) {
                *row = copy.at.into();
            }
            let mut first = 0;
            for run in block.chunk_by(|a, b| a.model == b.model) {
                let parts = run[0].block;
                let pose = sway.map(|_| Pose {
                    group: group(
                        w,
                        run.len() * parts as usize,
                        GroupWriter::Gpu,
                        GroupKind::Poses,
                    ),
                    index: 0,
                    variants: 1,
                    stride: 1,
                });
                let range = w.add_instances(&InstancesDesc {
                    model: run[0].model,
                    copies: run.len() as u32,
                    transforms,
                    first,
                    pose,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: f32::INFINITY,
                    animation_range: sway.unwrap_or(0.0),
                    user_tag: 0,
                });
                let range = range.expect("copies");
                patch.ranges.push(range);
                if pose.is_some() {
                    patch.swaying.push(Swaying {
                        copies: range,
                        parts,
                    });
                }
                first += run.len() as u32;
            }
        }
        patch
    }

    fn clear(self, w: &mut SceneWriter<'_>) {
        for range in self.ranges {
            w.remove(range);
        }
        for group in self.groups {
            w.remove_transform_group(group);
        }
    }
}
