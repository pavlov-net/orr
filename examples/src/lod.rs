//! Screen-size LODs for the scene viewer. A scene `N` can have a second glTF asset
//! `N/levels` cooked with the meshes layout, and a user entry `N/lods` (class 32768,
//! schema 1) containing a JSON array of chains. A chain looks like this.
//!
//! ```json
//! [{"center":[0,0,2], "radius":3, "levels":[
//!     {"pixels":250, "meshes":[0]}, {"pixels":60, "meshes":[1]},
//!     {"pixels":4, "meshes":[2,3,4,5]}
//! ]}]
//! ```
//!
//! The first mesh supplies the placements, with uniform scale. Each level starts at
//! its minimum projected sphere diameter in output pixels. Below the last, nothing
//! is placed. A level with several meshes is a ring of upright impostors, centered
//! at the local origin, with depth along +X. Views start at +X and go toward
//! +Y about local +Z. An impostor stands at the angle its view was taken from, so it
//! only changes when the eye moves to another view. The preceding mesh stays in the
//! original placement for shadow rays.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;

use orr::Renderer;
use orr::math::{Affine3, DVec3, IVec3, Mat3, Vec3};
use orr::pack::instance::{self, InstancePageInfo};
use orr::pack::layout::LayoutInfo;
use orr::pack::{AffineRows, Archive, AssetId, Class, Entry, names};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstanceRange, InstancesDesc, ModelId, MountId,
    SceneWriter, TransformGroupDesc, TransformGroupId,
};
use rayon::prelude::*;
use serde::Deserialize;

use crate::{entry_head, read_blob};

#[derive(Deserialize)]
struct Chain {
    center: [f32; 3],
    radius: f32,
    levels: Vec<Level>,
}

#[derive(Deserialize)]
struct Level {
    pixels: f32,
    meshes: Vec<u32>,
}

/// A mesh as copies of it are placed: its index and its [`InstanceFlags`].
type Look = (u32, u8);

/// What shows a placement: a mesh or impostor, and the mesh that casts an impostor's shadow.
type Parts = [Option<(Look, Affine3)>; 2];

impl Chain {
    fn select(&self, placement: Affine3, eye: Vec3, focal: f32) -> Parts {
        let visible = InstanceFlags::RASTER | InstanceFlags::RAY;
        let center = placement.transform_point3(self.center.into());
        let delta = eye - center;
        let [x, y, up, _] = placement.to_cols_array_2d().map(Vec3::from);
        let diameter = 2.0 * self.radius * up.length() * focal;
        let distance = delta.length();
        let Some(index) = self
            .levels
            .iter()
            .position(|l| diameter >= distance * l.pixels)
        else {
            return [None; 2];
        };
        let level = &self.levels[index];
        let n = level.meshes.len();
        if n == 1 {
            return [Some(((level.meshes[0], visible.0), placement)), None];
        }
        let caster = self.levels[..index]
            .iter()
            .rev()
            .find(|l| l.meshes.len() == 1)
            .expect("the placement mesh")
            .meshes[0];
        let step = TAU / n as f32;
        let azimuth = delta.dot(y).atan2(delta.dot(x));
        let view = ((azimuth / step).round() as i32).rem_euclid(n as i32);
        let turn = Mat3::from_rotation_z(view as f32 * step);
        let card = Affine3 {
            matrix3: placement.matrix3 * turn,
            translation: center,
        };
        let shown = visible | InstanceFlags::NO_SHADOW;
        let casts = InstanceFlags::RAY | InstanceFlags::NO_CAMERA | InstanceFlags::NO_SCATTER;
        [
            Some(((level.meshes[view as usize], shown.0), card)),
            Some(((caster, casts.0), placement)),
        ]
    }
}

/// A copy in the scene: its look, its transform group and entry there, and its instance slot.
#[derive(Clone, Copy)]
struct Placed {
    look: Look,
    group: TransformGroupId,
    entry: u32,
    slot: u32,
}

/// A transform group that the copies of a cell share, and its entries that none holds.
struct Block {
    group: TransformGroupId,
    count: u32,
    free: Vec<u32>,
}

/// Makes room in `blocks` for `copies` more, in one new block with room for as many again as the
/// others hold.
fn reserve(w: &mut SceneWriter<'_>, blocks: &mut Vec<Block>, anchor: DVec3, copies: usize) {
    let free: usize = blocks.iter().map(|b| b.free.len()).sum();
    if copies > free {
        let held = blocks.iter().map(|b| b.count).sum();
        let count = ((copies - free) as u32).max(held);
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count,
                anchor,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
            })
            .expect("LOD transforms");
        blocks.push(Block {
            group,
            count,
            free: (0..count).rev().collect(),
        });
    }
}

/// Places copies of `look` with `transforms` in free entries of `blocks`, which have room for them.
fn place(
    w: &mut SceneWriter<'_>,
    (look, model): (Look, ModelId),
    blocks: &mut [Block],
    transforms: &[AffineRows],
    mut placed: impl FnMut(usize, Placed),
) {
    let mut at = 0;
    for block in blocks {
        while at < transforms.len()
            && let Some(first) = block.free.pop()
        {
            // The entries that follow it go to the copies that follow.
            let mut copies = 1;
            while at + (copies as usize) < transforms.len()
                && block.free.last() == Some(&(first + copies))
            {
                block.free.pop();
                copies += 1;
            }
            // An entry may have held another copy.
            w.transforms_without_motion(block.group, first, copies)
                .expect("write LOD placements")
                .copy_from_slice(&transforms[at..at + copies as usize]);
            let range = w
                .add_instances(&InstancesDesc {
                    model,
                    copies,
                    transforms: block.group,
                    first,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags(look.1),
                    rt_range: f32::INFINITY,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .expect("LOD instances");
            for k in 0..copies {
                placed(
                    at + k as usize,
                    Placed {
                        look,
                        group: block.group,
                        entry: first + k,
                        slot: range.first + k,
                    },
                );
            }
            at += copies as usize;
        }
    }
    assert_eq!(at, transforms.len(), "room for the copies");
}

struct Copy {
    chain: usize,
    transform: Affine3,
    placed: [Option<Placed>; 2],
}

/// A part of a copy that has to look otherwise, or go.
struct Change {
    copy: usize,
    part: usize,
    to: Option<(Look, Affine3)>,
}

struct Copies {
    anchor: DVec3,
    copies: Vec<Copy>,
    blocks: Vec<Block>,
}

impl Copies {
    /// The parts of copies whose look or transform differs from what is placed. An impostor's
    /// transform follows from its view, which is a mesh of its own, so looks tell them apart.
    fn changes(&self, chains: &[Chain], eye: DVec3, focal: f32) -> Vec<Change> {
        let local = (eye - self.anchor).as_vec3();
        let mut changes = Vec::new();
        for (i, copy) in self.copies.iter().enumerate() {
            let parts = chains[copy.chain].select(copy.transform, local, focal);
            for (part, (now, to)) in copy.placed.iter().zip(parts).enumerate() {
                if now.map(|p| p.look) != to.map(|(look, _)| look) {
                    changes.push(Change { copy: i, part, to });
                }
            }
        }
        changes
    }

    fn apply(
        &mut self,
        w: &mut SceneWriter<'_>,
        models: &HashMap<u32, ModelId>,
        changes: &[Change],
    ) {
        for c in changes {
            let Some(p) = self.copies[c.copy].placed[c.part].take() else {
                continue;
            };
            w.remove(InstanceRange {
                first: p.slot,
                count: 1,
            });
            let block = self.blocks.iter_mut().find(|b| b.group == p.group);
            block.expect("its block").free.push(p.entry);
        }
        let mut arrivals: BTreeMap<Look, (Vec<AffineRows>, Vec<&Change>)> = BTreeMap::new();
        for c in changes {
            if let Some((look, transform)) = c.to {
                let (transforms, whose) = arrivals.entry(look).or_default();
                transforms.push(transform.into());
                whose.push(c);
            }
        }
        let copies = arrivals.values().map(|(t, _)| t.len()).sum();
        reserve(w, &mut self.blocks, self.anchor, copies);
        for (look, (transforms, whose)) in arrivals {
            place(
                w,
                (look, models[&look.0]),
                &mut self.blocks,
                &transforms,
                |k, p| self.copies[whose[k].copy].placed[whose[k].part] = Some(p),
            );
        }
        self.blocks.retain(|b| {
            let held = b.free.len() < b.count as usize;
            if !held {
                w.remove_transform_group(b.group);
            }
            held
        });
    }
}

/// Authored levels and their placements, grouped by source cell to keep positions local.
pub struct Lods {
    chains: Vec<Chain>,
    models: HashMap<u32, ModelId>,
    cells: Vec<Copies>,
    last: Option<(DVec3, f32)>,
}

impl Lods {
    /// Whether this layout supplies alternate models to a scene.
    pub fn is_companion(archive: &Archive, name: &str) -> bool {
        name.strip_suffix("/levels").is_some_and(|s| {
            archive
                .find(AssetId::from_name(&format!("{s}/lods")))
                .is_some_and(|e| e.class == Class::USER_FIRST)
        })
    }

    /// Resolve the chains and decode their root placements once, before closing the archive.
    pub fn read(
        archive: &Archive,
        asset: &str,
        renderer: &Renderer,
        mount: MountId,
    ) -> Option<Self> {
        let table = archive.find(AssetId::from_name(&format!("{asset}/lods")))?;
        assert_eq!((table.class, table.schema), (Class::USER_FIRST, 1));
        let chains: Vec<Chain> =
            serde_json::from_slice(&read_blob(archive, table, 0)).expect("LOD table");
        let source = format!("{asset}/levels");
        let head =
            entry_head(archive, AssetId::from_name(&names::layout(&source))).expect("LOD layout");
        let layout = LayoutInfo::parse(&head).expect("LOD layout");
        let id = |i| {
            AssetId::from_name(&names::ModelName::new(names::ModelBase::Mesh(i)).entry(&source))
        };
        let mut models = HashMap::new();
        let mut roots = HashMap::new();
        for (k, chain) in chains.iter().enumerate() {
            assert!(chain.radius > 0.0 && chain.center.iter().all(|v| v.is_finite()));
            assert_eq!(chain.levels[0].meshes.len(), 1, "one placement mesh");
            let mut last = f32::INFINITY;
            for level in &chain.levels {
                assert!(level.pixels >= 0.0 && level.pixels < last && !level.meshes.is_empty());
                last = level.pixels;
                for &index in &level.meshes {
                    models.insert(index, renderer.model(mount, id(index)).expect("LOD mesh"));
                }
            }
            assert!(roots.insert(id(chain.levels[0].meshes[0]), k).is_none());
        }
        // At once: a page of a pack on a server takes a round trip.
        let copies_of = |e: &Entry| {
            let page = read_blob(archive, e, 0);
            let info = InstancePageInfo::parse(&page).expect("instance page");
            let mut partitions = layout.partitions.iter();
            if !partitions.any(|p| p.sources.contains(&info.header.source)) {
                return None;
            }
            let (cell, records) =
                instance::decode(&page, &read_blob(archive, e, 1)).expect("LOD placements");
            let copies: Vec<_> = records
                .filter_map(|(i, t)| {
                    let model = info.prototypes[usize::from(i)].model;
                    Some(Copy {
                        chain: *roots.get(&model)?,
                        transform: t,
                        placed: [None; 2],
                    })
                })
                .collect();
            (!copies.is_empty()).then(|| Copies {
                anchor: IVec3::from(cell).as_dvec3() * f64::from(info.header.cell_log2).exp2(),
                copies,
                blocks: Vec::new(),
            })
        };
        let pages = archive.entries().par_iter();
        let cells = pages
            .filter(|e| e.class == Class::InstancePage as u16)
            .filter_map(copies_of)
            .collect();
        Some(Self {
            chains,
            models,
            cells,
            last: None,
        })
    }

    /// Places what shows each copy to `eye`, changing only the copies whose level or view it
    /// moved to another: a scene rebuilds little of its acceleration structure in a frame, so
    /// rewriting copies that stay as they are would leave rays an old forest.
    pub fn update(&mut self, w: &mut SceneWriter<'_>, eye: DVec3, height: u32, fov_y: f32) {
        let focal = 0.5 * height as f32 / (0.5 * fov_y).tan();
        if self.last == Some((eye, focal)) {
            return;
        }
        let changes: Vec<_> = self
            .cells
            .par_iter()
            .map(|cell| cell.changes(&self.chains, eye, focal))
            .collect();
        for (cell, changes) in self.cells.iter_mut().zip(&changes) {
            if !changes.is_empty() {
                cell.apply(w, &self.models, changes);
            }
        }
        if self.last.is_none() {
            let copies = || self.cells.iter().flat_map(|c| &c.copies);
            let total = copies().count();
            let shown = copies().filter(|c| c.placed[0].is_some()).count();
            let cards = copies().filter(|c| c.placed[1].is_some()).count();
            log::info!(
                "LOD placements: {total} total, {} meshes, {cards} impostors, {} culled",
                shown - cards,
                total - shown
            );
            let blocks = || self.cells.iter().flat_map(|c| &c.blocks);
            log::info!(
                "LOD groups: {} cells, {} groups, {} entries",
                self.cells.len(),
                blocks().count(),
                blocks().map(|b| u64::from(b.count)).sum::<u64>()
            );
        }
        self.last = Some((eye, focal));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_lod_and_impostor_azimuth() {
        let tree = Chain {
            center: [0., 0., 2.],
            radius: 2.,
            levels: [(400., vec![0]), (200., vec![1]), (25., vec![2, 3, 4, 5])]
                .map(|(pixels, meshes)| Level { pixels, meshes })
                .into(),
        };
        // The model's +X points north after a quarter turn, its scale doubles the
        // switching distances and its pivot lies four meters below its center.
        let t = Affine3::from_cols(
            2. * Vec3::Y,
            -2. * Vec3::X,
            2. * Vec3::Z,
            Vec3::new(3., 1., 5.),
        );
        let center = Vec3::new(3., 1., 9.);
        let along = |v| tree.select(t, center + v, 500.);
        let mesh = |v| along(v).map(|p| p.map(|((mesh, _), at)| (mesh, at)));
        assert_eq!(mesh(10. * Vec3::X), [Some((0, t)), None]);
        assert_eq!(mesh(20. * Vec3::X), [Some((1, t)), None]);
        // East of the tree is its -Y, the last of four views, a little off which the card stays.
        for off in [0., 60.] {
            let [Some((view, card)), caster] = mesh(Vec3::new(140., off, 9.)) else {
                panic!("an impostor");
            };
            assert_eq!((view, caster), (5, Some((1, t))));
            assert_eq!(card.transform_point3(Vec3::ZERO), center);
            assert!(
                card.transform_vector3(Vec3::X)
                    .abs_diff_eq(2. * Vec3::X, 1e-5)
            );
            assert_eq!(card.transform_vector3(Vec3::Z), 2. * Vec3::Z);
        }
        assert_eq!(mesh(100. * Vec3::Y)[0].unwrap().0, 2);
        assert_eq!(mesh(161. * Vec3::X), [None; 2]);
    }
}
