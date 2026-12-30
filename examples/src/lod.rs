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
//! The first mesh supplies the placements. Each level starts at its minimum projected
//! sphere diameter in output pixels, by a placement's largest scale. Below the last,
//! nothing is placed. A level with several meshes is a ring of flat pictures of the object. They
//! hold neither its depth nor its own shadows, so the level before stands in for it, down to
//! the size the ring would have shown: rays need that mesh in the scene all the same.

use std::collections::{BTreeMap, HashMap};

use orr::Renderer;
use orr::math::{Affine3, DVec3, IVec3, Vec3};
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

impl Chain {
    /// Leaves each level one mesh.
    fn without_pictures(mut self) -> Self {
        for i in (1..self.levels.len()).rev() {
            if self.levels[i].meshes.len() > 1 {
                self.levels[i - 1].pixels = self.levels[i].pixels;
                self.levels.remove(i);
            }
        }
        self
    }

    /// The mesh that shows `placement` to `eye`.
    fn select(&self, placement: Affine3, eye: Vec3, focal: f32) -> Option<u32> {
        let center = placement.transform_point3(self.center.into());
        let m = placement.matrix3;
        let scale = [m.x_axis, m.y_axis, m.z_axis].map(|a| a.length_squared());
        let scale = scale.into_iter().fold(0.0, f32::max).sqrt();
        let diameter = 2.0 * self.radius * scale * focal;
        let distance = center.distance(eye);
        let mut levels = self.levels.iter();
        let level = levels.find(|l| diameter >= distance * l.pixels)?;
        Some(level.meshes[0])
    }
}

/// A copy in the scene: its mesh, its transform group and entry there, and its instance slot.
#[derive(Clone, Copy)]
struct Placed {
    mesh: u32,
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

/// Places copies of `mesh` with `transforms` in free entries of `blocks`, which have room for them.
fn place(
    w: &mut SceneWriter<'_>,
    (mesh, model): (u32, ModelId),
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
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: f32::INFINITY,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .expect("LOD instances");
            for k in 0..copies {
                placed(
                    at + k as usize,
                    Placed {
                        mesh,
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
    placed: Option<Placed>,
}

/// A copy that has to show another mesh, or go.
struct Change {
    copy: usize,
    to: Option<u32>,
}

struct Copies {
    anchor: DVec3,
    copies: Vec<Copy>,
    blocks: Vec<Block>,
}

impl Copies {
    /// The copies whose mesh differs from what is placed.
    fn changes(&self, chains: &[Chain], eye: DVec3, focal: f32) -> Vec<Change> {
        let local = (eye - self.anchor).as_vec3();
        let mut changes = Vec::new();
        for (copy, c) in self.copies.iter().enumerate() {
            let to = chains[c.chain].select(c.transform, local, focal);
            if c.placed.map(|p| p.mesh) != to {
                changes.push(Change { copy, to });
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
            let Some(p) = self.copies[c.copy].placed.take() else {
                continue;
            };
            w.remove(InstanceRange {
                first: p.slot,
                count: 1,
            });
            let block = self.blocks.iter_mut().find(|b| b.group == p.group);
            block.expect("its block").free.push(p.entry);
        }
        let mut arrivals: BTreeMap<u32, (Vec<AffineRows>, Vec<usize>)> = BTreeMap::new();
        for c in changes {
            if let Some(mesh) = c.to {
                let (transforms, whose) = arrivals.entry(mesh).or_default();
                transforms.push(self.copies[c.copy].transform.into());
                whose.push(c.copy);
            }
        }
        let copies = arrivals.values().map(|(t, _)| t.len()).sum();
        reserve(w, &mut self.blocks, self.anchor, copies);
        for (mesh, (transforms, whose)) in arrivals {
            place(
                w,
                (mesh, models[&mesh]),
                &mut self.blocks,
                &transforms,
                |k, p| self.copies[whose[k]].placed = Some(p),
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
        let chains: Vec<_> = chains.into_iter().map(Chain::without_pictures).collect();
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
            let mut last = f32::INFINITY;
            for level in &chain.levels {
                assert!(level.pixels >= 0.0 && level.pixels < last && level.meshes.len() == 1);
                last = level.pixels;
                let index = level.meshes[0];
                models.insert(index, renderer.model(mount, id(index)).expect("LOD mesh"));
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
                        placed: None,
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

    /// Places what shows each copy to `eye`, changing only the copies whose level it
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
            let shown = copies().filter(|c| c.placed.is_some()).count();
            log::info!(
                "LOD placements: {total} total, {shown} shown, {} culled",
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
    fn the_last_mesh_stands_in_for_a_ring_of_pictures() {
        let tree = Chain {
            center: [0., 0., 2.],
            radius: 2.,
            levels: [(400., vec![0]), (200., vec![1]), (25., vec![2, 3, 4, 5])]
                .map(|(pixels, meshes)| Level { pixels, meshes })
                .into(),
        }
        .without_pictures();
        // Its width doubles the switching distances and its pivot lies two meters below its center.
        let t = Affine3::from_cols(
            2. * Vec3::Y,
            -2. * Vec3::X,
            Vec3::Z,
            Vec3::new(3., 1., 5.),
        );
        let shown = |distance| {
            let eye = Vec3::new(3., 1., 7.) + distance * Vec3::X;
            tree.select(t, eye, 500.)
        };
        assert_eq!(
            [9.9, 10.1, 100., 159., 161.].map(shown),
            [Some(0), Some(1), Some(1), Some(1), None]
        );
    }
}
