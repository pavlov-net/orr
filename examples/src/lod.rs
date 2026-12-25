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
//! +Y about local +Z. Each impostor turns about the chain's center to face the eye.
//! The preceding mesh stays in the original placement for shadow rays.

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;

use orr::Renderer;
use orr::math::{Affine3, DVec3, IVec3, Vec3};
use orr::pack::instance::{self, InstancePageInfo};
use orr::pack::layout::LayoutInfo;
use orr::pack::{AffineRows, Archive, AssetId, Class, names};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstanceRange, InstancesDesc, ModelId, MountId,
    SceneWriter, TransformGroupDesc, TransformGroupId,
};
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
    fn select(
        &self,
        placement: Affine3,
        eye: Vec3,
        focal: f32,
    ) -> Option<(u32, Affine3, Option<u32>)> {
        let center = placement.transform_point3(self.center.into());
        let delta = eye - center;
        let [x, y, up, _] = placement.to_cols_array_2d().map(Vec3::from);
        let scale = up.length();
        let diameter = 2.0 * self.radius * scale * focal;
        let distance = delta.length();
        let index = self
            .levels
            .iter()
            .position(|l| diameter >= distance * l.pixels)?;
        let level = &self.levels[index];
        let n = level.meshes.len();
        if n == 1 {
            return Some((level.meshes[0], placement, None));
        }
        let caster = self.levels[..index]
            .iter()
            .rev()
            .find(|l| l.meshes.len() == 1)
            .expect("the placement mesh")
            .meshes[0];
        // Directly above or below, no equatorial capture faces the eye.
        let Some(right) = up.cross(delta).try_normalize() else {
            return Some((caster, placement, None));
        };
        let right = right * scale;
        let forward = right.cross(up) / scale;
        let azimuth = delta.dot(y).atan2(delta.dot(x));
        let view = (azimuth * (n as f32 / TAU)).round() as i32;
        let mesh = level.meshes[view.rem_euclid(n as i32) as usize];
        Some((
            mesh,
            Affine3::from_cols(forward, right, up, center),
            Some(caster),
        ))
    }
}

struct Batch {
    model: ModelId,
    active: Option<(TransformGroupId, InstanceRange)>,
    placements: Vec<AffineRows>,
}

impl Batch {
    fn place(&mut self, w: &mut SceneWriter<'_>, anchor: DVec3, flags: InstanceFlags) {
        let count = self.placements.len() as u32;
        if let Some((group, range)) = self.active
            && range.count != count
        {
            w.remove(range);
            w.remove_transform_group(group);
            self.active = None;
        }
        if count == 0 {
            return;
        }
        let (group, _) = *self.active.get_or_insert_with(|| {
            let transforms = w
                .create_transform_group(&TransformGroupDesc {
                    count,
                    anchor,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                })
                .expect("LOD transforms");
            let range = w
                .add_instances(&InstancesDesc {
                    model: self.model,
                    copies: count,
                    transforms,
                    first: 0,
                    pose: None,
                    material_set: None,
                    flags,
                    rt_range: f32::INFINITY,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .expect("LOD instances");
            (transforms, range)
        });
        // A slot may have changed owners when another copy switched levels.
        w.transforms_without_motion(group, 0, count)
            .expect("write LOD placements")
            .copy_from_slice(&self.placements);
    }
}

struct Copies {
    anchor: DVec3,
    instances: Vec<(usize, Affine3)>,
    batches: BTreeMap<(u32, u8), Batch>,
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
        let mut cells = Vec::new();
        for e in archive
            .entries()
            .iter()
            .filter(|e| e.class == Class::InstancePage as u16)
        {
            let page = read_blob(archive, e, 0);
            let info = InstancePageInfo::parse(&page).expect("instance page");
            if !layout
                .partitions
                .iter()
                .any(|p| p.sources.contains(&info.header.source))
            {
                continue;
            }
            let (cell, records) =
                instance::decode(&page, &read_blob(archive, e, 1)).expect("LOD placements");
            let instances: Vec<_> = records
                .filter_map(|(i, t)| {
                    let model = info.prototypes[usize::from(i)].model;
                    Some((*roots.get(&model)?, t))
                })
                .collect();
            if !instances.is_empty() {
                cells.push(Copies {
                    anchor: IVec3::from(cell).as_dvec3() * f64::from(info.header.cell_log2).exp2(),
                    instances,
                    batches: BTreeMap::new(),
                });
            }
        }
        Some(Self {
            chains,
            models,
            cells,
            last: None,
        })
    }

    /// Refresh the active meshes and card frames for the current output projection.
    pub fn update(&mut self, w: &mut SceneWriter<'_>, eye: DVec3, height: u32, fov_y: f32) {
        let focal = 0.5 * height as f32 / (0.5 * fov_y).tan();
        if self.last == Some((eye, focal)) {
            return;
        }
        let mut total = 0;
        let mut placed = 0;
        let mut cards = 0;
        for cell in &mut self.cells {
            let local = (eye - cell.anchor).as_vec3();
            for batch in cell.batches.values_mut() {
                batch.placements.clear();
            }
            total += cell.instances.len();
            let mut add = |index, transform: Affine3, flags: InstanceFlags| {
                let batch = cell
                    .batches
                    .entry((index, flags.0))
                    .or_insert_with(|| Batch {
                        model: self.models[&index],
                        active: None,
                        placements: Vec::new(),
                    });
                batch.placements.push(transform.into());
            };
            let visible = InstanceFlags::RASTER | InstanceFlags::RAY;
            for &(i, t) in &cell.instances {
                if let Some((index, transform, caster)) = self.chains[i].select(t, local, focal) {
                    if let Some(mesh) = caster {
                        add(index, transform, visible | InstanceFlags::NO_SHADOW);
                        add(
                            mesh,
                            t,
                            InstanceFlags::RAY
                                | InstanceFlags::NO_CAMERA
                                | InstanceFlags::NO_SCATTER,
                        );
                        cards += 1;
                    } else {
                        add(index, transform, visible);
                    }
                    placed += 1;
                }
            }
            for (&(_, flags), batch) in &mut cell.batches {
                batch.place(w, cell.anchor, InstanceFlags(flags));
            }
        }
        if self.last.is_none() {
            log::info!(
                "LOD placements: {total} total, {} meshes, {cards} impostors, {} culled",
                placed - cards,
                total - placed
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
        assert_eq!(along(10. * Vec3::X), Some((0, t, None)));
        assert_eq!(along(20. * Vec3::X), Some((1, t, None)));
        let (view, card, caster) = along(160. * Vec3::X).unwrap();
        assert_eq!(caster, Some(1));
        assert_eq!(along(160. * Vec3::Z), Some((1, t, None)));
        assert_eq!(view, 5);
        assert_eq!(card.transform_point3(Vec3::ZERO), center);
        assert_eq!(card.transform_vector3(Vec3::X), 2. * Vec3::X);
        assert_eq!(card.transform_vector3(Vec3::Z), 2. * Vec3::Z);
        assert_eq!(along(30. * Vec3::Y).unwrap().0, 2);
        assert_eq!(along(161. * Vec3::X), None);
    }
}
