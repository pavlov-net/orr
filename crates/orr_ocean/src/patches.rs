//! The water's patches: rings of quads around the viewer, each ring's cells twice as wide as
//! the last one's, for a tessellated producer entry to dice.

use std::collections::HashMap;

use orr::Result;
use orr::gpu::{Allocation, ComputePipeline, Device, MemoryKind, ShaderStage, SpecData};
use orr::math::Vec2;
use orr::scene::{
    MaterialId, Opacity, ProducerDesc, ProducerId, ProducerUpdate, SceneCompute, TransformGroupId,
};

use crate::shaders::patches::{MODULE, Root};

/// Cells across the first ring, and across every later ring around the hole the rings inside
/// it fill.
const ACROSS: i32 = 4;

/// One ring's vertices, in cells of the first ring from the center, and its triangles.
struct Ring {
    vertices: Vec<[i32; 2]>,
    triangles: Vec<[u8; 3]>,
}

/// Ring `r`: 4 x 4 cells of $2^r$ first-ring cells each, without the middle 2 x 2 from ring 1
/// on. A cell that shares an edge with the hole meets two cells of the ring inside along it, so
/// it is three triangles around that edge's midpoint, and no vertex lies inside another
/// triangle's edge.
fn ring(r: u32) -> Ring {
    let cell = 1i32 << r;
    let mut index = HashMap::new();
    let mut out = Ring {
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    let hole = |i: i32| r > 0 && (1..ACROSS - 1).contains(&i);
    for j in 0..ACROSS {
        for i in 0..ACROSS {
            if hole(i) && hole(j) {
                continue;
            }
            // Around the cell, counterclockwise from above.
            let mut corners =
                [[i, j], [i, j + 1], [i + 1, j + 1], [i + 1, j]].map(|c| c.map(|v| (v - 2) * cell));
            let mut vertex = |at: [i32; 2]| {
                *index.entry(at).or_insert_with(|| {
                    out.vertices.push(at);
                    (out.vertices.len() - 1) as u8
                })
            };
            if hole(i) == hole(j) {
                let [a, b, c, d] = corners.map(&mut vertex);
                out.triangles.extend([[a, b, d], [d, b, c]]);
                continue;
            }
            // The edge on the hole has both ends on the hole's border.
            let on_hole = |p: [i32; 2]| p[0].abs() <= cell && p[1].abs() <= cell;
            let first = (0..4)
                .find(|&e| on_hole(corners[e]) && on_hole(corners[(e + 1) % 4]))
                .expect("a cell beside the hole has an edge on it");
            corners.rotate_left(first);
            let [a, b, c, d] = corners;
            let m = vertex([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
            let [a, b, c, d] = [a, b, c, d].map(&mut vertex);
            out.triangles.extend([[m, b, c], [m, c, d], [m, d, a]]);
        }
    }
    out
}

/// The patches of a water surface: `rings` rings of quads around a center, which a tessellated
/// producer entry with the linked `OceanDisplacement` dices and displaces.
pub struct OceanPatches {
    cell: f32,
    count: u32,
    vertex_count: u32,
    vertices: Allocation<[i32; 2]>,
    triangles: Allocation<u8>,
    rings: Allocation<[u32; 4]>,
    pipeline: ComputePipeline,
}

impl OceanPatches {
    /// Patches whose first ring's cells are `cell` m wide, in `rings` rings, at most 16: they
    /// reach $2^{\mathit{rings}}\,\mathit{cell}$ m from their center.
    pub fn new(device: &Device, cell: f32, rings: u32) -> Result<Self> {
        assert!(cell > 0.0, "cells are wider than 0 m");
        assert!((1..=16).contains(&rings), "1..=16 rings");
        let built: Vec<Ring> = (0..rings).map(ring).collect();
        let mut table = Vec::new();
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        for r in &built {
            table.push([
                vertices.len() as u32,
                r.vertices.len() as u32,
                triangles.len() as u32 / 3,
                r.triangles.len() as u32,
            ]);
            vertices.extend(&r.vertices);
            triangles.extend(r.triangles.iter().flatten());
        }
        fn upload<T: orr_shaders::bytemuck::Pod>(
            device: &Device,
            values: &[T],
            name: &str,
        ) -> Result<Allocation<T>> {
            let mut a = device.gpu_malloc(MemoryKind::Upload, values.len() as u64, name)?;
            a.as_mut_slice()
                .expect("upload memory")
                .copy_from_slice(values);
            Ok(a)
        }
        let stage = ShaderStage::new(device, &MODULE, "main", SpecData::default())?;
        Ok(Self {
            cell,
            count: rings,
            vertex_count: vertices.len() as u32,
            vertices: upload(device, &vertices, "ocean patch vertices")?,
            triangles: upload(device, &triangles, "ocean patch triangles")?,
            rings: upload(device, &table, "ocean patch rings")?,
            pipeline: device.create_compute_pipeline(&stage, "ocean patches")?,
        })
    }

    /// How far the patches reach from their center along x and z, m.
    pub fn extent(&self) -> f32 {
        self.cell * (1u32 << self.count) as f32
    }

    /// The producer entry of these patches: tessellated and written every frame, traced as a
    /// dielectric of `materials`' first, whose consumer data is
    /// [`OceanState::data`](crate::OceanState::data), displaced by up to `reach` m
    /// ([`OceanState::reach`](crate::OceanState::reach)) through the linked
    /// `OceanDisplacement`, whose id is `displacement`, and placed by `transform` with y up.
    /// `max_clusters` and `max_vertices` bound what the tessellator dices the patches into.
    pub fn desc<'a>(
        &self,
        reach: f32,
        displacement: u8,
        materials: &'a [MaterialId],
        transform: (TransformGroupId, u32),
        max_clusters: u32,
        max_vertices: u32,
    ) -> ProducerDesc<'a> {
        ProducerDesc {
            max_clusters,
            max_vertices,
            update: ProducerUpdate::EveryFrame,
            tessellated: true,
            max_patch_clusters: self.count,
            max_patch_vertices: self.vertex_count,
            displacement,
            displacement_reach: reach,
            opacity: Opacity::Dielectric,
            materials,
            transform,
            previous_positions: true,
            ..ProducerDesc::default()
        }
    }

    /// Records the kernel that emits the patches of entry `id` around `center`, m along the
    /// entry's x and z: where the viewer is. The patches move in steps of a first-ring cell.
    pub fn record(
        &self,
        cx: &mut SceneCompute<'_, '_>,
        id: ProducerId,
        center: Vec2,
    ) -> Result<()> {
        let producer = cx.producer_entry(id).expect("the entry is set");
        let center = (center / self.cell).floor() * self.cell;
        let root = cx.put_root(&Root {
            scene: cx.root,
            vertices: self.vertices.gpu(),
            triangles: self.triangles.gpu(),
            rings: self.rings.gpu(),
            producer,
            count: self.count,
            cell: self.cell,
            center_x: center.x,
            center_z: center.y,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        })?;
        cx.cmd
            .dispatch(&self.pipeline, root, [self.count.div_ceil(64), 1, 1]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings_tile_the_plane_with_matching_edges() {
        // Every triangle faces up, and over all rings each edge is either on the outer border or
        // shared by exactly two triangles, in opposite directions: no gap, overlap or T-junction.
        let rings = 4;
        let mut edges: HashMap<([i32; 2], [i32; 2]), i32> = HashMap::new();
        let mut area = 0;
        for r in 0..rings {
            let ring = ring(r);
            assert!(ring.vertices.len() <= 256 && ring.triangles.len() <= 128);
            for t in &ring.triangles {
                let [a, b, c] = t.map(|v| ring.vertices[usize::from(v)]);
                // Twice the area, positive where (x, z) turns clockwise: up, with y up.
                let twice = (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1]);
                assert!(twice > 0, "ring {r} triangle {t:?} faces down or is empty");
                area += twice;
                for (from, to) in [(a, b), (b, c), (c, a)] {
                    *edges.entry((from, to)).or_default() += 1;
                }
            }
        }
        let reach = 2 << (rings - 1);
        assert_eq!(area, 2 * (2 * reach) * (2 * reach));
        for (&(from, to), &n) in &edges {
            assert_eq!(n, 1, "edge {from:?} to {to:?} is used {n} times one way");
            let border = [from, to]
                .iter()
                .all(|p| p[0].abs() == reach || p[1].abs() == reach)
                && (from[0] == to[0] || from[1] == to[1]);
            assert_eq!(
                edges.contains_key(&(to, from)),
                !border,
                "edge {from:?} to {to:?}"
            );
        }
    }
}
