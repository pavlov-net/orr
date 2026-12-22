//! The water's patches: rings of quads around the viewer out to the horizon, each ring's cells
//! twice as wide as the last one's, for a tessellated producer entry to dice.

use std::collections::HashMap;

use orr::Result;
use orr::gpu::{Allocation, ComputePipeline, Device, MemoryKind, ShaderStage, SpecData};
use orr::math::DVec3;
use orr::scene::{
    MaterialId, Opacity, ProducerDesc, ProducerId, ProducerUpdate, SceneCompute, TransformGroupId,
};

use crate::chart::Placement;
use crate::shaders::patches::{MODULE, PatchBlock, Root};
use crate::state::OceanState;

/// Blocks across a ring. The rings inside a later ring fill its middle half.
const BLOCKS: i32 = 4;
/// Cells across a block.
const CELLS: i32 = 6;
/// The most rings.
const MAX_RINGS: u32 = 24;
/// Half cells from the center to a ring's border, and to its inner border.
const BORDER: i32 = BLOCKS * CELLS;
const HOLE: i32 = BORDER / 2;

/// One block's vertices, in half cells from its corner, and its triangles.
struct Block {
    corner: [i32; 2],
    vertices: Vec<[u8; 2]>,
    triangles: Vec<[u8; 3]>,
}

/// The block at `corner`, in half cells of its ring from the center. A cell that shares an edge
/// with the `hole` meets two cells of the ring inside along it, so it is three triangles around
/// that edge's midpoint, and no vertex lies inside another triangle's edge.
fn block(corner: [i32; 2], hole: bool) -> Block {
    let mut index = HashMap::new();
    let mut out = Block {
        corner,
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    let on_hole = |p: [i32; 2]| hole && p[0].abs().max(p[1].abs()) == HOLE;
    for j in 0..CELLS {
        for i in 0..CELLS {
            // Around the cell, counterclockwise from above.
            let mut corners = [[i, j], [i, j + 1], [i + 1, j + 1], [i + 1, j]]
                .map(|c| [corner[0] + 2 * c[0], corner[1] + 2 * c[1]]);
            let mut vertex = |at: [i32; 2]| {
                *index.entry(at).or_insert_with(|| {
                    out.vertices
                        .push([(at[0] - corner[0]) as u8, (at[1] - corner[1]) as u8]);
                    (out.vertices.len() - 1) as u8
                })
            };
            let beside = (0..4).find(|&e| on_hole(corners[e]) && on_hole(corners[(e + 1) % 4]));
            let Some(first) = beside else {
                let [a, b, c, d] = corners.map(&mut vertex);
                out.triangles.extend([[a, b, d], [d, b, c]]);
                continue;
            };
            corners.rotate_left(first);
            let [a, b, c, d] = corners;
            let m = vertex([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
            let [a, b, c, d] = [a, b, c, d].map(&mut vertex);
            out.triangles.extend([[m, b, c], [m, c, d], [m, d, a]]);
        }
    }
    out
}

/// The first ring's blocks, or a later ring's without the `hole` in its middle.
fn ring(hole: bool) -> Vec<Block> {
    let inside = |b: i32| (BLOCKS / 4..BLOCKS - BLOCKS / 4).contains(&b);
    let mut out = Vec::new();
    for j in 0..BLOCKS {
        for i in 0..BLOCKS {
            if !(hole && inside(i) && inside(j)) {
                out.push(block([i, j].map(|b| 2 * CELLS * b - BORDER), hole));
            }
        }
    }
    out
}

/// The patches of a water surface: rings of quads around the viewer, which a tessellated
/// producer entry with the linked `OceanDisplacement` dices and displaces.
///
/// The rings reach the horizon, and past it to the water below what stands up to
/// [`tallest`](Self::tallest) m behind it. As the viewer climbs their cells widen with its
/// height, so a few hundred patch clusters cover the water from the beach to orbit.
pub struct OceanPatches {
    /// The narrowest a cell of the first ring is, m.
    pub cell: f32,
    /// The height, m, of the tallest thing whose foot in the water the viewer or its light may
    /// see past the horizon.
    pub tallest: f64,
    /// The water's generated edges in the renderer's longest, 4 unless set before
    /// [`desc`](Self::desc). The normals come from the cascades at each hit's own footprint, so
    /// the triangles need only show the waves' outlines; but where a crest is steeper than its
    /// triangles its reflections meet them, which draws thin dark lines on waves near the eye.
    /// Halving this thins the lines and takes about four times the clusters.
    pub dice_scale: f32,
    rings: u32,
    /// The first ring's cells and the rings of the last [`follow`](Self::follow).
    now: (f64, u32),
    inner: u32,
    outer: u32,
    block_vertices: u32,
    blocks: Allocation<PatchBlock>,
    vertices: Allocation<[u8; 2]>,
    triangles: Allocation<[u8; 3]>,
    pipeline: ComputePipeline,
}

/// The first ring's cells, m, and the rings that reach `reach` m from the center, at most
/// `rings`, for an eye `height` m over the water: a power of two times `cell`, at most a quarter
/// of the height unless the rings need wider ones to reach.
fn layout(cell: f64, rings: u32, height: f64, reach: f64) -> (f64, u32) {
    let border = 0.5 * f64::from(BORDER);
    let widen = (0.25 * height / cell).max(1.0).log2().floor();
    let widest = f64::from(1u32 << (rings - 1));
    let needed = (reach / (border * widest * cell)).max(1.0).log2().ceil();
    let first = cell * widen.max(needed).exp2();
    let count = 1 + (reach / (border * first)).max(1.0).log2().ceil() as u32;
    (first, count.min(rings))
}

impl OceanPatches {
    /// Patches whose first ring's cells are at least `cell` m wide, in at most `rings` rings, 1
    /// to 24. Over a plane they reach $12 \cdot 2^{\mathit{rings} - 1}$ cells from the viewer;
    /// over a sphere, the horizon.
    pub fn new(device: &Device, cell: f32, rings: u32) -> Result<Self> {
        assert!(cell > 0.0, "cells are wider than 0 m");
        assert!((1..=MAX_RINGS).contains(&rings), "1..={MAX_RINGS} rings");
        let (inner, outer) = (ring(false), ring(true));
        let mut blocks = Vec::new();
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        for b in inner.iter().chain(&outer) {
            blocks.push(PatchBlock {
                x: b.corner[0],
                z: b.corner[1],
                first_vertex: vertices.len() as u32,
                vertices: b.vertices.len() as u32,
                first_triangle: triangles.len() as u32,
                triangles: b.triangles.len() as u32,
            });
            vertices.extend(&b.vertices);
            triangles.extend(&b.triangles);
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
            tallest: 0.0,
            dice_scale: 4.0,
            rings,
            now: (f64::from(cell), 1),
            inner: inner.len() as u32,
            outer: outer.len() as u32,
            block_vertices: blocks.iter().map(|b| b.vertices).max().expect("blocks"),
            blocks: upload(device, &blocks, "ocean patch blocks")?,
            vertices: upload(device, &vertices, "ocean patch vertices")?,
            triangles: upload(device, &triangles, "ocean patch triangles")?,
            pipeline: device.create_compute_pipeline(&stage, "ocean patches")?,
        })
    }

    fn clusters(&self, rings: u32) -> u32 {
        self.inner + (rings - 1) * self.outer
    }

    /// The producer entry of these patches over `ocean`: tessellated and written every frame,
    /// traced as a dielectric of `materials`' first, whose consumer data is
    /// [`OceanState::data`], displaced through the linked `OceanDisplacement`, whose id is
    /// `displacement`, and placed by `transform`, which holds the transform of
    /// [`follow`](Self::follow)'s [`Placement`] and nothing over it.
    /// `max_clusters` and `max_vertices` bound what the tessellator dices the patches into.
    pub fn desc<'a>(
        &self,
        ocean: &OceanState,
        displacement: u8,
        materials: &'a [MaterialId],
        transform: (TransformGroupId, u32),
        max_clusters: u32,
        max_vertices: u32,
    ) -> ProducerDesc<'a> {
        let clusters = self.clusters(self.rings);
        ProducerDesc {
            max_clusters,
            max_vertices,
            update: ProducerUpdate::EveryFrame,
            tessellated: true,
            dice_scale: self.dice_scale,
            max_patch_clusters: clusters,
            max_patch_vertices: clusters * self.block_vertices,
            displacement,
            displacement_reach: ocean.reach(),
            opacity: Opacity::Dielectric,
            materials,
            transform,
            previous_positions: true,
            ..ProducerDesc::default()
        }
    }

    /// Centers the patches and `ocean` under a viewer at world point `eye` from the next
    /// [`record`](Self::record), and returns where the water then stands: move the transform
    /// group to its anchor and write its transform each frame, before scene compute. The center
    /// moves in steps of a first-ring cell.
    pub fn follow(&mut self, ocean: &mut OceanState, eye: DVec3) -> Placement {
        let chart = ocean.ocean().chart;
        let (at, height) = chart.locate(eye);
        let height = height.abs();
        // The angle at the sphere's center to the horizon of a point `h` m up.
        let dip = |h: f64| {
            let h = h / chart.radius;
            (h * (2.0 + h)).sqrt().atan()
        };
        let reach = if chart.radius.is_finite() {
            // No water farther around than a quarter shows over the horizon but to an eye far
            // out, whose rings past there are behind the sphere.
            let angle = (dip(height) + dip(self.tallest)).min(std::f64::consts::FRAC_PI_2);
            2.0 * chart.radius * (0.5 * angle).tan()
        } else {
            f64::INFINITY
        };
        let cell = f64::from(self.cell);
        self.now = if reach.is_finite() {
            layout(cell, self.rings, height, reach)
        } else {
            (cell, self.rings)
        };
        let step = self.now.0;
        ocean.follow((at / step).round() * step)
    }

    /// Records the kernel that emits the patches of entry `id`, after `ocean`'s
    /// [`OceanState::record`].
    pub fn record(
        &self,
        cx: &mut SceneCompute<'_, '_>,
        ocean: &OceanState,
        id: ProducerId,
    ) -> Result<()> {
        let producer = cx.producer_entry(id).expect("the entry is set");
        let (cell, rings) = self.now;
        let root = cx.put_root(&Root {
            scene: cx.root,
            ocean: ocean.block(),
            blocks: self.blocks.gpu(),
            vertices: self.vertices.gpu().cast(),
            triangles: self.triangles.gpu().cast(),
            producer,
            inner_blocks: self.inner,
            outer_blocks: self.outer,
            cell: cell as f32,
            hole: 0.5 * HOLE as f32,
            _pad: 0,
        })?;
        cx.cmd
            .dispatch(&self.pipeline, root, [self.clusters(rings), 1, 1]);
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
            for block in ring(r > 0) {
                assert!(block.vertices.len() <= 128 && block.triangles.len() <= 128);
                for t in &block.triangles {
                    let [a, b, c] = t.map(|v| {
                        let v = block.vertices[usize::from(v)];
                        [0, 1].map(|i| (block.corner[i] + i32::from(v[i])) << r)
                    });
                    // Twice the area, positive where (x, z) turns clockwise: up, with y up.
                    let twice = (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1]);
                    assert!(twice > 0, "ring {r} triangle {t:?} faces down or is empty");
                    area += twice;
                    for (from, to) in [(a, b), (b, c), (c, a)] {
                        *edges.entry((from, to)).or_default() += 1;
                    }
                }
            }
        }
        let reach = BORDER << (rings - 1);
        assert_eq!(area, 2 * (2 * reach) * (2 * reach));
        for (&(from, to), &n) in &edges {
            assert_eq!(n, 1, "edge {from:?} to {to:?} is used {n} times one way");
            let border = (0..2).any(|i| from[i] == to[i] && from[i].abs() == reach);
            assert_eq!(
                edges.contains_key(&(to, from)),
                !border,
                "edge {from:?} to {to:?}"
            );
        }
    }

    #[test]
    fn rings_reach_the_horizon_at_every_height() {
        let radius = 6.36e6;
        for i in 0..80 {
            let height = 0.5 * 1.3f64.powi(i);
            let angle = (radius / (radius + height)).acos();
            let reach = 2.0 * radius * (0.5 * angle).tan();
            let (cell, rings) = layout(0.5, 16, height, reach);
            let border = 0.5 * f64::from(BORDER) * cell * f64::from(1u32 << (rings - 1));
            assert!(
                border >= reach * (1.0 - 1e-12),
                "{height}: {border} of {reach}"
            );
            assert!(rings <= 16 && (cell <= 0.5 || cell <= 0.25 * height));
        }
    }
}
