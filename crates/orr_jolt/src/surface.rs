//! The triangles that show a soft body, split into the clusters that orr draws.

use bytemuck::Pod;
use jolt::SoftBodyVertex;
use orr::gpu::{Allocation, Device, MemoryKind};
use orr::math::{Vec2, Vec3};
use rustc_hash::FxHashMap;

use crate::shaders::soft_body::{self, SurfaceCluster};

/// The most that a cluster of a producer entry holds.
const CLUSTER_TRIANGLES: usize = 128;
const CLUSTER_VERTICES: usize = 256;

/// A corner that triangles of a [`SoftBodySurface`] can share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceVertex {
    /// The vertex of the soft body that it moves with. Where a texture has a seam, several with
    /// different `uv`s share one.
    pub vertex: u32,
    /// Where the material's textures are read.
    pub uv: Vec2,
}

/// What shows soft bodies made of one mesh, for [`Simulation::show_soft_body`].
///
/// [`Simulation::show_soft_body`]: crate::Simulation::show_soft_body
pub struct SoftBodySurface {
    /// The number of vertices in the soft body.
    pub(crate) body_vertices: usize,
    pub(crate) vertices: Allocation<soft_body::SurfaceVertex>,
    pub(crate) clusters: Allocation<SurfaceCluster>,
    pub(crate) triangles: Allocation<[u8; 3]>,
    pub(crate) first_face: Allocation<u32>,
    pub(crate) faces: Allocation<[u32; 2]>,
}

impl SoftBodySurface {
    /// `body` is the vertices of the [`SoftBodyMesh`](jolt::SoftBodyMesh), and `triangles` have
    /// their corners in `vertices`. They face the side that sees them wind counterclockwise.
    ///
    /// Panics if there are no triangles, or if a corner or its vertex doesn't exist.
    pub fn new(
        gpu: &Device,
        body: &[SoftBodyVertex],
        vertices: &[SurfaceVertex],
        triangles: &[[u32; 3]],
    ) -> orr::Result<Self> {
        assert!(!triangles.is_empty(), "a surface has triangles");
        let clusters = Clusters::new(triangles, |corner| {
            body[vertices[corner as usize].vertex as usize].position
        });
        let corners = clusters.vertices.iter().map(|&corner| {
            let SurfaceVertex { vertex, uv } = vertices[corner as usize];
            soft_body::SurfaceVertex {
                vertex,
                uv: uv.to_array(),
            }
        });
        let on_body = triangles
            .iter()
            .map(|t| t.map(|corner| vertices[corner as usize].vertex));
        let (first_face, faces) = faces(body.len(), on_body);
        Ok(Self {
            body_vertices: body.len(),
            vertices: table(gpu, &corners.collect::<Vec<_>>())?,
            clusters: table(gpu, &clusters.clusters)?,
            triangles: table(gpu, &clusters.triangles)?,
            first_face: table(gpu, &first_face)?,
            faces: table(gpu, &faces)?,
        })
    }
}

fn table<T: Pod>(gpu: &Device, values: &[T]) -> orr::Result<Allocation<T>> {
    let count = values.len() as u64;
    let mut table = gpu.gpu_malloc(MemoryKind::Upload, count, "soft body surface")?;
    table
        .as_mut_slice()
        .expect("mapped")
        .copy_from_slice(values);
    Ok(table)
}

/// For each of `count` vertices and one more, where its part of the second list starts: the other
/// two corners of each of the `triangles` around it, in their winding.
fn faces(
    count: usize,
    triangles: impl Iterator<Item = [u32; 3]> + Clone,
) -> (Vec<u32>, Vec<[u32; 2]>) {
    let mut first = vec![0; count + 1];
    for vertex in triangles.clone().flatten() {
        first[vertex as usize + 1] += 1;
    }
    for i in 0..count {
        first[i + 1] += first[i];
    }
    let mut next = first.clone();
    let mut faces = vec![[0; 2]; first[count] as usize];
    for [a, b, c] in triangles {
        for [at, others @ ..] in [[a, b, c], [b, c, a], [c, a, b]] {
            let next = &mut next[at as usize];
            faces[*next as usize] = others;
            *next += 1;
        }
    }
    (first, faces)
}

/// Triangles in groups that orr can build, each with vertices of its own.
#[derive(Default)]
struct Clusters {
    clusters: Vec<SurfaceCluster>,
    /// Of the first cluster, then of the next.
    vertices: Vec<u32>,
    /// Corners in the vertices of their cluster.
    triangles: Vec<[u8; 3]>,
}

impl Clusters {
    fn new(triangles: &[[u32; 3]], position: impl Fn(u32) -> Vec3) -> Self {
        let center = |t: &[u32; 3]| t.iter().map(|&corner| position(corner)).sum::<Vec3>() / 3.0;
        let mut placed = triangles
            .iter()
            .map(|t| (center(t), *t))
            .collect::<Vec<_>>();
        let mut clusters = Self::default();
        clusters.split(&mut placed);
        clusters
    }

    /// Halves `triangles` across their longest side until the parts fit into a cluster. All but the
    /// last are full if their vertices let them.
    fn split(&mut self, triangles: &mut [(Vec3, [u32; 3])]) {
        let count = triangles.len();
        if count <= CLUSTER_TRIANGLES && self.push(triangles) {
            return;
        }
        let half = match count.div_ceil(CLUSTER_TRIANGLES) {
            1 => count / 2,
            clusters => clusters / 2 * CLUSTER_TRIANGLES,
        };
        let centers = || triangles.iter().map(|(center, _)| *center);
        let low = centers().fold(Vec3::INFINITY, Vec3::min);
        let high = centers().fold(Vec3::NEG_INFINITY, Vec3::max);
        let axis = (high - low).max_position();
        triangles.select_nth_unstable_by(half, |(a, _), (b, _)| a[axis].total_cmp(&b[axis]));
        let (near, far) = triangles.split_at_mut(half);
        self.split(near);
        self.split(far);
    }

    /// Adds `triangles` as one cluster, unless they have too many vertices.
    fn push(&mut self, triangles: &[(Vec3, [u32; 3])]) -> bool {
        let first_vertex = self.vertices.len();
        let first_triangle = self.triangles.len();
        let mut local = FxHashMap::default();
        for (_, triangle) in triangles {
            let corners = triangle.map(|corner| {
                *local.entry(corner).or_insert_with(|| {
                    self.vertices.push(corner);
                    self.vertices.len() - 1 - first_vertex
                }) as u8
            });
            self.triangles.push(corners);
        }
        if local.len() > CLUSTER_VERTICES {
            self.vertices.truncate(first_vertex);
            self.triangles.truncate(first_triangle);
            return false;
        }
        self.clusters.push(SurfaceCluster {
            first_vertex: first_vertex as u32,
            vertex_count: local.len() as u32,
            first_triangle: first_triangle as u32,
            triangle_count: triangles.len() as u32,
        });
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// A square of `side` by `side` quads.
    fn grid(side: u32) -> Vec<[u32; 3]> {
        let quads = (0..side).flat_map(|y| (0..side).map(move |x| y * (side + 1) + x));
        let triangles = quads.flat_map(|i| {
            let above = i + side + 1;
            [[i, i + 1, above], [i + 1, above + 1, above]]
        });
        triangles.collect()
    }

    /// The triangles of `clusters` with the corners they came from, starting at the least.
    fn triangles(clusters: &Clusters) -> HashSet<[u32; 3]> {
        let mut all = HashSet::new();
        for k in &clusters.clusters {
            assert!(k.triangle_count as usize <= CLUSTER_TRIANGLES);
            assert!(k.vertex_count as usize <= CLUSTER_VERTICES);
            let vertices = &clusters.vertices[k.first_vertex as usize..][..k.vertex_count as usize];
            let first = k.first_triangle as usize;
            for triangle in &clusters.triangles[first..][..k.triangle_count as usize] {
                assert!(all.insert(sorted(triangle.map(|corner| vertices[corner as usize]))));
            }
        }
        all
    }

    fn sorted(mut triangle: [u32; 3]) -> [u32; 3] {
        let least = (0..3).min_by_key(|&i| triangle[i]).unwrap();
        triangle.rotate_left(least);
        triangle
    }

    #[test]
    fn clusters_hold_every_triangle_once() {
        let side = 40;
        let source = grid(side);
        let position = |i: u32| Vec3::new((i % (side + 1)) as f32, (i / (side + 1)) as f32, 0.0);
        let clusters = Clusters::new(&source, position);
        assert_eq!(
            triangles(&clusters),
            source.iter().copied().map(sorted).collect()
        );
        assert_eq!(
            clusters.clusters.len(),
            source.len().div_ceil(CLUSTER_TRIANGLES)
        );
    }

    #[test]
    fn triangles_without_shared_vertices_take_more_clusters() {
        let source = (0..CLUSTER_TRIANGLES as u32)
            .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
            .collect::<Vec<_>>();
        let clusters = Clusters::new(&source, |i| Vec3::X * i as f32);
        assert_eq!(triangles(&clusters), source.iter().copied().collect());
        assert_eq!(clusters.clusters.len(), 2);
    }

    #[test]
    fn faces_list_the_corners_around_a_vertex() {
        let (first, faces) = faces(5, [[0, 1, 2], [2, 1, 3]].into_iter());
        assert_eq!(first, [0, 1, 3, 5, 6, 6]);
        assert_eq!(faces, [[1, 2], [2, 0], [3, 2], [0, 1], [1, 3], [2, 1]]);
    }
}
