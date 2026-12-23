//! The triangles that show a soft body, split into the clusters that orr draws.

use bytemuck::Pod;
use jolt::SoftBodyVertex;
use meshopt::VertexDataAdapter;
use orr::gpu::{self, Allocation, Device, MemoryKind};
use orr::math::Vec2;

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
    pub(crate) triangles: Allocation<u8>,
    pub(crate) first_face: Allocation<u32>,
    pub(crate) faces: Allocation<[u32; 2]>,
}

impl SoftBodySurface {
    /// `body` is the vertices of the [`SoftBodyMesh`](jolt::SoftBodyMesh), and `triangles` have
    /// their corners in `vertices`. They face the side that sees them wind counterclockwise.
    ///
    /// Triangles that share a vertex of the body are shaded as one smooth surface, so don't add
    /// reversed ones for the back of a cloth. A double-sided material shows it.
    ///
    /// Panics if there are no triangles, or if a corner or its vertex doesn't exist.
    pub fn new(
        gpu: &Device,
        body: &[SoftBodyVertex],
        vertices: &[SurfaceVertex],
        triangles: &[[u32; 3]],
    ) -> orr::Result<Self> {
        assert!(!triangles.is_empty(), "a surface has triangles");
        let on_body = triangles
            .iter()
            .map(|t| t.map(|corner| vertices[corner as usize].vertex));
        let (first_face, faces) = faces(body.len(), on_body);
        let positions = vertices.iter().map(|v| body[v.vertex as usize].position);
        let positions = positions.map(|at| at.to_array()).collect::<Vec<_>>();
        let positions = VertexDataAdapter::new(bytemuck::cast_slice(&positions), 12, 0);
        let split = meshopt::build_meshlets_spatial(
            triangles.as_flattened(),
            &positions.expect("whole positions"),
            CLUSTER_VERTICES,
            CLUSTER_TRIANGLES / 4,
            CLUSTER_TRIANGLES,
            0.5,
        );
        let clusters = split.meshlets.iter().map(|k| SurfaceCluster {
            first_vertex: k.vertex_offset,
            vertex_count: k.vertex_count,
            first_corner: k.triangle_offset,
            triangle_count: k.triangle_count,
        });
        let corners = split.vertices.iter().map(|&corner| {
            let SurfaceVertex { vertex, uv } = vertices[corner as usize];
            soft_body::SurfaceVertex {
                vertex,
                uv: uv.to_array(),
            }
        });
        Ok(Self {
            body_vertices: body.len(),
            vertices: table(gpu, "soft body surface", &corners.collect::<Vec<_>>())?,
            clusters: table(gpu, "soft body surface", &clusters.collect::<Vec<_>>())?,
            triangles: table(gpu, "soft body surface", &split.triangles)?,
            first_face: table(gpu, "soft body surface", &first_face)?,
            faces: table(gpu, "soft body surface", &faces)?,
        })
    }
}

/// Memory with `values` for the GPU to read.
pub(crate) fn table<T: Pod>(
    gpu: &Device,
    name: &str,
    values: &[T],
) -> Result<Allocation<T>, gpu::Error> {
    let count = values.len() as u64;
    let mut table = gpu.gpu_malloc(MemoryKind::Upload, count, name)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_list_the_corners_around_a_vertex() {
        let (first, faces) = faces(5, [[0, 1, 2], [2, 1, 3]].into_iter());
        assert_eq!(first, [0, 1, 3, 5, 6, 6]);
        assert_eq!(faces, [[1, 2], [2, 0], [3, 2], [0, 1], [1, 3], [2, 1]]);
    }
}
