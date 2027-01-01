/// The clusters of particle producer entries a view's culling kept, for transparency hooks:
/// one mesh workgroup per cluster of the view's particle list, which leaves out those outside the
/// frustum or wholly behind the opaque surfaces the view shows. The pixel stage finds its
/// surface with `primary_hit` on the cluster, user words included. Smoke entries' clusters are
/// listed apart, for the froxels. A point entry's cluster is POINT_GROUP of its points, each a
/// square of two triangles that holds the disc it is drawn as; a hook multiplies the opacity it
/// draws by the hit's `coverage`.
module particles;

import orr_shaders.abi;
import orr_scene.producer;
import orr_scene.scene_may;
__exported import orr_scene.visibility;

/// A particle cluster's draw: its visible cluster, batch and entry-to-eye placement.
public struct ParticleDraw
{
    uint visible;           ///< in the view's visible clusters
    VisibleCluster vc;          ///< the visible cluster
    ProducerBatch batch;        ///< the cluster's producer batch
    ProducerClusterGpu cluster; ///< the producer cluster
    Placement placement;        ///< the entry relative to the view's eye
}

/// The draw of mesh workgroup `group` of a particle draw with the raster record `r` it took;
/// false past the list.
public bool particle_draw(SceneRoot* s, ViewConstants* v, RasterGpu* r, uint3 group, out ParticleDraw d)
{
    d = ParticleDraw();
    uint index = grid_index(group) + r.draw_first;
    return index < r.counts[COUNT_PARTICLES] && listed_draw(s, v, r, r.particles[index], d);
}

/// The draw of workgroup `group` of the smoke clusters; false past the list.
public bool smoke_draw(SceneRoot* s, ViewConstants* v, RasterGpu* r, uint3 group, out ParticleDraw d)
{
    d = ParticleDraw();
    uint index = grid_index(group);
    return index < r.counts[COUNT_SMOKE] && listed_draw(s, v, r, r.smoke[index], d);
}

bool listed_draw(SceneRoot* s, ViewConstants* v, RasterGpu* r, uint visible, inout ParticleDraw d)
{
    d.visible = visible;
    d.vc = load_visible(s, r.gbuffer, visible);
    uint entry;
    if (!visible_producer(s, d.vc, entry))
        return false;
    d.batch = s.batches[entry];
    if (may2(MAY2_POINTS) && d.batch.points != 0)
    {
        // Four corners and two triangles per point.
        uint first = d.vc.cluster * POINT_GROUP;
        uint n = min(emitted_points(d.batch) - min(first, emitted_points(d.batch)), POINT_GROUP);
        d.cluster.first_vertex = first;
        d.cluster.vertex_count = uint16_t(4 * n);
        d.cluster.tri_count = uint8_t(2 * n);
    }
    else
        d.cluster = d.batch.clusters[d.vc.cluster];
    return visible_placement(s, v, d.vc, false, d.placement);
}

/// Vertex `i` of the draw in jittered clip space. A point the raster draws not at all, one not
/// valid or holding the eye, has its corners at one place, which covers no pixel.
public float4 particle_vertex(ViewConstants* v, ParticleDraw d, uint i)
{
    float3 q;
    if (may2(MAY2_POINTS) && d.batch.points != 0)
    {
        float pixels = pixels_per_radian(v);
        PointDraw p;
        uint point = d.cluster.first_vertex + i / 4;
        if (!point_draw(d.batch, d.placement, point, pixels, p))
            return float4(0.0, 0.0, 0.0, 1.0);
        q = point_corner(p, pixels, i % 4);
    }
    else
        q = place(d.placement, d.batch.positions[d.cluster.first_vertex + i]);
    return mul(v.clip_from_view_jittered, float4(view_from_relative(v, q), 1.0));
}

/// The cluster-local corners of triangle `t` of the draw.
public uint3 particle_triangle(ParticleDraw d, uint t)
{
    if (may2(MAY2_POINTS) && d.batch.points != 0)
    {
        uint first = 4 * (t / 2);
        return (t & 1) == 0 ? uint3(first, first + 1, first + 2) : uint3(first, first + 2, first + 3);
    }
    return cluster_corners(d.cluster, t);
}
