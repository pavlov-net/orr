// How orr's kernels shade a field's blades: each by the color its palette entry has where the
// blade is rooted. Where a patch's cover is partial, the blades that stand are told apart one
// by one, by the cover and the clearings at their roots.
//
// Uv set 0 holds where the blade is rooted (`patch_root`), which a foliage card records of the
// blade it shows too.
module blade_surface;

import orr_scene;
import orr_shaders.math;
import orr_terrain.grass.blades;
import orr_terrain.grass.inputs;
import orr_terrain.grass.palette;

// The point of a blade that a ray met and its root's place on the patch's plane, in the field's
// space.
public struct Rooted
{
    public float3 root;
    public float3 hit;
}

Rooted rooted(Field* f, SurfaceInput i)
{
    GroupGpu* g = i.scene.groups + f.group;
    float2 at = patch_root(i.uv[0].uv);
    Rooted r;
    r.hit = view_relative(i.cell, i.offset, g.anchor_cell, g.anchor_offset, uint(i.scene.origin_cell.w));
    r.root = r.hit + mul(i.object_to_render, float3(at.x, 0.0, at.y) - i.object_position);
    return r;
}

public struct BladeSurface : ISurface
{
    public override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        Field* f = (Field*)i.data;
        float2 at = rooted(f, i).root.xz;
        uint seed = blade_seed(i.uv[0].uv);
        Cover cover = Site.cover(f.site, at);
        PaletteEntry p = f.palettes[palette_pick(cover.palette, seed, f.palette_count)];
        float noise = palette_patch_noise(p, field_world(f, at), cover.dryness);
        s.base_color = blade_albedo(p, noise, cover.dryness, seed + 3);
    }

    public override static bool coverage(SurfaceInput i, out float coverage)
    {
        Field* f = (Field*)i.data;
        Rooted r = rooted(f, i);
        Cover cover = Site.cover(f.site, r.root.xz);
        Patch p = f.patches[i.instance - f.copies];
        float height = f.tallest * length(mul(i.object_to_render, float3(0.0, 1.0, 0.0))) / level_size(p.level);
        float2 left = clearings_at(f, r.root.xz, r.root.y, height);
        bool stands = cover.density * p.share * left.x > blade_threshold(i.uv[0].uv);
        coverage = stands && r.hit.y - r.root.y <= left.y ? 1.0 : 0.0;
        return true;
    }

    public override static uint coverage_reads(SurfaceInput i)
    {
        return COVERAGE_UV | COVERAGE_PLACE;
    }
}
