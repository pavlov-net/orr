// Places a field's patches for the frame: each fitted to the ground under it, leaning with the
// wind, and shown in the pieces that hold the share of its blades that the site's cover has there.
// Patches overlap softly, so shares that differ from one to the next blend across the ground.
// Where the cover breaks off or a clearing reaches, its blades are tested one by one instead. One
// thread per tile.
#include "orr_root.h"
import orr_scene;
import orr_shaders.math;
import orr_shaders.random;
import orr_terrain.grass.blades;
import orr_terrain.grass.inputs;
import orr_terrain.grass.palette;

// How far the cover may differ within a patch that is shown in pieces.
static const float STEEP = 0.5;

struct Root
{
    SceneRoot* scene;
    Field* field;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    if (id.x >= f.tile_count)
        return;
    Tile t = f.tiles[id.x];
    if (t.size == 0.0)
        return;
    float2 center = float2(t.x, t.z);
    float2 lo = center - t.reach;
    float2 hi = center + t.reach;

    // The plane through the ground at four points about the middle, by least squares.
    float arm = 0.5 * float(SPACING) * t.size;
    float a = Site.height(f.site, center + float2(-arm, -arm));
    float b = Site.height(f.site, center + float2(arm, -arm));
    float c = Site.height(f.site, center + float2(-arm, arm));
    float d = Site.height(f.site, center + float2(arm, arm));
    float2 slope = 0.25 * float2(b + d - a - c, c + d - a - b) / arm;
    float3 at = float3(center.x, 0.25 * (a + b + c + d), center.y);

    Cover cover = Site.cover(f.site, center);
    PaletteEntry p = f.palettes[min(uint(max(cover.palette, 0.0) + 0.5), f.palette_count - 1)];
    float noise = palette_patch_noise(p, field_world(f, center), cover.dryness);
    float scale = cover.height * stand_height_scale(p, noise, cover.dryness) * stand_unevenness(f, center);

    float2 span = Site.density_span(f.site, lo, hi);
    bool grown = span.y > 0.0 && scale > 0.0;
    uint shown = 0;
    if (grown && (span.y - span.x > STEEP || any_clearing(f, lo, hi)))
        shown = 1u << PIECE_TESTED;
    else if (grown)
    {
        // Eighths, rounded up or down by chance so that they are the cover's share on average.
        uint eighths = uint(saturate(cover.density) * t.share * 8.0 + pcg_float(asuint(t.turn)));
        shown = eighths >= 8 ? 1u << PIECE_WHOLE
            : ((eighths >> 2) << PIECE_HALF) | (((eighths >> 1) & 1) << PIECE_QUARTER) | ((eighths & 1) << PIECE_EIGHTH);
    }

    float2 turn = float2(cos(t.turn), sin(t.turn));
    float2 across = float2(-turn.y, turn.x);
    float3 x = t.size * float3(turn.x, dot(slope, turn), turn.y);
    float3 z = t.size * float3(across.x, dot(slope, across), across.y);
    GroupGpu* g = root.scene.groups + f.group;
    float3x4* rows[2] = { (float3x4*)g.current, (float3x4*)g.previous };
    float2 leans[2] = { wind_lean(f, f.wind, center), wind_lean(f, f.wind_before, center) };
    for (uint k = 0; k < 2; k++)
    {
        // The lean slides a blade's points sideways by their height and keeps its length.
        float2 lean = leans[k];
        float3 y = float3(lean.x, 1.0, lean.y) * (t.size * scale / sqrt(1.0 + dot(lean, lean)));
        float3x4 m = affine(transpose(float3x3(x, y, z)), at);
        for (uint j = 0; j < PIECES; j++)
            rows[k][PIECES * id.x + j] = (shown >> j & 1) != 0 ? m : float3x4(0.0);
    }
}
