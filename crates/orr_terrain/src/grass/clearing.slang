// Clearings: discs where grass is kept off, such as around a trunk or under a rock. A disc
// clears its core and lets grass back in across its fade band. It can also cap blade height
// by direction and distance from its center through a profile, a polar grid of heights such
// as the underside of a shrub's foliage. A tile holds the discs that reach it.
module clearing;

import orr_terrain.grass.noise;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;

// Discs a tile holds at most.
[Host] public static const uint TILE_CLEARINGS = 16;
// A profile cell whose samples all lie this low above a blade's ground clears the blade.
static const float FLAT_HEIGHT_CAP = 0.001;

public struct Clearing
{
    public float2 center;       // m from the first corner of the tile that holds it
    public float radius;        // m: the bare core
    public float fade;          // m: the band past the core that grass returns across
    public float reach;         // m: no effect farther from the center
    public float edge_noise;    // how far the clearing's outline wobbles, as a share of its distance from the center, at most 0.5
    public float profile_noise; // the same for the profile's
    public uint seed;           // sets the wobble apart from other discs'
    public uint profile;        // the profile's row in its low 16 bits, and above them the table it is a row of
    public float relaxed;       // m from the center where the profile has let go; 0 without a profile
    public float turns;         // the profile's +x, in turns from the field's +x toward its +z
    public float origin;        // m: the world height the profile's samples are above
    public float scale;         // a factor on the profile's samples
}

// The discs that reach one tile. A slot serves the world tiles that share its place modulo
// the table's side, so it names the one it holds.
public struct ClearingTile
{
    public int tile_x;
    public int tile_z;
    public uint count;
    public uint _pad0;
    public Clearing discs[TILE_CLEARINGS];
}

// The profile table: `count` rows of `stride` floats, each its ring count, its sector count
// and then its samples ring by ring.
public struct Profiles
{
    public float* rows;
    public uint count;
    public uint stride;
    public uint table;          // which table this is, as `Clearing.profile` names it
}

// A blade `height` tall under profile `row` at `u` of the distance where the profile has let
// go and `turns` of a turn from its +x, the row's samples times `scale` plus `lift` (the
// profile's origin above the blade's ground): x its height under the cap, bilinear between
// the four samples about it and rising to `height` across one ring step past the outer
// ring; y 1 where those four samples hold grass flat. A row of another table caps nothing.
float2 profile_cap(Profiles t, uint row, float u, float turns, float scale, float lift, float height)
{
    if ((row >> 16) != t.table)
        return float2(height, 0.0);
    float* samples = t.rows + (row & 0xffff) * t.stride;
    uint rings = uint(samples[0]);
    uint sectors = uint(samples[1]);
    uint last = rings - 1;
    float q = clamp(u * float(rings), 0.0, float(rings));
    uint i = min(uint(q), last);
    float f = q - float(i);
    float s = (turns - floor(turns)) * float(sectors);
    uint j0 = min(uint(s), sectors - 1);
    float g = s - float(j0);
    uint j1 = (j0 + 1) % sectors;
    float h00 = samples[2 + i * sectors + j0] * scale + lift;
    float h01 = samples[2 + i * sectors + j1] * scale + lift;
    float here = lerp(clamp(h00, 0.0, height), clamp(h01, 0.0, height), g);
    float next = height;
    float flat = 0.0;
    if (i < last)
    {
        float h10 = samples[2 + (i + 1) * sectors + j0] * scale + lift;
        float h11 = samples[2 + (i + 1) * sectors + j1] * scale + lift;
        next = lerp(clamp(h10, 0.0, height), clamp(h11, 0.0, height), g);
        if (max(max(h00, h01), max(h10, h11)) <= FLAT_HEIGHT_CAP)
            flat = 1.0;
    }
    return float2(lerp(here, next, f), flat);
}

// Disc `c` for a blade `height` tall rooted `offset` from its center, `lift` the profile's
// origin above the blade's ground: x the share of grass the disc lets stand (0 in its core,
// 1 past its fade, 0 where its profile holds grass flat), y the blade's height under its
// profile. Edge noise scales the distance by a smooth noise sized to the disc, so both
// outlines wobble.
public float2 clearing_effect(Profiles t, Clearing c, float2 offset, float lift, float height)
{
    float outer = c.radius + c.fade;
    float noise = 0.0;
    if (max(c.edge_noise, c.profile_noise) > 0.0)
    {
        float wavelength = max(0.5 * max(outer, c.relaxed), 0.25);
        noise = 2.0 * uniform_noise(offset / wavelength + 64.0 * float2(pcg_float(c.seed), pcg_float(c.seed + 1))) - 1.0;
    }
    float dist = length(offset);
    float stand = smoothstep(c.radius, outer, dist * (1.0 + c.edge_noise * noise));
    float capped = height;
    if (c.relaxed > 0.0)
    {
        float d = dist * (1.0 + c.profile_noise * noise);
        float turns = (dist > 0.0 ? atan2(offset.y, offset.x) * INV_TWO_PI : 0.0) - c.turns;
        float2 profile = profile_cap(t, c.profile, d / c.relaxed, turns, c.scale, lift, height);
        capped = profile.x;
        if (profile.y > 0.0)
            stand = 0.0;
    }
    return float2(stand, capped);
}
