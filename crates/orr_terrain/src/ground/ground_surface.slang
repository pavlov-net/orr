// The ground's surface: each hit shows the layer that wins there (`layers.slang`) as the standard
// surface shades that layer's own material, tinted, and darker and smoother where it is wet.
//
// A hit's uv is its x and z on the flat patch it came from, so the layers are chosen for the point
// the displacement moved, not for where it moved it: what is seen on a stone is the stone's.
//
// The shading frame is that of the land and the blocks its rock breaks into, not the triangles'. A
// layer's normal map holds all of its relief, whatever part of it the triangles have at the distance.
module ground_surface;

import orr_scene;
import orr_shaders.math;
import orr_shaders.packing;
import orr_terrain.grass.inputs;
import orr_terrain.ground.layers;

// How much longer than it is wide a hit's footprint may be before the land is read coarser for it.
static const float SLENDER = 8.0;
// The share of the light in wet ground that its film of water throws back into it: Lekner and Dorf
// 1988, for water over a diffuse surface.
static const float FILM_RETURNS = 0.47;
// m: how far the water's edge creeps up what stands out of it.
static const float FILM = 0.002;
static const float WATER_ROUGHNESS = 0.03;
// The steps in which a hit's share of water, how wet it is and its roughness are handed on: together as
// many as a float counts.
static const float WATER_STEPS = 1023.0;
static const float WET_STEPS = 127.0;
static const float ROUGH_STEPS = 127.0;

// What a hit keeps from `pick` for `adjust`.
public struct KeptGround
{
    float3 tint;
    float water; // 0 to 1: how much of it lies under water
    float wet;   // 0 to 1
    float rough; // 0 to 1: the roughness that the land's slopes too fine to show come to
    Cover grass;

    // No word holds the bits of a float that isn't a number.
    float4 packed()
    {
        uint3 w = uint3(as_halves(tint.rg), as_halves(float2(0.0, tint.b)), as_halves(float2(grass.palette, grass.height)));
        w.y |= pack_unorm8(grass.density) << 8 | pack_unorm8(grass.dryness);
        float rest = round(WATER_STEPS * water) * (WET_STEPS + 1.0) + round(WET_STEPS * wet);
        return float4(asfloat(w), rest * (ROUGH_STEPS + 1.0) + round(ROUGH_STEPS * rough));
    }

    static KeptGround of(float4 own)
    {
        uint3 w = asuint(own.xyz);
        KeptGround k;
        k.tint = float3(halves(w.x), halves(w.y).y);
        uint rest = uint(own.w);
        k.rough = float(rest % 128) / ROUGH_STEPS;
        k.wet = float(rest / 128 % 128) / WET_STEPS;
        k.water = float(rest / (128 * 128)) / WATER_STEPS;
        float2 grows = halves(w.z);
        k.grass = { unpack_unorm8(w.y >> 8), grows.y, grows.x, unpack_unorm8(w.y) };
        return k;
    }
}

public struct GroundSurface : ISurface
{
    override static void pick(inout SurfaceInput i, inout float4 own, bool report)
    {
        GroundGpu* g = (GroundGpu*)i.data;
        float3 px, py;
        hit_footprint(i, px, py);
        float3 lying = i.object_position;
        float3 normal = i.normal;
        if (g.bent != 0)
        {
            lying = chart_lowered(float2(g.center_x, g.center_z), g.curvature, float(g.origin_y), lying);
            ChartPoint r = ground_rest(g, lying.xz);
            normal = world_to_ground(g, r, normal);
            px = world_to_ground(g, r, px);
            py = world_to_ground(g, r, py);
        }
        float a = length(px);
        float b = length(py);
        // Only what the camera sees is worth reading heights for: elsewhere each candidate shows as
        // often as it covers the ground, on rock as smooth as its triangles' corners have it.
        bool heights = camera_sees(i.context.kind);
        uint4 words[3];
        displaced_words(i, words);
        float3 w = float3(1.0 - i.barycentrics.x - i.barycentrics.y, i.barycentrics);
        GroundPoint p = ground_point(g, words, w, i.uv[0].uv, max(min(a, b), max(a, b) / SLENDER), lying, normal);
        Softness soft = { 1.0, 1.0 };
        if (heights)
            soft = ground_softness(g, p);
        Contest contest = Contest(i.context.chance);
        Steps steps = Steps(px, py);
        // The ground's space is the world's but for where it lies, and its patches have no colors. Said
        // here, nothing has to be kept of either while the layers are gone through.
        i.vertex_color = float4(1.0);
        i.object_to_render = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        i.object_normal = p.normal;
        enter_layers(g, i.scene, p, steps, soft, heights, report, false, contest);

        LayerPlace won = contest.won;
        GroundLayer* l = g.layers + won.layer();
        i.material = l.material;
        float2 turn = won.turn(l);
        i.uv[0] = i.uv[1] = place_footprint(l, won, turn, steps, i.context.tap);

        float3 n = p.normal;
        float3 u, v;
        place_axes(turn, won.axis(), u, v);
        float3 t = safe_normalize(u - n * dot(u, n), u);
        // A normal map's y grows against v.
        float side = dot(cross(n, t), v) < 0.0 ? 1.0 : -1.0;
        if (g.bent != 0)
        {
            ChartPoint r = ground_rest(g, p.at.xz);
            n = ground_to_world(g, r, n);
            t = ground_to_world(g, r, t);
            i.object_normal = n;
        }
        i.normal = i.frame_normal = i.coat_frame_normal = n;
        i.tangent = i.coat_tangent = float4(t, side);

        float stops = l.variation > 0.0 ? l.variation * color_noise(g, p.land, won.layer()) : 0.0;
        stops += l.bands * p.shade;
        // Of heights not read, or read coarsely, some lie under the water: as many as if they were
        // spread evenly.
        float lost = p.room * p.room * (heights ? lost_variance(*l, p.land.step) : l.spread * l.spread);
        float water = saturate(0.5 + 0.5 * (p.cover.water - contest.height) / (FILM + sqrt(3.0 * lost)));
        // A GGX lobe of roughness r has slopes of variance r^4 over both axes.
        float strays = Land.strays(g.land, p.land.xz, p.land.step, -p.out.xz / p.out.y);
        KeptGround k = { p.cover.tint * exp2(stops), water, saturate(p.cover.wet), min(sqrt(sqrt(strays)), 1.0), p.cover.grass };
        own = k.packed();
    }

    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        KeptGround k = KeptGround.of(s.own);
        s.base_color = saturate(s.base_color * k.tint);
        if (k.rough > 0.0)
        {
            float2 r = float2(s.specular_roughness, k.rough) * float2(s.specular_roughness, k.rough);
            s.specular_roughness = min(sqrt(length(r)), 1.0);
        }
        float wet = lerp(k.wet, 1.0, k.water);
        if (wet <= 0.0)
            return;
        float3 soaked = s.base_color * (1.0 - FILM_RETURNS) / (1.0 - FILM_RETURNS * s.base_color);
        s.base_color = lerp(s.base_color, soaked, wet * (1.0 - s.metalness));
        // Water fills the finest of the surface first, then lies over it level.
        s.specular_roughness *= lerp(1.0, 0.45, wet);
        s.specular_roughness = lerp(s.specular_roughness, WATER_ROUGHNESS, k.water);
        float3 up = float3(0.0, 1.0, 0.0);
        GroundGpu* g = (GroundGpu*)i.data;
        if (g.bent != 0)
        {
            float3 e = chart_up(g.curvature, float(g.origin_y), i.object_position);
            up = g.along_x.xyz * e.x + g.up.xyz * e.y + g.along_z.xyz * e.z;
        }
        s.normal = safe_normalize(lerp(s.normal, up, k.water), i.frame_normal);
    }
}
