// What orr's kernels link for the blade field: `BladeGeometry` derives a drawn pixel's triangle
// again from its record's word and its primitive's id, and `BladeSurface` shades blades, drawn or
// traced, by the color their vertices' words carry. Drawn blades shade by their own rounded normals
// while rays trace what shades them, and past that wear the look of a stand of them
// (`orr_terrain.grass.stands`), as the ground does where none are drawn. A vertex's uv is a
// `BladePlace`.
module blade_surface;

import orr_terrain.grass.blades;
import orr_terrain.grass.noise;
import orr_terrain.grass.palette;
import orr_terrain.grass.stands;
import orr_shaders.math;
import orr_shaders.random;
import orr_scene.drawn;
import orr_scene.surface;

public struct BladeGeometry : IDrawn
{
    public static DrawnTriangle triangle(DrawnInput i)
    {
        Field* f = (Field*)i.data;
        uint item = f.items[i.word >> WORD_ITEM_SHIFT];
        bool tufts = (item & ITEM_TUFTS) != 0;
        uint steps = item_steps(item);
        uint per = tufts ? TUFT_ARMS : 2 * steps - 1;
        uint first = (i.word & WORD_RECORD_MASK) * RECORD_BLADES;
        uint index = item_slice(item) * SLICE + first + i.primitive / per;
        uint tile = item_tile(item);
        Blade b = blade_place(f, tile, index);
        uint page = f.pages[i.word >> WORD_ITEM_SHIFT];
        Rooted at;
        if (page != NO_PAGE)
            at = f.rooted[page * SLICE + index % SLICE];
        else
            at = blade_rooted(f, b);
        b.root.y = at.height;
        // As `blade_drawn` has it: from before what it is rooted on raises it.
        float away = distance(field_eye(f), b.root);
        blade_cover(b, uint2(at.cover, at.more));
        blade_grow(f, tile, b);
        float widen = blade_lod(f, item, b, away);
        BladeShape s = blade_shape(b.yaw);
        float3 sway = blade_sway(f, b, s, i.scene, false);
        float3 before = blade_sway(f, b, s, i.scene, true);
        BladePlace place = BladePlace(f, b);
        uint triangle = i.primitive % per;
        DrawnTriangle t;
        if (tufts)
        {
            uint word = tuft_word(f, b);
            float3 n = tuft_normal(s, b, sway, triangle);
            for (uint j = 0; j < 3; j++)
            {
                t.position[j] = tuft_point(s, b, widen, sway, 3 * triangle + j);
                t.previous[j] = tuft_point(s, b, widen, before, 3 * triangle + j);
                t.normal[j] = n;
                t.uv[j] = place.uv_of(float2(0.0, j == 2 ? 1.0 : 0.0));
                t.vertex_user[j] = word;
            }
        }
        else
        {
            BladeTone tone = blade_tone(f, b);
            uint3 corners = ribbon_triangle(triangle, steps);
            for (uint j = 0; j < 3; j++)
            {
                float2 at = ribbon_vertex(corners[j], steps);
                t.position[j] = blade_point(s, b, widen, sway, at);
                t.previous[j] = blade_point(s, b, widen, before, at);
                t.normal[j] = blade_normal(s, b, sway, at);
                t.uv[j] = place.uv_of(at);
                t.vertex_user[j] = tone_word(tone, at.y);
            }
        }
        // Of traced blades, which are no tufts, it is 0.
        t.cluster_user = tufts ? 1 : 0;
        // How far the drawn triangle may stray from what rays trace of its blade: nothing
        // where an exact cell traces it as drawn, a tuft's height from the chord through its
        // root, and a blade's sag from the chord through its root and tip.
        bool exact = !tufts && steps == FULL_STEPS && widen <= 1.0 && cell_exact(f, tile, index % CELL_COUNT)
            && blade_traced(f, b, cast_distance(f, b.root.xz));
        t.error = exact ? 0.0 : tufts ? BLADE_LENGTH * b.height : blade_sag(s, b, widen, sway);
        return t;
    }
}

// The share of a drawn blade that shades as its thin wall's subsurface, which holds the light it
// lets through; the rest reflects.
static const float THROUGH_SHARE = 0.5;

// Half the width of a blade's rib, over the blade's.
static const float RIB = 0.13;
// The veins to each side of it.
static const float VEINS = 5.0;
// How much a dry blade's blotches weigh over the whole of it.
static const float BLOTCHED = 0.285;

// The share of a span `pixel` wide about `x` that lies within `reach` of 0.
float covered(float x, float pixel, float reach)
{
    return saturate((min(x + 0.5 * pixel, reach) - max(x - 0.5 * pixel, -reach)) / pixel);
}

// Gives `s`, a blade of number `number`, what shows on its face from close up over the smooth color and normal
// of its vertices: a pale rib along its middle that lets little light through, veins beside it, streaks
// along it, and blotches where it has dried. Each fades out as a pixel grows over it and leaves the whole
// blade as bright as it is without. Returns the light that crosses the blade here, over its mean.
float blade_skin(SurfaceInput i, BladePlace place, inout PlainSurface s)
{
    float2 at = place.at;
    float2 pixel = max(abs(i.uv[0].dx) + abs(i.uv[0].dy), 1e-4);
    if (pixel.x >= 2.0)
        return 1.0;
    float rib = covered(at.x, pixel.x, RIB);
    float turn = PI * VEINS * at.x;
    float veins = (1.0 - rib) * saturate(1.0 - 0.5 * VEINS * pixel.x);
    // Cells of the streaks: about two across the blade and three along it.
    float3 noise = 2.0 * value_noise3(float2(at.x, 3.0 * at.y), place.number) - 1.0;
    float near = saturate(2.0 - pixel.x);
    // A leaf that has lost its green reflects as much red as green, and its skin breaks up.
    float dried = saturate(4.0 * (s.base_color.x / max(s.base_color.y, 1e-4) - 0.8));
    float3 blotch = float3(0.72, 0.6, 0.48) - 1.0;
    blotch = (1.0 + near * dried * smoothstep(0.1, 0.5, noise.y) * blotch) / (1.0 + near * dried * BLOTCHED * blotch);
    s.base_color *= (1.0 + 0.35 * near * noise.x + 0.3 * (rib - RIB) + 0.08 * veins * cos(2.0 * turn)) * blotch;
    // The tangent runs across the blade.
    s.normal = facing(safe_normalize(s.normal + i.tangent.xyz * (0.35 * veins * sin(2.0 * turn)), s.normal), -i.view_direction);
    return 1.0 - 0.5 * (rib - RIB) - 0.125 * veins * cos(2.0 * turn);
}

// A blade as a solid surface that lets no light through.
PlainSurface solid_blade(SurfaceInput i)
{
    MaterialGpu* m = i.scene.materials + i.material;
    PlainSurface s = PlainSurface();
    s.specular_color = m.specular_color;
    s.specular_weight = m.specular_weight;
    s.specular_ior = m.specular_ior;
    s.diffuse_roughness = m.diffuse_roughness;
    s.geometric_normal = i.geometric_normal;
    Field* f = (Field*)i.data;
    float2 w12 = i.barycentrics;
    float4 tone = unpack_tone(i.vertex_user.x) * (1.0 - w12.x - w12.y) + unpack_tone(i.vertex_user.y) * w12.x + unpack_tone(i.vertex_user.z) * w12.y;
    float3 base = tone.xyz;
    s.specular_roughness = tone.w;
    s.base_color = base;
    s.normal = facing(i.normal, -i.view_direction);
    return s;
}

/// Shades the blades the eye sees: thin walls that glow with the light on their far side.
public struct BladeSurface : ISurface
{
    public override static bool surface(SurfaceInput i, out PlainSurface s, out float depth_offset)
    {
        depth_offset = 0.0;
        s = solid_blade(i);
        Field* f = (Field*)i.data;
        BladePlace place = BladePlace(i.uv[0].uv);
        bool tuft = i.cluster_user != 0;
        float passes = tuft ? 1.0 : blade_skin(i, place, s);
        // A tuft stands for blades that face every way, so its arms never shade as single ones.
        if (tuft || place.stands)
        {
            wear_stand(s, f, i.object_position, -i.view_direction);
            return true;
        }
        float3 through = passes * light_through(f, s.base_color);
        if (any(through > 0.0))
        {
            s.own = float4(min(through / THROUGH_SHARE, 1.0), THROUGH_SHARE);
            s.base_color = min(s.base_color / (1.0 - THROUGH_SHARE), 1.0);
        }
        return true;
    }

    public override static void subsurface(SurfaceInput i, PlainSurface s, inout SubsurfaceLobe lobe)
    {
        lobe.weight = s.own.w;
        lobe.color = s.own.xyz;
        lobe.anisotropy = 1.0;
    }

    public override static void always_shades()
    {
    }
}

/// Shades the blades rays meet: solid, reflecting as much as a drawn blade reflects and lets
/// through together, so rays take the shortest hit shader.
public struct TracedBladeSurface : ISurface
{
    public override static bool surface(SurfaceInput i, out PlainSurface s, out float depth_offset)
    {
        depth_offset = 0.0;
        s = solid_blade(i);
        s.base_color = min(s.base_color + light_through((Field*)i.data, s.base_color), 1.0);
        return true;
    }

    public override static void always_shades()
    {
    }
}
