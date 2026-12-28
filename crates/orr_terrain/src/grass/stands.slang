// Grass too far off to tell its blades apart: what a stand of them reflects of the sun and of the sky,
// and the plain surface that looks the same. Far blades and tufts wear it, and so does the ground
// that carries what the field leaves undrawn (`cover_with_grass`), so where one takes over from the
// other shows nothing.
module stands;

import orr_scene;
import orr_color.luminance;
import orr_shaders.math;
import orr_terrain.grass.bands;
__exported import orr_terrain.grass.blades;
import orr_terrain.grass.inputs;
import orr_terrain.grass.level_site;
import orr_terrain.grass.noise;
import orr_terrain.grass.palette;

// The stand is a layer of leaves that face every way alike, whose single reflections of the sun
// have a closed form. The rest is fitted to light traced through stands of the field's blades, from
// 120 to 750 to a m^2, that reflect up to 0.6 of the light and let through up to 0.6 of that.
// The sky's light on a blade nothing shades, over what it does to level ground, and how fast it
// fades on its way down.
static const float SKY_OPEN = 0.466;
static const float SKY_FADING = 1.563;
// The share of the light blades scatter that others meet again, and of what then leaves them, how
// much goes toward an eye and how much to the ground.
static const float MET_AGAIN = 0.539;
static const float SCATTERED = 0.181;
static const float DOWNWARD = 0.421;
// The light the ground reflects that a blade meets.
static const float FROM_GROUND = 0.34;

// The share of an even light that a smooth blade's surface mirrors, at its index of refraction of 1.5,
// and a cubic's terms that fit how a rougher one's falls: its facets shade each other, and what they
// lose goes into the blade.
static const float MIRRORED = 0.0917;
static const float2 MIRRORED_FALLS = float2(2.04, 1.266);
// What rough blades mirror back to the light, over what they'd mirror every way if they were smooth and
// mirrored all of it, 0.25; and how much faster it falls away from there on the roughest.
static const float ROUGH = 0.3;
static const float ROUGH_FALLS = 2.7;

// The least cosine to the ground's normal that a view or a light is read at.
static const float LEAST_COS = 0.02;
// The least cosine between a shading normal and the view.
static const float VIEW_MARGIN = 0.1;
// The spots per m of ground that show blades where others show what lies between them.
static const float SPOTS = 12.0;

// A stand of blades about a point.
public struct Stand
{
    public float depth;     // m^2: what the blades over a m^2 of ground hide of a plane, whichever way it faces
    public float3 reflects; // of the light that meets a blade, linear Rec.2020
    public float3 through;  // of it, what leaves on the blade's other side
    public float roughness; // the blades' specular roughness
}

// The share of an even light that a blade of `roughness` mirrors.
float mirrors(float roughness)
{
    return MIRRORED * (1.0 - roughness * roughness * (MIRRORED_FALLS.x - MIRRORED_FALLS.y * roughness));
}

// What a blade of `s` sends on, every way, of an even light that meets it.
float3 whole_albedo(Stand s)
{
    return lerp(s.reflects + s.through, 1.0, mirrors(s.roughness));
}

// What crosses a blade that reflects `albedo`, over the light that meets it. It meets more of the
// blade's pigment than light the blade turns back, so it leaves more saturated.
public float3 light_through(Field* f, float3 albedo)
{
    return f.translucency * albedo * sqrt(albedo / max(max_component(albedo), 1e-4));
}

// The stand that the field's candidates make where the ground lies at `at`, of normal `n`, and `cover`
// grows, drawn or not. Blades stand upright on a slope, so fewer share a m^2 of it.
Stand stand_at(Field* f, Cover cover, float3 at, float3 n)
{
    if (cover.density <= 0.0)
        return Stand();
    float2 world = field_world(f, at.xz);
    // The two entries around the cover's, by how near each is.
    float upper = frac(max(cover.palette, 0.0));
    float scale = 0.0;
    float4 tone = float4(0.0);
    for (uint k = 0; k < 2; k++)
    {
        float share = k == 0 ? 1.0 - upper : upper;
        if (share <= 0.0)
            continue;
        PaletteEntry p = f.palettes[palette_entry(cover.palette, float(k), f.palette_count)];
        float noise = palette_patch_noise(p, world, cover.dryness);
        scale += share * stand_height_scale(p, noise, cover.dryness);
        tone += share * stand_tone(p, noise, cover.dryness);
    }
    float height = f.height_mean * cover.height * scale;
    float2 left = height > 0.0 ? clearings_at(f, at, height) : float2(0.0);
    Stand s;
    s.depth = f.depth_per_height * saturate(cover.density) * left.x * left.y * saturate(n.y);
    s.reflects = tone.xyz;
    s.through = light_through(f, tone.xyz);
    s.roughness = tone.w;
    return s;
}

// How bright a stand's blades and the ground between them look, over a white ground's brightness
// under the same light at a right angle to it.
struct Lit
{
    float3 blades;
    float3 ground;
}

// The mean, over a layer that a ray meets `depth` of, of what is left of the ray.
float left_over(float depth)
{
    return depth > 1e-3 ? (1.0 - exp(-depth)) / depth : 1.0 - 0.5 * depth;
}

// Stand `s` on ground of albedo `soil`, under a light that does `level` to level ground and reaches the
// ground by the share `reaches`, whose blades show `once` of it after one reflection.
Lit lit_stand(Stand s, float3 soil, float3 once, float level, float reaches)
{
    float3 albedo = whole_albedo(s);
    float3 scattered = level * (1.0 - reaches) * albedo / (1.0 - MET_AGAIN * albedo);
    Lit o;
    o.ground = soil * (level * reaches + DOWNWARD * scattered);
    o.blades = once + albedo * (SCATTERED * scattered + FROM_GROUND * o.ground);
    return o;
}

// Under the sun along `l`, seen from along `v`, at cosines `cos_l` and `cos_v` to the ground's normal.
Lit sunlit(Stand s, float3 soil, float3 v, float3 l, float cos_v, float cos_l)
{
    // The mean cosine to the sun over the faces turned toward the eye, on the eye's side of a blade
    // and on its other one.
    float c = clamp(dot(v, l), -1.0, 1.0);
    float angle = acos(c);
    float across = sqrt(1.0 - c * c);
    float front = ((PI - angle) * c + across) / (1.5 * PI);
    float behind = (across - angle * c) / (1.5 * PI);
    // Blades that face every way mirror the sun every way alike but for Fresnel's reflection and for
    // how much of it their roughness hides: near grazing, and past the light on rougher ones. As blades
    // stand up, few faces lie level: they mirror less the higher the direction between the eye and the
    // sun, fitted as the rest.
    float half_cos = max(sqrt(0.5 + 0.5 * c), LEAST_COS);
    float up = min(0.5 * (cos_v + cos_l) / half_cos, 1.0);
    float standing = 1.0 - up * up * up * up * (1.0 - 0.5 * half_cos);
    float falls = ROUGH_FALLS * s.roughness * s.roughness * sqrt(s.roughness);
    float mirrored = ROUGH * pow(half_cos, falls) * standing * (0.04 + 0.96 * pow(1.0 - half_cos, 5.0));
    // Of the blades the eye sees, those the sun also reaches.
    float both = left_over(s.depth / cos_v + s.depth / cos_l) / left_over(s.depth / cos_v);
    float3 once = both * ((s.reflects * front + s.through * behind) * (1.0 - mirrors(s.roughness)) + mirrored);
    return lit_stand(s, soil, once, cos_l, exp(-s.depth / cos_l));
}

// Under an even sky that does 1 to level ground.
Lit skylit(Stand s, float3 soil, float cos_v)
{
    float open = SKY_OPEN * left_over(s.depth / cos_v + SKY_FADING * s.depth) / left_over(s.depth / cos_v);
    return lit_stand(s, soil, whole_albedo(s) * open, 1.0, exp(-SKY_FADING * s.depth));
}

// The normal nearest `up` that meets `l`, above `up`'s horizon, at cosine `c`: on that cone, the nearest
// that faces the viewer along `v` by VIEW_MARGIN, or the nearest to the viewer where none does.
float3 normal_lit(float3 up, float3 v, float3 l, float c)
{
    float s = sqrt(1.0 - c * c);
    float l_dot_v = dot(l, v);
    float3 v_across = v - l * l_dot_v;
    float v_length = length(v_across);
    float3 toward = up - l * dot(up, l);
    float toward_length = length(toward);
    if (toward_length < 1e-4)
    {
        toward = v_across;
        toward_length = v_length;
    }
    if (toward_length < 1e-4)
        return up;
    float3 side = toward / toward_length;
    float3 nearest = l * c + side * s;
    if (dot(nearest, v) >= VIEW_MARGIN || v_length < 1e-4)
        return nearest;
    // Turn about the light toward the viewer until the normal faces them.
    float3 e_v = v_across / v_length;
    float3 e_w = cross(l, e_v);
    float reach = (VIEW_MARGIN - c * l_dot_v) / max(s * v_length, 1e-6);
    float3 across = e_v;
    if (reach <= 1.0)
        across = e_v * reach + e_w * ((dot(side, e_w) < 0.0 ? -1.0 : 1.0) * sqrt(max(1.0 - reach * reach, 0.0)));
    return l * c + across * s;
}

// `n` leaned toward the viewer along `v` until it faces them by VIEW_MARGIN, so the edge of a blade that
// turns away from them never shades black.
public float3 facing(float3 n, float3 v)
{
    float c = dot(n, v);
    if (c >= VIEW_MARGIN)
        return n;
    return safe_normalize(n - v * c) * sqrt(1.0 - VIEW_MARGIN * VIEW_MARGIN) + v * VIEW_MARGIN;
}

// A stand under the field's sun and sky: how its blades and the ground look under each, and the ground's
// normal and the view they were worked out for.
struct Look
{
    Lit sun;
    Lit sky;
    float3 l;
    float3 n;
    float3 v;
}

Look look_of(Field* f, Stand s, float3 soil, float3 n, float3 v)
{
    Look o;
    o.l = float3(f.sun_x, f.sun_y, f.sun_z);
    o.n = n;
    o.v = v;
    float cos_v = max(dot(n, v), LEAST_COS);
    float cos_l = dot(n, o.l);
    o.sun = Lit();
    if (cos_l > 0.0)
        o.sun = sunlit(s, soil, v, o.l, cos_v, max(cos_l, LEAST_COS));
    o.sky = skylit(s, soil, cos_v);
    return o;
}

// The light the field's sun and sky do to a white surface of normal `normal` on ground of normal `n`.
float light_on(Field* f, Look o, float3 normal)
{
    return f.sun_over_sky * max(dot(normal, o.l), 0.0) + 0.5 + 0.5 * dot(normal, o.n);
}

// Gives `s` the look `o` has of its blades: a matte surface whose normal splits the light between the
// sun and the sky as the blades do, and whose color carries their sum. Nothing wears a part of it:
// between the normal a surface has and this one, its gloss would mirror a sun that neither does.
void wear(inout PlainSurface s, Field* f, Look o)
{
    float c = dot(o.n, o.l);
    float3 normal = o.n;
    if (c > 0.0)
    {
        // The normal at cosine t to the sun, between it and the ground's, has t over its share of the
        // sky equal to `ratio`.
        float ratio = luminance_rec2020(o.sun.blades) / max(luminance_rec2020(o.sky.blades), 1e-6);
        float h = 0.5 * ratio;
        float t = 1.0;
        if (h * (1.0 + c) < 1.0)
        {
            float p = 1.0 - h * c;
            float q = h * sqrt(max(1.0 - c * c, 0.0));
            t = min((h * p + q * sqrt(max(1.0 - ratio * c, 0.0))) / (p * p + q * q), 1.0);
        }
        normal = normal_lit(o.n, o.v, o.l, t);
    }
    s.base_color = min((f.sun_over_sky * o.sun.blades + o.sky.blades) / light_on(f, o, normal), 1.0);
    s.normal = normal;
    s.specular_weight = 0.0;
    s.diffuse_roughness = 0.0;
    s.metalness = 0.0;
}

// Gives `s`, a blade at `at`, the look of a stand of its kind (`wears_stand`).
public void wear_stand(inout PlainSurface s, Field* f, float3 at, float3 v)
{
    float3 n = Site.normal(f.site, at.xz);
    Stand stand = stand_at(f, Site.cover(f.site, at.xz), at, n);
    stand.depth *= 1.0 - traced_share(f, cast_distance(f, at.xz));
    stand.reflects = s.base_color;
    stand.through = light_through(f, s.base_color);
    stand.roughness = s.specular_roughness;
    wear(s, f, look_of(f, stand, f.soil, n, v));
    // A stand is lit from any side, whichever way this blade's face turns.
    s.geometric_normal = s.normal;
}

/// Gives `s`, the application's ground at the hit `i`, the look of the grass of field `f` that stands
/// there and that nothing shows: of the blades the field leaves undrawn, in as many spots as they would
/// hide from where the ray comes, and between those the shade of the ones rays don't meet. Near the eye, where
/// the field draws and traces every blade, and where `f` is null, `s` stays as it is.
public void cover_with_grass(Field* f, SurfaceInput i, inout PlainSurface s)
{
    Undrawn u;
    if (undrawn_at(f, i, u))
        cover_undrawn(f, u, Site.cover(f.site, u.at.xz), i, s);
}

/// As the one above, where `cover` is known to grow at the hit.
public void cover_with_grass(Field* f, Cover cover, SurfaceInput i, inout PlainSurface s)
{
    Undrawn u;
    if (undrawn_at(f, i, u))
        cover_undrawn(f, u, cover, i, s);
}

// What a field leaves undrawn at a hit on its ground.
struct Undrawn
{
    float3 at;    // the hit, in the field's space
    float drawn;  // the share of the blades there that are drawn for the ray
    float traced; // the share that rays meet
}

// Whether some of the blades at the hit `i` on the ground of `f` are not drawn or not traced.
bool undrawn_at(Field* f, SurfaceInput i, out Undrawn u)
{
    u = Undrawn();
    if (f == nullptr)
        return false;
    GroupGpu* g = i.scene.groups + f.group;
    u.at = view_relative(i.cell, i.offset, g.anchor_cell, g.anchor_offset, uint(i.scene.origin_cell.w));
    u.traced = traced_share(f, cast_distance(f, u.at.xz));
    // Only the camera sees what the view's opaque hook draws.
    bool sees = i.context.kind == HIT_PRIMARY && i.view != nullptr && i.view.drawn != 0;
    u.drawn = sees ? band_drawn_share(field_bands(f), distance(field_eye(f), u.at)) : u.traced;
    // Nothing grows on the underside of an overhang.
    return min(u.drawn, u.traced) < 1.0 && i.geometric_normal.y > 0.0;
}

void cover_undrawn(Field* f, Undrawn u, Cover cover, SurfaceInput i, inout PlainSurface s)
{
    float3 n = i.geometric_normal;
    Stand stand = stand_at(f, cover, u.at, n);
    if (stand.depth <= 0.0)
        return;
    float3 v = -i.view_direction;
    float cos_v = max(dot(n, v), LEAST_COS);
    float hides = 1.0 - exp(-stand.depth * (1.0 - u.drawn) / cos_v);
    stand.depth *= 1.0 - u.traced;
    Look o = look_of(f, stand, s.base_color, n, v);
    if (uniform_noise(field_world(f, u.at.xz) * SPOTS) < hides)
    {
        wear(s, f, o);
        return;
    }
    s.base_color = (f.sun_over_sky * o.sun.ground + o.sky.ground) / light_on(f, o, n);
    // What the ground mirrors comes in as low as the ray goes out, through as many blades.
    s.specular_color *= exp(-stand.depth / cos_v);
}
