/// How a blade varies about its palette entry. Every blade takes an entry of the field's
/// palette table and varies around it with zero mean, so a stand's mean color is
/// `lerp(live, dry, dead share)` and its mean height the unvaried one on ground of neutral
/// dryness:
/// - dead: a blade is dead where the patch noise at its root crosses the entry's patch share
///   (dead patches) or where its own random falls under the single-blade share. The ground's
///   dryness scales the patch share by `2 * dryness`, so dry ground browns in patches and wet
///   ground stays green.
/// - height: `1 + variance * (blade + patch) / 2`, both terms in -1 to 1 with zero mean and
///   from the same two sources as the dead weight, so dead blades and dead patches run
///   short; times a factor of the ground's dryness that is 1 on neutral ground.
/// - color: a hue rotation about the gray axis and a value scale, each `jitter` times -1 to 1.
module palette;

import orr_shaders.abi;
import orr_shaders.packing;
import orr_shaders.random;
import orr_terrain.grass.noise;

/// One entry of the table.
public struct PaletteEntry
{
    public float4 live_jitter; ///< rgb: live blade albedo, linear Rec.2020. w: the per-blade color jitter
    public float4 dry_blade_share; ///< rgb: dry blade albedo. w: a blade whose random falls under it is dead
    public float3 variance; ///< x: height variance. y: 1 over the dead-patch size in m, 0 for none. z: the share of ground in dead patches at neutral dryness
    public float tip_dryness; ///< how far the driest live blade's tip has dried, 0 to 1
    public float3 root; ///< live blade albedo where it leaves the ground, linear Rec.2020
    public float live_roughness; ///< specular roughness of a live blade
    public float dry_roughness; ///< specular roughness of a dead blade
}

/// What a blade's color runs through from its root to its tip, linear Rec.2020, and how rough
/// it is.
public struct BladeTone
{
    public float3 root;
    public float3 middle;
    public float3 tip;
    public float roughness;
}

/// Ground dryness that keeps an entry's own dead-patch share.
public static const float NEUTRAL_DRYNESS = 0.5;
/// The most dry or wet ground scales a blade.
[Host] public static const float DRYNESS_HEIGHT_MAX = 1.1;
/// How far up a blade its root's color shows, of its length.
static const float ROOT_SHOWN = 0.4;
/// Where on a blade its tip's color begins, of its length.
static const float TIP_SHOWN = 0.6;
/// Hue rotation in radians at a color jitter of 1.
static const float HUE_JITTER = 1.0;

/// The entry `up` past the continuous `index`, rounded down, in a table of `count`.
public uint palette_entry(float index, float up, uint count)
{
    return min(uint(floor(max(index, 0.0) + up)), count - 1);
}

/// The entry of a blade with random `seed` from the continuous `index`: one of the two around
/// it, the upper with the chance of its fraction, in a table of `count`.
public uint palette_pick(float index, uint seed, uint count)
{
    return palette_entry(index, pcg_float(seed), count);
}

// The share of ground in dead patches on ground of `dryness`.
float patch_share(PaletteEntry p, float dryness)
{
    return saturate(p.variance.z * 2.0 * dryness);
}

// The chance a blade with patch noise `noise` is dead in patches of `share`. It rises over the whole
// of a patch, so patches have no outline, and its mean over the uniform noise is the share.
float patch_dead(float noise, float share)
{
    if (share <= 0.0 || share >= 1.0)
        return share;
    return pow(noise, 1.0 / share - 1.0);
}

/// The dead-patch noise at `world` on ground of `dryness`, shared by a blade's height and color;
/// 0.5 where the entry has no patches or the ground none of its share, which both then ignore.
public float palette_patch_noise(PaletteEntry p, float2 world, float dryness)
{
    if (p.variance.y <= 0.0 || patch_share(p, dryness) <= 0.0)
        return 0.5;
    return patch_noise(world * p.variance.y);
}

// The height factor of ground `dryness`: DRYNESS_HEIGHT_MAX on the wettest ground, 1 on
// neutral and 0.8 on the driest, linear between.
float dryness_height(float dryness)
{
    float d = saturate(dryness) - NEUTRAL_DRYNESS;
    return 1.0 - d * (d > 0.0 ? 0.4 : (DRYNESS_HEIGHT_MAX - 1.0) / NEUTRAL_DRYNESS);
}

/// The height factor of a stand where the patch noise is `noise`, on ground of `dryness`, of blades
/// whose own random gives them `blade_term` more, from -1 to 1 and none on average. The patch term is
/// the dead-patch chance below the share, over the larger of the share and its complement: patch blades
/// run short, the rest a little tall, and ground without patches keeps its height.
public float stand_height_scale(PaletteEntry p, float noise, float dryness, float blade_term = 0.0)
{
    float share = patch_share(p, dryness);
    float patch_term = (share - patch_dead(noise, share)) / max(share, 1.0 - share);
    return dryness_height(dryness) * (1.0 + p.variance.x * 0.5 * (blade_term + patch_term));
}

/// A blade's height factor from its patch noise, the ground's dryness and its random `seed`.
public float blade_height_scale(PaletteEntry p, float noise, float dryness, uint seed)
{
    return stand_height_scale(p, noise, dryness, 2.0 * pcg_float(seed) - 1.0);
}

// `color` turned about the gray axis by the angle of cosine `c` and sine `s`, which keeps the
// channel mean and turns the chroma (Rodrigues' rotation), and scaled by `value`.
float3 jittered(float3 color, float c, float s, float value)
{
    float3 k = float3(0.57735027);
    return max((color * c + cross(k, color) * s + k * dot(k, color) * (1.0 - c)) * value, 0.0);
}

/// A blade's tone from its patch noise, the ground's dryness and the random `seed` its height
/// factor took. A blade is live or dead: toward the rim of a dead patch fewer are dead. A live
/// one pales toward its root, and its tip has dried by a random share of the entry's, small on
/// most blades. Blades of a tuft, of random `tuft`, vary together by the share `alike`.
public BladeTone blade_tone(PaletteEntry p, float noise, float dryness, uint seed, uint tuft, float alike)
{
    float chance = patch_dead(noise, patch_share(p, dryness));
    bool dead = pcg_float(seed + 1) < chance || pcg_float(seed) < p.dry_blade_share.w;
    float jitter = p.live_jitter.w;
    float2 own = float2(pcg_float(seed + 2), pcg_float(seed + 3));
    float2 vary = 2.0 * lerp(own, float2(pcg_float(tuft), pcg_float(tuft + 1)), alike) - 1.0;
    float angle = jitter * vary.x * HUE_JITTER;
    float c = cos(angle);
    float s = sin(angle);
    float value = 1.0 + jitter * vary.y;
    BladeTone t;
    t.middle = jittered(dead ? p.dry_blade_share.rgb : p.live_jitter.rgb, c, s, value);
    t.root = dead ? t.middle : jittered(p.root, c, s, value);
    float dried = pcg_float(seed + 7);
    t.tip = dead ? t.middle : lerp(t.middle, jittered(p.dry_blade_share.rgb, c, s, value), p.tip_dryness * dried * dried);
    t.roughness = dead ? p.dry_roughness : p.live_roughness;
    return t;
}

/// The albedo of a blade of tone `t` at `along` of its length: the root's fades out over the
/// lowest ROOT_SHOWN, and the tip's comes in from TIP_SHOWN on.
public float3 tone_albedo(BladeTone t, float along)
{
    float3 low = lerp(t.root, t.middle, saturate(along / ROOT_SHOWN));
    return lerp(low, t.tip, saturate((along - TIP_SHOWN) / (1.0 - TIP_SHOWN)));
}

// Of the light a stand sends toward an eye that looks along the ground, what leaves the part of its
// blades that shows the root's color, and the part that shows the tip's, by how much they show it.
static const float ROOT_SEEN = 0.08;
static const float TIP_SEEN = 0.17;

/// The albedo of a blade of tone `t` as a whole, where it is too far off to tell its root from its tip.
public float3 tone_whole(BladeTone t)
{
    return t.middle + ROOT_SEEN * (t.root - t.middle) + TIP_SEEN * (t.tip - t.middle);
}

/// The mean of `tone_whole` over the blades of a stand in xyz, and of their roughness in w.
public float4 stand_tone(PaletteEntry p, float noise, float dryness)
{
    float chance = patch_dead(noise, patch_share(p, dryness));
    float dead = 1.0 - (1.0 - chance) * (1.0 - p.dry_blade_share.w);
    // The mean over the random share that a tip has dried by.
    float dried = p.tip_dryness / 3.0;
    BladeTone t = { p.root, p.live_jitter.rgb, lerp(p.live_jitter.rgb, p.dry_blade_share.rgb, dried), p.live_roughness };
    return lerp(float4(tone_whole(t), t.roughness), float4(p.dry_blade_share.rgb, p.dry_roughness), dead);
}

/// An albedo and a roughness as a blade's vertex word: 8 bits a channel of the albedo's square
/// root, which holds dark colors about as finely as sRGB does, then 8 bits of roughness.
public uint pack_tone(float3 albedo, float roughness)
{
    return pack_unorm4x8(float4(sqrt(saturate(albedo)), roughness));
}

/// The albedo of a blade's vertex word (`pack_tone`) in xyz and its roughness in w.
public float4 unpack_tone(uint word)
{
    float4 s = unpack_unorm4x8(word);
    return float4(s.xyz * s.xyz, s.w);
}
