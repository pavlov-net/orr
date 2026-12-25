/// How a blade varies about its palette entry. Every blade takes an entry of the field's
/// palette table and varies around it with zero mean, so a stand's mean color is
/// `lerp(live, dry, dead share)` and its mean height the unvaried one on ground of neutral
/// dryness:
/// - dead: a blade is dead by a chance that rises with the patch noise at its root (dead
///   patches) or where its own random falls under the single-blade share. The ground's
///   dryness scales the patch share by `2 * dryness`, so dry ground browns in patches and wet
///   ground stays green.
/// - height: `1 + variance * (blade + patch) / 2`, both terms in -1 to 1 with zero mean and
///   from the same two sources as the dead weight, so dead blades and dead patches run
///   short; times a factor of the ground's dryness that is 1 on neutral ground.
/// - color: a hue rotation about the gray axis and a value scale, each `jitter` times -1 to 1.
module palette;

import orr_shaders.random;
import orr_terrain.grass.noise;

/// One entry of the table.
public struct PaletteEntry
{
    public float4 live_jitter; ///< rgb: live blade albedo, linear Rec.2020. w: the per-blade color jitter
    public float4 dry_blade_share; ///< rgb: dry blade albedo. w: a blade whose random falls under it is dead
    /// x: height variance. y: 1 over the dead-patch size in m, 0 for none. z: the share of blades
    /// dead in patches at neutral dryness.
    public float4 variance;
}

/// Ground dryness that keeps an entry's own dead-patch share.
public static const float NEUTRAL_DRYNESS = 0.5;
/// The most `dryness_height` scales a blade.
public static const float DRYNESS_HEIGHT_MAX = 1.1;
/// Hue rotation in radians at a color jitter of 1.
static const float HUE_JITTER = 1.0;

/// The entry of a blade with random `seed` from the continuous `index`: one of the two around
/// it, the upper with the chance of its fraction, in a table of `count`.
public uint palette_pick(float index, uint seed, uint count)
{
    return min(uint(floor(max(index, 0.0) + pcg_float(seed))), count - 1);
}

/// The share of ground in dead patches on ground of `dryness`, for an entry whose share at
/// neutral dryness is `neutral`.
public float dead_patch_share(float neutral, float dryness)
{
    return saturate(neutral * 2.0 * dryness);
}

/// The chance a blade with patch noise `noise` is dead in patches of `share`. It rises over the
/// whole of a patch, so patches have no outline, and its mean over the uniform noise is the share.
public float dead_patch_chance(float noise, float share)
{
    if (share <= 0.0 || share >= 1.0)
        return share;
    return pow(noise, 1.0 / share - 1.0);
}

/// The dead-patch noise at the world point `world` for patches `frequency` per m.
public float dead_patch_noise(float2 world, float frequency)
{
    return patch_noise(world * frequency);
}

// The share of ground in dead patches on ground of `dryness`.
float patch_share(PaletteEntry p, float dryness)
{
    return dead_patch_share(p.variance.z, dryness);
}

/// The patch noise at `world` on ground of `dryness`, shared by a blade's height and color;
/// 0.5 where the entry has no patches or the ground none of its share, which both then ignore.
public float palette_patch_noise(PaletteEntry p, float2 world, float dryness)
{
    if (p.variance.y <= 0.0 || patch_share(p, dryness) <= 0.0)
        return 0.5;
    return dead_patch_noise(world, p.variance.y);
}

float patch_dead(PaletteEntry p, float noise, float share)
{
    return dead_patch_chance(noise, share);
}

/// The height factor of ground `dryness`: DRYNESS_HEIGHT_MAX on the wettest ground, 1 on
/// neutral and 0.8 on the driest, linear between.
public float dryness_height(float dryness)
{
    float d = saturate(dryness) - NEUTRAL_DRYNESS;
    return 1.0 - d * (d > 0.0 ? 0.4 : (DRYNESS_HEIGHT_MAX - 1.0) / NEUTRAL_DRYNESS);
}

/// The height factor of the blades of a patch of ground, from its dead-patch noise and its
/// dryness: the chance of being dead there below the share, over the larger of the share and its
/// complement. Dead patches run short, the rest a little tall, and ground without patches keeps
/// its height.
public float stand_height_scale(PaletteEntry p, float noise, float dryness)
{
    float share = patch_share(p, dryness);
    float patch_term = (share - patch_dead(p, noise, share)) / max(share, 1.0 - share);
    return dryness_height(dryness) * (1.0 + p.variance.x * patch_term);
}

/// A blade's albedo, linear Rec.2020, from its patch noise, the ground's dryness and the
/// random `seed` its height factor took. A blade is live or dead: toward the rim of a dead patch
/// fewer are dead, and none is tinted.
public float3 blade_albedo(PaletteEntry p, float noise, float dryness, uint seed)
{
    float chance = patch_dead(p, noise, patch_share(p, dryness));
    bool dead = pcg_float(seed + 1) < chance || pcg_float(seed) < p.dry_blade_share.w;
    float3 base = dead ? p.dry_blade_share.rgb : p.live_jitter.rgb;
    float jitter = p.live_jitter.w;
    // Rodrigues' rotation about the gray axis keeps the channel mean and turns the chroma.
    float angle = jitter * (2.0 * pcg_float(seed + 2) - 1.0) * HUE_JITTER;
    float3 k = float3(0.57735027);
    float3 rotated = base * cos(angle) + cross(k, base) * sin(angle) + k * dot(k, base) * (1.0 - cos(angle));
    return max(rotated * (1.0 + jitter * (2.0 * pcg_float(seed + 3) - 1.0)), 0.0);
}
