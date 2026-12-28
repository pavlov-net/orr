/// The distance bands of a field. Every candidate is drawn nearer the eye than `full`; from there to
/// `tuft_start` the share drawn falls linearly to a quarter, each blade wider to hold the ground the
/// dropped ones covered. From there to `tuft_full` tufts take the blades' place, one by one and each by its
/// own distance: blades go as tufts come, each seven arms standing for several blades. Tufts thin linearly
/// to `tuft_far` at `range` and shrink in height from `height_fade` to none at `range`. What rays trace is
/// measured by `cast_distance`, which grows faster outside the view cone.
module bands;

import orr_shaders.abi;

/// The one-triangle chord that stands for a blade in what rays trace is this much wider at its
/// root than the blade at its widest, which keeps its area.
[Host] public static const float CHORD_WIDTH = 1.44;
/// The most a drawn blade or a chord widens for the ones it stands for. Drawn blades thin no further than
/// its inverse; of what more chords stand for, the stand's look takes the place.
[Host] public static const float WIDEN_MAX = 4.0;
/// The most a tuft widens. Past it the ground carries what the tufts leave, so their arms stay
/// about as fine as the blades before them.
public static const float TUFT_WIDEN_MAX = 2.5;
/// A tuft's area over that of a blade of the same width and height.
[Host] public static const float TUFT_BLADE_AREA = 5.8;

/// A field's distances in m and its far tufts' share of the candidates.
public struct Bands
{
    public float full; ///< every candidate is drawn nearer than this
    public float tuft_start; ///< tufts take the blades' place from here
    public float tuft_full; ///< to here, past which only tufts are drawn
    public float height_fade; ///< tufts shrink from here to `range`
    public float range; ///< 0: the field draws nothing
    public float tuft_far; ///< the share of the candidates that stand as tufts at `range`
}

/// The share of the candidates that would stand as tufts at `tuft_start` with every blade gone: enough to
/// hold the blades' area at the widening cap, and never fewer than at `range`.
public float tuft_near(Bands b)
{
    return max(1.0 / (TUFT_BLADE_AREA * WIDEN_MAX), b.tuft_far);
}

/// The part of the grass `distance` m from the eye that is drawn as tufts, or else as blades.
float band_part(Bands b, bool tufts, float distance)
{
    float taken = saturate((distance - b.tuft_start) / max(b.tuft_full - b.tuft_start, 1e-3));
    return tufts ? taken : 1.0 - taken;
}

/// The share of the candidates drawn `distance` m from the eye where all of them are blades, or all tufts.
float band_whole(Bands b, bool tufts, float distance)
{
    if (distance >= b.range)
        return 0.0;
    if (tufts)
        return lerp(tuft_near(b), b.tuft_far, saturate((distance - b.tuft_start) / max(b.range - b.tuft_start, 1e-3)));
    return lerp(1.0, 1.0 / WIDEN_MAX, saturate((distance - b.full) / max(b.tuft_start - b.full, 1e-3)));
}

/// The share of the candidates drawn as blades, or as tufts, `distance` m from the eye.
public float band_keep(Bands b, bool tufts, float distance)
{
    return band_part(b, tufts, distance) * band_whole(b, tufts, distance);
}

/// The most that share comes to between `near` and `far` m from the eye.
public float band_keep_most(Bands b, bool tufts, float near, float far)
{
    return band_part(b, tufts, tufts ? far : near) * band_whole(b, tufts, near);
}

/// How much wider a blade or tuft drawn `distance` m from the eye is, holding the ground that those
/// dropped covered up to the cap.
public float band_widen(Bands b, bool tufts, float distance)
{
    float drawn = band_whole(b, tufts, distance) * (tufts ? TUFT_BLADE_AREA : 1.0);
    return min(1.0 / max(drawn, 1e-4), tufts ? TUFT_WIDEN_MAX : WIDEN_MAX);
}

/// A tuft's height factor `distance` m from the eye: 1 to `height_fade`, falling to 0 at `range`.
public float band_height(Bands b, bool tufts, float distance)
{
    return tufts ? saturate((b.range - distance) / max(b.range - b.height_fade, 1e-3)) : 1.0;
}

/// Around the eye the direction to a point says little, so `cast_distance` is the distance.
[Host] public static const float CAST_NEAR = 2.0;

/// How far a point `offset` m from the eye on the ground plane counts from it for what rays
/// trace: its distance, and past CAST_NEAR the part outside the view cone longer, up to
/// `stretch` times directly behind. `forward` is the view's unit direction on the ground plane
/// and `cone` the cosine of the cone's half angle. Every caller that compares it must agree,
/// so each operation rounds alone.
public float cast_distance(float2 offset, float2 forward, float cone, float stretch)
{
    precise float xx = offset.x * offset.x;
    precise float zz = offset.y * offset.y;
    precise float d2 = xx + zz;
    precise float d = sqrt(d2);
    if (d <= CAST_NEAR)
        return d;
    precise float ax = offset.x * forward.x;
    precise float az = offset.y * forward.y;
    precise float along = ax + az;
    precise float c = along / d;
    precise float gap = cone - c;
    precise float span = cone + 1.0;
    precise float behind = max(gap, 0.0) / span;
    precise float more = (stretch - 1.0) * behind;
    precise float past = d - CAST_NEAR;
    precise float longer = past * more;
    precise float stretched = d + longer;
    return stretched;
}

/// The share of the blades rays trace `cast` m from the eye by `cast_distance`: all of them to
/// `fade`, none from `range`, falling smoothly between.
public float cast_share(float fade, float range, float cast)
{
    float t = saturate((cast - fade) / max(range - fade, 1e-3));
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

/// The share of the grass's blade area drawn `distance` m from the eye: all of it while the
/// blades kept widen for the ones dropped, then more and more the tufts' share, which shrinks with their
/// height to none at `range`. A field that draws nothing has a `range` of 0.
public float band_drawn_share(Bands b, float distance)
{
    if (distance >= b.range)
        return 0.0;
    float tufts = min(TUFT_WIDEN_MAX * TUFT_BLADE_AREA * band_whole(b, true, distance), 1.0);
    return lerp(1.0, tufts * band_height(b, true, distance), band_part(b, true, distance));
}
