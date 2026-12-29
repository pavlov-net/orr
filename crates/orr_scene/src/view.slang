/// Per-view constants, exposure state, sky statistics and position reconstruction.
///
/// View space has no translation: x right, y up, the camera looking down -z. Clip space is
/// Vulkan's (y down) with reverse Z and an infinite far plane: depth 1 at the near plane, 0
/// at infinity.
module view;

import orr_shaders.math;

/// A view's exposure state, one per slot of `ViewConstants.exposure`.
public struct ExposureState
{
    float pre_exposure;      ///< what this render's radiance is multiplied by
    float prev_pre_exposure; ///< last render's `pre_exposure`, which histories rescale by
    float adapted_ev100;     ///< the exposure eye adaptation has reached
    float target_ev100;      ///< the exposure adaptation moves toward
    float long_term_ev100;   ///< the slow-moving exposure local exposure is relative to
    float2 white_point_xy;   ///< the white point the view is balanced from, CIE 1931 xy
    uint initialized;        ///< 0: no exposure set; 1: set, adapting
    uint level;              ///< the lower of the adapted and the target exposure over `pre_exposure`, a half float
}

/// The sky's statistics for exposure and white balance.
public struct SkyStats
{
    float dome_luminance; ///< the domes' mean luminance over the sphere
    float2 dome_xy;       ///< the domes' mean chromaticity, CIE 1931 xy
    float _pad;           ///< zero
    float4 directional;   ///< rgb: sum of directional illuminance at the first focus
}

/// One view's camera and frame constants.
public struct ViewConstants
{
    float4x4 clip_from_view;                ///< the projection, without jitter
    float4x4 clip_from_view_jittered;       ///< the projection with this frame's `jitter`
    float4x4 view_from_clip;           ///< inverse of clip_from_view_jittered
    float4x4 prev_clip_from_view;      ///< last frame's projection at this frame's aspect
    float3x4 view_from_world_rotation;  ///< translation column 0
    float3x4 prev_view_from_world_rotation; ///< last frame's `view_from_world_rotation`
    float4 eye_render;                 ///< camera in render space, w 0
    float4 eye_motion;                 ///< this frame's camera minus last frame's, w 0
    float3x4 before_view_from_world_rotation; ///< `view_from_world_rotation` of the frame before last
    float4 eye_motion_before;          ///< last frame's camera minus that of the frame before it, w 0
    int4 eye_cell;                     ///< w = cell_log2
    float4 eye_offset;                 ///< the camera's offset in its world cell `eye_cell`, m, w 0
    float2 jitter;                     ///< render pixels
    uint2 extent;                      ///< render pixels
    ExposureState* exposure;           ///< the slots renders write in turn
    uint exposure_slot;                ///< the slot this render is lit with
    uint frame_index;                       ///< the frame's id, counting the renderer's frames
    float delta_time;                       ///< s since the previous frame
    float mip_bias;                    ///< texture level-of-detail bias of camera-seen hits
    uint texture_filter;               ///< TEXTURE_FILTER_*
    uint sample_index;                 ///< `ViewDesc::sample_index`
    uint seed;                         ///< `ViewDesc::seed`
    uint exposure_newest;              ///< the slot the last render wrote
    uint exposure_next;                ///< the slot this render writes
    uint drawn;                        ///< 1 where the view's opaque hook draws over what its camera rays or its raster found
    /// Half the time the shutter is open, in frames, at most; 0 for a view without motion blur, whose
    /// scene then may not keep the transforms of the frame before last.
    float open_half;
    float step_ratio;                  ///< how long last frame took against this one
    uint camera_turns;                 ///< 1 where the camera turns enough for the paths of still points to bend
    uint _pad;                         ///< zero
}

/// `ViewConstants.texture_filter`.
public static const uint TEXTURE_FILTER_HARDWARE = 0;
public static const uint TEXTURE_FILTER_STOCHASTIC = 1;  ///< one stochastic texel per lookup

/// The largest channel value `apply_hdr_ceiling` leaves: a half float's power of two.
static const float HDR_CEILING = 16384.0;

/// Scales `c` so its largest channel is at most HDR_CEILING; NaN and infinite colors give 0. A
/// channel over it lands on it exactly: the ceiling is a half float's power of two, so a rounded
/// product a step under it stores a whole half-float step lower.
public float3 apply_hdr_ceiling(float3 c)
{
    if (any(isnan(c)) || any(isinf(c)))
        return float3(0);
    float m = max_component(c);
    return m > HDR_CEILING ? select(c == m, float3(HDR_CEILING), c * (HDR_CEILING / m)) : c;
}

// How far a position may land from the center of the previous image, in NDC: far off screen
// and well inside the range of the RG16F motion targets.
static const float PREVIOUS_NDC_LIMIT = 1024.0;

/// Previous uv minus current uv, from a position through `prev_clip_from_view` and through
/// `clip_from_view`. A point at or behind the previous camera's plane was on no part of that
/// image, so it lands far off screen on its own side, where a point just in front of the plane
/// does, not mirrored through the center.
public float2 motion_between(float4 previous, float4 current)
{
    float2 ndc = previous.xy / max(previous.w, 1e-6);
    float squared = dot(ndc, ndc);
    if (squared > PREVIOUS_NDC_LIMIT * PREVIOUS_NDC_LIMIT)
        ndc *= PREVIOUS_NDC_LIMIT / sqrt(squared);
    return (ndc - current.xy / current.w) * 0.5;
}

/// The view-space position at `uv` (0..1, y down, of the render extent) and reverse-Z
/// `depth`, as the jittered projection placed it. Depth 0 (infinity) gives a direction at
/// infinite distance; use `view_direction` there.
public float3 view_position(ViewConstants* v, float2 uv, float depth)
{
    float4 clip = float4(uv.x * 2 - 1, uv.y * 2 - 1, depth, 1);
    float4 p = mul(v.view_from_clip, clip);
    return p.xyz / p.w;
}

/// The unit view-space direction through `uv`.
public float3 view_direction(ViewConstants* v, float2 uv)
{
    float4 p = mul(v.view_from_clip, float4(uv.x * 2 - 1, uv.y * 2 - 1, 1, 1));
    return normalize(p.xyz / p.w);
}

/// A view-space point in render space.
public float3 render_from_view(ViewConstants* v, float3 p)
{
    float3x4 r = v.view_from_world_rotation;
    return mul(transpose(float3x3(r[0].xyz, r[1].xyz, r[2].xyz)), p) + v.eye_render.xyz;
}
