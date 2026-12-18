// How pixel chains and page aggregates measure what they stand in for, as NVIDIA's forest sample
// measures its plants and groups (vk_forest_ray_tracing, Apache 2.0: `distanceToAABB`,
// `intersectsFrustum`): a box's distance from the foci, 8 times farther off where no view's
// frustum holds it.
module foliage;

import orr_scene.tables;
import orr_scene.hit;
import orr_scene.visibility;
import orr_scene.view;

/// How far past each side of the clip square a view's frustum test reaches.
static const float FRUSTUM_OVERSCAN = 1.2;

/// The box of model bounds `lo..hi` placed by `p`, as its center relative to the scene's first
/// focus and its half extents.
public void placed_box(Placement p, float3 lo, float3 hi, out float3 center, out float3 half)
{
    center = place(p, 0.5 * (lo + hi));
    half = mul(abs(p.linear), 0.5 * (hi - lo));
}

/// The m from the scene's foci to the box of half extents `half` about `center`, relative to the
/// first focus, as `focus_distances` measures a sphere: x to the nearest focus, y the least over
/// the foci of the distance to each scaled to the largest pixels per radian. Both 0 without a
/// focus.
public float2 box_distances(SceneRoot* s, float3 center, float3 half)
{
    if (s.focus_count == 0)
        return float2(0.0);
    float3 first = s.foci[0].render.xyz;
    float2 o = float2(1e30);
    for (uint k = 0; k < s.focus_count; k++)
    {
        FocusGpu f = s.foci[k];
        float d = length(max(abs(center + (first - f.render.xyz)) - half, 0.0));
        o = min(o, float2(d, d * f.render.w));
    }
    return o;
}

/// Whether the frustum of any of `count` views' last renders, overscanned FRUSTUM_OVERSCAN times,
/// holds the box of half extents `half` about `center`, relative to the scene's first focus.
/// True without a view or a focus.
public bool box_in_views(SceneRoot* s, SeenView* views, uint count, float3 center, float3 half)
{
    if (count == 0 || s.focus_count == 0)
        return true;
    float3 first = s.foci[0].render.xyz;
    for (uint i = 0; i < count; i++)
    {
        ViewConstants* v = views[i].view;
        float3 c = center + (first - v.eye_render.xyz);
        if (all(abs(c) <= half))
            return true;
        float2 lo = float2(1e30);
        float2 hi = float2(-1e30);
        for (uint j = 0; j < 8; j++)
        {
            float3 corner = c + half * float3((j & 1) != 0 ? 1.0 : -1.0, (j & 2) != 0 ? 1.0 : -1.0, (j & 4) != 0 ? 1.0 : -1.0);
            float4 clip = mul(v.clip_from_view, float4(view_from_relative(v, corner), 1.0));
            // Corners behind the eye drop out, as the sample's do.
            if (clip.w <= 1e-4)
                continue;
            float2 ndc = clip.xy / clip.w;
            lo = min(lo, ndc);
            hi = max(hi, ndc);
        }
        if (all(hi >= -FRUSTUM_OVERSCAN) && all(lo <= FRUSTUM_OVERSCAN))
            return true;
    }
    return false;
}

/// A pixel chain's measure of a copy of `model` placed by `p` relative to the scene's first focus:
/// the m from its box to the focus that sees it largest per foliage pixel
/// (`SceneRoot.foliage_pixels`) at one pixel per radian, in mesh space, `CHAIN_UNSEEN_SCALE`
/// times that where no view's frustum holds the box, over `SceneRoot.part_throttle`. `distance`
/// gets the m from its sphere to the nearest focus, as other chains measure. Both 0 without a
/// focus.
public float copy_reach(SceneRoot* s, SeenView* views, uint view_count, ModelGpu* model, Placement p, out float distance)
{
    distance = 0.0;
    if (s.focus_count == 0)
        return 0.0;
    float3 lo = model.bounds_min;
    float3 hi = model.bounds_max;
    float3 center, half;
    placed_box(p, lo, hi, center, half);
    distance = focus_distances(s, center, 0.5 * length(hi - lo) * p.scale).x;
    float reach = box_distances(s, center, half).y / (s.foliage_pixels * p.scale * s.part_throttle);
    return box_in_views(s, views, view_count, center, half) ? reach : reach * CHAIN_UNSEEN_SCALE;
}
