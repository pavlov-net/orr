module alpha;

/// Premultiply straight RGBA after applying opacity to alpha.
public float4 premultiply_alpha(float4 color, float opacity = 1.0)
{
    float alpha = color.a * opacity;
    return float4(color.rgb * alpha, alpha);
}

/// `overlay`, whose first `extent` texels hold premultiplied RGBA, filtered bilinearly at `at`, in
/// texels from its corner.
public float4 overlay_at(Texture2D<float4> overlay, uint2 extent, float2 at)
{
    at -= 0.5;
    float2 corner = floor(at);
    float2 w = at - corner;
    float4 over = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
    {
        float2 o = float2(i & 1, i >> 1);
        float2 share = lerp(1.0 - w, w, o);
        int2 texel = clamp(int2(corner + o), 0, int2(extent) - 1);
        over += overlay.Load(int3(texel, 0)) * (share.x * share.y);
    }
    return over;
}

/// Source-over compositing of premultiplied RGBA in the same color space.
public float4 over_premultiplied(float4 source, float4 destination)
{
    return source + (1.0 - source.a) * destination;
}
