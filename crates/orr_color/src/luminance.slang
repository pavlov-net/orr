// Luminance of linear color and luma of encoded color.
module luminance;

import orr_color.primaries;

/// Relative luminance (CIE Y) of linear Rec.2020 `c`.
public float luminance_rec2020(float3 c)
{
    return dot(REC2020_TO_XYZ[1], c);
}

/// BT.709 luma weights applied to encoded RGB.
public float luma_rec709(float3 encoded)
{
    return dot(encoded, float3(0.2126, 0.7152, 0.0722));
}

/// The luminance ray reconstruction's depth-of-field guide takes.
public float guide_luminance(float3 c)
{
    return dot(c, float3(0.25, 0.5, 0.25));
}
