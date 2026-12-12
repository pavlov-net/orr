// An unlit view's image: each pixel's channel of its G-buffer surface, at paper white, into the
// radiance in Rec.2020 and into the display-linear image in the display's primaries. Colors are
// Rec.2020; normals and scalars are shown as Rec.709 values. The G-buffer is at the output
// extent.
#include "orr_root.h"
import orr_shaders.abi;
import orr_scene.gbuffer;
import orr_scene.material;
import orr_scene.view;
import orr_color.primaries;
import orr_output.display;

// `channel`: orr_scene's `GBufferChannel` discriminants.
static const uint CHANNEL_BASE_COLOR = 0;
static const uint CHANNEL_SHADING_NORMAL = 1;
static const uint CHANNEL_GEOMETRIC_NORMAL = 2;
static const uint CHANNEL_METALNESS = 3;
static const uint CHANNEL_SPECULAR_ROUGHNESS = 4;
static const uint CHANNEL_SPECULAR = 5;
static const uint CHANNEL_DIFFUSE_ROUGHNESS = 6;
static const uint CHANNEL_TRANSMISSION = 7;
static const uint CHANNEL_SUBSURFACE = 8;
static const uint CHANNEL_COAT = 9;
static const uint CHANNEL_FUZZ = 10;
static const uint CHANNEL_EMISSION = 11;

struct Root
{
    ViewConstants* view;
    GBufferGpu* gbuffer;
    StorageImageIndex radiance;
    StorageImageIndex linear;
    uint width;
    uint height;
    // ENCODING_* of the display the linear image is composed to.
    uint encoding;
    uint channel;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

void write(uint2 pixel, float3 c, uint primaries)
{
    float3 rec2020 = primaries == PRIMARIES_REC709 ? mul(REC709_TO_REC2020, c) : c;
    root.radiance.get<RWTexture2D<float4>>()[pixel] = float4(rec2020, 1.0);
    float3 linear = display_from(c, primaries, root.encoding);
    root.linear.get<RWTexture2D<float4>>()[pixel] = float4(linear, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    GSurface s = load_gsurface(root.view, root.gbuffer, id.xy);
    if (s.material == MATERIAL_NONE)
    {
        write(id.xy, 0.0, PRIMARIES_REC2020);
        return;
    }
    BsdfParams b = s.bsdf;
    switch (root.channel)
    {
    case CHANNEL_SHADING_NORMAL:
        write(id.xy, 0.5 + 0.5 * s.normal, PRIMARIES_REC709);
        break;
    case CHANNEL_GEOMETRIC_NORMAL:
        write(id.xy, 0.5 + 0.5 * s.geometric_normal, PRIMARIES_REC709);
        break;
    case CHANNEL_METALNESS:
        write(id.xy, b.metalness, PRIMARIES_REC709);
        break;
    case CHANNEL_SPECULAR_ROUGHNESS:
        write(id.xy, b.specular_roughness, PRIMARIES_REC709);
        break;
    case CHANNEL_SPECULAR:
        write(id.xy, b.specular_weight * b.specular_color, PRIMARIES_REC2020);
        break;
    case CHANNEL_DIFFUSE_ROUGHNESS:
        write(id.xy, b.diffuse_roughness, PRIMARIES_REC709);
        break;
    case CHANNEL_TRANSMISSION:
        write(id.xy, b.transmission_weight * b.transmission_color, PRIMARIES_REC2020);
        break;
    case CHANNEL_SUBSURFACE:
        write(id.xy, b.subsurface_weight * b.subsurface_color, PRIMARIES_REC2020);
        break;
    case CHANNEL_COAT:
        write(id.xy, b.coat_weight * b.coat_color, PRIMARIES_REC2020);
        break;
    case CHANNEL_FUZZ:
        write(id.xy, b.fuzz_weight * b.fuzz_color, PRIMARIES_REC2020);
        break;
    case CHANNEL_EMISSION:
        write(id.xy, b.emission, PRIMARIES_REC2020);
        break;
    case CHANNEL_BASE_COLOR:
    default:
        write(id.xy, b.base_color, PRIMARIES_REC2020);
        break;
    }
}
