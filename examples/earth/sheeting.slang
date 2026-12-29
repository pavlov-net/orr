// Reflective sheeting, as road signs have it: prisms under a printed film, which send light back to
// where it comes from.
module sheeting;

import orr_scene;

/// The standard surface with prisms under it. A mirror that faces each viewer returns to them the light
/// that comes from beside their eye, so the specular layer does what the prisms do where it stands on
/// the view direction: the material's roughness is how far they spread it, and its metalness how much
/// of the film's area they return in the print's color.
public struct Sheeting : ISurface
{
    override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
        float3 back = -normalize(i.view_direction);
        float entrance = dot(i.geometric_normal, back);
        // Prisms return less of what meets them aslant, and nothing past their critical angle.
        float returned = smoothstep(0.5, 0.94, entrance);
        s.metalness *= returned;
        s.normal = returned > 0.0 ? back : s.normal;
    }
}
