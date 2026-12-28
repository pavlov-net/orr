// What the Henyey-Greenstein phase function sends out of a medium through a smooth plane.
module exit_phase;

import orr_shaders.math;
import orr_lighting.openpbr;

// Steps of `transmitted_phase`'s midpoint rule.
static const uint EXIT_STEPS = 16;

// The complete elliptic integral of the second kind of parameter 1 - `rest`, `rest` in (0, 1]:
// Hastings' polynomial (Abramowitz and Stegun 17.3.36), within 2e-8.
float complete_elliptic_e(float rest)
{
    float a = rest * (0.44325141463 + rest * (0.06260601220 + rest * (0.04757383546 + rest * 0.01736506451)));
    float b = rest * (0.24998368310 + rest * (0.09200180037 + rest * (0.04069697526 + rest * 0.00526449639)));
    return 1.0 + a - b * log(rest);
}

// The Henyey-Greenstein phase function of anisotropy `g` over the directions whose cosine to a
// plane's normal is `c`, times that cosine and the Fresnel transmission out of a medium of `ior`
// times the IOR past the plane, integrated over the hemisphere on the normal's side, for light
// that travels at cosine `into` to the normal before it scatters.
// Around the normal the phase function integrates to an elliptic integral, which leaves an
// integral over the angle to the normal. It peaks where the angle is the travel's, over a width
// that vanishes as |g| nears 1, so the steps are even in the inverse hyperbolic sine of the
// distance from the peak over that width, drawn together at both ends, where the transmission's
// slope is unbounded.
public float transmitted_phase(float g, float into, float ior)
{
    float s = abs(g);
    // Backward scattering is forward scattering of the opposite travel.
    float peak = acos(clamp(g < 0.0 ? -into : into, -1.0, 1.0));
    float end = ior > 1.0 ? asin(1.0 / ior) : 0.5 * PI;
    // An even phase function has no peak to resolve: any width past the range steps evenly.
    float width = min((1.0 - s) / sqrt(max(s, 1e-6)), 16.0);
    float from = asinh(-peak / width);
    float span = asinh((end - peak) / width) - from;
    float sum = 0.0;
    [loop]
    for (uint i = 0; i < EXIT_STEPS; i++)
    {
        float x = (float(i) + 0.5) / float(EXIT_STEPS);
        float t = from + span * x * x * (3.0 - 2.0 * x);
        float angle = peak + width * sinh(t);
        float near = sin(0.5 * (peak - angle));
        float far = sin(0.5 * (peak + angle));
        float lo = (1.0 - s) * (1.0 - s) + 4.0 * s * near * near;
        float hi = (1.0 - s) * (1.0 - s) + 4.0 * s * far * far;
        float ring = complete_elliptic_e(lo / hi) / (lo * sqrt(hi));
        float c = cos(angle);
        sum += ring * (1.0 - openpbr_fresnel(1.0 / ior, c)) * c * sin(angle) * 6.0 * x * (1.0 - x) * width * cosh(t);
    }
    return (1.0 - s * s) * INV_PI * span / float(EXIT_STEPS) * sum;
}
