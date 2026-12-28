// Thin-film interference integrated over the visible spectrum, as OpenPBR recommends for RGB
// renderers: Belcour and Barla, "A Practical Extension to Microfacet Theory for the Modeling of
// Varying Iridescence" (2017). Their series writes the film's Airy reflectance as a Fourier
// series in the phase, so integrating it against a color matching function only needs the
// function's Fourier transform at multiples of the optical path difference. adobe/openpbr-bsdf
// evaluates the Airy sum at one wavelength per channel instead, which aliases once the fringes
// narrow.
//
// Order m weighs (R12 R23)^(m/2), which near grazing over a metal, or over a base close to the
// exterior's IOR, stays near 1 for many orders. Belcour and Barla's sum stops after the third and
// loses up to a sixth of the light there; this one sums orders 1 to 3 exactly and the rest in
// closed form (`FilmPass.tail`).
module film;

import orr_lighting.openpbr;

// Linear Rec.2020's color matching functions (the CIE 1931 2-degree observer through
// XYZ_TO_REC2020), each normalized to unit area, have the Fourier transform
//   S_c(x) = sum_k FILM_WEIGHT[k][c] exp(-FILM_WIDTH[k] x^2) exp(i FILM_FREQUENCY[k] x)
// at optical path difference x in nm: a transform of Gaussians in wavenumber, fitted by least
// squares over 0 to 16 um with each S_c(0) = 1 (lighting_math's `film` tests hold the reflectance
// built on it to the Airy sum integrated over the tabulated functions).
static const uint FILM_LOBES = 8;
// 2 pi times the mean wavenumber, rad/nm.
static const float FILM_FREQUENCY[FILM_LOBES] = {
    0.0101986343, 0.0110110653, 0.0136513106, 0.0119233006, 0.0144316541, 0.0127497864, 0.0111381473, 0.0130827054 };
// 2 pi^2 times the variance in wavenumber, 1/nm^2.
static const float FILM_WIDTH[FILM_LOBES] = {
    7.20994307e-08, 2.11148428e-07, 8.02947518e-08, 9.59416267e-08, 6.9308787e-08, 3.47331119e-07, 1.36717473e-07, 5.08025064e-07 };
static const float3 FILM_WEIGHT[FILM_LOBES] = {
    float3(0.242103573, -0.0292279704, -0.0026379843),
    float3(2.47282881, -0.130859227, 0.0181684904),
    float3(0.0230339357, -0.0464809479, 0.290414071),
    float3(-0.223135308, 0.355775937, -0.0365227351),
    float3(0.0246797301, -0.0335997652, 0.269432661),
    float3(-0.206136828, 0.294848449, -0.636727415),
    float3(-1.46397788, 0.741774714, -0.0552638181),
    float3(0.130603976, -0.152231186, 1.15313673) };

// Orders of the series summed exactly.
static const uint FILM_ORDERS = 3;
// Past them each channel's sensitivity is taken as one lobe,
// exp(-FILM_TAIL_WIDTH x^2) exp(i FILM_TAIL_FREQUENCY x): the lobes' mean frequency weighted by
// FILM_WEIGHT, which matches S_c's slope at 0, and their widths weighted by FILM_WEIGHT's
// magnitudes. The orders it carries count where the film is thin enough for the envelope to stay
// near 1, which it gets right.
static const float3 FILM_TAIL_FREQUENCY = float3(0.0104821602, 0.0114132701, 0.0139430403);
static const float3 FILM_TAIL_WIDTH = float3(1.88583854e-07, 1.96713308e-07, 3.50913782e-07);

// Half of one polarization's reflectance in one channel, by Belcour and Barla's equation 10, with
// r12 the exterior-to-film amplitude and r23 the film-to-base one, complex for a metal or past the
// critical angle:
// `flat + weight * sum over m >= 1 of Re(q^m S(m x))`, with x the optical path difference, q =
// -r12 r23 = r21 r23 the amplitude and phase of a round trip beside x's, and `flat` R12 plus the
// light the film returns after one pass or more, summed incoherently.
struct FilmPass
{
    float2 q;
    float flat;
    float weight;

    __init(float r12, float2 r23)
    {
        q = -r12 * r23;
        float big_r12 = r12 * r12;
        float through = 1.0 - big_r12;
        float big_r23 = dot(r23, r23);
        float r123 = big_r12 * big_r23;
        float returned = through * through * big_r23 / (1.0 - r123);
        // Both interfaces reflect everything where r123 is 1: grazing from a denser exterior over
        // a base past its critical angle.
        bool all_of_it = r123 >= 1.0 - 1e-6;
        flat = select(all_of_it, 0.5, 0.5 * (big_r12 + returned));
        weight = select(all_of_it, 0.0, returned - through);
    }

    // The orders past FILM_ORDERS, without `weight`, in a channel whose tail lobe has phase `z`
    // and envelope `g` at x. With w = q z, g^(m^2) becomes g^(7m - 12), equal to it at orders 3
    // and 4 and above it after, which makes them a geometric series: (w g^4)^4 / (1 - w g^7).
    float tail(float2 z, float g)
    {
        float g2 = g * g;
        float g4 = g2 * g2;
        float g8 = g4 * g4;
        float2 w = openpbr_complex_multiply(q, z);
        float2 w2 = openpbr_complex_multiply(w, w);
        float2 n = openpbr_complex_multiply(w2, w2) * (g8 * g8);
        float2 d = float2(1.0, 0.0) - w * (g4 * g2 * g);
        return dot(n, d) / dot(d, d);
    }
}

// exp(-width x^2), and exp(i frequency x) in `z`.
float film_lobe(float frequency, float width, float opd, out float2 z)
{
    sincos(frequency * opd, z.y, z.x);
    return exp(-width * opd * opd);
}

// A film's reflectance over each kind of base, per channel.
public struct FilmReflectance
{
    float3 dielectric;
    float3 metal;
}

// The reflectance of a thin film of IOR `eta_film` and thickness `thickness_nm` over a dielectric
// base of IOR `eta_base` and over a metal of reflectance `metal_f0` and F82 tint `metal_f82`, lit
// at cosine `cos_i` >= 0 from a medium of IOR `eta_exterior`, per channel: the counterpart of
// adobe's `openpbr_thin_film_and_base_reflectance`, with the same Fresnel amplitudes and the
// metal's complex IOR by Gulbrandsen, but integrated over the spectrum. A base whose flag is
// false gets 0.
//
// A BSDF with a film is at its most registers here, so the sum over the lobes comes last and takes
// both polarizations and bases at once: it then holds only what weighs the orders.
public FilmReflectance film_reflectance(float cos_i, float eta_exterior, float eta_film, float eta_base, float3 metal_f0, float3 metal_f82, bool dielectric, bool metal, float thickness_nm)
{
    FilmReflectance out = FilmReflectance();
    if (!dielectric && !metal)
        return out;
    float cos_film;
    OpenPBR_PolarizedFloat r12;
    OpenPBR_PolarizedFloat t12;
    openpbr_compute_fresnel_dielectric_polarized_amplitude(cos_i, eta_exterior, eta_film, r12, t12, cos_film);
    if (cos_film <= 0.0)
    {
        // Total internal reflection at the film's top.
        out.dielectric = float3(dielectric ? 1.0 : 0.0);
        out.metal = float3(metal ? 1.0 : 0.0);
        return out;
    }
    float opd = 2.0 * eta_film * thickness_nm * cos_film;
    // What weighs S(x), S(2 x) and S(3 x), real and imaginary parts: the metal's by channel, then
    // the dielectric's, which all channels share.
    float4 re[FILM_ORDERS] = {};
    float4 im[FILM_ORDERS] = {};
    if (dielectric)
    {
        OpenPBR_PolarizedComplex r23;
        openpbr_compute_fresnel_unified_polarized_reflection_amplitude(cos_film, eta_film, float2(eta_base, 0.0), r23);
        FilmPass passes[2] = { FilmPass(r12.s, r23.s), FilmPass(r12.p, r23.p) };
        out.dielectric = float3(passes[0].flat + passes[1].flat);
        [ForceUnroll]
        for (uint c = 0; c < 3; c++)
        {
            float2 z;
            float g = film_lobe(FILM_TAIL_FREQUENCY[c], FILM_TAIL_WIDTH[c], opd, z);
            out.dielectric[c] += passes[0].weight * passes[0].tail(z, g) + passes[1].weight * passes[1].tail(z, g);
        }
        [ForceUnroll]
        for (uint i = 0; i < 2; i++)
        {
            FilmPass f = passes[i];
            float2 power = f.weight * f.q;
            [ForceUnroll]
            for (uint m = 0; m < FILM_ORDERS; m++)
            {
                re[m].w += power.x;
                im[m].w += power.y;
                power = openpbr_complex_multiply(power, f.q);
            }
        }
    }
    if (metal)
    {
        // Each turn shifts its channel in, so that nothing is indexed at run time.
        float3 f0 = metal_f0;
        float3 f82 = metal_f82;
        float3 frequency = FILM_TAIL_FREQUENCY;
        float3 width = FILM_TAIL_WIDTH;
        [loop]
        for (uint c = 0; c < 3; c++)
        {
            OpenPBR_PolarizedComplex r23;
            openpbr_compute_fresnel_unified_polarized_reflection_amplitude(
                cos_film, eta_film, openpbr_compute_gulbrandsen_n_and_k(f0.x, f82.x), r23);
            FilmPass passes[2] = { FilmPass(r12.s, r23.s), FilmPass(r12.p, r23.p) };
            float2 z;
            float g = film_lobe(frequency.x, width.x, opd, z);
            float rest = 0.0;
            float2 orders[FILM_ORDERS] = {};
            [ForceUnroll]
            for (uint i = 0; i < 2; i++)
            {
                FilmPass f = passes[i];
                rest += f.flat + f.weight * f.tail(z, g);
                float2 power = f.weight * f.q;
                [ForceUnroll]
                for (uint m = 0; m < FILM_ORDERS; m++)
                {
                    orders[m] += power;
                    power = openpbr_complex_multiply(power, f.q);
                }
            }
            out.metal = float3(out.metal.yz, rest);
            [ForceUnroll]
            for (uint m = 0; m < FILM_ORDERS; m++)
            {
                re[m].xyz = float3(re[m].yz, orders[m].x);
                im[m].xyz = float3(im[m].yz, orders[m].y);
            }
            f0 = f0.yzx;
            f82 = f82.yzx;
            frequency = frequency.yzx;
            width = width.yzx;
        }
    }
    // Each lobe takes one exponential and one sine and cosine; the orders follow by products, as
    // exp(-w (m x)^2) = exp(-w x^2)^(m^2).
    [ForceUnroll]
    for (uint k = 0; k < FILM_LOBES; k++)
    {
        float2 z;
        float g = film_lobe(FILM_FREQUENCY[k], FILM_WIDTH[k], opd, z);
        // g^(m^2) for m = 1, 2, 3.
        float g2 = g * g;
        float g4 = g2 * g2;
        float envelope[FILM_ORDERS] = { g, g4, g4 * g4 * g };
        float4 sum = float4(0.0);
        float2 zm = z;
        [ForceUnroll]
        for (uint m = 0; m < FILM_ORDERS; m++)
        {
            sum += envelope[m] * (re[m] * zm.x - im[m] * zm.y);
            zm = openpbr_complex_multiply(zm, z);
        }
        out.metal += FILM_WEIGHT[k] * sum.xyz;
        out.dielectric += FILM_WEIGHT[k] * sum.w;
    }
    // Rec.2020's color matching functions dip below 0, so a channel's integral can stray a little
    // past 0 or 1; the layers take it as a share of the light.
    out.dielectric = saturate(out.dielectric);
    out.metal = saturate(out.metal);
    return out;
}
