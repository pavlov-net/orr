// Thin-film interference integrated over the visible spectrum, as OpenPBR recommends for RGB
// renderers: Belcour and Barla, "A Practical Extension to Microfacet Theory for the Modeling of
// Varying Iridescence" (2017). Their series writes the film's Airy reflectance as a Fourier
// series in the phase, so integrating it against a color matching function only needs the
// function's Fourier transform at multiples of the optical path difference. adobe/openpbr-bsdf
// evaluates the Airy sum at one wavelength per channel instead, which aliases once the fringes
// narrow.
//
// The sum stops after the third order, as Belcour and Barla's does. Order m weighs
// (R12 R23)^(m/2), so the rest counts only near grazing over a metal or a dense base.
module film;

import orr_lighting.openpbr;

// Linear Rec.2020's color matching functions (the CIE 1931 2-degree observer through
// XYZ_TO_REC2020), each normalized to unit area, have the Fourier transform
//   S_c(x) = sum_k FILM_WEIGHT[k][c] exp(-FILM_WIDTH[k] x^2) exp(i FILM_FREQUENCY[k] x)
// at optical path difference x in nm: a transform of Gaussians in wavenumber, fitted by least
// squares over 0 to 16 um with each S_c(0) = 1 (lighting_math's `film` tests hold it to the
// tabulated functions).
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

// Orders of the series after the zeroth.
static const uint FILM_ORDERS = 3;

// The channels' sensitivities at orders 1 to FILM_ORDERS of optical path difference `opd`, real
// and imaginary parts: exp(i 2 pi m opd / lambda) averaged over each channel's color matching
// function. Each lobe takes one exponential and one sine and cosine; the orders follow by
// products, as exp(-w (m x)^2) = exp(-w x^2)^(m^2).
void film_sensitivity(float opd, out float3 re[FILM_ORDERS], out float3 im[FILM_ORDERS])
{
    [ForceUnroll]
    for (uint m = 0; m < FILM_ORDERS; m++)
    {
        re[m] = float3(0.0);
        im[m] = float3(0.0);
    }
    [ForceUnroll]
    for (uint k = 0; k < FILM_LOBES; k++)
    {
        float g = exp(-FILM_WIDTH[k] * opd * opd);
        float s, c;
        sincos(FILM_FREQUENCY[k] * opd, s, c);
        // g^(m^2) and exp(i m phase) for m = 1, 2, 3.
        float g2 = g * g;
        float g4 = g2 * g2;
        float envelope[FILM_ORDERS] = { g, g4, g4 * g4 * g };
        float2 z = float2(c, s);
        float2 zm = z;
        [ForceUnroll]
        for (uint m = 0; m < FILM_ORDERS; m++)
        {
            re[m] += FILM_WEIGHT[k] * (envelope[m] * zm.x);
            im[m] += FILM_WEIGHT[k] * (envelope[m] * zm.y);
            zm = float2(zm.x * z.x - zm.y * z.y, zm.x * z.y + zm.y * z.x);
        }
    }
}

// One polarization's reflectance, integrated over the channels' color matching functions: Belcour
// and Barla's equation 10 with r12 the exterior-to-film amplitude, r23 the film-to-base one
// (complex, as real and imaginary parts, for a metal or past the critical angle) and the sensitivities of `film_sensitivity`.
float3 film_series(float r12, float2 r23, float3 re[FILM_ORDERS], float3 im[FILM_ORDERS])
{
    float big_r12 = r12 * r12;
    float t = 1.0 - big_r12;
    float big_r23 = openpbr_complex_magnitude_squared(r23);
    float r123 = big_r12 * big_r23;
    // The light the film returns after one pass or more, summed incoherently; below 1 unless
    // both interfaces reflect everything, which the caller has excluded at the top one.
    float returned = t * t * big_r23 / (1.0 - r123);
    float3 sum = float3(big_r12 + returned);
    if (r123 <= 0.0)
        return sum;
    float rho = sqrt(r123);
    // The phase of r21 r23 per round trip, beside the path difference's: r21 = -r12.
    float2 p = float2(r23.x, r23.y) * ((r12 > 0.0 ? -1.0 : 1.0) / sqrt(big_r23));
    float2 pm = p;
    float c = returned - t;
    [ForceUnroll]
    for (uint m = 0; m < FILM_ORDERS; m++)
    {
        c *= rho;
        sum += 2.0 * c * (pm.x * re[m] - pm.y * im[m]);
        pm = float2(pm.x * p.x - pm.y * p.y, pm.x * p.y + pm.y * p.x);
    }
    return sum;
}

// One channel's `film_series` (`channel` 0 to 2).
float film_series_channel(float r12, float2 r23, float3 re[FILM_ORDERS], float3 im[FILM_ORDERS], uint channel)
{
    float3 cre[FILM_ORDERS];
    float3 cim[FILM_ORDERS];
    [ForceUnroll]
    for (uint m = 0; m < FILM_ORDERS; m++)
    {
        cre[m] = float3(re[m][channel]);
        cim[m] = float3(im[m][channel]);
    }
    return film_series(r12, r23, cre, cim).x;
}

// A film's reflectance over each kind of base, per channel.
public struct FilmReflectance
{
    public float3 dielectric;
    public float3 metal;
}

// The reflectance of a thin film of IOR `eta_film` and thickness `thickness_nm` over a dielectric
// base of IOR `eta_base` and over a metal of reflectance `metal_f0` and F82 tint `metal_f82`, lit
// at cosine `cos_i` >= 0 from a medium of IOR `eta_exterior`, per channel: the counterpart of
// adobe's `openpbr_thin_film_and_base_reflectance`, with the same Fresnel amplitudes and the
// metal's complex IOR by Gulbrandsen, but integrated over the spectrum. A base whose flag is
// false gets 0.
public FilmReflectance film_reflectance(float cos_i, float eta_exterior, float eta_film, float eta_base, float3 metal_f0, float3 metal_f82, bool dielectric, bool metal, float thickness_nm)
{
    FilmReflectance out = FilmReflectance();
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
    float3 re[FILM_ORDERS];
    float3 im[FILM_ORDERS];
    film_sensitivity(2.0 * eta_film * thickness_nm * cos_film, re, im);
    if (dielectric)
    {
        OpenPBR_PolarizedComplex r23;
        openpbr_compute_fresnel_unified_polarized_reflection_amplitude(cos_film, eta_film, float2(eta_base, 0.0), r23);
        out.dielectric = saturate(0.5 * (film_series(r12.s, r23.s, re, im) + film_series(r12.p, r23.p, re, im)));
    }
    if (metal)
    {
        [ForceUnroll]
        for (uint c = 0; c < 3; c++)
        {
            OpenPBR_PolarizedComplex r23;
            openpbr_compute_fresnel_unified_polarized_reflection_amplitude(
                cos_film, eta_film, openpbr_compute_gulbrandsen_n_and_k(metal_f0[c], metal_f82[c]), r23);
            out.metal[c] = saturate(0.5 * (film_series_channel(r12.s, r23.s, re, im, c) + film_series_channel(r12.p, r23.p, re, im, c)));
        }
    }
    return out;
}
