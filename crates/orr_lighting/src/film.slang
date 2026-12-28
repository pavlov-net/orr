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
// closed form (`film_series`).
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

// The channels' sensitivities at a path difference x: S(m x), exp(i 2 pi m x / lambda) averaged
// over each channel's color matching function, for orders 1 to FILM_ORDERS, and the tail lobe's
// factors.
struct FilmSensitivity
{
    float3 re[FILM_ORDERS];
    float3 im[FILM_ORDERS];
    // The tail lobe's phase at x, as real and imaginary parts, and its envelope.
    float3 phase_x;
    float3 phase_y;
    float3 envelope;
}

// Each lobe takes one exponential and one sine and cosine; the orders follow by products, as
// exp(-w (m x)^2) = exp(-w x^2)^(m^2).
FilmSensitivity film_sensitivity(float opd)
{
    FilmSensitivity t = FilmSensitivity();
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
            t.re[m] += FILM_WEIGHT[k] * (envelope[m] * zm.x);
            t.im[m] += FILM_WEIGHT[k] * (envelope[m] * zm.y);
            zm = float2(zm.x * z.x - zm.y * z.y, zm.x * z.y + zm.y * z.x);
        }
    }
    t.envelope = exp(-FILM_TAIL_WIDTH * opd * opd);
    sincos(FILM_TAIL_FREQUENCY * opd, t.phase_y, t.phase_x);
    return t;
}

// One polarization of Belcour and Barla's equation 10, per channel, with r12 the exterior-to-film
// amplitude and r23 the film-to-base one, whose real parts are `r23_x` and imaginary ones `r23_y`
// (complex for a metal or past the critical angle). The reflectance is
// `incoherent + weight * sum over m >= 1 of Re(q^m S(m x))`, with q = -r12 r23 = r21 r23 the
// amplitude and phase of a round trip beside the path difference's, and `incoherent` R12 plus the
// light the film returns after one pass or more, summed incoherently. Orders 1 to FILM_ORDERS are
// exact. From the fourth on, with w = q z for the tail lobe's phase z and envelope g, g^(m^2) becomes
// g^(7m - 12), equal to it at orders 3 and 4 and above it after, which makes the rest a geometric
// series: (w g^4)^4 / (1 - w g^7).
// The factors that need no sensitivity come after the sum, which then holds little beside it: a
// BSDF with a film is at its most registers here.
float3 film_series(float r12, float3 r23_x, float3 r23_y, FilmSensitivity t)
{
    float3 qx = -r12 * r23_x;
    float3 qy = -r12 * r23_y;
    float3 sum = float3(0.0);
    float3 px = qx;
    float3 py = qy;
    [ForceUnroll]
    for (uint m = 0; m < FILM_ORDERS; m++)
    {
        sum += px * t.re[m] - py * t.im[m];
        float3 x = px * qx - py * qy;
        py = px * qy + py * qx;
        px = x;
    }
    // px + i py is q^4 now, and z2 and z4 the tail's phase at 2x and 4x.
    float3 z2x = t.phase_x * t.phase_x - t.phase_y * t.phase_y;
    float3 z2y = 2.0 * t.phase_x * t.phase_y;
    float3 z4x = z2x * z2x - z2y * z2y;
    float3 z4y = 2.0 * z2x * z2y;
    float3 g2 = t.envelope * t.envelope;
    float3 g4 = g2 * g2;
    float3 g8 = g4 * g4;
    float3 nx = (px * z4x - py * z4y) * (g8 * g8);
    float3 ny = (px * z4y + py * z4x) * (g8 * g8);
    float3 g7 = g4 * g2 * t.envelope;
    float3 dx = 1.0 - (qx * t.phase_x - qy * t.phase_y) * g7;
    float3 dy = -(qx * t.phase_y + qy * t.phase_x) * g7;
    sum += (nx * dx + ny * dy) / (dx * dx + dy * dy);

    float big_r12 = r12 * r12;
    float through = 1.0 - big_r12;
    float3 big_r23 = r23_x * r23_x + r23_y * r23_y;
    float3 r123 = big_r12 * big_r23;
    float3 returned = through * through * big_r23 / (1.0 - r123);
    // Both interfaces reflect everything where r123 is 1: grazing from a denser exterior over a base
    // past its critical angle.
    return select(r123 >= 1.0 - 1e-6, float3(1.0), big_r12 + returned + 2.0 * (returned - through) * sum);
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
    FilmSensitivity t = film_sensitivity(2.0 * eta_film * thickness_nm * cos_film);
    // Rec.2020's color matching functions dip below 0, so a channel's integral can stray a little
    // past 0 or 1; the layers take it as a share of the light.
    if (dielectric)
    {
        OpenPBR_PolarizedComplex r23;
        openpbr_compute_fresnel_unified_polarized_reflection_amplitude(cos_film, eta_film, float2(eta_base, 0.0), r23);
        float3 s = film_series(r12.s, float3(r23.s.x), float3(r23.s.y), t);
        out.dielectric = saturate(0.5 * (s + film_series(r12.p, float3(r23.p.x), float3(r23.p.y), t)));
    }
    if (metal)
    {
        float3 s_x, s_y, p_x, p_y;
        [loop]
        for (uint c = 0; c < 3; c++)
        {
            OpenPBR_PolarizedComplex r23;
            openpbr_compute_fresnel_unified_polarized_reflection_amplitude(
                cos_film, eta_film, openpbr_compute_gulbrandsen_n_and_k(metal_f0[c], metal_f82[c]), r23);
            s_x[c] = r23.s.x;
            s_y[c] = r23.s.y;
            p_x[c] = r23.p.x;
            p_y[c] = r23.p.y;
        }
        float3 s = film_series(r12.s, s_x, s_y, t);
        out.metal = saturate(0.5 * (s + film_series(r12.p, p_x, p_y, t)));
    }
    return out;
}
