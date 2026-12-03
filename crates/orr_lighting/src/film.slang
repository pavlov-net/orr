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
// closed form (`film_lobe`).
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

// One polarization of Belcour and Barla's equation 10, with r12 the exterior-to-film amplitude and
// r23 the film-to-base one (complex, as real and imaginary parts, for a metal or past the
// critical angle): the reflectance is `incoherent + weight * sum over m >= 1 of
// Re(q^m S(m opd))`, S the channels' sensitivities at path difference opd.
struct FilmSeries
{
    // R12 plus the light the film returns after one pass or more, summed incoherently.
    float incoherent;
    float weight;
    // -r12 r23 = r21 r23, the amplitude and phase of a round trip beside the path difference's.
    float2 q;
}

FilmSeries film_series(float r12, float2 r23)
{
    FilmSeries s = FilmSeries();
    float big_r12 = r12 * r12;
    float t = 1.0 - big_r12;
    float big_r23 = openpbr_complex_magnitude_squared(r23);
    float r123 = big_r12 * big_r23;
    if (r123 >= 1.0 - 1e-6)
    {
        // Both interfaces reflect everything: grazing from a denser exterior over a base past its
        // critical angle.
        s.incoherent = 1.0;
        return s;
    }
    float returned = t * t * big_r23 / (1.0 - r123);
    s.incoherent = big_r12 + returned;
    s.weight = 2.0 * (returned - t);
    s.q = -r12 * r23;
    return s;
}

// One sensitivity lobe's share of a series' interference sum, sum over m >= 1 of
// Re((q z)^m) g^(m^2), for the lobe's envelope g and phase z at the path difference. Orders 1 to 3
// are exact. From the fourth on, g^(m^2) becomes g^(7m - 12), equal to it at orders 3 and 4 and
// above it after, which makes the rest a geometric series: (q z g^4)^4 / (1 - q z g^7). Where the
// envelope is near 1 the two agree, and where it has decayed the orders past the third are small.
float film_lobe(float2 q, float g, float2 z)
{
    float2 w = openpbr_complex_multiply(q, z);
    float2 w2 = openpbr_complex_multiply(w, w);
    float2 w3 = openpbr_complex_multiply(w2, w);
    float g2 = g * g;
    float g4 = g2 * g2;
    float g8 = g4 * g4;
    float2 head = w2 * g8;
    float2 rest = openpbr_complex_multiply(head, head);
    float2 ratio = float2(1.0, 0.0) - w * (g4 * g2 * g);
    return w.x * g + w2.x * g4 + w3.x * (g8 * g) + dot(rest, ratio) / dot(ratio, ratio);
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
    // The sensitivity lobes' envelopes and phases are shared by every series, so they are
    // the outer loop.
    float opd = 2.0 * eta_film * thickness_nm * cos_film;
    FilmSeries d[2] = { FilmSeries(), FilmSeries() };
    float3 d_sum[2] = { float3(0.0), float3(0.0) };
    if (dielectric)
    {
        OpenPBR_PolarizedComplex r23;
        openpbr_compute_fresnel_unified_polarized_reflection_amplitude(cos_film, eta_film, float2(eta_base, 0.0), r23);
        d[0] = film_series(r12.s, r23.s);
        d[1] = film_series(r12.p, r23.p);
    }
    FilmSeries m[2][3] = { { FilmSeries(), FilmSeries(), FilmSeries() }, { FilmSeries(), FilmSeries(), FilmSeries() } };
    float3 m_sum[2] = { float3(0.0), float3(0.0) };
    if (metal)
    {
        [ForceUnroll]
        for (uint c = 0; c < 3; c++)
        {
            OpenPBR_PolarizedComplex r23;
            openpbr_compute_fresnel_unified_polarized_reflection_amplitude(
                cos_film, eta_film, openpbr_compute_gulbrandsen_n_and_k(metal_f0[c], metal_f82[c]), r23);
            m[0][c] = film_series(r12.s, r23.s);
            m[1][c] = film_series(r12.p, r23.p);
        }
    }
    [ForceUnroll]
    for (uint k = 0; k < FILM_LOBES; k++)
    {
        float g = exp(-FILM_WIDTH[k] * opd * opd);
        float2 z;
        sincos(FILM_FREQUENCY[k] * opd, z.y, z.x);
        [ForceUnroll]
        for (uint p = 0; p < 2; p++)
        {
            if (dielectric)
                d_sum[p] += FILM_WEIGHT[k] * film_lobe(d[p].q, g, z);
            if (metal)
            {
                [ForceUnroll]
                for (uint c = 0; c < 3; c++)
                    m_sum[p][c] += FILM_WEIGHT[k][c] * film_lobe(m[p][c].q, g, z);
            }
        }
    }
    [ForceUnroll]
    for (uint p = 0; p < 2; p++)
    {
        if (dielectric)
            out.dielectric += 0.5 * (d[p].incoherent + d[p].weight * d_sum[p]);
        if (metal)
        {
            [ForceUnroll]
            for (uint c = 0; c < 3; c++)
                out.metal[c] += 0.5 * (m[p][c].incoherent + m[p][c].weight * m_sum[p][c]);
        }
    }
    // Rec.2020's color matching functions dip below 0, so a channel's integral can stray a little
    // past 0 or 1; the layers take it as a share of the light.
    out.dielectric = saturate(out.dielectric);
    out.metal = saturate(out.metal);
    return out;
}
