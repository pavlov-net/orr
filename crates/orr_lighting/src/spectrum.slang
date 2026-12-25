// Hero-wavelength sampling for dispersion. Colors stay linear Rec.2020: at a wavelength a color
// keeps its channels, each weighed by that channel's share of a D65 white there
// (`d65_rec2020_density`), so that a single wavelength of white light has that wavelength's hue
// and a color sent through sampled wavelengths and back keeps its value on average.
module spectrum;

import orr_lighting.openpbr;

static const float WAVELENGTH_MIN = 360.0;   // nm
static const float WAVELENGTH_MAX = 830.0;

// The spectral table's texels: `orr_color::d65_rec2020_density` every 5 nm over the visible
// range, in the heap (`orr_lighting.tables`), or compiled in from `ORR_SPECTRAL_TABLE`, their
// values in order as float4s, where the OpenPBR tables are too. orr_lighting's build script checks
// this count and the range above against the CIE tables.
static const int SPECTRAL_TEXELS = 95;
#ifdef ORR_OPENPBR_ARRAY_LUTS
static const float4 SPECTRAL[SPECTRAL_TEXELS] = { ORR_SPECTRAL_TABLE };
float3 spectral_texel(int i)
{
    return SPECTRAL[i].xyz;
}
#else
import orr_lighting.tables;
float3 spectral_texel(int i)
{
    return table_texel_2d(SPECTRAL_TABLE, int2(i, 0)).xyz;
}
#endif

// Each Rec.2020 channel's share of a D65 white per nm at `nm`, linear between the spectral
// table's texels, and 0 outside the visible range.
float3 d65_rec2020_density(float nm)
{
    float t = (nm - WAVELENGTH_MIN) * (float(SPECTRAL_TEXELS - 1) / (WAVELENGTH_MAX - WAVELENGTH_MIN));
    if (!(t >= 0.0) || !(t <= float(SPECTRAL_TEXELS - 1)))
        return float3(0.0);
    int i = min(int(t), SPECTRAL_TEXELS - 2);
    return lerp(spectral_texel(i), spectral_texel(i + 1), t - float(i));
}
// Wavelengths a dispersive path carries: the hero and its stratified companions.
public static const uint WAVELENGTHS = 4;

// The density `sample_wavelength` draws with, per nm, over the visible range (Radziszewski,
// Boryczko and Alda's fit to the luminance response, as pbrt uses it).
float wavelength_pdf(float nm)
{
    if (nm < WAVELENGTH_MIN || nm > WAVELENGTH_MAX)
        return 0.0;
    float c = cosh(0.0072 * (nm - 538.0));
    return 0.0039398042 / (c * c);
}

float sample_wavelength(float u)
{
    return 538.0 - 138.888889 * atanh(0.85691062 - 1.82750197 * u);
}

// A path's wavelengths, hero first, and their densities.
public struct Wavelengths
{
    float4 nm;
    float4 pdf;
}

// The sample that draws wavelength `i` of those `u` draws: `u` offset by `i` quarters.
public float companion_sample(float u, uint i)
{
    return frac(u + float(i) / float(WAVELENGTHS));
}

public float wavelength_nm(float u, uint i)
{
    return clamp(sample_wavelength(companion_sample(u, i)), WAVELENGTH_MIN, WAVELENGTH_MAX);
}

// The hero wavelength from `u` and companions at `u` offset by quarters.
public Wavelengths sample_wavelengths(float u)
{
    Wavelengths w;
    for (uint i = 0; i < WAVELENGTHS; i++)
    {
        w.nm[i] = wavelength_nm(u, i);
        w.pdf[i] = wavelength_pdf(w.nm[i]);
    }
    return w;
}

// A wavelength keeps its share of the original draw after it leaves the others.
public float3 wavelength_transfer(float nm, float pdf, float3 weight)
{
    if (!any(weight != 0.0) || !(pdf > 0.0))
        return float3(0.0);
    return d65_rec2020_density(nm) * weight / (float(WAVELENGTHS) * pdf);
}

public float3 single_transfer(float sample, float3 weight)
{
    float nm = wavelength_nm(sample, 0);
    return wavelength_transfer(nm, wavelength_pdf(nm), weight);
}

// The weights that take each channel of a path's contribution to Rec.2020 through wavelengths
// `w`, each wavelength's estimate scaled per channel by `weight`'s column for it.
public float3 spectral_transfer(Wavelengths w, float3x4 weight)
{
    float3 t = float3(0.0);
    for (uint i = 0; i < WAVELENGTHS; i++)
    {
        float3 wi = float3(weight[0][i], weight[1][i], weight[2][i]);
        t += wavelength_transfer(w.nm[i], w.pdf[i], wi);
    }
    return t;
}

// What Abbe number `abbe` over `scale` multiplies an IOR's distance from 1 by at `nm`, over that at
// 587.6 nm: OpenPBR's Cauchy fit moves every IOR's by one factor. 1 where `scale` or `abbe` is not
// above 0.
public float dispersion_factor(float scale, float abbe, float nm)
{
    if (!(scale > 0.0) || !(abbe > 0.0))
        return 1.0;
    // An IOR of 2 is a distance of 1.
    return openpbr_dispersion_adjusted_ior(2.0, 20.0 * scale / abbe, nm) - 1.0;
}

// IOR `ior` at 587.6 nm where the wavelength's `dispersion_factor` is `factor`. One below 1
// disperses as its reciprocal does.
public float dispersed(float ior, float factor)
{
    if (factor == 1.0)
        return ior;
    return ior < 1.0 ? 1.0 / (1.0 + (1.0 / ior - 1.0) * factor) : 1.0 + (ior - 1.0) * factor;
}

// OpenPBR's IOR at `nm` for IOR `ior` at 587.6 nm and Abbe number `abbe` over `scale`.
public float dispersed_ior(float ior, float scale, float abbe, float nm)
{
    return dispersed(ior, dispersion_factor(scale, abbe, nm));
}
