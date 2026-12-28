// C entry points over orr_lighting's `bsdf` (array LUTs), `exit_phase`, `hair`, `film` and `spectrum`,
// and orr_scene's `swept_intersect`, for the CPU harness.
// Directions are in the shading frame (normal +z) and pass as float arrays.
import orr_lighting.bsdf;
import orr_lighting.exit_phase;
import orr_lighting.film;
import orr_lighting.hair;
import orr_lighting.spectrum;
import orr_scene.material;
import orr_scene.producer;
import lighting_math.bsdf_inputs;
import openpbr_ref.openpbr_inputs;

float3 load3(float* p) { return float3(p[0], p[1], p[2]); }
void store3(float* p, float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

void store_sample(BsdfSample s, float* wi, float* weight, float* pdf, uint* lobe)
{
    store3(wi, s.wi);
    store3(weight, s.weight);
    *pdf = s.pdf;
    *lobe = s.lobe;
}

export __extern_cpp uint lighting_bsdf_inputs_size() { return sizeof(Inputs); }

export __extern_cpp uint lighting_bsdf_size() { return sizeof(Bsdf); }

export __extern_cpp void lighting_bsdf_prepare(Inputs* m, float* view, uint collapse, Bsdf* out)
{
    *out = prepare(*m, load3(view), collapse != 0);
}

// `m` at wavelength `nm`.
export __extern_cpp void lighting_bsdf_prepare_at(Inputs* m, float* view, float nm, Bsdf* out)
{
    *out = prepare(*m, load3(view), false, dispersion_factor(m.transmission_dispersion_scale, m.transmission_dispersion_abbe_number, nm));
}

// `m` at shading normal `normal` over the geometric normal +z.
export __extern_cpp void lighting_bsdf_prepare_tilted(Inputs* m, float* normal, float* view, Bsdf* out)
{
    *out = bsdf_prepare(bsdf_params(*m), load3(normal), float3(0.0, 0.0, 1.0), load3(view), m.exterior_ior, true);
}

// Leaves the walk lobe to walks, as a path does where its vertex walks.
export __extern_cpp void lighting_bsdf_walk_apart(Bsdf* p)
{
    p.walk_apart = true;
}

export __extern_cpp void lighting_bsdf_eval(Bsdf* p, float* wi, float* diffuse, float* specular)
{
    float3 d;
    float3 total = p.eval(load3(wi), d);
    store3(diffuse, d);
    store3(specular, total - d);
}

export __extern_cpp float lighting_bsdf_pdf(Bsdf* p, float* wi)
{
    return p.pdf(load3(wi));
}

export __extern_cpp float lighting_bsdf_density(Bsdf* p, float* wi)
{
    return p.density(load3(wi));
}

export __extern_cpp uint lighting_bsdf_specular_only(Bsdf* p)
{
    return p.specular_only() ? 1 : 0;
}

export __extern_cpp void lighting_bsdf_sample(Bsdf* p, float* u, float* wi, float* weight, float* pdf, uint* lobe)
{
    store_sample(p.sample(load3(u)), wi, weight, pdf, lobe);
}

// The lobe `sample` draws from `u`.
export __extern_cpp uint lighting_bsdf_sample_component(Bsdf* p, float* u)
{
    return p.sample(load3(u)).component;
}

export __extern_cpp void lighting_bsdf_delta_value(Bsdf* p, uint component, float* wi, float* value, float* chance)
{
    store3(value, p.delta_value(component, load3(wi), *chance));
}

// The weight of a path that goes straight on, the share of it that strays, and whether one does.
export __extern_cpp uint lighting_bsdf_straight_on(Bsdf* p, float* wi, float* weight, float* stray)
{
    BsdfDraw d = p.straight_on(load3(wi), *stray);
    store3(weight, d.weight);
    return d.drawn ? 1 : 0;
}

// A camera path's sample weight from `u` over a light path's.
export __extern_cpp float lighting_bsdf_camera_weight(Inputs* m, float* view, float* u)
{
    float3 n = float3(0.0, 0.0, 1.0);
    BsdfParams p = bsdf_params(*m);
    BsdfSample camera = bsdf_prepare(p, n, n, load3(view), m.exterior_ior).sample(load3(u));
    BsdfSample light = bsdf_prepare(p, n, n, load3(view), m.exterior_ior, true).sample(load3(u));
    return camera.weight.x / light.weight.x;
}

// `rough_way_in` of GGX `alpha` along its frame's x and y and IOR `ior` for light along `s`, in that
// frame.
export __extern_cpp void lighting_rough_way_in(float* alpha, float ior, float* s, float* u, float even, float* r, float* pdf)
{
    store3(r, rough_way_in(float2(alpha[0], alpha[1]), ior, load3(s), load3(u), even, *pdf));
}

export __extern_cpp float lighting_dispersed_ior(float ior, float scale, float abbe, float nm)
{
    return dispersed_ior(ior, scale, abbe, nm);
}

export __extern_cpp float lighting_transmitted_phase(float g, float into, float ior)
{
    return transmitted_phase(g, into, ior);
}

// `film_reflectance` of a film over a dielectric and a metal base: `colors` holds the metal's F0
// and F82 tint, `out` the two reflectances.
export __extern_cpp void lighting_film_reflectance(float cos_i, float eta_exterior, float eta_film, float eta_base, float* colors, float thickness_nm, float* out)
{
    FilmReflectance r = film_reflectance(cos_i, eta_exterior, eta_film, eta_base, load3(colors), load3(colors + 3), true, true, thickness_nm);
    store3(out, r.dielectric);
    store3(out + 3, r.metal);
}

// `spectral_transfer` of the wavelengths drawn from `u` with weights `weight`, a row of 4 per
// channel.
export __extern_cpp void lighting_spectral_transfer(float u, float* weight, float* out)
{
    float3x4 w;
    for (uint c = 0; c < 3; c++)
        w[c] = float4(weight[4 * c], weight[4 * c + 1], weight[4 * c + 2], weight[4 * c + 3]);
    store3(out, spectral_transfer(sample_wavelengths(u), w));
}

export __extern_cpp void lighting_bsdf_subsurface_entry(Bsdf* p, float* u, float* wi, float* weight, float* pdf, uint* lobe)
{
    store_sample(p.subsurface_entry(load3(u)), wi, weight, pdf, lobe);
}

// The weight and density `subsurface_entry` gives a direction `wi` it draws that is not delta.
export __extern_cpp void lighting_bsdf_walk_toward(Bsdf* p, float* wi, float* weight, float* pdf)
{
    Bsdf b = *p;
    b.walk_apart = true;
    // `subsurface_entry` draws from no other lobe.
    for (uint i = 0; i < b.probability.getCount(); i++)
        b.probability[i] = 1.0;
    BsdfDraw d = BsdfDraw();
    d.drawn = true;
    d.wi = load3(wi);
    d.l = float3(dot(d.wi, b.t), dot(d.wi, b.bitangent()), dot(d.wi, b.n));
    d.lobe = LOBE_TRANSMISSION | LOBE_VOLUME;
    BsdfSample s = b.drawn_sample(d, float3(0.0), 0.0, float3(0.0));
    store3(weight, s.weight);
    *pdf = s.pdf;
}

// Diffuse, specular, transmission and subsurface, three floats each.
export __extern_cpp void lighting_bsdf_albedo(Bsdf* p, float* out)
{
    LobeAlbedo a = p.albedo();
    store3(out, a.diffuse);
    store3(out + 3, a.specular);
    store3(out + 6, a.transmission);
    store3(out + 9, a.subsurface);
}

export __extern_cpp void lighting_bsdf_emission(Inputs* m, Bsdf* p, float* out)
{
    store3(out, bsdf_params(*m).emission * p.emission_layer());
}

// Along `wi`, through a surface whose geometric normal is the shading normal.
export __extern_cpp void lighting_bsdf_straight_transmission(Inputs* m, float* wi, float* out)
{
    store3(out, bsdf_straight_transmission(bsdf_params(*m), float3(0.0, 0.0, 1.0), load3(wi), m.exterior_ior));
}

export __extern_cpp void lighting_bsdf_volume(Inputs* m, float* extinction, float* albedo, float* anisotropy)
{
    SubsurfaceVolume v = bsdf_subsurface_volume(bsdf_params(*m));
    store3(extinction, v.extinction);
    store3(albedo, v.albedo);
    *anisotropy = v.anisotropy;
}

// The fitting harness: `prepare` split at `Bsdf.finish`, then eval and pdf with the
// coefficients `fit` and their forward derivatives along each coefficient.
static const uint FIT_COEFFICIENTS = 7;

BsdfFit load_fit(float* p)
{
    BsdfFit f = { p[0], p[1], p[2], p[3], p[4], p[5], p[6] };
    return f;
}

// Collapsed `prepare` up to `Bsdf.finish`.
Bsdf prepare_layers(Inputs m, float3 view, out BsdfLayers layers)
{
    BsdfParams p = bsdf_collapse(bsdf_params(m));
    float3 n = float3(0.0, 0.0, 1.0);
    return bsdf_prepare_layers(p, n, n, view, m.exterior_ior, true, layers);
}

[ForwardDifferentiable]
float4 fitted(no_diff Bsdf layered, no_diff BsdfLayers layers, BsdfFit fit, no_diff float3 wi)
{
    Bsdf s = layered;
    s.finish(layers, fit);
    return float4(s.eval(wi), s.pdf(wi));
}

export __extern_cpp uint lighting_bsdf_fit_coefficients() { return FIT_COEFFICIENTS; }

export __extern_cpp uint lighting_bsdf_layers_size() { return sizeof(BsdfLayers); }

// The constants `bsdf_prepare` uses.
export __extern_cpp void lighting_bsdf_fit_constants(float* out)
{
    out[0] = FOLD_COAT;
    out[1] = FOLD_COAT_SLOPE;
    out[2] = FOLD_FUZZ;
    out[3] = METAL_COS;
    out[4] = METAL_COS_VIEW;
    out[5] = METAL_ESCAPE;
    out[6] = METAL_NEAR;
}

export __extern_cpp void lighting_bsdf_fit_prepare(Inputs* m, float* view, Bsdf* out, BsdfLayers* layers)
{
    *out = prepare_layers(*m, load3(view), *layers);
}

// Eval (3 floats) and pdf toward `wi`, and in `d_eval` (3 per coefficient) and `d_pdf` their
// derivatives along each coefficient.
export __extern_cpp void lighting_bsdf_fit_eval(Bsdf* layered, BsdfLayers* layers, float* fit, float* wi, float* eval, float* pdf, float* d_eval, float* d_pdf)
{
    BsdfFit f = load_fit(fit);
    float3 w = load3(wi);
    float4 r = fitted(*layered, *layers, f, w);
    store3(eval, r.xyz);
    *pdf = r.w;
    for (uint k = 0; k < FIT_COEFFICIENTS; k++)
    {
        float unit[FIT_COEFFICIENTS] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        unit[k] = 1.0;
        DifferentialPair<float4> d = fwd_diff(fitted)(*layered, *layers, diffPair(f, load_fit(&unit[0])), w);
        store3(d_eval + 3 * k, d.d.xyz);
        d_pdf[k] = d.d.w;
    }
}

// Collapsed `prepare` with the coefficients `fit` in place of the fitted constants.
export __extern_cpp void lighting_bsdf_prepare_fit(Inputs* m, float* view, float* fit, Bsdf* out)
{
    BsdfLayers layers;
    *out = prepare_layers(*m, load3(view), layers);
    out.finish(layers, load_fit(fit));
}

export __extern_cpp bool lighting_swept_intersect(float* d, float* a, float* b, float ra, float rb, float* t, float* n)
{
    float3 normal;
    bool hit = swept_intersect(float3(0.0), load3(d), load3(a), load3(b), ra, rb, *t, normal);
    store3(n, normal);
    return hit;
}

export __extern_cpp uint lighting_hair_size() { return sizeof(HairBsdf); }

export __extern_cpp uint lighting_hair_params_size() { return sizeof(HairGpu); }

// `frame` holds the strand's normal and direction.
export __extern_cpp void lighting_hair_prepare(HairGpu* m, float* color, float* frame, float* view, HairBsdf* out)
{
    *out = hair_prepare(*m, load3(color), load3(frame), load3(frame + 3), load3(view));
}

export __extern_cpp float lighting_hair_eval(HairBsdf* p, float* wi, float* value)
{
    float pdf;
    float3 diffuse;
    store3(value, p.eval_and_pdf(load3(wi), pdf, diffuse));
    return pdf;
}

export __extern_cpp float lighting_hair_density(HairBsdf* p, float* wi)
{
    return p.density(load3(wi));
}

export __extern_cpp void lighting_hair_albedo(HairBsdf* p, float* out)
{
    LobeAlbedo a = p.albedo();
    store3(out, a.diffuse + a.specular);
}

// The lobe drawn, or its count where none was.
export __extern_cpp uint lighting_hair_sample(HairBsdf* p, float* u, float* wi, float* weight, float* pdf)
{
    BsdfDraw d = p.draw(load3(u));
    float3 diffuse;
    float density;
    float3 f = p.eval_and_pdf(d.wi, density, diffuse);
    BsdfSample s = p.drawn_sample(d, f, density, diffuse);
    store3(wi, s.wi);
    store3(weight, s.weight);
    *pdf = s.pdf;
    return s.component;
}
