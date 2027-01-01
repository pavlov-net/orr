// C entry points over orr's math libraries for the CPU tests. Vectors and matrices pass
// as float arrays; matrices are row-major.
import orr_shaders.math;
import orr_shaders.metal_triangle;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.turn;

float3 load3(float* p) { return float3(p[0], p[1], p[2]); }
float4 load4(float* p) { return float4(p[0], p[1], p[2], p[3]); }
float3x3 load3x3(float* p) { return float3x3(load3(p), load3(p + 3), load3(p + 6)); }
float3x4 load3x4(float* p) { return float3x4(load4(p), load4(p + 4), load4(p + 8)); }
void store3(float* p, float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
void store4(float* p, float4 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
void store3x3(float* p, float3x3 m) { store3(p, m[0]); store3(p + 3, m[1]); store3(p + 6, m[2]); }
void store3x4(float* p, float3x4 m) { store4(p, m[0]); store4(p + 4, m[1]); store4(p + 8, m[2]); }

// math

export __extern_cpp void orr_orthonormal_basis(float* n, float* t, float* b)
{
    float3 tt, bb;
    orthonormal_basis(load3(n), tt, bb);
    store3(t, tt);
    store3(b, bb);
}
export __extern_cpp void orr_quat_to_matrix(float* q, float* out) { store3x3(out, quat_to_matrix(load4(q))); }
export __extern_cpp void orr_affine_mul(float* a, float* b, float* out) { store3x4(out, affine_mul(load3x4(a), load3x4(b))); }
export __extern_cpp void orr_transform_point(float* m, float* p, float* out) { store3(out, transform_point(load3x4(m), load3(p))); }
export __extern_cpp void orr_transform_vector(float* m, float* v, float* out) { store3(out, transform_vector(load3x4(m), load3(v))); }
export __extern_cpp void orr_transform_normal(float* m, float* n, float* out) { store3(out, transform_normal(load3x4(m), load3(n))); }
export __extern_cpp float orr_largest_scale(float* m) { return largest_scale(load3x3(m)); }
export __extern_cpp float orr_sphere_scale(float* m) { return sphere_scale(load3x3(m)); }
export __extern_cpp void orr_linear_inverse(float* m, float* out) { store3x3(out, linear_inverse(load3x3(m))); }
export __extern_cpp void orr_hilbert_index(uint x, uint y, uint z, uint* out)
{
    uint2 i = hilbert_index(uint3(x, y, z));
    out[0] = i.x;
    out[1] = i.y;
}

// metal_triangle

export __extern_cpp void orr_metal_cluster_triangle(float* vertices, uint corners, int cluster, uint geometry, uint* out)
{
    metal_cluster_triangle(out, (uint64_t)vertices, corners, cluster, geometry);
}
export __extern_cpp void orr_metal_triangle(uint* data, int* names, float* out)
{
    names[0] = int(metal_triangle_index(data));
    names[1] = metal_triangle_cluster(data);
    names[2] = int(metal_triangle_geometry(data));
    float3 p[3] = metal_triangle_corners(data);
    for (uint c = 0; c < 3; c++)
        store3(out + 3 * c, p[c]);
}

// turn

// The offset at `time` of the turn that a body's linear parts and a point's places now, last frame and
// the frame before, which took `ratio` times as long, give, once packed and unpacked. Without `before`
// the body turns about a fixed axis.
export __extern_cpp void orr_turn_offset(float* linear, float* x, uint before, float ratio, float time, float* out)
{
    float3 rate = rotation_vector(mul(load3x3(linear), linear_inverse(load3x3(linear + 9))));
    float3 step = load3(x) - load3(x + 3);
    Turn t = before != 0 ? turn_through(step, load3(x + 3) - load3(x + 6), rate, ratio) : turn_about_axis(step, rate);
    store3(out, turn_offset(unpack_turn(pack_turn(t)), time));
}
// Where the body's point that is at `at` at `time` is now, where point `x` turns about `pivot`.
export __extern_cpp void orr_turn_source(float* x, float* pivot, float* drift, float* rate, float* at, float time, float* out)
{
    Turn t = turn_about_pivot(load3(x) - load3(pivot), load3(drift), load3(rate));
    float speed;
    float3 axis = unit_and_length(t.rate, speed);
    float3 arm;
    store3(out, turn_source(load3(x) - t.arm, t.drift, axis, speed, load3(at), time, arm));
}

// packing

export __extern_cpp uint orr_oct_encode_snorm16(float* n) { return oct_encode_snorm16(load3(n)); }
export __extern_cpp void orr_oct_decode_snorm16(uint e, float* out) { store3(out, oct_decode_snorm16(e)); }
export __extern_cpp uint orr_oct_encode_tangent(float* t, float sign) { return oct_encode_tangent(load3(t), sign); }
export __extern_cpp void orr_oct_decode_tangent(uint e, float* out) { store4(out, oct_decode_tangent(e)); }
export __extern_cpp uint orr_oct_encode_snorm8(float* n) { return oct_encode_snorm8(load3(n)); }
export __extern_cpp void orr_oct_decode_snorm8(uint e, float* out) { store3(out, oct_decode_snorm8(e)); }

export __extern_cpp void orr_unpack_unorm2x16(uint p, float* out) { float2 v = unpack_unorm2x16(p); out[0] = v.x; out[1] = v.y; }
export __extern_cpp uint orr_pack_snorm2x16(float x, float y) { return pack_snorm2x16(float2(x, y)); }
export __extern_cpp void orr_unpack_snorm2x16(uint p, float* out) { float2 v = unpack_snorm2x16(p); out[0] = v.x; out[1] = v.y; }
export __extern_cpp uint orr_pack_unorm4x8(float* v) { return pack_unorm4x8(load4(v)); }
export __extern_cpp void orr_unpack_unorm4x8(uint p, float* out) { store4(out, unpack_unorm4x8(p)); }
export __extern_cpp void orr_unpack_snorm4x8(uint p, float* out) { store4(out, unpack_snorm4x8(p)); }
export __extern_cpp float orr_quantize_half(float v, float u) { return quantize_half(v, u); }
export __extern_cpp void orr_quantize_half_vectors(float* v, float* u, float* uniform, float* per_lane)
{
    float4 values = load4(v);
    store3(uniform, quantize_half(values.xyz, u[0]));
    store4(per_lane, quantize_half(values, load4(u)));
}
export __extern_cpp uint orr_pack_half2x16(float x, float y) { return pack_half2x16(float2(x, y)); }
export __extern_cpp void orr_unpack_half2x16(uint p, float* out) { float2 v = unpack_half2x16(p); out[0] = v.x; out[1] = v.y; }
export __extern_cpp uint orr_pack_rgb9e5(float* c) { return pack_rgb9e5(load3(c)); }
export __extern_cpp uint orr_pack_rgb9e5_by(float* c, float u) { return pack_rgb9e5(load3(c), u); }
export __extern_cpp void orr_unpack_rgb9e5(uint p, float* out) { store3(out, unpack_rgb9e5(p)); }
export __extern_cpp uint orr_pack_signed9e5(float* v) { return pack_signed9e5(load3(v)); }
export __extern_cpp uint orr_pack_signed9e5_by(float* v, float u) { return pack_signed9e5(load3(v), u); }
export __extern_cpp void orr_unpack_signed9e5(uint p, float* out) { store3(out, unpack_signed9e5(p)); }
export __extern_cpp uint orr_pack_rgbe(float* c) { return pack_rgbe(load3(c)); }
export __extern_cpp void orr_unpack_rgbe(uint p, float* out) { store3(out, unpack_rgbe(p)); }

export __extern_cpp float orr_grid_step(int k) { return grid_step(k); }
export __extern_cpp void orr_grid_position(int* anchor, uint* local, float step, float* out)
{
    store3(out, grid_position(int3(anchor[0], anchor[1], anchor[2]), uint3(local[0], local[1], local[2]), step));
}
export __extern_cpp void orr_decode_rotation(uint r, float* out) { store4(out, decode_rotation(r)); }
export __extern_cpp void orr_instance_rotation(uint r, uint exact_axis, float* out) { store3x3(out, instance_rotation(r, exact_axis != 0)); }

// random

export __extern_cpp uint orr_sobol(uint index, uint dim) { return sobol(index, dim); }
export __extern_cpp void orr_owen_sobol4(uint index, uint seed, float* out) { store4(out, owen_sobol4(index, seed)); }
// `count` 2D draws of one pixel and frame, one per dimension.
export __extern_cpp void orr_sampler_next2(uint px, uint py, uint frame, uint count, float* out)
{
    Sampler s = Sampler(uint2(px, py), frame);
    for (uint i = 0; i < count; i++)
    {
        float2 u = s.next2();
        out[2 * i] = u.x;
        out[2 * i + 1] = u.y;
    }
}

// sampling

export __extern_cpp uint orr_upper_bound_float(float* cdf, uint count, float target)
{
    return upper_bound(cdf, count, target);
}
export __extern_cpp uint orr_upper_bound_uint(uint* cdf, uint count, uint target)
{
    return upper_bound(cdf, count, target);
}

export __extern_cpp void orr_sample_cosine_hemisphere(float u0, float u1, float* out) { store3(out, sample_cosine_hemisphere(float2(u0, u1))); }
export __extern_cpp float orr_cosine_hemisphere_pdf(float cos_theta) { return cosine_hemisphere_pdf(cos_theta); }
export __extern_cpp void orr_sample_uniform_hemisphere(float u0, float u1, float* out) { store3(out, sample_uniform_hemisphere(float2(u0, u1))); }
export __extern_cpp void orr_sample_uniform_sphere(float u0, float u1, float* out) { store3(out, sample_uniform_sphere(float2(u0, u1))); }
export __extern_cpp void orr_sample_cone(float u0, float u1, float one_minus_cos, float* out) { store3(out, sample_cone(float2(u0, u1), one_minus_cos)); }
export __extern_cpp void orr_sample_vmf(float x, float y, float z, float kappa, float u0, float u1, float* out) { store3(out, sample_vmf(float3(x, y, z), kappa, float2(u0, u1))); }
export __extern_cpp float orr_vmf_pdf(float kappa, float c) { return vmf_pdf(kappa, c); }
export __extern_cpp float orr_cone_pdf(float one_minus_cos) { return cone_pdf(one_minus_cos); }

export __extern_cpp void orr_sample_ggx_vndf_bounded(float* v, float ax, float ay, float u0, float u1, float* out)
{
    store3(out, sample_ggx_vndf_bounded(load3(v), float2(ax, ay), float2(u0, u1)));
}
export __extern_cpp float orr_ggx_vndf_bounded_pdf(float* v, float* l, float ax, float ay)
{
    return ggx_vndf_bounded_pdf(load3(v), load3(l), float2(ax, ay));
}

export __extern_cpp void orr_facet_change(float* n, float* slope, float* dn, float* dslope, float* out)
{
    store3(out, facet_change(load3(n), float2(slope[0], slope[1]), load3(dn), float2(dslope[0], dslope[1])));
}

export __extern_cpp float orr_mis_balance(float a, float b) { return mis_balance(a, b); }
export __extern_cpp uint orr_pack_unorm8(float v) { return pack_unorm8(v); }
export __extern_cpp float orr_unpack_unorm8(uint p) { return unpack_unorm8(p); }
export __extern_cpp uint orr_pack_snorm8(float v) { return pack_snorm8(v); }
export __extern_cpp float orr_unpack_snorm8(uint p) { return unpack_snorm8(p); }
