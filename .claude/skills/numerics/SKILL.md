---
name: numerics
description: "Explains how to size an epsilon, floor, tolerance or ray-origin offset from the error it covers, where orr needs f64, half-float and fixed-point traps, exact encodings, the shared math in orr_math and orr_shaders, and vectorizing CPU loops with fearless_simd so every SIMD level gives the same bytes. Use when adding or changing a margin, tolerance or ray offset; a quantization, packing or fixed-point sum; a transform or matrix composition; a CPU loop over many items in orr_cook or orr_pack; or a numeric test."
---

# Numerics in orr

## Size a margin from its error

AGENTS.md says to show a case is real before handling it. Once it is, size the margin (epsilon,
floor, offset, tolerance) from the error it covers, at every site that uses it:

1. List the error sources at the site and their magnitudes as functions of the inputs.
2. Build the margin from those terms, not from a constant that works in one scene.
3. Check the smallest and largest scales the site sees: orr spans millimeters to tens of
   kilometers.

A fixed margin that is too large hides other errors. A ray-origin floor of a millimeter plus a
millimeter per meter from the camera leaks light through creases in a small room, pushes origins
tens of meters out at tens of kilometers, and covers for clearances that are too small elsewhere.
Don't take an existing fixed floor as precedent.

## Ray origins

An offset clears the sum of the position errors at the hit:

- f32 rounding at the point's magnitude, about `ulp(max |p|)`, which depends on world
  coordinates, not camera distance
- transform rounding, at the magnitude of the operands before they cancel, from the reference
  point that placed the geometry
- hit reconstruction: barycentric hits err relative to the triangle, while `origin + t * dir` hits
  (strands, swept spheres) err in proportion to `t`
- geometric error (LOD, raster depth), only under the origin policies that read it

Offset along the geometric normal toward the ray's side, never along the light or ray direction,
which shrinks by cos θ at grazing angles. Carry the vertex's origin policy to every ray that
leaves it, walk and interior exits included.

## Precision

- Compose CPU transforms, matrices and clocks in f64 and round to f32 last. Walk local chains
  instead of inverting world matrices.
- Reduce a growing angle modulo a full turn in f64 before an f32 `sin`.
- Keep integer ids as integers: f64 loses them past 2^53.
- Halves end at 65504 and some devices truncate on store. Fold or refuse a value past the range,
  and round with `orr_shaders.packing`'s exact helpers where the bias matters.
- A format's maximum clips (RGBA16F at 65504, unorm at 1). Pick the format from the value's range.
- Fixed-point sums in u32 wrap. Bound them by the inputs' maxima, or widen them.
- File offsets are u64. Keep u32 math off offsets and off sums of lengths.

## Exact encodings

- Quantize on power-of-two grids aligned to zero, so whole, dyadic and stored values decode
  exactly.
- A GPU decoder and its CPU twin give the same bits, and a test says so.

## Use the shared math

- **orr_math** is the only way into glam: CPU vectors, matrices, quaternions, `Affine3`, camera
  projections, and `jitter`. No crate depends on glam directly. GPU-facing and on-disk structs
  use plain arrays.
- **Slang**: `orr_shaders.math` (bases, quaternions, 3x4 affines), `.sampling` (warps and their
  densities, CDF search), `.random` (the `Sampler` sequence and hashes) and `.packing`
  (octahedral normals, unorm, snorm and half words, following Vulkan's rounding rules). Encoders
  there compile for the CPU too, so Rust tests can call them.
- Color math is orr_color's (see the color skill).

Before writing a helper, search these. A second copy drifts from the first.

## Vectorized CPU loops

Data-parallel loops in orr_cook and orr_pack use `fearless_simd`, which compiles one function
per instruction level and dispatches at run time:

- In orr_cook, use `crate::simd` (`zip`, `mapped`, `update`, or a function generic over `Simd`
  with `#[simd]`, called through `dispatch` at `simd::level()`), and `crate::par`'s prelude in
  place of `rayon::prelude`. Dispatch inside each parallel piece, never around the loop, because
  target features reach only code inlined into the annotated function.
- Every level must produce the same bytes as the scalar code. Vectorize lane-wise IEEE operations
  in the order the scalar code states them: no fused multiply-add, reordered sums, estimate
  instructions or lane-defined min and max.
- Check a vectorized loop at a forced level (`--simd`, or the `simd-fallback` feature) against
  the scalar result.

## Testing numeric code

- Test against a closed form, an f64 reference or an independent implementation, never a copy of
  the formula.
- Use inputs that real producers create.
- Base a tolerance on the error analysis or the measured noise, not on today's output.
