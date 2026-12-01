---
name: numerics
description: Floating-point and integer care in orr: how to size an epsilon, floor or ray-origin offset from the error it covers, where f64 is needed, half-float and fixed-point traps, exact quantization grids and decode tables, and how to test numeric code without copying it. Use when adding or changing an epsilon, clamp, floor, tolerance or offset; a ray origin or self-intersection rule; a quantization, packing or fixed-point sum; a transform or matrix composition; or a numeric test's tolerance.
---

# Numerics in orr

AGENTS.md's rule decides most cases: before adding code for a case, show the case is real. This
skill is about sizing what remains, such as an offset, a tolerance or a precision, from the error
it has to cover.

## Size a margin from its error

A margin (epsilon, floor, offset, tolerance) states which error it covers and is at least that
error at every site that uses it. To write one:

1. List the error sources at the site, with their magnitudes as functions of the inputs.
2. Write the margin from those terms, not from a constant that happens to work in one scene.
3. Check the largest and smallest scales the site sees. orr covers millimeters to tens of
   kilometers.

A fixed margin that is too large hides other errors. A ray-origin floor of 1 mm plus 1 mm per
meter from the camera leaks light through creases in a small scene, pushes origins 30 m off
surfaces at 30 km, and covers for clearances elsewhere that are too small, so that taking it away
exposes every site that leaned on it.

## Ray origins

The position error at a hit has several sources, and the offset clears their sum:

- **f32 rounding at the point's magnitude**: about `ulp(max |p|)`. It is relative to the world
  coordinates, not to the camera distance.
- **Transform rounding**: a placement's translation rounds at the magnitude of its operands
  before they cancel. Take the magnitude before cancellation, from the reference point that
  actually placed the geometry.
- **Hit reconstruction**: a triangle hit rebuilt from barycentrics has error relative to the
  triangle's coordinates. A hit computed as `origin + t * dir` (strands, swept spheres) has error
  that grows with `t`.
- **Geometric error**: LOD and raster depth error. These are surface-shape errors, not rounding,
  and apply only under the policies that read them.

Offset along the geometric normal toward the ray's side, not along the ray or the light
direction. At grazing angles the distance along the light direction is the offset times cos θ,
which can fall below one ulp. Carry the vertex's origin policy through every later ray that
leaves it, including walk and interior exits. Wächter and Binder 2019 (Ray Tracing Gems ch. 6)
analyze intersection rounding only. They don't cover transform rounding or geometric error.

## Precision

- **CPU transforms, matrices and clocks** are composed in f64 and rounded to f32 last. Walk local
  chains rather than inverting world matrices. Color matrices are derived in f64.
- **Angles**: reduce a growing angle modulo a full turn in f64 before an f32 `sin`.
- **Integers through f64** lose precision past 2^53. Keep ids as integers.
- **Halves**: their range ends at 65504, devices may truncate rather than round on store, and
  denormals need care. Use the exact helpers in `orr_shaders.packing`. A value that can exceed the
  range is folded or refused, never stored to infinity.
- **Formats clip.** A format's maximum (RGBA16F's 65504, unorm's 1) clips bright values. Reference
  radiance goes to RGBA32F for that reason.

## Integers and sizes

- Fixed-point sums in u32 wrap. Bound the sum by the inputs' maxima, or widen it.
- File offsets are u64. The pack format's per-range lengths are u32 by design, so flag u32 math
  on offsets or on sums of lengths, and rounding that can pass 4 GiB.
- Dispatch counts and indices are checked against device limits, not assumed to fit.

## Exact encodings

- 8-bit sRGB decodes and encodes through the exact tables, not `pow`.
- Quantization grids are powers of two aligned to zero, so whole, dyadic and stored values
  decode exactly.
- A GPU decoder and its CPU twin give the same bits, and a test says so.

## Testing numeric code

- Test against a closed form, an f64 reference or an independent implementation. Never test
  against a copy of the formula, because that only proves the code equals itself.
- Use inputs that real producers create. A case nothing produces is not a reason for a guard,
  and its test is not a reason either.
- Base a tolerance on the error analysis or the measured noise, not on today's output.
