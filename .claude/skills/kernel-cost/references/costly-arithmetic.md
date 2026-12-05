# Finding costly arithmetic

`python -I ${CLAUDE_SKILL_DIR}/scripts/spv_ops.py --kernel plain rich walk layer`, on a build
with line tables (dev, or the `profiling` profile), totals each path kernel's divides, powers,
trigonometry, exponentials, square roots and 64-bit multiplies, and lists the source lines with
the most of each.

- A count is a line's instructions over all its inlined copies, times vector lanes: code the
  driver compiles, not work the GPU runs. A line in a loop every path runs can matter more than
  one with many copies in rare branches, so rank candidates with a per-line shader profile
  (Nsight Graphics on NVIDIA, Xcode's shader profiler on Metal) and judge a change by pass times
  before and after.
- Divides are classed by their divisor. Slang already turns a float divide by a constant into a
  multiply, and drivers turn an integer one into a multiply and shifts, so `const` divides cost
  nothing to remove; float remainders by a constant still cost, and are listed. A `uniform`
  divisor comes only from constants and frame data, or is one of several such values picked by a
  branch: reciprocals the host stores beside the data (shifts for powers of two, or constant
  reciprocals where the choices are constants), picked the same way, can replace it. Check that
  the host writes that data, not an earlier pass or the kernel itself. A `varying` float divide
  gets cheaper only by sharing one reciprocal among several divides, and a `varying` integer one
  by a shift where the divisor is always a power of two.
- A multiply by a reciprocal can round differently from the divide. Where a CPU twin must give
  the same bits, change both.
