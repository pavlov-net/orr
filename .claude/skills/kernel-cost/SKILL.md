---
name: kernel-cost
description: "Explains what orr's Slang GPU kernels cost in the driver and on the GPU (registers and spill, driver compile time, per-thread state, code a scene does not run) and how to measure each. Use when editing or adding .slang code that a path stage, a support kernel, a surface evaluation or a hit resolve can reach; adding a material, light, medium or geometry feature; adding or changing a path_may or path_may2 bit, per-path state or a ray payload; restructuring, splitting or merging kernels, or moving work into a ray tracing pipeline; looking into a slow pass, slow pipeline compiles, cold start, spill or low occupancy; or hunting for costly arithmetic (divides, powers, trigonometry) in kernels. Use it for small changes too, because one more call site of a heavy body is a full copy of it in every kernel that reaches the site."
---

# Kernel cost

A kernel's cost comes from how the driver compiles it and how the GPU runs it, not from its
size or structure. This skill holds no measurements: read the current numbers from the driver
and the counters, for the GPU, driver, scene and mask in front of you.

## Where the cost comes from

- **Registers.** A GPU core keeps many warps resident and switches to another when one waits
  on memory or a ray. Its register file is fixed, so the registers each thread gets decide how
  many warps fit. At the register ceiling a core has few to switch between and idles.
- **Spill.** The driver picks a kernel's register count when it compiles the pipeline, from
  the point where the most values are live (values kept across a ray query or a loop, a large
  struct kept for a later use, a candidate handler inside a query's loop), whether or not a
  scene runs that code. What the registers cannot hold spills to memory, which each thread
  crossing that point loads and stores.
- **Per-thread state.** A path's shaders load and store its state in memory at every vertex. An
  array indexed at run time lives in each thread's local memory, and every invocation writes a
  `static` array's initializer whether or not anything reads the array.
- **Call sites.** Slang inlines every call. That is what makes the code fast, and it is not
  the thing to fight. What costs is a heavy body reached from many sites: each is another full
  copy for the driver to compile and for threads to hold registers for, often where only part
  of it is needed. The driver's compile time grows faster than the code, and a scene's first
  lit frame waits for its slowest pipeline.
- **Ray tracing pipelines.** A launch has one register count for all its threads, set by the
  largest stage of a kind its raygen can reach, whether or not that stage runs: a hit, miss or
  any-hit stage of the pipeline counts for a raygen that traces, a callable for one that calls.
  On NVIDIA the count moves in steps of 8 between a floor of 64 and a ceiling of 128, lower than
  a compute kernel's. Payload bytes cost registers in every thread.
- **Instruction fetch.** A ray tracing launch runs many shaders at once and its warps can wait
  with no instruction to issue: the code in play does not fit the instruction caches. That
  share of warp time grows with the code a launch's threads run between reorders, not with
  what a pipeline merely holds, and shrinks when hit objects are reordered by shader before
  they are invoked.

## What the work aims for

- **No spill:** each kernel under its launch's register ceiling.
- **Little code in play:** a ray tracing pass's warps rarely waiting for an instruction.
- **Driver compile time a person can live with:** about ten to fifteen seconds cold for a
  large kernel on a scene's mask.
- **Little state that every thread pays for:** per-path state, per-thread arrays, payload.
- **Code a scene does not use costs that scene nothing:** gated by the mask.

A kernel of any size or structure that meets these is fine, and none of them picks a design.
For a heavy body, look at how many sites reach it and whether each needs it: one site where
possible, a narrower helper where a site needs only part, the mask where a scene needs none.

Per-hit bookkeeping is code in play too. Pixel chains count each copy's pixels from the resolve
and from camera-ray and first-bounce hits (`count_pixel`): one atomic add, on even pixels only,
gated by `MAY2_PIXEL_CHAINS`. Keep any such counting that small and gated the same way.

## Gating with the mask

`path_may` and `path_may2` say what a scene's paths may meet. A pipeline's mask has a third word,
`orr_scene::stage_may`, for what only decides which stages its hit groups have: no shader reads
it, so such a feature takes no bit of the other two. The fold
(`crates/orr_gpu/src/specialize.rs`) deletes the blocks a scene's mask rules out before
the driver sees the module; specialization constants alone leave the driver to read all of it.
`handed_instructions` there counts what a stage hands the driver after the fold, which
`orr_lighting::path_stage_sizes` reports per path stage without a GPU.

- Gate large code that not every scene uses with a direct test where the feature is used:
  `if (may2(MAY2_DECALS) && has_decal) { ... }`. The fold follows a bit through integer and
  boolean tests and scalar locals; a gate that reads it from a root or record field removes
  nothing.
- Set the bit from what the scene holds, as narrowly as the scene allows (`SceneFeatures`,
  `scene_may`, `state_may`). A bit set without need keeps code that holds registers and
  compile time; a bit clear where the feature is used gives a wrong image with no error.
- Add a rendered test that fails with the bit forced clear, like the `specialized_pipelines_*`
  tests in `tests/lighting_suite`. The driver may round two specializations differently, so
  last-bit differences alone are not a wrong bit.

## Measuring

Measure what ships (release, or a dev build run with `ORR_SHADER_DEBUG_INFO=off` and
`ORR_SHADER_ASSERTS=0`, which pick the kernel variant), before and after, on the same machine,
scene, mask and build, and report those with the GPU and driver beside every number.

- **Registers, spill, code size, compile time.** With `RUST_LOG=orr_gpu=debug`, orr_gpu logs
  each pipeline it creates: its name (a path stage's carries its mask), the creation time and
  every statistic the driver reports. On NVIDIA those include the register count, the machine
  code size, and local and shared memory, which hold spill beside the kernel's own arrays and
  `groupshared` data. The local memory value's low 32 bits are bytes per thread. Kernels that
  overflow all report the same register count: the ceiling. A creation time is a compile only
  with an empty pipeline store (one in a new directory `ORR_CACHE` names) and driver disk cache
  (NVIDIA: `__GL_SHADER_DISK_CACHE_PATH`), and it varies between runs, so compare within one run or
  over several. The examples read `RUST_LOG`, as do the tests on the tests package's shared
  device (the lighting suite's among them), whose output Bazel writes to
  `bazel-testlogs/<package>/<test>/test.log`, a passing test's only with `--test_arg=--nocapture`.
- **Spill and stacks per test run.** Each pipeline a test run uses is a line in
  `compiles.txt` in its `test.outputs` there (`orr_gpu::CompileRecord`), one from a cache or the
  pipeline store marked `hit=1`: its entries and their specialization, registers, local and
  shared memory, and a ray tracing pipeline's stack and instructions per shader, whose stacks
  the log also prints, at info for a compile and at debug for a hit. NVIDIA reports no
  executables for ray tracing pipelines, so a stage's stack is the one figure of its own. The
  driver spills to shared memory before local memory, and keeps arrays indexed at run time in
  either, so neither figure alone is spill.
  These figures move with the driver, the compiler and the GPU, so nothing holds them to fixed
  numbers: compare a run before the change with one after it, on the same machine.
- **Call sites.** `python -I ${CLAUDE_SKILL_DIR}/scripts/spv_size.py --lines --kernel plain`,
  on a build with line tables (dev, or the `profiling` profile), lists a path kernel's
  instructions by source file and the lines with the most copies: a heavy body inlined at many
  sites.
- **Costly arithmetic.** `scripts/spv_ops.py` lists a path kernel's divides, powers,
  trigonometry and square roots by source line, and says which divisors the host could replace;
  `references/costly-arithmetic.md` says how to run it and read its counts.
- **What holds registers or spill.** The driver reports no liveness per line, so find the
  holder by removal: clear one mask bit, or replace one part with a load from memory keyed on
  that part's inputs, then recompile and compare. At the ceiling, spill bytes are the measure
  of progress; under it the register count can rise as code is removed, because the driver
  picks it. A stand-in that loads a whole struct makes every field live and can raise spill.
- **Why a pass is slow.** `examples/bench.rs` reports exact pass times (`--exact-frame` /
  `--exact-frames`) and, built with `--features nsight-perf` (`NVPERF_SDK_PATH`), per-pass
  hardware counters (`--counter-metrics`, `--stage-passes`; see `orr_gpu`'s `CounterSession`).
  The counters tell the causes apart (the
  words in parentheses find them in the SDK's metric list):
  - too few threads: few launched for the items handled (`threads_launched`) and cores mostly
    idle, where a dispatch sized from the data gives each item a thread;
  - register-limited: a full register file (`registers_allocated`) with few warps resident
    (`warps_active`); the two also give a ray tracing launch's registers per thread where the
    driver reports no statistics for its pipeline:
    `tpc__sm_rf_registers_allocated_realtime.sum / tpc__warps_active_realtime.sum / 32`. Warps
    resident follow that count, but a pass's time follows it only weakly: halving a launch's
    occupancy costs a trace-bound pass a few percent, so a register count is no target of its
    own;
  - waiting: warps stall on the long scoreboard (`warp_issue_stalled`), with cache hit rates
    and DRAM throughput pointing at memory, RT core throughput at traversal, `sysmem` and
    `pcie` traffic at a buffer in host memory, and `mem_local` bytes at spill or arrays;
  - instruction fetch: warps stall with no instruction
    (`smsp__warp_issue_stalled_no_instruction_per_warp_active.pct`), which points at the code
    the pass runs. For a ray tracing pass this share and the pass's time are the measures of a
    code change: compare them before and after on the same scene, and find what holds them by
    swapping one part of a stage for a stub that keeps the rays the same.

Metal has neither the statistics nor the counters.

## Numbers from a half-built design

Most structural changes here pay off only once several pieces are in: the mask folding, heavy
bodies at one site, state slimmed, kernels under the register ceiling. A number taken before
then measures the stand-ins as much as the idea.

- With an intermediate or probe result, say what was unbuilt or still fat on each side. A
  technique measured on a kernel at the register ceiling says little about it on a thin one,
  and a restructured kernel can measure slower for something else that changed with it, such
  as where its buffers live.
- Build the correct, image-identical steps of an agreed design through, and judge it on whole
  frames of real scenes once the pieces are in. Building it all is cheap, and a design that
  then fails can be rolled back.
- A failure seen once with an unknown cause says nothing yet about the technique.

## Facts about the API


- Lanes that split at a branch are guaranteed back together for subgroup (wave) operations
  only where the whole workgroup entered the branch together, unless the kernel declares
  maximal reconvergence (`[MaximallyReconverges]`, as the software raster does).
