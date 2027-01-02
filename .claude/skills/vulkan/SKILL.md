---
name: vulkan
description: "Explains orr's Vulkan backend: the required Vulkan features and optional Caps, orr_gpu's model of roots, heap slots, queues, timelines and deferred destruction, cluster and partitioned acceleration structures, device limits, and debugging on the GPU (validation levels and their gaps, shader asserts, device-lost reports, Aftermath and captures). Use when editing crates/orr_gpu (the Vulkan backend or the shared API), orr_memory or orr_dlss, when changing barriers, queues or resource lifetimes anywhere, or when a GPU run faults or validation reports an error."
---

# Vulkan in orr

orr_gpu requires a recent Vulkan core version and picks the first GPU (discrete first) that has
every required feature. `crates/orr_gpu/src/vulkan/features.rs` lists the required features and
extensions and the optional ones that become `Caps` flags. It is the only place a feature is
required. Check `Caps` before using an optional one.

## Where the answer comes from

- The Vulkan spec and each extension's appendix and proposal on registry.khronos.org, at the
  header version the bindings pin. Many extensions orr uses are new, so read the extension text,
  not a tutorial or an older answer from memory.
- `vk.xml` for valid usage, struct chains and which feature gates which command.
- NVIDIA's documentation for `VK_NV_*` extensions and driver behavior. None is required, so
  Mesa's CPU driver, lavapipe, runs orr without a GPU.
  On a CPU with AVX-512, set `GALLIUM_OVERRIDE_CPU_CAPS=avx`: LLVM 21 miscompiles some of the
  larger kernels for it, which then crash or draw wrong.

## orr_gpu's model (read `crates/orr_gpu/src/lib.rs` first)

- **One root per dispatch.** Shaders reach everything through a root struct: buffers by device
  address, textures and samplers as heap slots (`VK_EXT_descriptor_heap` with untyped pointers),
  and acceleration structures as TLAS addresses. There are no descriptor sets.
- **Copies and indirect commands by device address** where `Caps::device_address_commands` and
  `Caps::indirect_copy` are set (`VK_KHR_device_address_commands`, `VK_KHR_copy_memory_indirect`).
  The buffer-handle forms remain for devices without them, and a test covers that case.
- **One image layout for life.** `CommandList::discard` starts a texture's contents, and there are
  no layout transitions to track. `Caps::unified_image_layouts` says whether the device
  guarantees that layout is optimal.
- **Queues.** Each `Queue` has one owner thread that submits. Any thread records its own command
  lists and sends them to the owner. Work is ordered by timeline points.
- **Lifetimes.** An object freed while the GPU may still use it waits in the garbage list for its
  timeline point (`vulkan/garbage.rs`), and the `orr reclaim` thread (`vulkan/reclaim.rs`) destroys
  it there, whether or not another frame begins. Images' heap slots come from `ImageSlots`, which
  gives them back the same way. Device, host-import, NGX and pipeline temporaries are held in drop
  guards, so errors and panics free them too.
- **Ray tracing.** `VK_NV_cluster_acceleration_structure` (CLAS) and
  `VK_NV_partitioned_acceleration_structure` (PTLAS), and ray tracing pipelines created through
  deferred operations that threads join. A device needs both and
  `VK_EXT_ray_tracing_invocation_reorder` for `Variant::cluster_structures`. Without it, the
  backend-neutral `clusters` module builds plain structures in their place, as on Metal, and
  pipelines take no hit objects (`vulkan/portable.rs`, `pipeline.portable.slang`).
  `ORR_SHADER_CLUSTERS=0` runs a device that has them all that way. Foliage adds to both: card clusters carry 2-state
  opacity micromaps from their mesh's card sets, each set built once per mount and shared by
  every mesh in the pack naming it, a posed foliage copy
  traces its parts as one BLAS per merged part group of its part level (`accel.rs`
  `PartGroups`), and a page's aggregate and its copies take turns in the PTLAS (`RT_STOOD_IN`).
- **Atomic float adds.** Kernels add through `atomic_add_f32`, a compare-and-exchange loop where the
  device lacks `shaderBufferFloat32AtomicAdd` (`Variant::float_atomic_add`).
  `ORR_SHADER_FLOAT_ADD=0` runs a device that has it that way.
- **Windows.** `vulkan/surface.rs` makes the surface of a Win32, X11 or Wayland window. Wayland's
  don't report their size, so `WindowExtent::set` passes it.
- **Optional `Caps`**: opacity micromaps, linear swept spheres for strands, ray tracing pipelines,
  device-generated commands, cooperative vectors and cooperative matrices, among others.
  `features.rs` is the list.

## Rules that are easy to get wrong

- **Device limits.** Debug builds refuse a dispatch past the least `maxComputeWorkGroupCount` Vulkan
  promises. Check sizes the GPU writes for indirect dispatches against it yourself, and PTLAS
  partitions and global partition instances against the device's partition limit.
  `DeviceDesc::max_partitions` lowers the reported limit so tests can reach it. Check image
  sizes against the device's limits at mount.
- **Heap slots.** Hold image slots in `ImageSlots`, which returns them when it drops, also when what
  takes them fails halfway. A slot leak doesn't fault, so nothing shows one held by hand but a
  review.
- **Results per submit.** Pass timings and queries belong to the submit that recorded them until
  they're read, or tests sharing a device lose them.
- **Pointer steps.** NVIDIA's driver treats `p - 1` on a device pointer as an unsigned 32-bit
  offset (see the slang skill).

## Debugging on the GPU

`DeviceDesc::from_env` takes validation and diagnostics from the environment. The examples and
the GPU tests start every device's description from it, so that no run ignores a setting.

### Validation

- `DeviceDesc::validation` picks the level. The default, `Validation::Environment`, loads the
  layer only when the environment asks: correctness runs set
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, plus
  `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true` for changes to barriers, queues or lifetimes.
  Leave validation off for timings.
- `Validation::Full` turns on every check from code: sync, GPU-assisted (GPU-AV) and NVIDIA's
  ray tracing validation. Its doc lists what the environment must still provide, such as
  `NV_ALLOW_RAYTRACING_VALIDATION=1`. `ORR_VALIDATION=full` asks for it. Run one test at a time
  with it, to find a bad address before it faults the device.
- What validation misses (recheck after a Vulkan SDK upgrade):
  - GPU-AV can't instrument pipelines created for device-generated commands, so
    `Validation::Full` turns those commands off.
  - Sync validation doesn't track device-address copies, which orr records whenever
    `VK_KHR_device_address_commands` is present.
  - A render pass's load and store write-after-write isn't reported either.
  A clean run is therefore not proof for those paths.
- The layer's messages are logged and counted (`Device::validation_messages`).

### Shader asserts

`orr_assert` and checks such as `Tlas.get()` on address 0 abort the device with a message, which
the device's report carries when the device has `VK_KHR_device_fault`. Asserts are built in by
default outside release builds and need `shaderAbort`: the device's kernel variant
(`Caps::kernels`) has them when asked for and the device has it. `ORR_SHADER_ASSERTS=1` asks for
them at run time and `0` leaves them out.

### When a device is lost

- Stop. Read the report and the code before running anything again, and never rerun the same
  program unchanged: repeated faults can hang the machine.
- `Device::diagnostics_report` (also logged) holds what each queue was running and, for a lost
  device, the fault data (`VK_KHR_device_fault`, falling back to the EXT), the abort message
  and GPU memory statistics. `DeviceDesc::diagnostics` adds more, at a cost:
  - `Diagnostics::Checkpoints` names the passes and labels that had begun and not ended. Each
    waits for its work, so they stop overlapping and a race can hide. Name the work of a list
    without passes, such as the loading side's, with `CommandList::label`, or the report can't.
  - `Diagnostics::Aftermath` also writes Nsight Aftermath crash dumps with shader debug info,
    which Nsight Graphics opens. Aftermath hides NVIDIA's ray tracing validation.
  `ORR_DIAGNOSTICS=checkpoints` asks for the first, and `ORR_DIAGNOSTICS=aftermath` with
  `ORR_AFTERMATH_DIR` for the second.
- A test that faults on purpose is `#[ignore]` and calls `tests::gpu::fault_allowed()` first.

### Captures

`Diagnostics::Capture` leaves off the extensions Nsight Graphics can't capture, so the device's
kernel variant has no asserts or micromaps. `ORR_CAPTURE=1` asks for it.

### CI

CI has no GPU. Every GPU test runs locally.
