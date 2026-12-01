---
name: vulkan
description: orr's Vulkan backend: Vulkan 1.4 with descriptor heaps, device-address commands, unified image layouts, cluster and partitioned acceleration structures, device-generated commands and cooperative vectors; where the spec and extension texts are; orr_gpu's model of roots, heap slots, timelines and deferred destruction; and what the validation layer does and doesn't catch. Use when editing crates/orr_gpu/src/vulkan or orr_gpu's backend-neutral API, orr_memory, orr_dlss, barriers, queues or resource lifetimes anywhere, or when a GPU run faults or validation reports an error.
---

# Vulkan in orr

orr_gpu requires Vulkan 1.4 and picks the first GPU (discrete first) that has every required
feature. `crates/orr_gpu/src/vulkan/features.rs` lists the required features and extensions and
the optional ones that become `Caps` flags. It is the only place a feature is required. Check
`Caps` before using an optional one.

## Where the answer comes from

- The Vulkan spec and each extension's appendix and proposal on registry.khronos.org, at the
  header version the bindings pin. Many extensions orr uses are new, so read the extension text,
  not a tutorial or an older answer from memory.
- `vk.xml` for valid usage, struct chains and which feature gates which command.
- NVIDIA's documentation for `VK_NV_*` extensions and driver behavior. Several required
  extensions are NVIDIA-only, so lavapipe and other drivers can't run orr.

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
  timeline point (`vulkan/garbage.rs`, `Device::collect_garbage`). Device, host-import, NGX and
  pipeline temporaries are held in drop guards, so errors and panics free them too.
- **Ray tracing.** `VK_NV_cluster_acceleration_structure` (CLAS) and
  `VK_NV_partitioned_acceleration_structure` (PTLAS), and ray tracing pipelines created through
  deferred operations that threads join.
- **Optional `Caps`**: opacity micromaps, linear swept spheres for strands, ray tracing pipelines,
  device-generated commands and cooperative vectors, among others. `features.rs` is the list.

## Rules that have gone wrong before

- **Device limits.** Check dispatch sizes against `maxComputeWorkGroupCount`, and PTLAS
  partitions and global partition instances against the device's partition limit.
  `DeviceDesc::max_partitions` lowers the reported limit so tests can reach it. Check image sizes against the device's limits at mount.
- **Heap slots.** Every slot a resource takes is returned when it drops: atmosphere LUTs, frame
  storage views, mounted textures. A slot leak doesn't fault, so nothing catches it but a review.
- **Results per submit.** Pass timings and queries belong to the submit that recorded them, until
  read. Tests on a shared device have lost them.
- **Pointer steps.** NVIDIA's driver treats `p - 1` on a device pointer as an unsigned 32-bit
  offset (see the slang skill).

## Validation and faults

- Correctness runs use `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`. Add
  `VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true` for changes to barriers, queues or lifetimes. Leave
  validation off for timings.
- What validation misses (layer 1.4.363):
  - GPU-AV can't instrument pipelines created for device-generated commands, so the full
    validation level turns those commands off.
  - Sync validation doesn't track device-address copies, which orr records whenever
    `VK_KHR_device_address_commands` is present.
  - Two-pass load and store write-after-write isn't reported either.
  A clean run is therefore not proof for those paths.
- The full validation level uses its own pipeline store, because instrumented pipelines would
  overwrite the normal ones.
- If a run faults the device, stop. Read the code, use validation and device-fault reports
  (`VK_KHR_device_fault`, falling back to the EXT, diagnostic checkpoints,
  Aftermath), and never rerun the same program
  unchanged: repeated faults can hang the machine.
- A test that faults on purpose is `#[ignore]` and calls `gpu_suite::fault_allowed()` first.
- CI has no GPU. Every GPU test runs locally.
