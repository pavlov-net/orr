# orr_anr

Ray reconstruction, super resolution and frame generation through
[Apex Neural Rendering](https://github.com/apex-compute/ANR) (ANR) on Vulkan, for GPUs of NVIDIA,
AMD and Intel.

orr_anr is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_anr/).

Applications using `orr` get ANR through its `anr` feature, which is off by default, as
`orr::output::Anr` and `orr::output::anr`.

## Building

ANR's SDK is not part of this crate. Download it from ANR's
[releases](https://github.com/apex-compute/ANR/releases) and set `ANR_SDK` to the absolute path of
the unpacked copy. The build generates bindings from its headers with bindgen, so it needs clang. No
library is linked.

| orr_anr | ANR SDK |
| --- | --- |
| 0.0.3 | 0.2.0 |

Without `ANR_SDK` the crate builds without ANR and reports it unavailable at run time. For targets
where orr_gpu has no Vulkan backend the crate is empty.

## Use

Create the orr_gpu device with `DeviceDesc::hooks` set to `AnrSdk::device_hooks()`, then
`AnrSdk::new` on it. A pair of hooks is hooks too, so `(DlssSdk::device_hooks(id),
AnrSdk::device_hooks())` makes a device for both. `RayReconstruction::record`,
`SuperResolution::record` and `FrameGeneration::record` record into an orr command list. Frame
generation is usually driven by orr_output's `Display`, which presents the generated images.

## Runtime files

The library is `anr.dll` on Windows and `libanr.so` on Linux. It loads from the executable's
directory, or else from `$ANR_SDK/bin`, and reads its models and kernels from the directory it is
in.

## Shipping

ANR is closed source, and its SDK comes without a license. Before you give anyone a program with
ANR's files in it, get terms from [Apex Compute](https://github.com/apex-compute/ANR) in writing.
