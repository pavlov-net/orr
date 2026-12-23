# orr_dlss

DLSS ray reconstruction, super resolution, DLAA and frame generation through NVIDIA NGX on
Vulkan, without Streamline.

orr_dlss is part of [orr](https://orr.graphics/), a path-tracing renderer in Rust for Vulkan and
Metal. See its [API docs](https://orr.graphics/rust/orr_dlss/).

Applications using `orr` get DLSS through its default `dlss` feature, as `orr::output::dlss`.

## Building

The DLSS SDK is not part of this crate. Download it from NVIDIA under its license and set
`DLSS_SDK` to the absolute path of the copy. The build generates bindings from its headers
with bindgen, so it needs clang and the Vulkan SDK headers (`VULKAN_SDK`).

| orr_dlss | DLSS SDK |
| --- | --- |
| 0.0.1 | v310.9.16 |

On Linux it also links the C++ standard library.

Without `DLSS_SDK` the crate builds without NGX and reports DLSS unavailable at run time. For
targets where orr_gpu has no Vulkan backend the crate is empty.
Features:

- `mock`: no SDK needed. Every feature reports unsupported, and ray reconstruction and super
  resolution copy their color input to the output with a bilinear upscale.
- `debug-overlay`: loads the SDK's `dev` libraries, which draw the DLSS debug overlay. Never ship
  these.

## Use

Create the orr_gpu device with `DeviceDesc::hooks` set to `DlssSdk::device_hooks(project_id)`,
then `DlssSdk::new` on it. `RayReconstruction::record`, `SuperResolution::record` and
`FrameGeneration::record` record into an orr command list. Ray reconstruction upscales path
traced views; super resolution upscales views that are not path traced, such as raster debug
views. Frame generation is usually driven by orr_output's `Display`, which presents the
generated images. The `raw` module offers the same features on lye handles for programs
without orr_gpu. Its `lye::` types come from lye 0.1.

## Runtime libraries

NGX looks for its feature libraries (DLLs on Windows, `.so` files on Linux) beside the executable,
then in `$DLSS_SDK` at run time.

## Shipping

- Copy `lib/Windows_x86_64/rel/nvngx_dlss.dll` (super resolution and DLAA),
  `nvngx_dlssd.dll` (ray reconstruction) and `nvngx_dlssg.dll` (frame generation) from the SDK
  beside the executable. On Linux copy `libnvidia-ngx-dlss.so.*`, `libnvidia-ngx-dlssd.so.*` and
  `libnvidia-ngx-dlssg.so.*` from `lib/Linux_x86_64/rel` (or `lib/Linux_aarch64/rel`). Never ship
  the `dev` libraries.
- When code-signing, append your signature; never strip NVIDIA's.
- Include the copyright and license notices listed in section 9.5 of the DLSS programming
  guide that comes with the SDK.
- The SDK's `LICENSE.txt` (section 1c) allows distributing the SDK's files in object code
  inside an application, except developer tools meant for internal use.
- The license requires notice to NVIDIA before a commercial release (section 4), and NVIDIA
  marks on the splash screen, the about box and the credits (section 7.1b).
- NGX is initialized with your project ID (a UUID you choose) and the custom engine type.
