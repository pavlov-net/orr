---
title: DLSS, MetalFX, display output, and UI
description: Wire up DLSS or MetalFX ray reconstruction and frame generation, tune HDR and exposure, and draw UI overlays.
sidebar:
  order: 7
---

In real-time mode, orr traces one path per pixel into a linear Rec.2020 radiance buffer. This
guide covers turning that signal into a crisp, high-framerate window with ray reconstruction,
frame generation, HDR/SDR output, post-processing, and a UI overlay.

## Ray reconstruction and upscaling (DLSS & MetalFX)

Ray reconstruction denoises path-traced radiance and upscales it to the window's output resolution
in a single pass. Enabling it makes the single biggest visual and performance difference in a
real-time orr app.

### Windows and Linux: DLSS (NVIDIA NGX)

Make sure you configured `DLSS_SDK`, `VULKAN_SDK`, and LLVM/clang as described in
[Setup](/start/setup/).

1. **Choose a UUID** for your application's NGX project ID:

```rust
use orr::output::dlss::Uuid;

const PROJECT_ID: Uuid = Uuid::from_u128(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);
```

2. **Pass NGX device hooks when creating the [`Device`](/rust/orr_gpu/device/)** (required so Vulkan enables the extensions
   DLSS needs):

```rust
use orr::gpu::{Device, DeviceDesc, QueueRequest};
use orr::output::dlss::DlssSdk;

let dlss_hooks = DlssSdk::device_hooks(PROJECT_ID);

let gpu = Device::new(&DeviceDesc {
    name: "my-orr-app",
    hooks: Some(&dlss_hooks),
    queues: QueueRequest { present: true, render_compute: true, ..QueueRequest::default() },
    ..DeviceDesc::default()
})
.expect("device");
```

3. **Create [`DlssSdk`](/rust/orr_dlss/dlsssdk/) and attach it to [`Renderer`](/rust/orr/renderer/):**

```rust
if let Ok(dlss) = DlssSdk::new(&gpu, PROJECT_ID) {
    renderer.set_reconstruction(dlss);
}
```

If the user is on a machine without DLSS support (or `DLSS_SDK` wasn't set at build time),
`DlssSdk::new` returns an `Err` and your app gracefully keeps running without ray reconstruction.

:::note[Shipping DLSS with your app]
During development, NGX automatically finds its shared libraries inside `DLSS_SDK`. When
distributing your app, copy them next to your executable. `crates/orr_dlss/README.md` lists the files
for each system, and NVIDIA's license and attribution requirements.
:::

### macOS: MetalFX (Apple silicon)

MetalFX needs no extra SDK or device hooks: just construct [`orr::output::MetalFx`](/rust/orr_metalfx/) and pass it to
the renderer:

```rust
#[cfg(target_vendor = "apple")]
{
    let metalfx = orr::output::MetalFx::new(&gpu);
    renderer.set_reconstruction(metalfx);
}
```

### Other Vulkan GPUs: Open Image Denoise

[`orr::output::Oidn`](/rust/orr_output/oidn/) runs the temporal denoiser and upscaler of Intel's
Open Image Denoise 3 on any Vulkan GPU orr supports, and uses the GPU's matrix units where the
driver offers them. It upscales up to 3 times per axis and has no frame generation.

Ship the network's weights with your app: `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` from
[its weights repository](https://github.com/RenderKit/oidn-weights/tree/oidn3). A smaller network
pruned from it, which is faster and less exact, loads the same way.

```rust
#[cfg(not(target_vendor = "apple"))]
{
    let weights = std::fs::read("rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza")?;
    renderer.set_reconstruction(orr::output::Oidn::new(&gpu, &weights)?);
}
```

orr's examples use it where the GPU has no DLSS. Set `ORR_DENOISER=oidn`, or `oidn-pruned` for the
smaller network, to use it on an NVIDIA GPU too.

### Choosing a quality preset

[`ViewOutput::default()`](/rust/orr_output/viewoutput/) enables ray reconstruction automatically ([`Reconstruction::Upscale`](/rust/orr_output/reconstruction/)([`UpscaleQuality::Auto`](/rust/orr_output/upscalequality/))),
which lets the backend choose a quality mode suited to the output resolution. You can override it
per frame:

```rust
use orr::output::{Reconstruction, UpscaleQuality, ViewOutput};

let output = ViewOutput {
    reconstruction: Reconstruction::Upscale(UpscaleQuality::Quality),
    // Or Reconstruction::Dlaa (native resolution), or Reconstruction::Off
    ..ViewOutput::default()
};
```

## Frame generation

Both DLSS and MetalFX support frame generation on [`Display`](/rust/orr_output/display/) where the GPU supports it. Clone the
same backend (`DlssSdk` or `MetalFx`) and pass it to `display.set_frame_generation`:

```rust
use orr::output::{FrameGenerationBackend, FrameGenerationMode};

if let Ok(dlss) = DlssSdk::new(&gpu, PROJECT_ID) {
    renderer.set_reconstruction(dlss.clone());

    let max_gen = dlss.max_generated(&gpu, display.latency().is_some()).unwrap_or(0);
    let mode = FrameGenerationMode::recommended(max_gen);
    let _ = display.set_frame_generation(dlss, mode);
}
```

[`FrameGenerationMode::recommended`](/rust/orr_output/framegenerationmode/) selects `Dynamic` mode (scaling generated frames automatically
to match the base cadence), or `Off` if the hardware doesn't support it. You can also pass
`FrameGenerationMode::Fixed(n)` or `FrameGenerationMode::Off` to toggle it at runtime.

See `examples/reconstruction.rs` for a full cross-platform DLSS + MetalFX setup with live
toggles.

## Display settings, HDR, and exposure

### HDR and vsync (`DisplayRequest`)

[`DisplayRequest::default()`](/rust/orr_output/displayrequest/) turns HDR on automatically whenever the OS display has HDR enabled
(using HDR10 PQ or scRGB) and falls back to SDR otherwise, with vsync on. You can change it at
creation or anytime later with `display.set_request(...)`:

```rust
use orr::output::DisplayRequest;

let request = DisplayRequest {
    hdr: true,   // false forces SDR even on an HDR display
    vsync: true, // false uses immediate presentation
    ..DisplayRequest::default()
};
```

### Auto vs manual exposure and lens effects

- **Auto exposure** is on by default ([`Exposure::Auto`](/rust/orr_output/exposure/)([`AutoExposure::default()`](/rust/orr_output/autoexposure/))) and smoothly
  adapts to the scene's luminance. Read back the current EV100 and pre-exposure on any frame with
  `f.exposure_telemetry(history)`.
- **Manual exposure** locks the camera to a fixed EV100:

```rust
use orr::output::{Exposure, ViewOutput};

let output = ViewOutput {
    exposure: Exposure::Manual { ev100: 13.0 }, // typical sunny outdoor exposure
    ..ViewOutput::default()
};
```

- **Glare, motion blur, and depth of field** live on [`LitView::lens`](/rust/orr/litview/) ([`Lens::default()`](/rust/orr_scene/lens/) enables
  glare and shutter motion blur; set `lens.glare = None` or `lens.shutter = 0.0` to turn them off,
  and set `lens.depth_of_field` for physical depth of field). Motion blur follows turning objects
  along their arcs; see [Moving objects from frame to frame](/guides/scenes/#moving-objects-from-frame-to-frame)
  for what turns half a revolution or more in a frame. Straight streaks end at
  `ViewOutput::post.motion_blur_radius` of the output width each way (3% by default). Raise it where a
  fast background or camera blurs too little, with `motion_blur_samples` to keep long streaks smooth.

## Drawing a UI overlay (`ViewHooks::ui`)

orr provides a dedicated transparent **UI layer** that composites cleanly over both SDR and HDR
output, and over generated frames when frame generation is active (call
`display.set_ui_per_present(true)` to re-paint UI at the full generated refresh rate).

Pass a closure to [`ViewHooks::ui`](/rust/orr/viewhooks/) when calling `render_view`:

```rust
use orr::ViewHooks;
use orr::output::UiPass;

let mut draw_ui = |pass: &mut UiPass<'_, '_>| {
    // Paint with orr_egui, orr_gpui, or your own vertex shader into `pass.layer`.
};

let mut hooks = ViewHooks {
    ui: Some(&mut draw_ui),
    ..ViewHooks::default()
};

f.render_view(&view, &lighting, &output, &mut hooks)
    .expect("render view");
```

### Using `orr_egui`

Add [`orr_egui`](/rust/orr_egui/), `egui`, and (if using `winit`) `egui-winit` to your `Cargo.toml`. Create an
[`orr_egui::Painter::new`](/rust/orr_egui/painter/)`(&gpu, desc.frames_in_flight)` once, run your `egui::Context` each frame to
produce `textures_delta` and tessellated `primitives`, and paint them inside `ViewHooks::ui`:

```rust
let mut draw_ui = |pass: &mut UiPass<'_, '_>| {
    painter
        .update_textures(pass.cmd, frame_id, std::mem::take(&mut textures_delta))
        .expect("egui textures");
    painter
        .paint(pass.cmd, frame_id, &mut pass.layer, &primitives, pixels_per_point)
        .expect("egui paint");
};
```

Check `examples/src/overlay.rs` for a complete, ready-to-copy wrapper.

### Using `orr_gpui`

If your app uses GPUI, [`orr_gpui::Painter`](/rust/orr_gpui/painter/) integrates in the same UI hook (`examples/gpui-overlay.rs`
shows the setup).

### Loading screens and menus (`Frame::ui_only`)

When you have no 3D scene ready yet (for example while mounting packs on startup), pass
`scenes: &[]` to `begin_frame` and call [`f.ui_only(&mut draw_ui)`](/rust/orr/frame/) instead of `render_view` to
present just your UI layer.

### Other `ViewHooks`

Besides `ui`, [`ViewHooks`](/rust/orr/viewhooks/) lets you insert custom GPU passes at specific points in the pipeline:

- `opaque`: draw custom procedural geometry into the visibility buffer.
- `transparency`: draw lit, fogged transparent geometry and particles.
- `scene_referred`: run compute passes on pre-exposed linear Rec.2020 radiance (before exposure
  metering and tonemapping).
- `display_linear`: run compute passes on display-linear color (after tonemapping, before
  compositing).

## Next step

You now have everything needed for a full, real-time orr application! When you're ready to extend
orr's rendering with your own Slang materials, displacement, geometry, or compute passes, head to
[Custom Slang shaders](/guides/custom-shaders/).
