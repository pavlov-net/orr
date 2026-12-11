---
title: Device, display, and renderer
description: Set up the GPU device, disk pipeline cache, window display, loading workers, and clean shutdown.
sidebar:
  order: 2
---

Your application starts by creating three objects: an [`orr::gpu::Device`](/rust/orr_gpu/device/),
an optional [`Display`](/rust/orr_output/display/) tied to your window, and the
[`Renderer`](/rust/orr/renderer/) itself, then lending a few threads to
[`renderer.loading()`](/rust/orr_scene/loading/).

## 1. Create the GPU device (and enable pipeline caching)

Path-tracing pipelines are expensive for the GPU driver to compile from scratch. Always give
[`DeviceDesc`](/rust/orr_gpu/devicedesc/) a persistent disk cache path so only the very first
launch pays that cost:

- **Vulkan (Windows / Linux)** uses `pipeline_store`: a directory holding one file per compiled
  pipeline. Each pipeline is saved as soon as it compiles, so even an interrupted run keeps its
  progress. Use [`orr::gpu::trim_pipeline_store`](/rust/orr_gpu/) at startup to cap its size on
  disk (for example 1 GiB).
- **Metal (macOS)** uses `pipeline_cache`: a single binary archive file per executable.

Setting both fields is safe and cross-platform: each backend uses the one it supports and ignores
the other.

```rust
use std::path::PathBuf;
use orr::gpu::{Device, DeviceDesc, QueueRequest, trim_pipeline_store};

let store_dir = std::env::temp_dir().join("my-orr-app-pipelines");
let _ = trim_pipeline_store(&store_dir, 1 << 30); // keep at most 1 GiB
let cache_file = store_dir.join("my-orr-app.cache");

let gpu = Device::new(&DeviceDesc {
    name: "my-orr-app",
    pipeline_cache: Some(&cache_file),
    pipeline_store: Some(&store_dir),
    queues: QueueRequest {
        present: true,        // required if you create a Display
        render_compute: true, // lets output/post passes overlap with the next frame
        async_compute: true,
        copy: true,
    },
    ..DeviceDesc::default()
})
.expect("create GPU device");
```

:::tip[Enabling DLSS hooks on Windows]
If you plan to use DLSS Ray Reconstruction or Frame Generation on Windows, you must pass
[`DlssSdk::device_hooks`](/rust/orr_dlss/dlsssdk/) in `DeviceDesc::hooks` when creating the
`Device`, because NGX registers its required Vulkan extensions at device creation time. See
[DLSS, MetalFX, display output, and UI](/guides/output-and-ui/) for the exact snippet.
:::

## 2. Attach your window with `Display`

orr never creates or owns your OS window. Use whatever windowing library you prefer (such as
`winit`, `sdl3`, or native platform APIs) and hand [`Display::new`](/rust/orr_output/display/) its
`RawWindowHandle` and `RawDisplayHandle` from `raw-window-handle`:

```rust
use orr::Renderer;
use orr::output::{Display, DisplayRequest};
use orr::scene::RendererDesc;
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};

let desc = RendererDesc::default();

let mut display = Display::new(
    &gpu,
    window.window_handle().expect("window handle").as_raw(),
    window.display_handle().expect("display handle").as_raw(),
    &DisplayRequest::default(),
    desc.frames_in_flight,
)
.expect("create display");

let mut renderer = Renderer::new(&gpu, desc).expect("create renderer");
```

A few important details:

- `display`'s `frames_in_flight` must match [`RendererDesc::frames_in_flight`](/rust/orr_scene/rendererdesc/).
- [`DisplayRequest::default()`](/rust/orr_output/displayrequest/) automatically enables HDR when the
  OS and monitor have HDR turned on, and falls back to SDR otherwise, with vsync on.
- Headless / offscreen apps can skip creating `Display` completely and pass `display: None` in
  [`FrameDesc`](/rust/orr/framedesc/) (and set `present: false` on
  [`QueueRequest`](/rust/orr_gpu/queuerequest/)).
- Keep your window alive until after `Display` is dropped!

## 3. Lend worker threads to `renderer.loading()`

orr starts only two lightweight threads of its own (one to coordinate loading, one to present).
Heavy background work (archive reads, decompression, mesh/texture decoding, and GPU pipeline
compilation) runs as jobs on threads your application lends to [`Loading`](/rust/orr_scene/loading/)
via `Renderer::loading()`:

```rust
use std::sync::Arc;
use std::thread::JoinHandle;
use orr::scene::Loading;

struct LoadingWorkers {
    loading: Arc<Loading>,
    threads: Vec<JoinHandle<()>>,
}

impl LoadingWorkers {
    fn spawn(loading: Arc<Loading>) -> Self {
        // Leave one core for the render thread, with at least two workers.
        let count = std::thread::available_parallelism()
            .map_or(2, |n| n.get().saturating_sub(1).max(2));

        let threads = (0..count)
            .map(|i| {
                let loading = Arc::clone(&loading);
                std::thread::Builder::new()
                    .name(format!("orr-worker-{i}"))
                    .spawn(move || loading.run_worker())
                    .expect("spawn loading worker")
            })
            .collect();

        Self { loading, threads }
    }
}

impl Drop for LoadingWorkers {
    fn drop(&mut self) {
        self.loading.stop_workers();
        // Join threads that finished quickly; don't block shutdown if a driver
        // pipeline compile is still in progress.
        for handle in self.threads.drain(..) {
            if handle.is_finished() {
                let _ = handle.join();
            }
        }
    }
}

let _workers = LoadingWorkers::spawn(renderer.loading());
```

:::caution[Don't forget to spawn workers!]
If you don't spawn at least one thread calling `loading.run_worker()`, pack mounts and path-tracing
pipeline compiles will never make progress.
:::

## 4. Shut down cleanly

Because the GPU runs frames asynchronously ahead of the CPU, wait for presentation and your last
submitted [`TimelinePoint`](/rust/orr_gpu/timelinepoint/) before dropping `Display`, `Renderer`,
and your window:

```rust
use std::time::Duration;
use orr::gpu::QueueKind;

display.wait_idle();
if let Some(last_point) = last_submitted_point {
    gpu.queue(QueueKind::Render)
        .expect("render queue")
        .wait(last_point, Duration::from_secs(10))
        .expect("wait for final frame");
}

// Drop GPU-owning objects before the window and device.
drop(display);
drop(renderer);
drop(window);
```

## Next step

Now that you have a device, display, and renderer running, move on to
[Cooking and loading assets](/guides/assets/) to get 3D geometry and textures into orr.
