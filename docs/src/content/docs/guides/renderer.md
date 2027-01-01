---
title: Device, display, and renderer
description: Set up the GPU device, stores, window display, loading workers, and clean shutdown.
sidebar:
  order: 2
---

Your application starts by creating three objects: an [`orr::gpu::Device`](/rust/orr_gpu/device/),
an optional [`Display`](/rust/orr_output/display/) tied to your window, and the
[`Renderer`](/rust/orr/renderer/) itself, then lending a few threads to
[`renderer.loading()`](/rust/orr_scene/loading/).

## 1. Create the GPU device

Path-tracing pipelines are expensive for the GPU driver to compile from scratch. Vulkan drivers
keep what they compiled for a program, so its next launch is quick without any setting. NVIDIA's
goes by the program's file name, so a renamed program compiles everything again.

On Metal, name a directory in [`DeviceDesc`](/rust/orr_gpu/devicedesc/)'s `pipeline_store`, where
orr keeps compiled pipelines between launches. It holds one file per pipeline, written as soon as
the pipeline compiles, so even an interrupted run keeps its progress. A file is read only when its
pipeline is first needed, so the store's size costs disk space, not launch time. The files work
only on the GPU and OS version they were made on, so an application can't ship them. On Vulkan the
setting does nothing.

Keep the store in your application's own cache directory, not the temporary directory, whose
cleaners remove files by age. orr never removes a pipeline on its own: old ones, such as those an
update replaced, stay until you remove them. To bound them, call
[`orr::gpu::trim_pipeline_store`](/rust/orr_gpu/) at startup, which removes the pipelines nothing
has used for the time you give, then the ones used longest ago until the store fits the size you
give.

With the default `compile-kernels` feature, orr compiles a kernel's Slang code the first time a
launch needs it, which can take minutes. Name a kernel store with
[`orr::gpu::set_kernel_store`](/rust/orr_gpu/) before you create the device, so that code is kept
for the next launch; without one it is compiled again on every launch. Trim it the same way, with
`trim_kernel_store`.

```rust
use std::path::PathBuf;
use std::time::Duration;
use orr::gpu::{
    Device, DeviceDesc, QueueRequest, set_kernel_store, trim_kernel_store, trim_pipeline_store,
};

// Your application's own cache directory.
let cache_dir: PathBuf = my_app_cache_dir();
let unused = Duration::from_secs(90 * 24 * 60 * 60);
let kernel_dir = cache_dir.join("kernels");
let _ = trim_kernel_store(&kernel_dir, unused, 8 << 30); // keep at most 8 GiB
set_kernel_store(&kernel_dir);
let store_dir = cache_dir.join("pipelines");
let _ = trim_pipeline_store(&store_dir, unused, 8 << 30);

let gpu = Device::new(&DeviceDesc {
    name: "my-orr-app",
    pipeline_store: Some(&store_dir), // Metal only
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

:::tip[Enabling DLSS hooks]
If you plan to use DLSS Ray Reconstruction or Frame Generation, you must pass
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
- A Wayland window doesn't tell the graphics driver its size. Pass it to
  [`Display::window_extent`](/rust/orr_output/display/)`().set(size)` when you create the display and
  each time the window is resized. Other windows report their own size and ignore the call.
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
        // Leave a third of the cores to rendering, presenting, physics and sound.
        let count = std::thread::available_parallelism()
            .map_or(2, |n| (n.get() * 2 / 3).max(2));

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
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

let _workers = LoadingWorkers::spawn(renderer.loading());
```

With a worker on every core, a burst of loading holds up your other threads, and frames come late.
Use fewer workers rather than workers of a lower priority: where your physics or your own tasks run
as [`Loading`](/rust/orr_scene/loading/) jobs too, a frame can end up waiting for a worker that the
system keeps off the cores.

:::caution[Don't forget to spawn workers!]
If you don't spawn at least one thread calling `loading.run_worker()`, pack mounts and path-tracing
pipeline compiles will never make progress.
:::

### Start as much as possible side by side

`Renderer::new` returns before its pipelines are made: they are jobs for the threads you lend. A
frame that needs a pipeline no job has made yet makes it itself, so spawn the workers right after
`Renderer::new`, before you mount anything. The path-tracing pipelines start with the first view
history, so create it next:

```rust
let mut renderer = Renderer::new(&gpu, desc).expect("create renderer");
let _workers = LoadingWorkers::spawn(renderer.loading());
let history = renderer.create_view_history().expect("view history");
// Now mount packs, build the sky and create scenes, while the workers make pipelines.
```

Two more things take long enough to run on threads of their own beside the device and the
renderer:

- Cooking, if your application cooks when it starts. It needs no device. Give
  [`CookOptions::cache`](/rust/orr_cook/cookoptions/) a directory, so that later launches only read
  what the first one cooked.
- Creating the DLSS or MetalFX backend. It needs only the device. Hand it to
  `Renderer::set_reconstruction` when it is there.

Give the compute pipelines of your own passes to the same threads with
[`Renderer::pipeline_jobs`](/rust/orr/renderer/).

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

`LoadingWorkers` joins its threads when it drops, before `main` returns. A worker may still be
compiling a pipeline then, which nothing can interrupt and which can take minutes the first time.
Without the join, a return from `main` on Linux and macOS takes the driver and the Slang compiler
apart under that worker, which crashes. So that the player doesn't wait, save what you must and end
the process with `libc::_exit` on those systems. Windows stops the threads first, so there you can
return from `main` without the join.

## Next step

Now that you have a device, display, and renderer running, move on to
[Cooking and loading assets](/guides/assets/) to get 3D geometry and textures into orr.
