---
title: Create the renderer
description: The device, the renderer, a display, and the threads that load assets.
sidebar:
  order: 2
---

An orr program starts with a device, a renderer on it and, to show frames in a window, a
display:

```rust
use orr::Renderer;
use orr::gpu::{Device, DeviceDesc, QueueRequest};
use orr::output::{Display, DisplayRequest};
use orr::scene::RendererDesc;

let gpu = Device::new(&DeviceDesc {
    name: "my-app",
    // Compiled pipelines kept between runs: a store directory on Vulkan, a cache file on Metal.
    pipeline_cache: Some(&cache_file),
    pipeline_store: Some(&store_dir),
    queues: QueueRequest { present: true, ..QueueRequest::default() },
    ..DeviceDesc::default()
})
.expect("device");
let desc = RendererDesc::default();
// raw_window and raw_display are the window's RawWindowHandle and RawDisplayHandle.
let mut display = Display::new(
    &gpu,
    raw_window,
    raw_display,
    &DisplayRequest::default(),
    desc.frames_in_flight,
)
.expect("display");
let mut renderer = Renderer::new(&gpu, desc).expect("renderer");
```

A device that presents to a window must ask for a present queue. The window is yours: orr takes
its raw handles and never owns it.

## Lend threads to loading

orr's own threads only coordinate and wait. The work itself, such as reads, decompression and
pipeline compiles, runs as jobs on threads you lend to `Renderer::loading`:

```rust
let loading = renderer.loading();
for i in 0..workers {
    let loading = std::sync::Arc::clone(&loading);
    std::thread::Builder::new()
        .name(format!("loading worker {i}"))
        .spawn(move || loading.run_worker())
        .expect("loading worker");
}
```

`Loading::stop_workers` ends them. The path tracing kernels compile on these threads, which takes
minutes until the device's pipeline cache holds them. Until they finish, a view renders black and
says so with `RenderedView::compiling`, and nothing else waits.
