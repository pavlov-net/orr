---
title: Run frames
description: The frame loop, which updates scenes and renders views of them.
sidebar:
  order: 5
---

Every frame runs the same steps, in a fixed order, on one render thread. The loop below shows
them, and the [crate overview](/rust/orr/) gives the whole order, including material writes
and running your own passes on the G-buffer.

```rust
use orr::lighting::ViewLighting;
use orr::output::ViewOutput;
use orr::scene::{FrameTime, Lens, Projection, TextureFilter};
use orr::{FrameDesc, LitView, ViewHooks, ViewTarget};

let history = renderer.create_view_history().expect("view history");
let (lighting, output) = (ViewLighting::default(), ViewOutput::default());
let listed = [scene];
let start = std::time::Instant::now();
let mut previous = 0.0;
loop {
    let t = start.elapsed().as_secs_f64();
    let time = FrameTime { absolute: t, delta: (t - previous) as f32 };
    previous = t;
    let mut f = renderer
        .begin_frame(FrameDesc { time, scenes: &listed, display: Some(&mut display) })
        .expect("begin frame");
    if f.display().is_none() {
        // The window is minimized or has no area: there is nothing to render into.
        f.end().expect("end frame");
        continue;
    }
    let view = LitView {
        scene,
        history,
        position,
        rotation,
        projection: Projection { fov_y: 0.8, near: 0.05 },
        lens: Lens::default(),
        camera_cut: false,
        not_rendering_scene: false,
        screenshot: None,
        texture_filter: TextureFilter::Hardware,
        target: ViewTarget::Display,
    };
    // Before update_scenes, so the scene picks geometry for the size this view renders at.
    f.prepare_view(&view, &lighting, &output).expect("prepare view");
    // Applies the frame's scene writes and runs scene compute, such as a sky's passes.
    f.update_scenes(&mut |_| {}).expect("update scenes");
    f.render_view(&view, &lighting, &output, &mut ViewHooks::default())
        .expect("render view");
    f.end().expect("end frame");
}
```

`ViewLighting` sets bounces and other path tracing settings. With `reference` set, a still view
renders the accumulation reference instead of real time. `ViewOutput` sets exposure, glare and
tonemapping. `ViewHooks` lets you run your own passes on the scene-referred image and draw a UI.
