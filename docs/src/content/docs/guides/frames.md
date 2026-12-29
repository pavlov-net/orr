---
title: The frame loop and camera
description: Drive orr's fixed frame order, configure cameras and view history, handle compiling kernels, and export screenshots and films.
sidebar:
  order: 5
---

Every frame in orr runs on one render thread in a fixed sequence. There's no render graph to build:
each step records directly into the frame's GPU command lists.

## The fixed frame order

```text
1. renderer.begin_frame(...)   Wait for oldest in-flight frame & open swapchain slot
2. f.scene(...) / materials()  Write transforms, lights, and material edits into mapped memory
   f.prepare_view(...)         Tell the scene each view's render resolution for LOD traversal
3. f.update_scenes(...)        Apply writes on the GPU, traverse LODs, run scene compute (sky, skinning)
4. f.render_view(...)          Trace camera rays, path trace, denoise, expose, tonemap, draw UI
5. f.end()                     Record frame generation (if on), submit, and present
```

## Create a view history

Before entering your main loop, allocate a [`ViewHistoryId`](/rust/orr_scene/viewhistoryid/) for each persistent camera (most apps
have one):

```rust
let history = renderer.create_view_history().expect("view history");
```

The first call to `create_view_history()` also kicks off background compilation of orr's
path-tracing kernels on your loading worker threads.

A view history remembers everything that carries from one frame to the next for that camera:
auto-exposure adaptation, light sampling feedback, and temporal reconstruction buffers. If you
teleport the camera or cut to a different shot, set `camera_cut: true` on that frame's [`LitView`](/rust/orr/litview/)
so motion blur, exposure, and ray reconstruction reset cleanly instead of smearing across the cut.

## A complete frame loop

```rust
use std::time::Instant;
use orr::lighting::ViewLighting;
use orr::math::camera::rh::view;
use orr::math::{DVec3, Vec3};
use orr::output::ViewOutput;
use orr::scene::{FrameTime, Lens, Projection, TextureFilter};
use orr::{FrameDesc, LitView, ViewHooks, ViewTarget};

let lighting = ViewLighting::default();
let output = ViewOutput::default();
let listed = [scene];

let started = Instant::now();
let mut previous = 0.0;

loop {
    // 1. Pump your window's event loop and break when closed.
    if !pump_window_events() {
        break;
    }

    let t = started.elapsed().as_secs_f64();
    let time = FrameTime {
        absolute: t,
        delta: (t - previous) as f32,
    };
    previous = t;

    // 2. Open the frame.
    let mut f = renderer
        .begin_frame(FrameDesc {
            time,
            scenes: &listed,
            display: Some(&mut display),
        })
        .expect("begin frame");

    // 3. Handle minimized or zero-area windows cleanly.
    if f.display().is_none() {
        f.end().expect("end frame");
        continue;
    }

    // 4. Write any per-frame scene updates (moving objects, lights, etc.).
    {
        let mut _w = f.scene(scene).expect("scene writer");
        // e.g. update transform groups or lights here
    }

    // 5. Build the camera view.
    let eye = Vec3::new(0.0, 2.0, 6.0);
    let target = Vec3::new(0.0, 1.0, 0.0);
    let view = LitView {
        scene,
        history,
        position: eye.as_dvec3(),
        // `rotation` is world-from-view, the inverse of look_at_quat.
        rotation: view::look_at_quat(eye, target, Vec3::Y).inverse(),
        projection: Projection { fov_y: 0.8, near: 0.05 },
        lens: Lens::default(),
        camera_cut: false,
        not_rendering_scene: false,
        screenshot: None,
        texture_filter: TextureFilter::Hardware,
        target: ViewTarget::Display,
    };

    // 6. Tell the scene what this view needs before running update_scenes.
    f.prepare_view(&view, &lighting, &output).expect("prepare view");

    // 7. Apply scene writes and run scene compute passes (such as sky LUTs).
    f.update_scenes(&mut |_cx| {}).expect("update scenes");

    // 8. Render the view (and optionally draw UI via ViewHooks).
    let rendered = f
        .render_view(&view, &lighting, &output, &mut ViewHooks::default())
        .expect("render view");

    if rendered.compiling {
        // Path-tracing pipelines are still compiling in the background.
        // The view is black for now, but your UI hook still draws!
    }

    // 9. Submit and present.
    let _submitted = f.end().expect("end frame");
}
```

### Why `prepare_view` comes before `update_scenes`

`update_scenes` traverses each scene's meshlet LOD DAG once for all views that will render that
frame. Calling `prepare_view` first tells orr the exact render extent (including any DLSS or
MetalFX upscaling factor) so the LOD traversal picks the right detail level for the screen.

### Window resize and minimization

You don't need to recreate swapchains manually on resize: [`Display`](/rust/orr_output/display/) tracks the window size on
`begin_frame`. When the window is minimized (zero width or height) or occluded on macOS,
[`f.display()`](/rust/orr/frame/) returns `None`; simply skip `render_view` and call `f.end()`.

## Handling background kernel compilation

On a first run, compiling the GPU path-tracing pipelines takes a few minutes on your
loading workers:

- **In an interactive window:** Don't block! Keep pumping frames so the OS doesn't mark your
  window "not responding." While [`rendered.compiling`](/rust/orr/renderedview/) is `true`, the 3D view renders black, but
  your UI overlay still draws, and you can show a status message using `renderer.paths_outstanding()`
  (or `renderer.kernels_ready()`).
- **In a headless or fixed-frame capture:** Call `renderer.wait_paths().expect("path kernels")`
  before your render loop so every captured frame is lit.

## Real-time vs unbiased reference rendering

[`ViewLighting::default()`](/rust/orr_lighting/viewlighting/) runs real-time path tracing tuned for interactive frame rates (meant to
be paired with DLSS or MetalFX ray reconstruction).

For ground-truth comparisons or offline renders of a still camera, enable the unbiased
accumulation reference mode and pair it with [`orr::output::Accumulator`](/rust/orr_output/accumulator/) in
[`ViewHooks::scene_referred`](/rust/orr/viewhooks/):

```rust
use orr::lighting::{ReferenceSettings, ViewLighting};

let reference_lighting = ViewLighting {
    max_bounces: 64,
    dielectric_depth: 64,
    reference: Some(ReferenceSettings::default()),
    ..ViewLighting::default()
};
```

See `examples/viewer.rs` (with `--reference --still`) for a complete example of averaging frames
with [`Accumulator`](/rust/orr_output/accumulator/).

## Rendering into a texture

To render without a window (or into a texture of your own), pass `display: None` to `begin_frame`
and set `target: `[`ViewTarget::Texture`](/rust/orr/viewtarget/)`(&texture)` on [`LitView`](/rust/orr/litview/) (created with
[`TextureUsage::STORAGE`](/rust/orr_gpu/textureusage/)` | TextureUsage::SAMPLED`).

## Exporting images and films

To save one frame, from a window or not, set
`screenshot: Some(`[`ScreenshotRequest::Display`](/rust/orr_output/screenshotrequest/)` { include_ui: true })` on that frame's `LitView`. Once
that frame's [`TimelinePoint`](/rust/orr_gpu/timelinepoint/) completes on [`QueueKind::Render`](/rust/orr_gpu/queuekind/), take the
[`Screenshot`](/rust/orr_output/screenshot/) with `renderer.screenshots(history, frame_id)` and write it with
`shot.save("frame.png")`: 8-bit sRGB, or 16-bit PQ from an HDR display. `frame.exr` keeps the floats,
which with `ScreenshotRequest::SceneReferred` are the scene's own light in cd/m².

To save every frame, make a [`Recording`](/rust/orr_output/recording/) and render into the display it opens, with
`ViewTarget::Display` and your UI as in a window. It writes a video through `ffmpeg`, or numbered PNGs,
and what each frame took to render beside it:

```rust
use orr::output::{Recording, RecordingDesc};

let mut recording = Recording::new(RecordingDesc {
    path: "film.mp4".into(),
    rate: 60,
    frames: 600,
    settle: 120, // Rendered first and left out.
    hdr: false,
    ffmpeg: "ffmpeg".into(), // The one on PATH.
})?;
let mut display = recording.open_display(&gpu, [1920, 1080], frames_in_flight)?;

for i in 0..recording.rendered() {
    recording.update(renderer.completed_stats())?;
    let mut f = renderer.begin_frame(FrameDesc {
        time: recording.time(i), // Steps by exactly 1/60 s, however long a frame takes.
        scenes: &[scene],
        display: Some(&mut display),
    })?;
    recording.begin(f.id());
    // Update the scene and render the view, then `f.end()`.
}
recording.update(renderer.completed_stats())?;
// Wait for the last frame, then begin and end an empty one, which reads the last figures.
recording.update(renderer.completed_stats())?;
let film = recording.finish(display)?;
```

`examples/src/film.rs` is a complete use of it. To take the images yourself, for an encoder of your own
or a stream, open a [`Display::offscreen`](/rust/orr_output/display/), which hands you each
[`DisplayImage`](/rust/orr_output/displayimage/) in order.

## Next step

If you run the loop above right now, your models will be lit by your sun against a **pure black**
sky because the scene doesn't have an environment yet. Head to
[Sky, atmosphere, and environments](/guides/sky-and-environment/) to add a physical sky or an HDR
dome.
