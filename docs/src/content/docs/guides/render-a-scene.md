---
title: Render a scene
description: The parts of an orr program, from the device to a frame on screen.
sidebar:
  order: 2
---

This page walks through what an orr program does, in the order it does it. The code is trimmed
from `examples/viewer.rs` and `examples/src/scene.rs`, which are the complete, running version.
Every type here is in the [Rust API](/orr/rust/orr/). The snippets also use `orr_math` and
`orr_atmosphere`, from the same repository.

## The pieces

- A **device** (`orr_gpu::Device`) is the GPU, its queues and its pipeline caches.
- The **renderer** ([`Renderer`](/orr/rust/orr/struct.Renderer.html)) holds the assets every scene
  shares and any number of scenes.
- A **display** (`Display`) presents to a window. A program that only renders to textures
  doesn't need one.
- A **pack** is assets that `orr_cook` cooked ahead of time. The renderer **mounts** packs, and
  scenes place their **models**.
- A **scene** holds instances, lights, an environment and a medium.
- A **view** is a camera into a scene. Its **view history** carries what one frame passes to the
  next, such as exposure and the frames ray reconstruction blends.

## Create the device and the renderer

```rust
use orr::orr_gpu::{Device, DeviceDesc, QueueRequest};
use orr::{Display, DisplayRequest, Renderer, RendererDesc};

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

## Cook and mount a pack

`orr_cook` turns glTF, USD, MaterialX, images and volumes into a pack, written to an archive
file. The cook is incremental: when the sources haven't changed, it leaves the archive as it is,
so it's cheap to run at every start:

```rust
use orr::orr_pack::Target;
use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, Source};

let manifest = Manifest {
    archives: vec![ArchiveSpec::new(
        Target::File("sponza.orr".into()),
        vec![AssetSpec {
            name: "sponza".into(),
            source: Source::Gltf {
                path: "Sponza.gltf".into(),
                settings: GltfSettings::default(),
            },
        }],
    )],
};
orr_cook::cook(&manifest, &Default::default()).expect("cook");
let mount = renderer.mount(orr::PackSource::File("sponza.orr".into()));
```

A mount loads in the background. Keep running frames, which may be empty, until
`renderer.mount_state(mount)` is no longer `LoadState::Pending`. `LoadState::Failed` carries the
error, such as a corrupt archive. Once it's loaded, look up each model by its asset name:

```rust
let model = renderer
    .model(mount, orr::orr_pack::AssetId::from_name("sponza"))
    .expect("model");
```

## Create a scene and place models

```rust
use orr::{
    FrameDesc, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, SceneDesc,
    SceneLightingSettings, TransformGroupDesc,
};

let scene = renderer
    .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
    .expect("scene");
let listed = [scene];
let f = renderer
    .begin_frame(FrameDesc { time, scenes: &listed, display: None })
    .expect("begin frame");
let mut w = f.scene(scene).expect("scene writer");
let group = w
    .create_transform_group(&TransformGroupDesc {
        count: 1,
        writer: GroupWriter::Cpu,
        kind: GroupKind::Placements,
        anchor: orr_math::DVec3::ZERO,
    })
    .expect("transform group");
w.transforms(group, 0, 1).expect("transforms").fill(orr_math::Affine3::IDENTITY.into());
w.add_instances(&InstancesDesc {
    model,
    copies: 1,
    transforms: group,
    first: 0,
    pose: None,
    material_set: None,
    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
    rt_range: 1000.0,
    animation_range: 0.0,
    user_tag: 0,
})
.expect("instances");
let sun = w
    .add_light(&Light::Directional(orr_atmosphere::presets::solar_disc(sun_direction)))
    .expect("sun");
drop(w);
f.end().expect("end frame");
```

Scene changes are writes into mapped memory, made inside a frame. A transform group holds the
placements, and moving an instance later is a write to its transform. A scene has one writer at a
time, and a writer can move to another thread, so different scenes can be written in parallel.

## Run frames

Every frame runs the same steps, in a fixed order, on one render thread. The loop below shows
them, and the [crate overview](/orr/rust/orr/) gives the whole order, including material writes
and running your own passes on the G-buffer.

```rust
use orr::{
    Lens, LitView, Projection, TextureFilter, ViewHooks, ViewLighting, ViewOutput, ViewTarget,
};

let history = renderer.create_view_history().expect("view history");
let (lighting, output) = (ViewLighting::default(), ViewOutput::default());
let listed = [scene];
loop {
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

## Link a sky and a medium

Surfaces, displacement, skies and media are Slang functions linked into orr's kernels when your
crate builds. `RendererDesc::default()` links nothing. To add `orr_atmosphere`'s sky and air, as
`viewer` does, add `orr_atmosphere` and `orr_shaders` as dependencies, and `orr_shaders` with its
`build` feature as a build dependency. Then compile the kernels in your `build.rs`:

```rust
use orr_shaders::build::{Build, LinkPoint, module_file};

let roots = std::env::var("DEP_ORR_ATMOSPHERE_SHADER_DIRS").expect("shader roots");
let module = module_file(&roots, "orr_atmosphere.atmosphere").expect("atmosphere module");
Build::new()
    .expect("build")
    .dep("orr_atmosphere")
    .link(LinkPoint::Environment, "sky", &module, "AtmosphereSky")
    .link(LinkPoint::Medium, "air", &module, "AtmosphereMedium")
    .compile()
    .expect("kernels");
```

Then include the generated `orr_kernels.rs` and pass its `KERNELS` as `RendererDesc::kernels`.
Create an `orr_atmosphere::AtmosphereState`, and pass it the sun's `LightId` with `set_lights` so
the sky is lit by it. Record its passes with `AtmosphereState::record` in `update_scenes`, and
give the scene its environment and medium with `set_environment` and `set_medium`.
`examples/build.rs` and `examples/src/scene.rs` show the whole setup.
