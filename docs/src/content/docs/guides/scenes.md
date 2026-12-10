---
title: Build a scene
description: Creating a scene and placing models and lights in it.
sidebar:
  order: 4
---

A scene holds instances of models, lights, an environment and a medium. This one places one
model from a [mounted pack](/guides/assets/) and adds a sun:

```rust
use orr::FrameDesc;
use orr::lighting::SceneLightingSettings;
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, SceneDesc, TransformGroupDesc,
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
        anchor: orr::math::DVec3::ZERO,
    })
    .expect("transform group");
w.transforms(group, 0, 1).expect("transforms").fill(orr::math::Affine3::IDENTITY.into());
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
