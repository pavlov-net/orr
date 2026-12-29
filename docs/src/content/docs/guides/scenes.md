---
title: Scenes, transforms, and lights
description: Create a scene, place and move models, load whole glTF/USD layouts, and add physical lights.
sidebar:
  order: 4
---

A scene holds everything that exists in one world: model instances, transform groups, lights,
decals, domes, and an optional sky/environment and medium. You can have multiple scenes in one
[`Renderer`](/rust/orr/renderer/) (for example, a main world and an inset preview), and every frame
you choose which ones to update.

## Create a scene

Create a scene once on the `Renderer` with a [`SceneDesc`](/rust/orr_scene/scenedesc/) and
[`SceneLightingSettings`](/rust/orr_lighting/scenelightingsettings/):

```rust
use orr::lighting::SceneLightingSettings;
use orr::scene::SceneDesc;

let scene = renderer
    .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
    .expect("create scene");
```

All mutations to a scene (adding instances, updating transforms, changing lights) happen inside
a frame through a [`SceneWriter`](/rust/orr/scenewriter/). Writes go straight into mapped GPU upload
memory with no CPU-side scene mirror to keep in sync.

Only one `SceneWriter` can be open for a given scene at a time, and `SceneWriter` is `Send`, so
apps with multiple scenes can update them in parallel on different threads.

## Place models with transform groups

Instances don't store inline transforms; they read from a transform group
([`TransformGroupId`](/rust/orr_scene/transformgroupid/)). Separating transforms into groups lets
you:

- Keep large-world precision: every group has a double-precision `anchor: DVec3`, while each
  entry is a compact `f32` `Affine3` relative to that anchor. Moving the anchor shifts the whole
  group cleanly without precision loss.
- Animate or move objects every frame with a single flat slice write (or from a GPU compute
  shader when `writer: GroupWriter::Gpu`).

Here is how to place a mounted model and add a sun in one frame:

```rust
use orr::FrameDesc;
use orr::math::{Affine3, DVec3, Vec3};
use orr::scene::{
    DirectionalLight, DiscProfile, FrameTime, GroupKind, GroupWriter, InstanceFlags,
    InstancesDesc, Light, TransformGroupDesc,
};

let listed = [scene];
let f = renderer
    .begin_frame(FrameDesc {
        time: FrameTime { absolute: 0.0, delta: 0.0 },
        scenes: &listed,
        display: None,
    })
    .expect("begin frame");

{
    let mut w = f.scene(scene).expect("scene writer");

    // 1. Allocate a transform group for 1 placement at the world origin.
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");

    w.transforms(group, 0, 1)
        .expect("transforms")
        .fill(Affine3::IDENTITY.into());

    // 2. Place 1 copy of `model` reading from slot 0 of `group`.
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
    .expect("add instances");

    // 3. Add a sun (directional light).
    let sun_dir = Vec3::new(-0.45, 0.65, 0.60).normalize();
    let _sun = w
        .add_light(&Light::Directional(DirectionalLight {
            direction_to_light: sun_dir,
            illuminance: Vec3::splat(100_000.0), // ~100,000 lux direct sunlight
            angular_radius: 0.00465,             // solar disc radius in radians (~0.266°)
            disc: DiscProfile::LimbDarkened,
        }))
        .expect("add sun");
} // drop SceneWriter before ending the frame (or calling update_scenes)

f.end().expect("end frame");
```

:::tip[What do `InstanceFlags` and `rt_range` do?]
- [`InstanceFlags::RASTER`](/rust/orr_scene/instanceflags/) makes the instance visible to the
  camera; `InstanceFlags::RAY` makes it visible to all other rays (shadows, reflections, global
  illumination). Most objects want `RASTER | RAY`.
- `rt_range` sets the distance (in meters) beyond which only the camera sees the instance: it casts
  no shadow and is in no reflection, which saves traversal cost, and its glass and other layered
  materials are not shown. Use `f32::INFINITY` for landmarks or small scenes whose instances should
  always do both.
:::

## Moving objects from frame to frame

Keep the `TransformGroupId` returned by `create_transform_group`. On any later frame, write the
new transforms through [`SceneWriter::transforms`](/rust/orr_scene/scenewriter/):

```rust
let mut w = f.scene(scene)?;
let slots = w.transforms(group, 0, count)?;
slots[0] = Affine3::from_translation(pos).into();
```

orr automatically compares each frame's transform with the previous frame's to compute motion
vectors (used by DLSS/MetalFX ray reconstruction, frame generation, and motion blur).

Motion blur follows turning objects (wheels, propellers, a tumbling crate) along their arcs. It works
out the turn and its center from the transforms of the last three frames, so a rolling wheel needs
nothing from you, wherever its mesh has its origin. Transforms can't show a turn of half a
revolution or more in one frame, since the shorter way round looks the same. For those, say how fast
the entry turns with [`SceneWriter::spins`](/rust/orr_scene/scenewriter/):

```rust
use orr::scene::SpinGpu;

// 40 revolutions a second about the propeller's own z axis, through its origin.
let axis = rotation * Vec3::Z;
w.spins(group, 0, 1)?[0] = SpinGpu {
    pivot: [0.0; 3],
    rate: (axis * 40.0 * std::f32::consts::TAU).to_array(),
};
```

A spin holds until you write the entry's spin again. A `rate` of zero goes back to the transforms.

If an object teleports rather than moving smoothly (so it shouldn't smear across the screen),
use `w.transforms_without_motion(group, first, count)` instead.

## Letting the GPU choose what stands where

A compute shader of yours can scatter copies over a world with nothing coming back to the CPU: write
their transforms to a group with `writer: GroupWriter::Gpu`, and choose each copy's model in the same
shader. Add the copies once, with every model one of them may ever show:

```rust
use orr::scene::ChosenInstancesDesc;

let copies = w.add_chosen_instances(&ChosenInstancesDesc {
    models: &rocks,
    copies: 10_000,
    transforms: group,
    first: 0,
    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
    rt_range: f32::INFINITY,
    user_tag: 0,
})?;
```

Then, from a shader you dispatch in `update_scenes`, call
[`choose_model`](/slang/orr_scene/tables/) with a copy's slot, `copies.first` for the first, and the
place in `models` of the one it shows. The copy is drawn and traced as that model from the same frame
on. A transform of all zeroes hides a copy.

## Placing an entire glTF or USD scene at once

If you cooked a complex glTF or USD stage (with instancers, multiple meshes, UsdLux lights, and
environment domes), you don't need to place every piece manually. Look up its cooked
[`Layout`](/rust/orr_pack/layout/) and place its partitions with `add_partition` and
[`PartitionRef`](/rust/orr_scene/partitionref/):

```rust
use orr::pack::{AssetId, names};
use orr::scene::{InstanceFlags, PartitionRef};

let layout = renderer
    .layout(mount, AssetId::from_name(&names::layout("sponza")))
    .expect("layout");

// Inside a frame with `mut w = f.scene(scene)?`:
for partition in 0..layout.partitions.len() {
    w.add_partition(&PartitionRef {
        layout: &layout,
        partition,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: f32::INFINITY,
        animation_range: 0.0,
        user_tag: 0,
        splat_nits: 200.0,
    })
    .expect("add partition");
}
```

`add_partition` places all of the partition's instance pages, lights, decals, domes, and Gaussian
splats in one call (and returns a [`PartitionId`](/rust/orr_scene/partitionid/) so you can inspect its lights via
`w.partition_lights(id)` or remove it cleanly later).

### Hair and subdivision cages

Partitions don't place hair, or the subdivision cages that a USD source cooks with
[`Subdivision::Cage`](/rust/orr_cook/subdivision/) (those it cooks with `Subdivision::Refined` are
ordinary meshes, which partitions do place). Place those copy by copy, each under a
[`ProducerId`](/rust/orr_scene/producerid/) of its own. For hair, call `set_groom` with a
[`GroomDesc`](/rust/orr_scene/groomdesc/) for each section of the model's groom:

```rust
use orr::scene::{GroomDesc, ProducerId};

// `model` holds the groom, and `group` is a transform group with the copy's transform.
let sections = renderer.groom_sections(model)?.len() as u32;

// Once, inside a frame with `mut w = f.scene(scene)?`; write to `group` to move the copy:
for section in 0..sections {
    w.set_groom(
        ProducerId(section), // any number that names no other producer of the scene
        Some(&GroomDesc { model, section, transform: (group, 0), ..GroomDesc::default() }),
    )?;
}
```

The strands hold still unless `GroomDesc::pose` says what moves them: a skeleton's palette, or
positions your own simulation writes. [`orr_jolt`](/rust/orr_jolt/) can simulate them for you.

For a cage, call `set_subd` with a [`SubdDesc`](/rust/orr_scene/subddesc/). Set its `max_clusters`
and `max_vertices`, the most geometry orr may generate for the copy each frame: both default to 0,
which draws nothing. The [`scene-viewer`](/start/examples/) example sizes them from the output
resolution.

### Gaussian splats

A [`SplatField`](/rust/orr_scene/splatfield/) holds a captured scene as
[3D Gaussian splats](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). `add_partition`
places the splats of a cooked glTF or USD scene with the rest of it, their white as bright as
`PartitionRef::splat_nits` says. For splats your own code makes, build a field once, then place it
under a `ProducerId` with `set_splats`:

```rust
use orr::pack::splats::Splats;
use orr::scene::{ProducerId, SplatField, SplatsDesc};

let mut splats = Splats::new(3, false); // spherical harmonics up to degree 3, sRGB colors
for (splat, harmonics) in captured {
    splats.push(&splat, &harmonics);
}
let field = SplatField::new(renderer.device(), &splats)?;

// Once, inside a frame with `mut w = f.scene(scene)?`:
w.set_splats(
    ProducerId(0), // any number that names no other producer of the scene
    Some(&SplatsDesc { field: &field, transform: (group, 0), white_nits: 200.0 }),
)?;
```

Splats glow with the light they were captured with, at the brightness `white_nits` gives their
white. They light the meshes around them, cast shadows, and show in reflections, but the scene's
own lights don't change them. The camera sees splats where its rays are traced, which is the
default ([`ViewLighting::traced_primary`](/rust/orr_lighting/viewlighting/)).

## Lights and physical units

orr supports four analytic light types in [`Light`](/rust/orr_scene/light/), plus emissive OpenPBR
meshes and HDR environment domes:

| Light type | Key unit | Typical values |
| --- | --- | --- |
| `Light::Directional` | `illuminance` in lux (lm/m²) | Direct sun: ~100,000 lux (or use [`orr_atmosphere::presets::solar_disc`](/rust/orr_atmosphere/presets/)); full moon: ~0.25 lux |
| `Light::Point` | `intensity` in candela (lm/sr) | 60 W bulb: ~65 cd; bright streetlamp: ~1,000–3,000 cd |
| `Light::Sphere` | `intensity` in candela + `radius` in meters | Soft shadows and visible specular reflections |
| `Light::Rect` | `luminance` in nits (cd/m²) + `edge_x`, `edge_y` | Softbox / ceiling panel: ~500–5,000 nits |

Remember that light colors are linear Rec.2020. Convert a linear Rec.709 / sRGB-primaries tint
with [`orr_color`](/rust/orr_color/):

```rust
let warm_bulb = orr_color::rec709_to_rec2020(Vec3::new(1.0, 0.72, 0.45)).as_vec3();

let lamp = w.add_light(&Light::Sphere {
    position: DVec3::new(0.0, 2.5, 0.0),
    radius: 0.15,
    intensity: warm_bulb * 120.0,
    shaping: None,
    shadows: true,
})?;
```

You can modify or remove lights on any frame with `w.set_light(id, &light)` and
`w.remove_light(id)`.

:::tip[Sudden lighting changes]
If your world changes dramatically in one frame (such as jumping from day to night or switching
levels), call `w.reset_lighting_history()`. That clears the world radiance cache and light
feedback so stale lighting from the previous state doesn't linger.
:::

## Next step

With a scene populated and lit, build the live frame loop and camera in
[The frame loop and camera](/guides/frames/).
