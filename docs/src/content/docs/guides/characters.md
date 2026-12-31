---
title: Animated characters
description: Play the animations of a skinned glTF or USD character with orr_animation, blend between them, and adjust limbs in code.
sidebar:
  order: 12
---

[`orr_animation`](/rust/orr_animation/) plays the animations of skinned characters: people, animals,
or anything else whose skin follows a skeleton. Your app decides what plays. The crate works out the
pose, on the GPU for a crowd or on the CPU where your code needs to change it, and orr bends the mesh
to it for the camera and for rays alike.

## Cook a character

`orr_cook` turns the skins and animations of a glTF or USD file into a skeleton and clips. One setting
matters for skinned meshes:

```rust
use orr_cook::{GltfSettings, MeshSettings, Source};

let source = Source::Gltf {
    path: "assets/fox.glb".into(),
    settings: GltfSettings {
        mesh: MeshSettings {
            // No vertex gets farther than this from its place in the rest pose, in m.
            deformation_bound: 1.0,
            ..MeshSettings::default()
        },
        ..GltfSettings::default()
    },
};
```

Set [`deformation_bound`](/rust/orr_cook/meshsettings/) to the farthest that any vertex moves from the
rest pose in any animation. Ray tracing relies on it, and the cook can't tell what your app will play.
For a USD file, the same setting is in `UsdSettings::mesh`.

A clip takes the name of its animation in the file.

## Load the skeleton and its clips

A [`Rig`](/rust/orr_animation/rig/) is a skeleton with the clips that it can play:

```rust
use orr::pack::AssetId;
use orr::pack::names::ModelName;
use orr_animation::{ClipSource, PoseKernels, Rig};

let id = AssetId::from_name;
// The one character of a glTF file. For a USD file, see below.
let name = ModelName::WHOLE;
let model = renderer.model(mount, id(&name.entry("fox")))?;
let skeleton_id = renderer.model_skeleton(model)?.expect("a skinned model");
let skeleton = renderer.skeleton(mount, skeleton_id)?;

let mut rig = Rig::new(renderer.skeleton_info(mount, skeleton_id)?);
let mut add_clip = |clip| -> orr::Result<_> {
    let clip = id(&name.clip("fox", clip));
    Ok(rig.add_clip(ClipSource { cpu: None, gpu: Some(renderer.clip(mount, clip)?) }))
};
let [walk, run] = [add_clip("Walk")?, add_clip("Run")?];

let kernels = PoseKernels::new(&mut renderer)?;
```

`ModelName::WHOLE` names the model of a glTF file that holds nothing but the character. A USD file
has a model for each `SkelRoot`, named after it, so use `ModelName::source("Fox")` for a root called
`Fox`. A glTF file that holds more than the character names its model after its first joint. If you
aren't sure, `orr_cook inspect <archive>` lists the names of all models and clips.

## Place characters

A [`SkinnedPool`](/rust/orr_animation/skinnedpool/) holds all the characters in a scene that share a
rig. Create it once, inside a frame with `mut w = f.scene(scene)?`. Then take a slot for each
character, and give each one an [`Animator`](/rust/orr_animation/animator/):

```rust
use orr::scene::InstanceFlags;
use orr_animation::{Animator, PieceDesc, Playback, PoolDesc, SkinnedPool};

let mut foxes = SkinnedPool::new(
    gpu,
    &mut w,
    &PoolDesc {
        scene,
        rig: &rig,
        skeleton,
        pieces: &[PieceDesc {
            model,
            skeleton,
            remap: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 200.0,
        }],
        capacity: 32,
        anchor: DVec3::ZERO,
    },
)?;

let fox = foxes.alloc().expect("a free slot");
foxes.set_transform(fox, DVec3::new(2.0, 0.0, 0.0), Mat3::IDENTITY);
let mut animator = Animator::new();
animator.play(Playback::looping(walk), 0.0);
```

A character in several meshes, such as a body and its clothes, has a `PieceDesc` for each. If a piece
was cooked with a skeleton of its own, [`joint_remap`](/rust/orr_animation/) matches the joints by
name.

## Play them each frame

```rust
// `samples` is a `Vec` to reuse from frame to frame.
animator.advance(&rig, delta);
animator.samples(&mut samples);
foxes.pose_gpu(fox, &samples);
let mut w = f.scene(scene)?;
foxes.write(&mut w)?;
drop(w);

f.update_scenes(&mut |cx| {
    if cx.scene == scene {
        foxes.record(cx, &kernels).expect("poses");
    }
})?;
```

Record the pool in every `update_scenes` of its scene, from the frame after you create it, even when
nobody moves. Call `set_transform` again to move a character. If it jumps to another place, call
`teleport` instead, so that motion blur and ray reconstruction don't smear it across the view.

To change to another clip, give `play` the seconds to blend over:

```rust
// Over 0.3 s.
animator.play(Playback::looping(run), 0.3);
```

You can start another blend before the last one ends, and the character still moves smoothly.

Keep posing characters that are out of sight. orr itself skips most of the skinning of a character
that no view shows and no ray hits, and most of the work for its hair, until something sees it
again. When the camera cuts to another place, set `camera_cut` on that frame's
[`LitView`](/rust/orr/litview/), so that every character there is ready in the same frame.

## Change a pose in code

To plant a foot on a step or reach for a door handle, work out the pose on the CPU. That needs the
clip on the CPU too, so give `add_clip` both forms when you load the rig:

```rust
let clip = id(&name.clip("fox", "Walk"));
let both = ClipSource {
    cpu: Some(renderer.decode_clip(mount, clip)?),
    gpu: Some(renderer.clip(mount, clip)?),
};
```

Then sample it, bend the limb, and give the pool the finished pose instead of the samples:

```rust
use orr_animation::PoseArrays;

let joint = |name| rig.skeleton().find(name).expect("a joint of this name");
let leg = ["hip", "knee", "foot"].map(joint);
let mut poses = PoseArrays::new(rig.joint_count(), 1);

// Each frame, in place of `pose_gpu`:
poses.sample(&rig, 0, &samples);
let mut pose = poses.pose_mut(0);
pose.update_model(&rig);
pose.solve_two_bone(&rig, leg, target - rig.origin(), pole, 0.0);
foxes.pose_cpu(fox, pose.model());
```

`target` is where the foot should go, in the model's own space. Poses have an origin inside the
skeleton, which is why the code subtracts `rig.origin()`. `pole` is the direction the knee points.
Characters can switch between `pose_gpu` and `pose_cpu` in any frame, so keep the CPU for the ones that
need it.

## See it all together

`examples/skinned.rs` is a complete program: a field of tentacles that sway, curl up and uncurl, each
at its own time.

```sh
bazelisk run //examples:skinned
```

## Next step

Let characters fall over, and dress them in cloth and hair that move, in
[Physics, cloth, and hair](/guides/physics/).
