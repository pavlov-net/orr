---
title: Trees, foliage, and wind
description: Cook foliage so whole forests stay cheap far off, sway trees in the wind on the GPU, and let instance pages stand in for their trees in the distance.
sidebar:
  order: 9
---

Foliage is hard on a path tracer. A tree has thousands of thin leaves. Ordinary simplification
thins the canopy out as it shrinks, and a forest has more trees than a ray tracing structure can
hold one by one. orr handles foliage the way NVIDIA's forest ray tracing work does:

- Near, a tree is its own mesh, simplified only as far as it can go without losing a leaf.
- Farther off, a **cards model** stands in. It is the tree simplified further, with its leaves
  replaced by flat cards whose opacity micromaps hold the leaves' shapes.
- Farthest, a **proxy** of three cards stands in for the whole tree.
- Trees placed through a cooked instance page share one **aggregate** far off: one model holding
  every tree's proxy cards, which replaces the page's trees with a single instance.
- A tree whose joints sway takes its pose from orr's wind writer on the GPU. Far trees merge
  joints into their parents, then stop swaying, as their swing drops under a pixel.

The cook does most of this. Your app turns it on per mesh, sets up the chain of models, and gives
the wind.

## Mark a mesh as foliage

Set [`MeshSettings::foliage`](/rust/orr_cook/meshsettings/) on the meshes that are foliage. The
setting covers the mesh's alpha-tested and double-sided sections, apart from glass-like ones:
those are the leaves. Other sections, such as a trunk, simplify as usual.

```rust
use orr_cook::{FoliageSettings, GltfSettings, MeshSettings, Source};

let settings = GltfSettings {
    // Each leaf cluster that follows one joint rigidly becomes a part that can sway.
    parts_from_skin: true,
    mesh: MeshSettings {
        foliage: Some(FoliageSettings {
            // How many copies of this tree stand on a square meter of your world.
            density: Some(0.05),
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    },
    ..GltfSettings::default()
};
let source = Source::Gltf { path: "assets/oak.glb".into(), settings };
```

[`FoliageSettings`](/rust/orr_cook/foliagesettings/) has one value you must give: `density`, the
copies planted per square meter. The cook uses it to pick how far the cards model simplifies and
how many joints each of its levels merges: the choice that makes a field of copies at that density
take the fewest bytes. If you'd rather set the cards' error yourself, give `cards_error` in meters
in place of `density`. A foliage mesh with neither fails to cook.

The other settings have working defaults:

- `geometry_pixels` (1) and `motion_pixels` (4.5): how many pixels of shape and of lost swing a
  level may show, on a 1080-row view with a 60° vertical field of view.
- `still_pixels` (2.5): how many pixels of swing a copy may lose standing still.
- `size` (`medium`): the plant's size class, `ground_cover`, `small`, `medium` or `large`. It
  sets how stiff the plant is and how its copies group far off.
- `branch_rigidity` and `leaf_rigidity`: how stiff branches and leaves are, 0 to 1, in place of
  the size class's (0.6 and 0.4 for medium and large plants). A stiffness of 1 halves the
  joints' swing.
- `margin` (0.03): how close to a leaf's vanishing point a simplification may go. Larger values
  simplify further and thin the canopy sooner.

A foliage model `tree` cooks two more models beside it: `tree/cards` and `tree/proxy`.

### Swaying trees

A tree sways when its leaves and branches are rigid parts on a skeleton. Rig the tree with glTF
joints and set `parts_from_skin`: each piece of the mesh that follows one joint rigidly becomes a
part. The cook works out how far each joint leans and sways from the skeleton's shape: how deep
each joint sits and whether it ends a chain.

The cards model keeps the parts, so cards sway too, with fewer joints at each farther level. The
proxy holds still.

## Switch trees by their size on screen

Give each foliage model its far forms as a pixel chain with
[`Renderer::set_pixel_chain`](/rust/orr/renderer/). Unlike a distance chain, a pixel chain switches a
copy to each farther model as soon as that model's cooked error fits the pixel budgets in
[`PixelSwitch`](/rust/orr_scene/pixelswitch/) at the copy's distance. It switches without a
cross-fade.

```rust
use orr::pack::AssetId;
use orr::scene::PixelSwitch;

let tree = renderer.model(mount, AssetId::from_name("tree"))?;
let cards = renderer.model(mount, AssetId::from_name("tree/cards"))?;
let proxy = renderer.model(mount, AssetId::from_name("tree/proxy"))?;
renderer.set_pixel_chain(tree, &[cards, proxy], PixelSwitch::default())?;
```

A copy is measured at the focus that sees it largest, at no more than 1080 rows as NVIDIA's sample
does: a 4K view switches at the same distances as a 1080p one. A copy outside every view's
frustum is measured as if it were 8 times farther off, where that would take it past the model
or part level it has, as the sample tests the frustum only then. A copy that covers under a couple of pixels keeps the model it
has. The default budgets match the cook's defaults. If you change `geometry_pixels`,
`motion_pixels` or `still_pixels` in the cook, give the same values here.

With `PixelSwitch::posed` (on by default), the cards model takes the copy's pose like the tree
itself, so a tree keeps swaying when its cards stand in.

## Sway trees in the wind

orr's wind writer fills the poses of swaying copies on the GPU each frame. The trees bend toward
the wind with some inertia, as if on a spring, so they lag behind a change and overshoot a little.
Each joint leans along that bend and sways in a wave of its own, both growing with its speed: half
their largest at 2 m/s.

Give the copies a pose group that the GPU writes, with one pose block per copy, and turn on their
pose within an `animation_range`:

```rust
use orr::math::DVec3;
use orr::scene::{GroupKind, GroupWriter, InstancesDesc, Pose, TransformGroupDesc};

let parts = renderer.pose_block(tree)?.max(renderer.pose_block(cards)?);
let poses = s.create_transform_group(&TransformGroupDesc {
    count: copies * parts,
    writer: GroupWriter::Gpu,
    kind: GroupKind::Poses,
    anchor: DVec3::ZERO,
})?;
let trees = s.add_instances(&InstancesDesc {
    model: tree,
    copies,
    transforms: placements,
    first: 0,
    pose: Some(Pose { group: poses, index: 0, variants: 1, stride: 1 }),
    animation_range: 500.0,
    ..desc
})?;
```

The bend lives in a GPU buffer you allocate once and keep: one
[`WindBend`](/rust/orr_scene/windbend/) per cell of your wind field, or one without a field, all
zero to start. Then call [`SceneCompute::sway`](/rust/orr_scene/scenecompute/) for those copies in
`update_scenes`:

```rust
use orr::gpu::MemoryKind;
use orr::math::Vec2;
use orr::scene::{Wind, WindBend};

let mut bend = renderer.device().gpu_malloc::<WindBend>(MemoryKind::Readback, 1, "bend")?;
bend.as_mut_slice().unwrap().fill(bytemuck::Zeroable::zeroed());

f.update_scenes(&mut |cx| {
    if cx.scene == scene {
        let wind = Vec2::new(3.0, 1.0);
        cx.sway(&Wind { copies: trees, parts, wind, field: None, bend: bend.gpu(), wake: None })
            .expect("sway");
    }
})?;
```

`wind` is the prevailing wind's velocity along world x and z, in m/s. For air that changes over
the ground, pass a [`WindField`](/rust/orr_scene/windfield/): a grid of velocities in a GPU buffer
you write, sampled at each copy's root. Trees bend toward the air there plus a light breeze along
`wind`. Gusts, shelter, and how the air moves are yours to model in that field; how trees answer
it is orr's.

A copy merges joints into their parents as it gets smaller on screen, and stops swaying once its
swing fits within `PixelSwitch::still` pixels; a swaying copy holds on 15% farther, so one at the
edge doesn't flicker. It blends across each change, so nothing pops. In stronger wind than the
cook planned for, copies keep their finer levels farther out, and after a strong gust (about 20 m/s and up) they come one or two levels nearer for a
while.

## Forests on instance pages

When you place trees through a cooked instance page (an [`Instances`](/rust/orr_cook/instances/)
source), the cook also builds each page's aggregate: one model, `<page>/aggregate`, holding the
proxy cards of every tree on the page. orr places it with the page.

Each frame, the aggregate stands in for the page's trees once the page is far enough off that every
tree on it shows its proxy and stands still, as NVIDIA's sample switches a group of plants. The
cook works that distance out from each proxy's error and still arc, at the foliage settings'
`geometry_pixels` and `still_pixels`, and the trees' sizes on the page. A page outside every
view's frustum takes its aggregate 8 times nearer. The page's trees and its aggregate switch on
the same frame, in the raster and in ray tracing, so you never see both or neither.

Only medium and large trees go in an aggregate (`size` in the foliage settings). Smaller plants
keep their proxies at any distance, as in NVIDIA's sample, where the terrain takes them over far
off. If your app reads a page's records itself, for
gameplay or physics, note that a page with an aggregate has one more record than you placed: the
last one, which places `<page>/aggregate`. Its prototype has no
[`Prototype::AGGREGATED`](/rust/orr_pack/instance/prototype/) flag. The trees it stands in for
have it. Its user data bytes are zeros.

Pages whose copies move over time, and pages already holding the most records a page can hold,
have no aggregate.

## What stays in your app

- **Placement**: where trees stand, and at what density.
- **The wind field**: the air's speed and direction over the ground, and how it changes over
  time.
- **Terrain**: what the ground looks like under and between distant trees.
