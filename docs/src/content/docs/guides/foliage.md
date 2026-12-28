---
title: Trees, foliage, and wind
description: Cook foliage so whole forests stay cheap far off, sway trees in the wind on the GPU, and let instance pages stand in for their trees in the distance.
sidebar:
  order: 9
---

Foliage is hard on a path tracer. A tree has thousands of thin leaves. Ordinary simplification
thins the canopy out as it shrinks, and a forest has more trees than a ray tracing structure can
hold one by one. orr handles foliage by the method of van Antwerpen et al.,
["Real-time Path Tracing of Massive Dynamic Foliage"](https://doi.org/10.1145/3820021) (HPG 2026):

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

[`FoliageSettings`](/rust/orr_cook/foliagesettings/) takes `density`, the copies planted per
square meter, for a mesh to get its far forms. The cook uses it to pick how far the cards model
simplifies and how many joints each of its levels merges: the choice that makes a field of copies
at that density take the fewest bytes. If you'd rather set the cards' error yourself, give
`cards_error` in meters in place of `density`. A foliage mesh with neither still simplifies
without losing a leaf, but gets no cards model or proxy, so it holds every leaf however far off it
is, and where its twigs are copies of one another it stores them all once more, for ray tracing to
show while a copy's own twigs find no room.

The other settings have working defaults:

- `geometry_pixels` (1) and `motion_pixels` (4.5): how many pixels of shape and of lost swing a
  level may show, on a 1080-row view with a 60° vertical field of view. A copy stops swaying once
  all its swing fits in `motion_pixels`.
- `card_pixels` (4.5): how many pixels a card may stand off the leaves it replaces.
- `size` (`medium`): the plant's size class, `ground_cover`, `small`, `medium` or `large`. It
  sets how stiff the plant is and how its copies group far off.
- `branch_rigidity` and `leaf_rigidity`: how stiff branches and leaves are, 0 to 1, in place of
  the size class's (0.6 and 0.4 for medium and large plants). A stiffness of 1 halves the
  joints' swing.
- `margin` (0.95): how far below a leaf's vanishing point simplification stays, as a share of
  the squared error at which the leaf collapses: at 0.95, contractions into a leaf reach at most
  5% of it. Smaller values simplify further, down to 0, where a leaf may shrink to nothing at the
  very error it collapses at.

A foliage model `tree` with a `density` or a `cards_error` cooks two more models beside it:
`tree/cards` and `tree/proxy`. Where the cheapest choice for the density has no cards model,
`tree/cards` is a copy of the proxy, so the chain below steps from the tree straight to its
proxy. With or without a chain, rays meet `tree/cards` in place of a tree whose twigs found no room
among the scene's ray traced instances, for the few frames that room takes to grow.

### Swaying trees

A tree sways when its leaves and branches are rigid parts on a skeleton. Rig the tree with glTF
joints and set `parts_from_skin`: each piece of the mesh that follows one joint rigidly becomes a
part. A mesh you build names its joints in [`MeshParts::joints`](/rust/orr_cook/meshparts/)
instead. The cook works out how far each joint leans and sways from the skeleton's shape: how deep
each joint sits and whether it ends a chain. Where a skeleton's longest chain has 3 to 11 joints,
orr turns every joint further, up to 4 times, so that short plants bend about as far as tall ones,
and the cook plans the levels for those turns.

The cards model keeps the parts, so cards sway too, with fewer joints at each farther level. The
proxy holds still.

### Trees that share leaves

A tree whose leaves are copies of a few leaf or twig meshes (a USD point instancer bound to the
tree's joints, or [`MeshParts::copies`](/rust/orr_cook/meshparts/) for a mesh you build) places
one small shape mesh per leaf mesh, scaled and turned per copy, instead of holding every leaf in its
own triangles.

Trees in one archive whose copies place the same leaf mesh, cooked with the same settings apart
from `density`, `size` and the two rigidities, form a **family**:

- They place one shape mesh of each leaf mesh they share, simplified so that its largest copy in
  any of them keeps within each level's error.
- In their cards models, the copies of a leaf mesh either share its cards, simplified once for all
  of them, or merge with their neighbors into larger cards, whichever takes fewer bytes. A leaf
  mesh goes the same way in every tree of the family.
- Those of them with a `density` and no `cards_error` take one cards error between them: the one
  that makes all of them, each planted at its own density, take the fewest bytes.

A tree that shares no leaf mesh with another cooks as it would alone, and its cards model makes the
same choice per leaf mesh. Changing one tree of a
family can recook the others.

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

A copy is measured at the focus that sees it largest, at that view's rendering resolution and field
of view: a 4K view switches twice as far off as a 1080p one. A copy outside every view's
frustum is measured as if it were 8 times farther off, where that would take it past the model
or part level it has. A copy that covers under a couple
of pixels keeps the model it has. Give the cook's `geometry_pixels` as `PixelSwitch::geometry`
and its `motion_pixels` as `PixelSwitch::motion`.

With `PixelSwitch::posed` (on by default), the cards model takes the copy's pose like the tree
itself, so a tree keeps swaying when its cards stand in.

## Sway trees in the wind

A scene has one wind. Trees, fields of grass, and anything of your own that reads the scene's air
move in it. Set it with [`SceneWriter::set_wind`](/rust/orr_scene/scenewriter/), once or whenever it
changes:

```rust
use orr::math::Vec2;
use orr::scene::Wind;

s.set_wind(&Wind { velocity: Vec2::new(5.0, 1.5), ..Wind::default() });
```

`velocity` is in m/s along world x and z, 10 m above the ground, as weather reports give it. At 5 m/s,
a gentle breeze, leaves and twigs stir; 15 m/s, a near gale, bends trees half as far as any wind does.
Trees take up a new wind over a second or two and grass at once, so change it over seconds, as
weather does. `gustiness` is how far gusts swell and slacken the wind. They
cross the scene at the wind's speed, so you see them pass over the grass and through the trees.

For wind that differs over the ground, such as in the lee of a hill, add a
[`WindField`](/rust/orr_scene/windfield/): a grid of velocities in a GPU buffer you write. The gusts
then cross each place with the wind there, so they turn with a valley. The grid must hold the wind
before `update_scenes`: a kernel of yours that runs in it writes the grid of a later frame. Move a
grid that follows the camera by whole cells: trees remember the wind per cell, so while a grid moves
by anything else, they feel a smoother wind than it holds. If the grid holds gusts of its own, such
as from a simulation, say how long the shortest of them are in `gusts`, and the scene adds only
shorter ones. Set `gusts` to `f32::INFINITY` for a grid without any.

orr's wind writer fills the poses of swaying trees on the GPU each frame. Each joint leans downwind
and sways in a wave of its own, both by the wind at the tree.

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

Then call [`SceneCompute::sway`](/rust/orr_scene/scenecompute/) for those copies in `update_scenes`,
once with every range of them:

```rust
use orr::scene::Swaying;

f.update_scenes(&mut |cx| {
    if cx.scene == scene {
        cx.sway(&[Swaying { copies: trees, parts }], None).expect("sway");
    }
})?;
```

To move something of your own in the same air, read it in your kernel with `air_at` from the Slang
module `orr_scene`. `SceneRoot.air` is the frame's air and `SceneRoot.air_before` that of the scene's
update before, for motion vectors. Both take positions about the render origin, from which
`anchor_in_render_space` gives the place of a transform group's anchor.

A copy merges joints into their parents as it gets smaller on screen, and stops swaying once its
swing fits within `PixelSwitch::motion` pixels; a swaying copy holds on 15% farther, so one at the
edge doesn't flicker. It blends across each change, and comes to rest over the outer half of its
`animation_range`, so nothing pops. Where a copy's joints turn further than the cook planned for,
in stronger wind or where a body pushes them, the copy keeps its finer levels farther out, by the
largest factor any joint turns past its planned angle.

## Forests on instance pages

When you place trees through a cooked instance page (an [`Instances`](/rust/orr_cook/instances/)
source), the cook also builds each page's aggregate: one model, `<page>/aggregate`, holding the
proxy cards of every tree on the page. orr places it with the page.

Each frame, the aggregate stands in for the page's trees once the page is far enough off that every
tree on it shows its proxy and stands still. The
cook works that distance out from each proxy's error and swing, at the foliage settings'
`geometry_pixels` and `motion_pixels`, and the trees' sizes on the page. A page outside every
view's frustum takes its aggregate 8 times nearer. The page's trees and its aggregate switch on
the same frame, so you never see both or neither.

Only medium and large trees go in an aggregate (`size` in the foliage settings). Smaller plants
keep their proxies at any distance. If your app reads a page's records itself, for
gameplay or physics, note that a page with an aggregate has one more record than you placed: the
last one, which places `<page>/aggregate`. Its prototype has no
[`Prototype::AGGREGATED`](/rust/orr_pack/instance/prototype/) flag. The trees it stands in for
have it. Its user data bytes are zeros.

Pages whose copies move over time, and pages already holding the most records a page can hold,
have no aggregate.

## What stays in your app

- **Placement**: where trees stand, and at what density.
- **The weather**: how fast and which way the wind blows, how it changes over time, and where the
  ground shelters from it.
- **Terrain**: what the ground looks like under and between distant trees.
