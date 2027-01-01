---
title: Cooking and loading assets
description: Turn glTF, USD, MaterialX, and images into GPU-ready .orr packs, mount them, and look up models.
sidebar:
  order: 3
---

orr doesn't parse `.gltf` or `.usd` files directly at render time. Instead,
[`orr_cook`](/rust/orr_cook/) converts your source assets into `.orr` packs
([`orr_pack`](/rust/orr_pack/)), compact archives of GPU-ready data:

- Meshes split into meshlets and a cluster LOD DAG (for GPU culling and ray tracing)
- Opacity micromaps for alpha-tested foliage and cutouts
- BCn (or neural NTC) tiled textures ready for sparse GPU streaming
- Subdivision cages, hair, skeletons and animation clips, sparse volumes, and scene layouts
  (instances, lights, cameras, domes, sounds)
- Sound files, which your audio engine streams

Because all the heavy preprocessing is done once during cooking, the GPU can stream pages and
texture tiles straight from disk as the camera moves.

## Two ways to cook assets

You can cook assets either in-process at startup (great while iterating) or offline with the CLI
(great for larger projects and shipping). Both use the same incremental, content-cached pipeline:
if a source file hasn't changed, cooking skips it in milliseconds.

### Option A: Cook in your app with `orr_cook`

Calling [`orr_cook::cook`](/rust/orr_cook/) with a [`Manifest`](/rust/orr_cook/manifest/) from Rust
is the quickest way to get started:

```rust
use orr::pack::Target;
use orr_cook::{ArchiveSpec, AssetSpec, CookOptions, GltfSettings, Manifest, Source};

let manifest = Manifest {
    archives: vec![ArchiveSpec::new(
        Target::File("assets/sponza.orr".into()),
        vec![AssetSpec {
            name: "sponza".into(),
            source: Source::Gltf {
                path: "assets/Sponza.glb".into(),
                settings: GltfSettings::default(),
            },
        }],
    )],
};

orr_cook::cook(&manifest, &CookOptions::default()).expect("cook assets");
```

[`Source`](/rust/orr_cook/source/) also supports:

- `Source::Usd { path, settings }`: `.usd`, `.usda`, `.usdc`, `.usdz` stages (including UsdLux
  lights, cameras, domes, subdivision meshes, and hair and fur authored as
  `BasisCurves`, which each model holds as its groom). UsdPhysics rigid bodies,
  colliders, and joints cook to [`PhysicsInfo`](/rust/orr_pack/physics/) entries, which
  [`orr_jolt`](/rust/orr_jolt/) simulates with Jolt.

  [`UsdSettings::subdivision`](/rust/orr_cook/usdsettings/) says what a subdivision mesh cooks as.
  By default it is the mesh's control faces, unsmoothed. `Subdivision::Refined` cooks its smooth
  surface as an ordinary mesh with levels of detail, which partitions place like any other, with
  triangles that lie within `UsdSettings::subdivision_error` of it (0.1 mm by default).
  `Subdivision::Cage` leaves the cutting to the GPU, each frame as finely as the view needs, for a
  Catmull-Clark mesh that is seen up close or changes its shape. You
  [place those copy by copy](/guides/scenes/#hair-and-subdivision-cages).

  glTF and USD files can also hold captures as [Gaussian splats](/guides/scenes/#gaussian-splats),
  glTF's as `KHR_gaussian_splatting` and USD's as `ParticleField3DGaussianSplat`. orr_cook doesn't read
  the `.ply` files that captures often come in, so convert them first, with `gltfpack` for example.

  The sounds a USD stage places with `SpatialAudio` prims
  [cook along with it](/guides/sound/#place-sounds-in-usd).
- `Source::Sound { path }`: a WAV, AIFF, FLAC, MP3, or Ogg Vorbis sound file.
- `Source::Texture { path, settings }`: PNG, JPEG, WebP, Radiance HDR, OpenEXR, KTX2, or DDS
  (including environment maps).
- `Source::MaterialX { path, material, textures }`: `.mtlx` materials.
- `Source::Volume { input, settings }`: OpenVDB `.vdb` volumes.
- `Source::Mesh { mesh, materials, settings }`: procedural geometry constructed directly in Rust
  (with [`Target::Memory`](/rust/orr_pack/target/), you don't even have to write a file to disk;
  `examples/src/scene.rs` does this). `Source::MakeMesh` takes a function that makes the mesh
  instead, called when the cook comes to it, so that your copy of a large mesh does not stand in
  memory beside the cook's.

### Option B: Cook offline with the `orr_cook` CLI

For larger asset libraries, describe your packs in a TOML manifest and run the `orr_cook` binary:

```toml
# assets/manifest.toml
[[archive]]
output = "out/world.orr" # paths are resolved relative to this manifest

[[archive.asset]]
name = "sponza"
gltf = { path = "Sponza.glb" }

[[archive.asset]]
name = "sky_dome"
texture = { path = "studio.exr", settings = { usage = { environment = { max_lights = 4 } } } }
```

Build, inspect, and verify packs from the command line:

```sh
cargo run --release -p orr_cook -- build assets/manifest.toml
cargo run --release -p orr_cook -- inspect assets/out/world.orr
cargo run --release -p orr_cook -- verify assets/out/world.orr
```

### Files that don't hold what glTF says

orr_cook reads a glTF file as the format's specification says. Some exporters write something else,
which only you can tell, so [`GltfSettings`](/rust/orr_cook/gltfsettings/) has a setting for each:

```toml
[archive.asset.gltf]
path = "Boulder.gltf"

[archive.asset.gltf.settings]
# COLOR_0 holds baked data, not a tint of the base color.
ignore_colors = true
# NORMAL holds placeholders: make normals from the triangles, smooth across edges of up to 50
# degrees. If only the winding is wrong, "facing" turns triangles to the side their normals face.
normals = { smooth = 50.0 }
# The normal maps were made for DirectX, with green pointing down. "" matches every image.
textures = { overrides = [["", { green_down = true }]] }
# Instances of EXT_mesh_gpu_instancing are parts of one object, not copies to place apart.
join_instances = true
```

:::tip[Dev cook speed]
If you run `orr_cook::cook` inside a `cargo run` dev build, make sure you added the
`[profile.dev.package.orr_cook] opt-level = 3` override from [Create your app](/start/your-app/).
Unoptimized texture compression and meshlet building are orders of magnitude slower.
:::

## Mount a pack and wait for it to load

Tell the renderer to mount a `.orr` file (or an in-memory `Arc<[u8]>` returned by `Target::Memory`)
via [`PackSource`](/rust/orr_scene/packsource/):

```rust
use orr::scene::{LoadState, PackSource};

let mount = renderer.mount(PackSource::File("assets/sponza.orr".into()));
```

Mounting runs asynchronously on your loading workers so it never freezes your window. Keep pumping
your frame loop (frames can have `scenes: &[]` and even draw a loading UI via
[`Frame::ui_only`](/rust/orr/frame/)) until `renderer.mount_state(mount)` leaves
[`LoadState::Pending`](/rust/orr_scene/loadstate/):

```rust
match renderer.mount_state(mount) {
    LoadState::Pending => {
        // Still loading; keep running frames.
    }
    LoadState::Ready => {
        // Safe to look up models, layouts, and textures from this mount.
    }
    LoadState::Failed(err) => {
        panic!("failed to mount pack: {err}");
    }
}
```

If you're writing a simple startup sequence or headless tool, you can loop empty frames
(`begin_frame` with `scenes: &[], display: None` followed by `f.end()`) while sleeping 1 ms until
`mount_state(mount)` is `LoadState::Ready`.

:::note[Re-cooking while running]
On Windows and Linux, `PackSource::File` opens archive handles with read/delete sharing, so you can
re-cook a new `.orr` file over the path while the app is running, then `unmount` the old pack and
`mount` the new one.
:::

## Look up assets by `AssetId`

Every entry in a pack is addressed by an [`AssetId`](/rust/orr_pack/assetid/) (`orr::pack::AssetId`)
hashed from its name. For an asset named `"sponza"` in your manifest:

| Lookup | Asset name | Method |
| --- | --- | --- |
| Whole-scene model | `"sponza"` | `renderer.model(mount, AssetId::from_name("sponza"))` |
| Scene layout (partitions, instances, lights, cameras) | [`orr::pack::names::layout`](/rust/orr_pack/names/)`("sponza")` (`"sponza/layout"`) | `renderer.layout(mount, ...)` |
| Standalone texture | `"sky_dome"` | `renderer.texture(mount, AssetId::from_name("sky_dome"))` |
| Material | `"..."` | `renderer.material(mount, ...)` |
| Skeleton / animation clip | `"<model>/skeleton"`, `"<model>/clip/<name>"` | `renderer.skeleton(...)` / `renderer.clip(...)`; on the CPU `renderer.skeleton_info(...)` / `renderer.decode_clip(...)` |

Use `orr_cook inspect <archive>` anytime you want to see the exact entry names inside a cooked
pack.

```rust
use orr::pack::{AssetId, names};

// Single combined model:
let model = renderer
    .model(mount, AssetId::from_name("sponza"))
    .expect("model");

// Or the full glTF/USD layout (preserves instancing, lights, cameras, and domes):
let layout = renderer
    .layout(mount, AssetId::from_name(&names::layout("sponza")))
    .expect("layout");
```

## Streaming happens automatically

Once a pack is mounted and its models are placed in a scene, you don't have to manage mesh LODs or
texture mip residency by hand:

- As views render, the GPU requests finer meshlet pages and higher-resolution texture tiles as
  needed, staying within the VRAM budgets in [`RendererDesc::budgets`](/rust/orr_scene/rendererdesc/).
- If you know a model or world region is about to come into view (for example after a camera cut),
  you can warm it early with `renderer.prefetch(model, cell_distance)` or
  `renderer.prefetch_region(center, radius)`.

## Next step

You have cooked assets mounted in the renderer. Next, put them into a scene and light them
in [Scenes, transforms, and lights](/guides/scenes/).
