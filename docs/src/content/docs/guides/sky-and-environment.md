---
title: Sky, atmosphere, and environments
description: Light your scene with an HDR environment dome or a physically based spectral sky from orr_atmosphere.
sidebar:
  order: 6
---

By default, a fresh scene has no environment and no participating medium, so rays that miss geometry
see pure black. You have two main options to light your background and ambient bounce light:

- **Option 1: Environment domes (`add_dome`).** Simplest! Works out of the box with
  [`RendererDesc::default()`](/rust/orr_scene/rendererdesc/) and requires **no `build.rs` or shader linking**. Great for studio
  HDRIs, skyboxes, or getting your first lit scene on screen fast.
- **Option 2: Physical sky & air ([`orr_atmosphere`](/rust/orr_atmosphere/)).** Physically based spectral sky, Rayleigh
  and Mie scattering, sun/moon discs, aerial perspective haze, and optional height fog. Requires
  linking `orr_atmosphere` into orr's kernels in a tiny `build.rs`.

## Option 1: Environment domes (no shader linking)

### Quick constant ambient sky

Even without an HDR texture, you can add a uniform sky [`Dome`](/rust/orr_scene/dome/) in three lines inside a frame so
ambient lighting and reflections are immediately visible:

```rust
use orr::gpu::TextureIndex;
use orr::math::{Quat, Vec3};
use orr::scene::Dome;

// Inside a frame with `mut w = f.scene(scene)?`:
let sky_radiance = orr_color::rec709_to_rec2020(Vec3::new(0.35, 0.55, 0.95)).as_vec3() * 2_000.0;
w.add_dome(&Dome {
    map: TextureIndex::NONE,
    primaries: 0,
    rotation: Quat::IDENTITY,
    color: sky_radiance,
});
```

### Cooked HDRI environment map

To use an `.exr` or `.hdr` panorama, cook it with [`orr_cook`](/rust/orr_cook/) as an environment texture (or let a
USD stage's dome light cook it automatically), mount the pack, and pass its [`TextureIndex`](/rust/orr_shaders/abi/textureindex/) to
`add_dome`:

```rust
use orr::math::{Quat, Vec3};
use orr::pack::AssetId;
use orr::scene::Dome;

let id = AssetId::from_name("sky_dome");
let map = renderer.texture(mount, id).expect("environment texture");
let primaries = renderer
    .texture_primaries(mount, id)
    .expect("texture primaries")
    .map_or(0, |p| p.id());

// Inside a frame with `mut w = f.scene(scene)?`:
w.add_dome(&Dome {
    map,
    primaries,
    rotation: Quat::IDENTITY,
    color: Vec3::ONE,
});
```

## Option 2: Physical sky and air with `orr_atmosphere`

For outdoor worlds, [`orr_atmosphere`](/rust/orr_atmosphere/) gives you a physically based spectral sky, realistic sunrise
and sunset colors, aerial perspective over kilometers, and optional height fog, all evaluated in
both the sky background and path-traced bounce lighting.

### 1. Add dependencies in `Cargo.toml`

Add `orr_atmosphere` and [`orr_shaders`](/rust/orr_shaders/) to `[dependencies]`, and `orr_shaders` with its `build`
feature to `[build-dependencies]`:

```toml
[dependencies]
orr_atmosphere = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }
orr_shaders = { git = "https://github.com/pavlov-net/orr", rev = "<commit>" }

[build-dependencies]
orr_shaders = { git = "https://github.com/pavlov-net/orr", rev = "<commit>", features = ["build"] }
```

### 2. Link the sky and medium in `build.rs`

Create a `build.rs` next to `Cargo.toml` that links [`AtmosphereSky`](/slang/orr_atmosphere/atmosphere/atmospheresky/) (as the environment) and
[`AtmosphereMedium`](/slang/orr_atmosphere/atmosphere/atmospheremedium/) (as the atmospheric medium) into orr's kernels:

```rust
// build.rs
use orr_shaders::build::{Build, LinkPoint};

fn main() {
    Build::new()
        .expect("shader build")
        .dep("orr_atmosphere")
        .link(
            LinkPoint::Environment,
            "sky",
            "orr_atmosphere.atmosphere",
            "AtmosphereSky",
        )
        .link(
            LinkPoint::Medium,
            "air",
            "orr_atmosphere.atmosphere",
            "AtmosphereMedium",
        )
        .compile()
        .expect("compile linked kernels");
}
```

### 3. Pass the linked `KERNELS` to `RendererDesc`

Include the generated `orr_kernels.rs` in your crate and pass `&linked::KERNELS` when creating the
[`Renderer`](/rust/orr/renderer/):

```rust
mod linked {
    include!(concat!(env!("OUT_DIR"), "/orr_kernels.rs"));
}

let desc = RendererDesc {
    kernels: &linked::KERNELS,
    ..RendererDesc::default()
};
let mut renderer = Renderer::new(&gpu, desc).expect("renderer");
```

### 4. Create `AtmosphereState`, attach it to the scene, and record it each frame

```rust
use orr::math::{DVec3, Vec3};
use orr::scene::Light;
use orr_atmosphere::{Atmosphere, AtmosphereState, presets::solar_disc};

// Create the atmosphere LUT state on the GPU device.
let atmosphere = Atmosphere::earth(DVec3::ZERO, Vec3::Y);
let mut sky = AtmosphereState::new(&gpu, &atmosphere, 0).expect("atmosphere");
sky.skip_fades(); // show the sun immediately on frame 1

// Inside your scene setup frame with `mut w = f.scene(scene)?`:
let sun_dir = Vec3::new(-0.45, 0.65, 0.60).normalize();
let sun = w
    .add_light(&Light::Directional(solar_disc(sun_dir)))
    .expect("sun");

// Tell the atmosphere which directional light(s) illuminate the sky:
sky.set_lights(&[sun]);
w.set_environment(sky.data());
w.set_medium(sky.data());
```

Then, every frame in `update_scenes`, record the atmosphere's LUT passes:

```rust
f.update_scenes(&mut |cx| {
    sky.record(cx, &[]).expect("sky passes");
})
.expect("update scenes");
```

Move the sun anytime with `w.set_light(sun, &Light::Directional(solar_disc(new_dir)))` and the sky
color, shadows, and haze update automatically! You can also tune haze, aerosols, ground albedo, or
add height fog by updating [`Atmosphere`](/rust/orr_atmosphere/atmosphere/) and calling [`sky.set(&atmosphere)`](/rust/orr_atmosphere/atmospherestate/).

## Next step

Now that your scene is lit under a real sky, let's turn on DLSS or MetalFX ray reconstruction,
configure HDR/exposure, and add a UI overlay in
[DLSS, MetalFX, display output, and UI](/guides/output-and-ui/).
