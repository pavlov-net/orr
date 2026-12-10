---
title: Overview
description: The parts of an orr program and the order it runs them in.
sidebar:
  order: 1
---

These pages walk through what an orr program does, in the order it does it. The code is trimmed
from `examples/viewer.rs` and `examples/src/scene.rs`, which are the complete, running version.
Every type here is in the [Rust API](/rust/orr/): orr's own at its root, and the rest in its
modules, such as `orr::scene` and `orr::gpu`. The snippets also use `orr_atmosphere`, from the
same repository.

## The pieces

- A **device** (`orr::gpu::Device`) is the GPU, its queues and its pipeline caches.
- The **renderer** ([`Renderer`](/rust/orr/struct.Renderer.html)) holds the assets every scene
  shares and any number of scenes.
- A **display** (`Display`) presents to a window. A program that only renders to textures
  doesn't need one.
- A **pack** is assets that `orr_cook` cooked ahead of time. The renderer **mounts** packs, and
  scenes place their **models**.
- A **scene** holds instances, lights, an environment and a medium.
- A **view** is a camera into a scene. Its **view history** carries what one frame passes to the
  next, such as exposure and the frames ray reconstruction blends.

## The steps

1. [Create the renderer](/guides/renderer/): the device, the renderer, a display and the
   threads that load assets.
2. [Cook and mount assets](/guides/assets/) into packs the renderer reads.
3. [Build a scene](/guides/scenes/) from models, transforms and lights.
4. [Run frames](/guides/frames/) that update the scenes and render views of them.
5. [Link a sky and a medium](/guides/linking/), or your own Slang, into orr's kernels.
