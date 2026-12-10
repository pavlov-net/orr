---
title: Cook and mount assets
description: Cooking glTF and USD into packs, mounting them, and finding their models.
sidebar:
  order: 3
---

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
