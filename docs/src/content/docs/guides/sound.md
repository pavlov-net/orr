---
title: Sound
description: Trace how a scene carries sound to a listener, through walls and by echoes, and say what its materials are made of.
sidebar:
  order: 14
---

orr plays no sound itself. It traces how your scene carries sound on the GPU, against the same
geometry its light is traced against, and hands your audio engine the result for each thing that
sounds: how much comes straight through what stands in between, and the echoes. A closed door
muffles, a church rings and a field doesn't, with no zones to place and nothing to bake.

## Trace what a listener hears

Create a listener once:

```rust
let listener = renderer.create_listener()?;
```

Then call [`Frame::listen`](/rust/orr/frame/) once a frame, after you have written what moved, and
also while nothing sounds, so that the first sound has its echoes:

```rust
use orr::scene::{ListenerDesc, SoundSource};

let sources = [SoundSource {
    id: radio,
    position: radio_position,
    radius: 0.2,
}];
f.listen(listener, &ListenerDesc {
    scene,
    position: ear_position,
    radius: 0.2,
    sources: &sources,
})?;
```

An `id` is any number that stays the same while the source sounds. A source's `radius` is the size
of what makes the sound: a radio's own case, if it lies within it, doesn't muffle the radio. The
listener's `radius` does the same for the head and body around it.

The result comes back a few frames later. [`Renderer::heard`](/rust/orr/renderer/) gives the newest:

```rust
if let Some(heard) = renderer.heard(listener).and_then(|heard| heard.source(radio)) {
    // By octave band from 62.5 Hz to 8 kHz, the share of the energy that comes straight through.
    let direct = heard.direct;
    // The echoes, 10 ms after 10 ms: energy by band, and the direction it comes from.
    let echoes = heard.echoes();
}
```

Echoes are energy beside that of the source's own sound 1 m away in the open. `direct` leaves out
what distance takes, since audio engines work that out themselves. Both follow a listener or a
source that moves within a fraction of a second.

Tracing costs more with each source up to 8. Past that it stays about the same: the sources share the
rays of 8, so their echoes take longer to settle. Above 90 frames a second, orr doesn't trace in every
frame, so a faster picture doesn't trace more sound.

A listener far from every camera needs [`Frame::add_focus`](/rust/orr/frame/) at its position, or
the scene around it may be traced with less detail.

## Say what things are made of

Every material has a [`SoundMaterial`](/rust/orr_pack/sound/soundmaterial/), such as `wood`, `glass`
or `carpet`, which sets how much sound it takes, how widely it scatters the rest and how well it
blocks. The cook finds one from the names of the material and its texture, so a material called
`oak_floor` is wood with nothing more to do. Its report lists what it chose.

To set one yourself, tag the material with `orr:sound` in the source file:

```usda
def Material "Panel"
{
    custom token orr:sound = "foam"
}
```

In glTF it is a key of the material's `extras`, `"orr:sound": "foam"`, and in MaterialX the
attribute `orr_sound` of the `surfacematerial`. For a file you can't edit, use
[`MaterialPatch::sound`](/rust/orr_cook/materialpatch/).

The physics of a cooked source has the same types, to choose the sound of a step or a hit by.
Each [`Material`](/rust/orr_pack/physics/material/) of its shapes has one as `sound`, the type of the
material that shades the shape unless its physics material is tagged itself. `orr_jolt` gives Jolt the
index of that material, so a ray cast or a contact leads to it.

A closed wall blocks sound by its own thickness, and a single sheet by what is usual for its type.
Leaves, hair and blades of grass let sound pass.

## Ship sound files

Sound files can go in the same packs as your scenes. List one in a cook manifest:

```toml
[[archive.asset]]
name = "door_slam"
sound = { path = "sounds/door_slam.wav" }
```

WAV, AIFF, FLAC, MP3 and Ogg Vorbis files cook. Plain WAV and AIFF recordings are stored as FLAC,
which loses nothing and takes less room. Every other file keeps its bytes, and so does a WAV file
with loop points or 32-bit samples.

A pack holds each one as a whole file, without compression of its own, so a decoder can stream it
from the pack:

```rust
use orr::pack::{Archive, AssetId};

let archive = Archive::open("assets/out/world.orr".as_ref())?;
let entry = archive.find(AssetId::from_name("door_slam")).expect("cooked above");
let file = &archive.blobs(entry)[0];
// The file starts at this byte of the pack and is this long.
let (start, length) = (archive.stored_range(file, None).offset, file.raw_len);
```

## Place sounds in USD

A USD stage places sounds with `SpatialAudio` prims:

```usda
def SpatialAudio "Stream"
{
    uniform asset filePath = @sounds/stream.wav@
    uniform token playbackMode = "loopFromStage"
    double gain = 0.5
    double3 xformOp:translate = (4, 0, -2)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
```

Their files cook into the stage's pack, and each
[`Partition::sounds`](/rust/orr_scene/partition/) lists the sounds of a partition of its layout: the
file, where it sounds from, how loud, when it starts and stops and whether it repeats. A prim whose
`auralMode` is `nonSpatial`, such as music, has no position. Start them in your audio engine when
you place the partition, and give those with a position to `Frame::listen` as sources.

A sound that the stage moves over time keeps the place it has when the cook reads it, with a warning.
The cook leaves out M4A files, also with a warning, since few decoders read them.
