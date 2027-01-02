---
title: Sound
description: Trace how a scene carries sound to a listener, through walls, around corners and by echoes, play it with FMOD, and say what its materials are made of.
sidebar:
  order: 14
---

orr traces how your scene carries sound on the GPU, against the same geometry its light is traced
against. For each thing that sounds it finds how much comes straight through what stands in
between, how much bends around that, and the echoes. A closed door muffles, a voice in the next room
comes from the doorway, a church rings and a field doesn't, with no zones to place and nothing to
bake.

[`orr_fmod`](/rust/orr_fmod/) plays the result through [FMOD](https://www.fmod.com/). For any other
audio engine, [trace it yourself](#use-another-audio-engine).

## Play sounds with FMOD

orr comes without FMOD. Download the FMOD Engine 2.03 from
[fmod.com](https://www.fmod.com/download), and set `FMOD_SYS_FMOD_DIRECTORY` to the absolute path of
its directory. Then add the crate with its feature:

```sh
cargo add orr_fmod --features fmod
```

To ship a program that plays through FMOD, you need a license from its makers.

Start it with the number of sounds to trace at the same time:

```rust
use orr_fmod::fmod::Mode;
use orr_fmod::{Audio, Ears, PlayDesc};

let mut audio = Audio::new(&mut renderer, 32)?;
```

[`Audio::system`](/rust/orr_fmod/audio/) is the FMOD system it plays through. To set one up
yourself, give it to [`Audio::with_system`](/rust/orr_fmod/audio/), initialized with a right-handed
space as orr's.

Load a [sound file from a pack](#ship-sound-files) once, and play it wherever something happens:

```rust
let slam = audio.load(&archive, AssetId::from_name("door_slam"), Mode::CREATE_COMPRESSED_SAMPLE)?;

let channel = audio.play(slam, &PlayDesc {
    position: hinge,
    radius: 1.0,
    min_distance: 2.0,
    ..Default::default()
})?;
```

`radius` is how far the door reaches from its hinge, and `min_distance` how far from it you would
have to stand for it to be as loud as the recording. The
[`Channel`](https://docs.rs/fmod-oxide/latest/fmod/struct.Channel.html) is FMOD's own, to change its
volume and pitch, move it or stop it. To change something
before the first sample plays, start it with `paused: true`, then unpause it.

A sound farther than 2 m from the listener starts a few frames later, once it is traced, as a wall
may be in the way. It waits at most 125 ms, or as long as sound takes to travel that far if that is
longer.

Once a frame, after you have written what moved, say where the ears are. This traces the sounds
that play and updates FMOD. If you call `update_scenes` yourself, call it first:

```rust
audio.update(&mut f, scene, &Ears {
    position: ear_position,
    forward,
    up,
    ..Default::default()
})?;
```

With more sounds than you asked to trace, the loudest are traced and the others keep their last
result. In a menu or while a scene loads, pass `None` for the scene, and sounds play as in the open.

FMOD's own coordinates are `f32`. In a world many kilometers wide, move their start along with the
listener by [`Audio::set_origin`](/rust/orr_fmod/audio/).

### Use events from FMOD Studio

FMOD Studio needs a library for an effect that isn't its own. Build it from the crate's example,
then copy it from `target/release/examples` to the folder `Plugins` of your Studio project:

```sh
cargo build --release -p orr_fmod --features fmod --example studio_plugin
```

In Studio, put the effect "orr spatializer" on the master track of each 3D event, in place of FMOD's
own spatializer. In Studio's window, events sound as in the open. In your program, start with
[`Audio::with_studio`](/rust/orr_fmod/audio/) before you load the banks.

### Film with sound

A [film](/guides/frames/#exporting-images-and-films) renders slower or faster than it plays, so its
sound can't come from FMOD running live. Have FMOD write a WAV file instead, and give the film the
same file as its [`RecordingDesc::sound`](/rust/orr_output/recordingdesc/):

```rust
let mut audio = Audio::film("film.wav".as_ref(), &mut renderer, 32)?;
```

From the first frame you render on, call `audio.update` as before. Then end the frame and call
[`Audio::mix`](/rust/orr_fmod/audio/), which mixes exactly as long as the frame of the film lasts:

```rust
audio.update(&mut f, scene, &ears)?;
// Render the view.
f.end()?;
audio.mix(&mut renderer)?;
```

After the last frame, close the file, then finish the film:

```rust
audio.destroy(&mut renderer);
let film = recording.finish()?;
```

For FMOD Studio, or more speakers, make the system yourself with `WavWriterNRT` as its output, and
pass it to `Audio::with_studio` or `Audio::with_system`. With Studio, also call its builder's
`synchronous_update()` and add `LOAD_FROM_UPDATE` to its flags. Otherwise its events load at their own
pace and start late in the film.

## Use another audio engine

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
    // What bends around what stands between, by the same bands, and the direction it comes from.
    let around = heard.around;
    // The echoes, 10 ms after 10 ms from when the sound itself arrives: energy by band, and the
    // direction it comes from.
    let echoes = heard.echoes();
}
```

Echoes are energy beside that of the source's own sound 1 m away in the open. `direct` and `around`
leave out what distance takes, since audio engines work that out themselves. All three follow a
listener or a source that moves within a fraction of a second.

Behind a wall or a corner, sound takes the shortest way around, with up to eight bends, and gets
duller the further it turns at each. Add the shares of `around` to those of `direct`,
and play the sound from `around.arrival` where most of it comes that way. In a clear view `around`
is silent.

That way is found among the paths of the echoes, so it takes surfaces that send sound there: a wall
alone in empty space, with no ground, has nothing go around it.

Tracing costs more with each source, most for the first 8. Past that the sources share the echo rays
of 8, so their echoes take longer to settle, and each source adds only the few rays for what comes
straight and around. Above 90 frames a second, orr doesn't trace in every frame, so a faster
picture doesn't trace more sound.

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
`auralMode` is `nonSpatial`, such as music, has no position. When you place the partition, start
each with [`Audio::place`](/rust/orr_fmod/audio/). With another audio engine, give those with a
position to `Frame::listen` as sources.

To hear a stage without writing any code, play it with
[the `orr` command](/start/cli/#hear-the-scene).

A sound that the stage moves over time keeps the place it has when the cook reads it, with a warning.
The cook leaves out M4A files, also with a warning, since few decoders read them.
