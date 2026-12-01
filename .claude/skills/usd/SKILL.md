---
name: usd
description: How orr imports USD and how to settle what a USD attribute means: where the spec text is, which renderer to follow where it is silent, the openusd reader's limits, and the unit, space and time conventions past imports got wrong. Use when editing crates/orr_cook/src/usd, USD-facing parts of shading.rs or materialx.rs, crates/orr_cook/tests/spec_usd.rs or usd_import.rs, when writing or checking a .usda test scene, or when deciding what any USD value should cook to.
---

# USD in orr

orr_cook reads USD through the `openusd` and `openusd-schemas` crates and cooks what the composed
stage says. The module docs in `crates/orr_cook/src/usd/` (`mod.rs`, `mesh.rs`, `shade.rs`,
`skel.rs`, `lux.rs`, `camera.rs`) are the map of what is read and how. Read the one you touch
before changing it, and keep it true.

## Where the answer comes from

1. **The spec text.** OpenUSD v26.05, the version Houdini 22.0.508 ships. The schemas live in
   `pxr/usd/<lib>/schema.usda`, the rules in each library's headers and `.dox` files:
   - usdGeom: `xformOp.h`, `xformable.h`, `mesh.h`, `primvar.h`, `pointBased.h`,
     `pointInstancer.h`, `overview.dox`
   - usdSkel: `bindingAPI.h`, `cache.h`, `schemas.dox`
   - usdShade: `materialBindingAPI.h`, `connectableAPI.h`
   - usdLux: `schema.usda`, `overview.dox`
   - `spec_usdpreviewsurface.rst` and the AOUSD core spec
   raw.githubusercontent.com serves `PixarAnimationStudios/OpenUSD` at tag `v26.05` to the cloud.
2. **Where the text is silent**, follow OpenUSD's own imaging, Hydra Storm. For UsdLux, follow
   `hdEmbree`, which `overview.dox` names as the reference implementation. For what Storm doesn't
   do, such as depth of field, follow hdPrman. Storm is no reference for several dome lights: it
   binds the last dome's texture but adds every dome's color. hdEmbree and Karma add every dome.
3. **Where none of them settles it**, ask the owner before building the choice. Don't pick a value
   because it looks reasonable.

Cite the clause in the module doc. `crates/orr_cook/tests/spec_usd.rs` holds the importer to USD one clause at a
time, and each row cites its text. A new clause gets a row there.

Karma (husk) is a second opinion on renders, not the spec. It ignores material bindings on prims
without `MaterialBindingAPI`, which USD itself still counts, so test scenes apply the API.

## The reader's limits

- openusd 0.9.0 reads `.usda`, `.usdc` and `.usdz` only, and can't register other file formats.
  A reference to a `.mtlx` file (usdMtlx) does not compose in orr_cook, though Karma reads it.
- Unauthored attributes take the fallbacks openusd-schemas declares. Don't hard-code a fallback the
  schema already gives.
- Any composition error fails the import. All payloads load, and variants come from
  `UsdSettings::variants`.

## Conventions that have gone wrong before

- **Units.** An unauthored `metersPerUnit` is 0.01, as USD's. Camera `focalLength` and apertures are
  in tenths of a scene unit. `open_pbr_surface` lengths with no unit are centimeters (OpenPBR), not
  scene units. UsdLux `normalize` divides by the world-space area, with `metersPerUnit` and the
  light's transform applied.
- **Axes.** Stage space turns into scene space (Y up, meters) through `upAxis` and
  `metersPerUnit`. A camera looks down its own −Z with +Y up, whatever `upAxis` says.
- **uv origin.** USD's `st` has its origin at the bottom left and the cook's is at the top left, so
  the importer flips v once. Check that a new uv path doesn't flip it twice or not at all.
- **Primvars.** Unauthored interpolation is `constant`. An empty primvar counts as unauthored. A
  missing element reads the reader's fallback. Read varying primvars at their own stride.
- **Integers** stay as stored (`read::integers`). An id past 2^53 doesn't survive an f64.
- **Transforms.** Compose in f64 and walk local chains. Don't invert world matrices. Shear, mirrors
  and flat axes are legal in mesh and instance placements, and a flat bind takes the
  pseudo-inverse. A camera whose transform skews, mirrors or collapses isn't cooked, and a dome
  that stretches or mirrors fails. A root prototype was once
  transformed twice, so check prototypes when changing placement.
- **Subdivision.** `subdivisionScheme`'s fallback is `catmullClark`, so a mesh that doesn't author
  `none` is a subdivision surface by spec. Test scenes author `none` so that they test what they
  mean to.
- **Bindings.** Materials resolve as `ComputeBoundMaterial` does for the `full` purpose, through
  direct and collection bindings, `bindMaterialAs` and `GeomSubset`s of family `materialBind`.
  A collection binding to a collection that isn't applied binds nothing and warns.
- **Purpose and visibility** resolve per Imageable prim, inherited down the tree.
- **Time.** Values are read at `UsdSettings::time`. Rate alignment is judged as USD judges it, on
  the samples ahead of a time that falls on one. An instancer whose array lengths disagree at a
  time places nothing then, with a warning.
- **Color.** Every color, whether a texture, a primvar, a light or a shader input, is in the space
  `UsdColorSpaceAPI` resolves for it, and the cook converts it to linear Rec.2020.
- **Unsupported input warns or fails**, as each module doc says, and is never read as something
  else. A drawn `Volume` prim warns. Unsupported light types, light filters and shader nodes fail
  the import. A bad `protoIndex` or a length mismatch empties the instancer at that time, and a
  non-finite value skips that instance, with warnings.

## Checking a change

- Behavior: add or change the `crates/orr_cook/tests/spec_usd.rs` row that cites the clause.
- Image: the render test scenes in orr_assets compare orr with Karma references. On a machine with
  Houdini 22.0.508, `usdrecord` renders Storm and `husk` renders Karma. Neither runs in the cloud.
