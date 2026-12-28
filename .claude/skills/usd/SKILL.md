---
name: usd
description: "Explains how orr imports USD and how to settle what a USD value should cook to: which OpenUSD texts to cite, which renderer to follow where they are silent, the openusd reader's limits, and the units, axes, primvar, binding and transform conventions that are easy to get wrong. Use when editing crates/orr_cook/src/usd or its tests (spec_usd.rs, usd_import.rs), USD-facing parts of shading.rs or materialx.rs, or a .usda test scene."
---

# USD in orr

orr_cook reads USD through the `openusd` and `openusd-schemas` crates and cooks what the composed
stage says. The module docs in `crates/orr_cook/src/usd/` (`mod.rs`, `mesh.rs`, `curves.rs`,
`scalp.rs`, `splats.rs`, `shade.rs`, `skel.rs`, `lux.rs`, `camera.rs`, `physics.rs`) are the map of
what is read and how. Read the one you touch before changing it, and keep it true.

## Where the answer comes from

1. **The spec text** of the current OpenUSD release. The schemas live in
   `pxr/usd/<lib>/schema.usda`, the rules in each library's headers and `.dox` files:
   - usdGeom: `xformOp.h`, `xformable.h`, `mesh.h`, `primvar.h`, `pointBased.h`,
     `pointInstancer.h`, `overview.dox`
   - usdVol: `schema.usda`, for Gaussian splats
   - usdSkel: `bindingAPI.h`, `cache.h`, `schemas.dox`
   - usdShade: `materialBindingAPI.h`, `connectableAPI.h`
   - usdLux: `schema.usda`, `overview.dox`
   - usdPhysics: `schema.usda`, `overview.dox`
   - `spec_usdpreviewsurface.rst` and the AOUSD core spec
2. **Where the text is silent**, follow OpenUSD's own imaging, Hydra Storm. For UsdLux, follow
   `hdEmbree`, which `overview.dox` names as the reference implementation. For what Storm doesn't
   do, such as depth of field, follow hdPrman. Storm is no reference for several dome lights: it
   binds the last dome's texture but adds every dome's color. hdEmbree and Karma add every dome.
   For UsdPhysics, follow the parser that comes with it (`parseUtils.cpp`) and
   `UsdPhysicsRigidBodyAPI::ComputeMassProperties`.
   Displacement is the exception the owner chose: Storm reads it as a world length, while Cycles,
   Karma, RenderMan and Blender scale it with the object, and orr follows them.
3. **Where none of them settles it**, ask the owner before building the choice. Don't pick a value
   because it looks reasonable.

Cite the clause in the module doc. `crates/orr_cook/tests/cook/spec_usd.rs` holds the importer to
USD one clause at a time, each row citing its text. A new clause gets a row there.

Karma (husk) is a second opinion on renders, not the spec. It ignores material bindings on prims
without `MaterialBindingAPI`, which USD itself still counts, so test scenes apply the API.

## The reader's limits

- The pinned openusd reads `.usda`, `.usdc` and `.usdz` only, and can't register other file formats.
  A reference to a `.mtlx` file (usdMtlx) does not compose in orr_cook, though Karma reads it.
- Unauthored attributes take the fallbacks openusd-schemas declares. Don't hard-code a fallback the
  schema already gives.
- Any composition error fails the import. All payloads load, and variants come from
  `UsdSettings::variants`.

## Conventions that are easy to get wrong

- **Units.** An unauthored `metersPerUnit` is 0.01, as USD's. Camera `focalLength` and apertures are
  in tenths of a scene unit. `open_pbr_surface` lengths with no unit are centimeters (OpenPBR), not
  scene units. UsdLux `normalize` divides by the world-space area, with `metersPerUnit` and the
  light's transform applied.
- **Displacement.** UsdPreviewSurface and MaterialX heights are lengths of the mesh prim's own
  space, in stage units, so they scale with every transform above the mesh. Where the cook bakes a
  transform into a mesh's vertices, the mesh's section, or a cage's, carries it as its frame
  (`orr_pack::mesh::Frame`) and the material keeps the heights as stated.
- **Axes.** Stage space turns into scene space (Y up, meters) through `upAxis` and
  `metersPerUnit`. A camera looks down its own −Z with +Y up, whatever `upAxis` says.
- **uv origin.** USD's `st` has its origin at the bottom left and the cook's is at the top left, so
  the importer flips v once. Check that a new uv path doesn't flip it twice or not at all.
- **Primvars.** Unauthored interpolation is `constant`. An empty primvar counts as unauthored. A
  missing element reads the reader's fallback. Read varying primvars at their own stride.
- **Integers** stay as stored (`read::integers`). An id past 2^53 doesn't survive an f64.
- **Transforms.** Compose in f64 and walk local chains. Don't invert world matrices. Shear, mirrors
  and flat axes are legal in mesh and instance placements, and a flat bind takes the
  pseudo-inverse. `camera.rs` and `lux.rs` say what happens to a camera or dome transform the
  cook can't honor: the camera is skipped with a warning, the dome fails the import.
- **Subdivision.** `subdivisionScheme`'s fallback is `catmullClark`, so a mesh that doesn't author
  `none` is a subdivision surface by spec. Test scenes author `none` so that they test what they
  mean to.
- **Bindings.** Materials resolve as `ComputeBoundMaterial` does for the `full` purpose, through
  direct and collection bindings, `bindMaterialAs` and `GeomSubset`s of family `materialBind`.
  A collection binding to a collection that isn't applied binds nothing and warns.
- **Purpose and visibility** resolve per Imageable prim, inherited down the tree.
- **Time.** Values are read at `UsdSettings::time`, and time samples follow USD's own rules, as
  `mod.rs` describes.
- **Color.** Every color is in the space `UsdColorSpaceAPI` resolves for it. Convert it where the
  color skill says, not in new code.
- **Unsupported input warns or fails** and is never read as something else. Each module doc
  lists what it warns about and what fails the import; keep that list true.

## Checking a change

- Behavior: add or change the `crates/orr_cook/tests/cook/spec_usd.rs` row that cites the clause.
- Image: the render test scenes in orr_assets compare with the reference each one names. On a
  machine with Houdini, `usdrecord` renders Storm and `husk` renders Karma. Neither runs in the
  cloud.
