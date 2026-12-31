---
name: transport
description: "Explains light transport correctness in orr: what reference mode promises and how real time may differ, keeping light sampling, BSDF sampling and MIS on the same densities, counting each light once, caustic photons and refraction scales, and how to show an estimator change is right (render test scenes and seeds). Use when editing crates/orr_lighting paths, light sampling, caustics, media, froxels, subsurface walks, the world cache or the environment, or when a render disagrees with its reference or with reference mode."
---

# Light transport in orr

`crates/orr_lighting/src/lib.rs` describes the frame: the scene pass, then per view the media,
paths, media apply, guides and frosted glass. `view.rs` defines `ViewLighting` and
`ReferenceSettings`. Read them first.

## Two modes, one answer

- **Reference mode** is an accumulation reference; `ReferenceSettings` lists how it differs from
  real time. It is consistent: it converges to the right image as frames accumulate. Anything
  that keeps it off the right image in the limit is a bug.
- **Real time** takes shortcuts such as the world cache, light tiles, feedback-driven selection,
  froxels, a share of pixels traced and capped walks. Those shortcuts may bias it, but it agrees
  with reference mode to within what they explain. A larger difference is a bug to find, not a
  tolerance to widen.
- A change to an estimator applies to both modes, or says why they differ.
- Real time splits a view path into all four of its wavelengths at its first ideal refraction by
  dispersive glass, and runs the other three in launches of their own (`PathSpectral.splits`,
  `CompanionList`): ray reconstruction does not average one wavelength's saturated color back to
  the right one. Reference mode accumulates, so its paths keep one hero wavelength there.

## Estimators that must agree

- **Light sampling and BSDF rays.** A BSDF ray that hits an emitter reads the same density, from
  the same triangle as traced, as light sampling would give it, so MIS weighs the two exactly. An
  emissive entry that BSDF rays can't hit must be weighed the same way in both techniques.
- **Count each light once.** The environment, domes, the sky through an atmosphere, and the sky
  in froxels and in particle light past them are easy to add twice or not at all. Write down
  which technique owns each light at each vertex type.
- **Glass and caustics.** `lib.rs` sets out which light reaches a surface through glass as caustic
  photons and which through BSDF rays, and the docs of `ReferenceSettings::photons` and
  `CausticSettings::photons` what changes with photons off. The two split the light with nothing
  left out and nothing counted twice. A change to which rays pass glass changes what the photons
  must carry.
- **Refraction** scales radiance by 1/eta² on non-adjoint paths, in both modes and on thin
  segments too.

## Rays

Origins, offsets and self-intersection are a numerics question: use the numerics skill. A
clearance that is too large shows as light leaking at creases and shifted contact shadows. One
that is too small shows as speckle at grazing angles.

## Showing a change is right

- **Render test scenes** compare with what their metadata names: a closed form, such as the
  radiance of a white furnace, or a third-party renderer, such as Blender's Cycles. Set thresholds
  from noise and from agreement on scenes that render correctly. Never loosen one to pass a
  failing scene. A scene that fails because of a real renderer bug stays failing, and gets a bug
  filed for the owner. A third-party renderer has errors of its own (see the openpbr skill).
- **Seeds**: independent runs differ only by noise. Compare noise away from edges, since one jitter
  offset per frame shifts every pixel and correlates edge errors.
- `render_view` doesn't accumulate. A test that wants a converged image uses
  `orr_output::Accumulator`: after the view, as the render suite does, or in a scene-referred hook.
- An image-level bug gets an image-level regression test, such as the region where it showed, not
  a copy of the fixed formula.
