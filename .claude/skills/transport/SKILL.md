---
name: transport
description: Light transport correctness in orr: what reference mode promises and how it differs from real time, keeping light sampling, BSDF sampling and MIS on the same densities, counting each light once, radiance scales at refraction, caustic photons, media and subsurface walks, and how to show an estimator change is right (furnace, Karma regions, seeds). Use when editing crates/orr_lighting (path, light sampling, caustics, media, froxels, subsurface, world cache, environment), orr_atmosphere's coupling to lighting, or when a render disagrees with Karma or with reference mode.
---

# Light transport in orr

`crates/orr_lighting/src/lib.rs` describes the frame: the scene pass, then per view the media,
paths, media apply, guides and frosted glass. `view.rs` defines `ViewLighting` and
`ReferenceSettings`. Read them first.

## Two modes, one answer

- **Reference mode** is an accumulation reference. It has no world cache, no Russian roulette
  before 64 bounces, a full subsurface walk at every subsurface vertex, its own camera rays
  through a pinhole or thin lens, the environment at its exact radiance, and caustic photons
  gathered with a radius that shrinks every frame as in progressive photon mapping. It is
  consistent: it converges to the right image as frames accumulate. Anything that keeps it off the
  right image in the limit is a bug.
- **Real time** takes shortcuts such as the world cache, light tiles, feedback-driven selection,
  froxels, a share of pixels traced and capped walks. Those shortcuts may bias it, but it agrees
  with reference mode to within what they explain. A larger difference is a bug to find, not a
  tolerance to widen.
- A change to an estimator applies to both modes, or says why they differ. The two have drifted
  apart before, for example over the 1/ior² scale on thin segments.

## Estimators that must agree

- **Light sampling and BSDF rays.** A BSDF ray that hits an emitter reads the same density, from
  the same triangle as traced, as light sampling would give it, so MIS weighs the two exactly. An
  emissive entry that BSDF rays can't hit must be weighed the same way in both techniques.
- **Count each light once.** The environment, domes, the sky through an atmosphere, and the sky
  in froxels and in particle light past them are easy to add twice or not at all. Write down
  which technique owns each light at each vertex type.
- **Glass and caustics.** Shadow rays end at solid glass and at thin walls other than ideal
  windows. Light from any light but the environment that reaches diffuse surfaces through them
  arrives as caustic photons, and BSDF rays through such a chain keep only the rest of the
  vertex's light. With no photons (`ReferenceSettings::photons` or `CausticSettings::photons` 0),
  BSDF rays carry caustics instead. A change to which rays pass glass changes
  what the photons must carry.
- **Refraction** scales radiance by 1/eta² on non-adjoint paths, in both modes and on thin segments
  too.

## Rays

Origins, offsets and self-intersection are a numerics question: use the numerics skill. A clearance
that is too large shows up as light leaking at creases and contact shadows shifting. One that is
too small shows up as speckle at grazing angles.

## Showing a change is right

- **Furnace scenes**: a closed white furnace returns its radiance exactly. The render suite's
  furnace regions and openpbr_ref's harness check energy.
- **Karma regions**: the render suite compares region means with Karma references. Set thresholds
  from noise and from agreement on scenes that render correctly. Never loosen one to pass a
  failing scene. A scene that fails because of a real renderer bug stays failing, and the owner
  hears of it through a Linear bug. Karma itself loses energy on very rough surfaces (see the
  openpbr skill).
- **Seeds**: independent runs differ only by noise. Compare noise away from edges, since one jitter
  offset per frame shifts every pixel and correlates edge errors.
- `render_view` doesn't accumulate. A test that wants a converged image uses
  `orr_output::Accumulator` in a scene-referred hook, as the render suite does, and creates a view
  history before `Renderer::wait_paths`.
- An image-level bug gets an image-level regression test, such as the region where it showed, not
  a copy of the fixed formula.
