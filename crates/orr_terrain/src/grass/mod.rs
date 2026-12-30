//! Fields of grass on orr: blades derived each frame, with nothing stored of one but what the ground
//! under it is like.
//!
//! A [`Grass`] is a window of 8 m tiles around the eye on a lattice fixed in the world. Every
//! blade is a function of its tile's place on that lattice and its index in the tile, so the
//! same grass grows at a place whenever the eye comes by. A task and mesh pipeline derives
//! the blades and draws them from the view's opaque hook; the material resolve derives a
//! pixel's blade again through a geometry linked into orr's kernels; and the field's
//! producer entry holds only what rays trace: the drawn blades near the eye and fewer, wider
//! one-triangle chords past that.
//!
//! # The site
//!
//! A field cannot see an application's ground. Its kernels ask a Slang type the
//! application writes, its site, for the ground's height and normal at a point, for what
//! grows there (`Cover`: how densely, how tall, which palette entry, how dry the ground is)
//! and for bounds on the ground's height and on the cover over a tile. Its interface is
//! `ISite` of `orr_terrain`'s Slang API:
//!
//! ```text
//! // my_shaders/meadow.slang
//! module meadow;
//! import orr_terrain;
//!
//! public struct Meadow : ISite
//! {
//!     static float height(uint64_t data, float2 xz) { /* ... */ }
//!     static float2 height_span(uint64_t data, float2 lo, float2 hi) { /* ... */ }
//!     static float3 normal(uint64_t data, float2 xz) { /* ... */ }
//!     static Cover cover(uint64_t data, float2 xz) { /* ... */ }
//!     static float most(uint64_t data, float2 lo, float2 hi) { /* ... */ }
//! }
//! ```
//!
//! `data` is [`FrameInput::site`], a record of the application's own, whose Rust type names the
//! site that reads it ([`SiteData`]). Points are in the field's space, m from [`Grass::origin`], so
//! that record says where the origin lies in whatever the site reads.
//!
//! The field keeps the height and the cover under the blades it draws from frame to frame, for up to
//! [`GrassSettings::kept_blades`] of them, and asks the site only for those that come into view and for the blades rays trace. When
//! the ground or its cover changes, change [`FrameInput::site_version`] with it, or the blades
//! in view stay as they were.
//!
//! The application's build script links the site beside the blades' geometry and surfaces:
//!
//! ```ignore
//! let blades = "orr_terrain.grass.blade_surface";
//! Build::new()
//!     .dep("orr_terrain")
//!     .include("my_shaders")
//!     .link(LinkPoint::Site, "meadow", "meadow", "Meadow")
//!     .link(LinkPoint::Drawn, "grass", blades, "BladeGeometry")
//!     .link(LinkPoint::Surface, "grass", blades, "BladeSurface")
//!     .link(LinkPoint::Surface, "traced_grass", blades, "TracedBladeSurface")
//!     .out_dir("linked")
//!     .compile()?;
//! ```
//!
//! The generated `orr_kernels.rs` holds the `KERNELS` for the renderer's
//! [`RendererDesc`](orr::scene::RendererDesc), the field's own among them, and the ids for
//! [`GrassDesc`]: `surface::GRASS`, `surface::TRACED_GRASS` and `drawn::GRASS`. An application that
//! shades blades its own way links its own surfaces in their place: a blade's vertex word is its
//! color and roughness there (`unpack_tone` of `orr_terrain.grass.palette`), and its uv says where
//! on the blade it lies (`BladePlace` of `orr_terrain.grass.blades`).
//!
//! # The ground
//!
//! A field draws fewer blades with distance and none past [`GrassSettings::range`]. The ground
//! carries the rest: `cover_with_grass` gives it the look that the blades standing there have
//! from afar, under the frame's [`Sun`] and the sky, by as much as they hide it. An application
//! links a surface for its ground that calls it last:
//!
//! ```text
//! // my_shaders/ground.slang
//! module ground;
//! import orr_scene;
//! import orr_terrain.grass.stands;
//!
//! public struct GroundSurface : ISurface
//! {
//!     public override static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
//!     {
//!         cover_with_grass((Field*)i.data, i, s);
//!     }
//! }
//! ```
//!
//! # A frame
//!
//! ```no_run
//! # use orr::gpu::GpuPtr;
//! # use orr::{Frame, ViewHooks};
//! # use orr::scene::{OpaquePass, SceneId};
//! # use orr_terrain::gpu::Field;
//! # use orr_terrain::grass::{FrameInput, Grass, SiteData, Sun};
//! # use orr_math::{DVec3, Mat4, Vec3};
//! # #[allow(clippy::too_many_arguments)]
//! # fn frame<Meadow: SiteData>(
//! #     frame: &mut Frame<'_>,
//! #     scene: SceneId,
//! #     grass: &mut Grass,
//! #     eye: DVec3,
//! #     forward: Vec3,
//! #     clip_from_eye: Mat4,
//! #     site: &dyn Fn(DVec3) -> GpuPtr<Meadow>,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! // In the write phase: the site's record for the field's origin, then the field.
//! let input = FrameInput {
//!     frame: frame.id(),
//!     eye,
//!     forward,
//!     clip_from_eye,
//!     sun: Sun { direction: Vec3::new(0.3, 0.8, 0.5), over_sky: 4.0 },
//!     site: site(grass.origin(eye)),
//!     // Another number once the meadow itself has changed.
//!     site_version: 0,
//! };
//! let field: GpuPtr<Field> =
//!     grass.write(&mut frame.materials(), &mut frame.scene(scene)?, &input)?;
//! // The ground above reads the field as the data of the scene's surfaces.
//! frame.scene(scene)?.set_surface_data(field.address());
//!
//! // At the scene's turn in `update_scenes`: the frame's lists and what rays trace.
//! frame.update_scenes(&mut |cx| grass.record(cx).expect("grass kernels"))?;
//!
//! // In the view's opaque hook: the blades.
//! let pipeline = frame.mesh_pipeline(grass.pipeline());
//! let mut blades = |pass: &mut OpaquePass<'_, '_>| {
//!     grass.draw(pass, pipeline).expect("grass draw");
//! };
//! let hooks = ViewHooks { opaque: Some(&mut blades), ..ViewHooks::default() };
//! // ... `frame.render_view` with `hooks`.
//! # drop(hooks);
//! # Ok(())
//! # }
//! ```
//!
//! A field serves one view a frame: the one whose eye and frustum [`FrameInput`] gives.
//!
//! # What grows
//!
//! [`GrassSettings`] fixes the blades' size, their number where the cover is full and the
//! distance bands: every candidate is drawn out to `full`, then a share falling linearly to a
//! quarter at `tuft_start`, each blade wider to cover for the ones dropped. From there to
//! `tuft_full` tufts of seven arms, each standing for several blades, take the blades' place one by
//! one, thinning to `tuft_far` per m^2 and shrinking from `height_fade` to none at `range`. A blade is a
//! tapered ribbon along an arc that its yaw leans and bends. Near blades shade by their own
//! rounded normals and let light through; those that rays no longer trace, and tufts, take the
//! look of the whole stand about them, as the ground past them does. A field grown to a leaf area
//! divides it by [`GrassSettings::mean_blade_area`] for its density.
//!
//! Blades gather in tufts, by [`GrassSettings::tuftedness`], whose blades are alike in height and
//! tint by [`GrassSettings::tuft_likeness`].
//!
//! The site's cover thins the candidates: a blade stands where the cover's density beats
//! its own threshold, which follows clumps of [`Look::clump_size`] by
//! [`Look::clumpiness`]. Each blade takes a [`Palette`] entry by the cover's palette index,
//! one of the two entries around a fractional index, and varies around it: single dead
//! blades and dead patches that spread on dry ground, hue and value jitter, height, and how far
//! its tip has dried.
//! Rewrite the table as the seasons turn ([`Grass::set_palettes`]).
//!
//! A [`Clearing`] keeps grass off a disc of ground, such as around a trunk, and can cap
//! blade height by direction through a [`ClearingProfile`], such as under a shrub's skirt.
//! The application hands each tile the clearings that reach it
//! ([`Grass::set_clearings`]).
//!
//! # Wind
//!
//! Blades lean and swing in the wind over the scene
//! ([`SceneWriter::set_wind`](orr::scene::SceneWriter::set_wind)), by [`Look::sway`] and
//! [`Look::stiffness`], and its gusts cross the field as waves. A blade's motion vectors come from
//! deriving it again as it swayed in the last frame.
//!
//! # Large worlds
//!
//! Every position the kernels hold is an f32 offset from the field's origin, a world point
//! on a 64 m grid near the eye. When the eye has moved 96 m from it, the origin steps to
//! the grid point nearest the eye, a whole number of tiles, so the tiles keep their place
//! in the world. A step moves no blade: the frame after it derives every one, and where it stood
//! last frame, in the new space, and asks the site about them all again.
//!
//! The noises that clump the cover and lay dead patches read a blade's world position as f32, so
//! they are exact to f32's step at the field's distance from the world's zero.

mod clearing;
mod field;
mod palette;
mod roots;
mod settings;

pub use clearing::{
    Clearing, ClearingProfile, EDGE_NOISE_MAX, NO_HEIGHT_CAP, ProfileId, TILE_CLEARINGS, TILE_SIZE,
    tile_of,
};
pub use field::{Counts, FrameInput, Grass, GrassDesc, Pipelines, SiteData, Sun};
pub use palette::{PALETTE_CAPACITY, Palette};
pub use settings::{Capacity, GrassSettings, Look};
