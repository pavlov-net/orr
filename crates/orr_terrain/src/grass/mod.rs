//! Fields of grass on orr: blades derived each frame with nothing stored per blade.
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
//! application writes, `Site`, for the ground's height and normal at a point, for what
//! grows there (`Cover`: how densely, how tall, which palette entry, how dry the ground is)
//! and for bounds on the ground's height and on the cover over a tile. Its interface is
//! `ISite` of `orr_terrain`'s Slang API:
//!
//! ```text
//! // my_shaders/grass/site.slang
//! module site;
//! import orr_terrain;
//!
//! public struct Site : ISite
//! {
//!     public static float height(uint64_t data, float2 xz) { /* ... */ }
//!     public static float2 height_span(uint64_t data, float2 lo, float2 hi) { /* ... */ }
//!     public static float3 normal(uint64_t data, float2 xz) { /* ... */ }
//!     public static Cover cover(uint64_t data, float2 xz) { /* ... */ }
//!     public static float most(uint64_t data, float2 lo, float2 hi) { /* ... */ }
//! }
//! ```
//!
//! `data` is [`FrameInput::site`], an address of the application's own block. Points are in
//! the field's space, m from [`Grass::origin`], so that block says where the origin lies in
//! whatever the site reads.
//!
//! The application's build script compiles the field's kernels over its site, and links
//! the blades' geometry and surface into orr's kernels over the same site. Both find the
//! site's folder under the name `orr_terrain_site`:
//!
//! ```ignore
//! let site = manifest.join("my_shaders/grass");
//! // The field's kernels: `blade_items`, `blade_draw` and `blade_casters`.
//! Build::new()?
//!     .dep("orr_terrain")
//!     .kernels_of("orr_terrain.grass")
//!     .include_as("orr_terrain_site", &site)
//!     .out_dir(out.join("grass"))
//!     .compile()?;
//! // orr's kernels with the blades linked, beside the application's other links.
//! Build::new()?
//!     .dep("orr_terrain")
//!     .include_as("orr_terrain_site", &site)
//!     .link(LinkPoint::Drawn, "grass", "orr_terrain.grass.blade_surface", "BladeGeometry")
//!     .link(LinkPoint::Surface, "grass", "orr_terrain.grass.blade_surface", "BladeSurface")
//!     .link(LinkPoint::Surface, "traced_grass", "orr_terrain.grass.blade_surface", "TracedBladeSurface")
//!     .out_dir(out.join("linked"))
//!     .compile()?;
//! ```
//!
//! The first build's generated `orr_shaders.rs` holds the modules for [`Kernels`], whose
//! [`Pipelines`] an application makes once and gives every field; the second's
//! `orr_kernels.rs` holds the ids for [`GrassDesc`]: `surface::GRASS`, `surface::TRACED_GRASS` and
//! `drawn::GRASS`. An application that shades blades its own way links its own surfaces in their
//! place: a blade's vertex word is its color and roughness there (`unpack_tone` of
//! `orr_terrain.grass.palette`), and its uv says where on the blade it lies (`BladePlace` of
//! `orr_terrain.grass.blades`).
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
//! # use orr::gpu::{GpuAddress, GpuPtr};
//! # use orr::{Frame, ViewHooks};
//! # use orr::scene::{OpaquePass, SceneId};
//! # use orr_terrain::gpu::Field;
//! # use orr_terrain::grass::{FrameInput, Grass, Sun, Wind};
//! # use orr_math::{DVec3, Mat4, Vec3};
//! # #[allow(clippy::too_many_arguments)]
//! # fn frame(
//! #     frame: &mut Frame<'_>,
//! #     scene: SceneId,
//! #     grass: &mut Grass,
//! #     eye: DVec3,
//! #     forward: Vec3,
//! #     clip_from_eye: Mat4,
//! #     time: f64,
//! #     site: &dyn Fn(DVec3) -> GpuAddress,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! // In the write phase: the site's block for the field's origin, then the field.
//! let input = FrameInput {
//!     frame: frame.id(),
//!     eye,
//!     forward,
//!     clip_from_eye,
//!     time,
//!     wind: Wind::default(),
//!     sun: Sun { direction: Vec3::new(0.3, 0.8, 0.5), over_sky: 4.0 },
//!     site: site(grass.origin(eye)),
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
//! quarter at `tuft_start`, each blade wider to cover for the ones dropped. Tiles past
//! `tuft_start` draw tufts of seven arms, each standing for several blades, thinning to
//! `tuft_far` per m^2 and shrinking from `height_fade` to none at `range`. A blade is a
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
//! Each frame passes the [`Wind`] and its clock. Blades sway along the wind in crests that
//! travel downwind, under gusts that swell and slacken across the field. A blade's motion
//! vectors come from deriving it again at last frame's clock. The clock is f64 and the
//! kernels get the sway's and the gusts' phases at the frame's time, so a long session
//! keeps the sway smooth.
//!
//! # Large worlds
//!
//! Every position the kernels hold is an f32 offset from the field's origin, a world point
//! on a 64 m grid near the eye. When the eye has moved 96 m from it, the origin steps to
//! the grid point nearest the eye, a whole number of tiles, so the tiles keep their place
//! in the world. Blades are derived, not stored, so a step moves nothing: the frame after
//! it derives every blade, and where it stood last frame, in the new space.
//!
//! The noises that clump the cover, lay dead patches and shape the gusts read a blade's
//! world position as f32, so they are exact to f32's step at the field's distance from the
//! world's zero. The sway's phase is kept in f64 on the CPU and handed to the kernels at
//! the origin.

mod clearing;
mod field;
mod palette;
mod settings;

pub use clearing::{
    Clearing, ClearingProfile, EDGE_NOISE_MAX, NO_HEIGHT_CAP, ProfileId, TILE_CLEARINGS, TILE_SIZE,
    tile_of,
};
pub use field::{Counts, FrameInput, Grass, GrassDesc, Kernels, Pipelines, Sun, Wind};
pub use palette::{PALETTE_CAPACITY, Palette};
pub use settings::{Capacity, GrassSettings, Look};
