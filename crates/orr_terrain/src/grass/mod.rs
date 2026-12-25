//! Fields of grass on orr: ready-made patches of blades around the eye.
//!
//! A [`Grass`] covers the ground about the eye with patches of real blades, copies of a few
//! that are cooked once. A hash of a place in the world picks which patch stands there and how
//! it is turned, so the same grass grows at a place whenever the eye comes by. The patches are
//! ordinary foliage to orr: every ray meets their blades, near or far, and the small ones switch to
//! their cooked far forms by their size on screen, as a tree does.
//!
//! The GPU chooses the patches anew each frame, fits each to the ground under it and leans it with
//! the wind; nothing is stored or rebuilt per blade, and nothing comes back to the CPU. Patches are
//! 2 m apart near the eye and twice as wide each time the distance doubles past
//! [`GrassSettings::near`]. Where the plane of one would leave the ground, or the cover breaks off
//! within it, smaller ones stand instead, down to 1 m apart. Where one size hands over to the next,
//! each stands with a share of its blades, so the grass is as thick there as elsewhere and no border
//! shows.
//!
//! # The site
//!
//! A field cannot see an application's ground. Its kernel and the blades' surface ask a Slang
//! type the application writes, `Site`, for the ground's height at a point, for what grows
//! there (`Cover`: how densely, how tall, which palette entry, how dry the ground is) and for
//! bounds on the cover's density over a square. Its interface is `ISite` of `orr_terrain`'s
//! Slang API:
//!
//! ```text
//! // my_shaders/grass/site.slang
//! module site;
//! import orr_terrain;
//!
//! public struct Site : ISite
//! {
//!     public static float height(uint64_t data, float2 xz) { /* ... */ }
//!     public static Cover cover(uint64_t data, float2 xz) { /* ... */ }
//!     public static float2 density_span(uint64_t data, float2 lo, float2 hi) { /* ... */ }
//! }
//! ```
//!
//! `data` is [`FrameInput::site`], an address of the application's own block. Points are in
//! the field's space, m from [`Grass::origin`], so that block says where the origin lies in
//! whatever the site reads.
//!
//! The application's build script compiles the field's kernel over its site, and links the
//! blades' surface into orr's kernels over the same site. Both find the site's folder under the
//! name `orr_terrain_site`:
//!
//! ```ignore
//! let site = manifest.join("my_shaders/grass");
//! // The field's kernels: `placement`.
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
//!     .link(LinkPoint::Surface, "grass", "orr_terrain.grass.blade_surface", "BladeSurface")
//!     .out_dir(out.join("linked"))
//!     .compile()?;
//! ```
//!
//! The first build's generated `orr_shaders.rs` holds the module for [`Kernels`], whose
//! [`Pipelines`] an application makes once and gives every field; the second's
//! `orr_kernels.rs` holds the id `surface::GRASS` that the patches are cooked with.
//!
//! # The patches
//!
//! With the feature `cook`, `patches` gives the assets of a field's patches as sources for a cook.
//! They cook in about the time a level takes to start, so an application can cook them into
//! memory as it starts, or ahead of time into an archive. It mounts them, waits until the
//! mount is ready and makes the [`Grass`] with it.
//!
//! # A frame
//!
//! ```no_run
//! # use orr::Frame;
//! # use orr::gpu::GpuAddress;
//! # use orr::scene::SceneId;
//! # use orr_terrain::grass::{FrameInput, Grass, Wind};
//! # use orr_math::DVec3;
//! # fn frame(
//! #     frame: &mut Frame<'_>,
//! #     scene: SceneId,
//! #     grass: &mut Grass,
//! #     eye: DVec3,
//! #     time: f64,
//! #     site: &dyn Fn(DVec3) -> GpuAddress,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! // In the write phase: the site's block for the field's origin, then the field.
//! let input = FrameInput {
//!     frame: frame.id(),
//!     eye,
//!     time,
//!     wind: Wind::default(),
//!     site: site(grass.origin(eye)),
//! };
//! let mut writer = frame.scene(scene)?;
//! let field = grass.write(&mut writer, &input)?;
//! // The blades' surface reads the field as the scene's surface data.
//! writer.set_surface_data(field.address());
//! drop(writer);
//!
//! // At the scene's turn in `update_scenes`: the patches' places.
//! frame.update_scenes(&mut |cx| grass.record(cx).expect("grass kernel"))?;
//! // ... `frame.render_view`, with nothing of the grass's own.
//! # Ok(())
//! # }
//! ```
//!
//! # What grows
//!
//! [`GrassSettings`] fixes the blades' size, the tufts they gather in and their number where the
//! cover is full, from the thinnest stands to the thickest. The site's cover thins them. Every
//! patch is cooked with several shares of its blades, and since patches overlap, a cover that
//! changes over a few meters thins the grass smoothly at no cost to the rays. Where it breaks off,
//! as at the edge of a path, the smallest patches stand, and near the eye rays test their blades
//! against it one by one, which costs more. Where there is none, no patch stands. So the tighter a
//! site's bounds, the faster its grass.
//!
//! Each blade takes a [`Palette`] entry by the cover's palette index, one of the two entries
//! around a fractional index, and varies around it: single dead blades, dead patches that spread
//! on dry ground, hue and value. A patch of blades stands as tall as the cover, the ground's
//! dryness and the dead patches at its center make it. Rewrite the table as the seasons turn
//! ([`Grass::set_palettes`]).
//!
//! A [`Clearing`] keeps grass off a disc of ground, such as around a trunk, and can cap
//! its height by direction through a [`ClearingProfile`], such as under a shrub's skirt.
//! The application hands each tile the clearings that reach it
//! ([`Grass::set_clearings`]).
//!
//! # Wind
//!
//! Each frame passes the [`Wind`] and its clock. Patches lean downwind, more and less as gusts
//! drift across the field. The kernel also gives orr each patch's lean in the last frame
//! written, which motion vectors come from. The clock is f64 and the CPU keeps how far the gusts
//! have drifted, so a long session keeps them smooth and a turn of the wind does not jump them.
//!
//! # Large worlds
//!
//! Every position the kernels hold is an f32 offset from the field's origin, a world point
//! on a 64 m grid near the eye. When the eye has moved 96 m from it, the origin steps to
//! the grid point nearest the eye, and the group of the patches' transforms moves with it.
//!
//! The noises that lay dead patches and make stands uneven read a world position as f32, so they
//! are exact to f32's step at the field's distance from the world's zero.

#[cfg(feature = "cook")]
mod blades;
mod clearing;
#[cfg(feature = "cook")]
mod cook;
mod field;
mod levels;
mod palette;
mod patches;
mod settings;

pub use clearing::{
    Clearing, ClearingProfile, EDGE_NOISE_MAX, NO_HEIGHT_CAP, ProfileId, TILE_CLEARINGS, TILE_SIZE,
    tile_of,
};
#[cfg(feature = "cook")]
pub use cook::patches;
pub use field::{FrameInput, Grass, GrassDesc, Kernels, Pipelines, Wind};
pub use palette::{PALETTE_CAPACITY, Palette};
pub use settings::{GrassSettings, Look, TUFT_MAX};
