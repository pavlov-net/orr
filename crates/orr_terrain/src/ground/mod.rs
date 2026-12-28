//! The ground on orr: an application's land under its own materials, from the stones at the eye's
//! feet to the mountains.
//!
//! A [`Ground`] is one surface about the eye. The GPU lays flat patches over the land, twice as wide
//! each time the distance doubles, and orr's tessellator dices them as finely as the screen asks and
//! moves them onto the land's surface and by the relief of what lies there. Every view and every ray
//! meets the same triangles, so stones cast shadows and light bounces off the slopes that are seen.
//! Nothing is cooked: a land that changes shows at once, and as finely as it now needs within as many
//! frames as the ground has distances.
//!
//! The crate holds no textures and decides nothing about what lies where. The application gives
//! both: its materials as [`Layer`]s, and a Slang type that says how high the land is at a point and
//! which layers lie there.
//!
//! # What makes the layers one ground
//!
//! - **No repeat shows.** Each layer's textures are shifted and turned anew every
//!   [`Layer::patch`] m over a hex lattice that stays exact anywhere in the world.
//! - **Cliffs keep their textures' size.** Where the ground is steep a layer is seen from the side,
//!   along whichever of the world's axes it faces most, with what is up in its textures up.
//! - **Bedrock breaks into blocks.** A layer with [`Beds`] stands in ledges and cracks along beds
//!   that run through the whole land, and what lies on level ground lies on the ledges too. Pieces of
//!   it lie as [`Stones`] in the layers under it.
//! - **Heights decide what shows.** Where layers, turns or sides meet, the higher of them stands
//!   out, as stones do out of the soil between them, rather than one fading into the other.
//!   Geometry and shading decide by the same heights, so a stone's color ends where the stone does.
//! - **Each hit reads one material.** Of what might show at a point one is picked, by chance where
//!   they are about as high, so a hit costs the standard surface once however many layers, turns
//!   and sides meet there, and every feature of the application's materials works.
//! - **Borders are ragged and colors vary**, by as much as each layer says, at scales from a hand to
//!   a field, each gone where it would be finer than a pixel.
//! - **It gets wet.** Damp ground is darker and smoother, and water stands in the hollows of its
//!   relief.
//!
//! # The land
//!
//! The ground's kernels, its surface and its displacement ask a Slang type the application writes
//! about its land. Its interface is `ILand` of `orr_terrain`'s Slang API:
//!
//! ```text
//! // my_shaders/hills.slang
//! module hills;
//! import orr_terrain;
//!
//! public struct Hills : ILand
//! {
//!     static LandHeight height(uint64_t data, float2 xz, float step) { /* ... */ }
//!     static LandCover cover(uint64_t data, LandPoint p) { /* ... */ }
//! }
//! ```
//!
//! `data` is [`FrameInput::land`], a record of the application's own, whose Rust type names the
//! land that reads it ([`LandData`]). Points are in the ground's space, m from [`Ground::origin`],
//! so that record says where the origin lies in whatever the land reads. A land gives at most four
//! layers at a point. It reads its maps no finer than the step it is given, and says nothing of the
//! layers' own relief. A land whose heights lie in a grid keeps them in a [`HeightMap`] and reads
//! them with `height_surface`; [`HeightGrid::surface`] is the same surface on the CPU, for what is
//! to stand on it. A land too large for one holds the tiles its views need in [`HeightTiles`].
//!
//! The land's points are the world's own, or with a [`Chart`](crate::Chart) of a planet's sphere in
//! [`GroundDesc::chart`] those of the chart, whose third is the height over the sphere: the ground then
//! curves with the planet, and an [`ocean`](crate::ocean) of the same chart with it. Fields of grass
//! stay flat, so they take the default chart's lands alone.
//!
//! The ground leaves out the patches of squares where `ILand.present` says there is no land, as where a
//! mesh of its own stands in a hole. Far patches are wide, so holes line up with them best where their
//! sides lie on multiples of a large power of two in m.
//!
//! The application's build script links the land beside the ground's surface and displacement:
//!
//! ```ignore
//! Build::new()
//!     .dep("orr_terrain")
//!     .include("my_shaders")
//!     .link(LinkPoint::Land, "hills", "hills", "Hills")
//!     .link(LinkPoint::Surface, "ground", "orr_terrain.ground.ground_surface", "GroundSurface")
//!     .link(LinkPoint::Displacement, "ground", "orr_terrain.ground.ground_height", "GroundHeight")
//!     .out_dir("linked")
//!     .compile()?;
//! ```
//!
//! The generated `orr_kernels.rs` holds the `KERNELS` for the renderer's
//! [`RendererDesc`](orr::scene::RendererDesc), the ground's own among them, and the ids
//! `surface::GROUND` and `displacement::GROUND` for [`GroundDesc`].
//!
//! # Grass on it
//!
//! A field of [`grass`](crate::grass) that grows on the ground hands it over in
//! [`FrameInput::grass`], and the application links `GrownGroundSurface` of
//! `orr_terrain.ground.grown_surface` in place of `GroundSurface`: where the field draws no blades,
//! the ground takes on the look they have from there. The field's site tells of the same land, and
//! its `cover` is `ground_grass` of `orr_terrain.ground.layers`, asked of the ground at
//! [`Ground::address`]: what the land has growing there, but for where stones lie and bedrock
//! shows.
//!
//! # A frame
//!
//! ```no_run
//! # use orr::Frame;
//! # use orr::gpu::GpuPtr;
//! # use orr::scene::SceneId;
//! # use orr_terrain::ground::{FrameInput, Ground, LandData};
//! # use orr_math::DVec3;
//! # fn frame<Hills: LandData>(
//! #     frame: &mut Frame<'_>,
//! #     scene: SceneId,
//! #     ground: &mut Ground,
//! #     eye: DVec3,
//! #     land: &dyn Fn(DVec3) -> GpuPtr<Hills>,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! // In the write phase: the land's record for the ground's origin, then the ground.
//! let input = FrameInput {
//!     frame: frame.id(),
//!     eye,
//!     land: land(ground.origin(eye)),
//!     grass: None,
//! };
//! ground.write(&mut frame.materials(), &mut frame.scene(scene)?, &input)?;
//!
//! // At the scene's turn in `update_scenes`: how finely the ground needs dicing, and its patches.
//! frame.update_scenes(&mut |cx| ground.record(cx).expect("ground kernel"))?;
//! // ... `frame.render_view`, with nothing of the ground's own.
//! # Ok(())
//! # }
//! ```

mod height_map;
mod height_tiles;
mod host;
mod relief;
mod rings;

pub use height_map::{HeightGrid, HeightMap};
pub use height_tiles::HeightTiles;
pub use host::{
    Beds, FrameInput, Ground, GroundDesc, GroundSettings, LandData, Layer, Pipelines, Stones,
};
pub use relief::Relief;
