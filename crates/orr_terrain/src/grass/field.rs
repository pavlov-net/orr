//! The field: its lists and per-frame blocks, and the frame's three steps.

use std::f64::consts::TAU;

use orr::gpu::{
    Allocation, CommandList, DEFAULT_SITE, Device, GpuPtr, Hazards, LinkPoint, MemoryKind,
    MeshPipeline, SpecData, Stages, check_data,
};
use orr::pack::material::{Material, slot};
use orr::scene::{
    BoundTexture, ClusterTopology, InstanceFlags, MaterialGpu, MaterialId, MaterialWriter,
    MeshPipelineId, MeshStages, OpaquePass, PipelineId, ProducerDesc, ProducerId, ProducerUpdate,
    SceneCompute, SceneId, SceneRoot,
};
use orr::{Renderer, SceneWriter};
use orr_math::{DVec2, DVec3, IVec2, Mat4, Vec2, Vec3, Vec3Swizzles};

use super::clearing::{
    Clearing, ClearingProfile, Clearings, FrameUpload, ProfileId, Tables, Window,
};
use super::palette::{PALETTE_CAPACITY, Palette};
use super::settings::{Capacity, GrassSettings, Look, TILE, Traced, capacity};
use crate::gpu::{DrawTile, Field, FieldWind, PaletteEntry};
use crate::shaders::grass::blades::{CASTER_SLICE_CHORD, CASTER_SLICE_EXACT, FULL_STEPS};
use crate::shaders::grass::{blade_casters, blade_draw, blade_items, blades};
use crate::shaders::orr_scene::visibility::GRID_X;
use crate::space::{Space, origin};
use crate::{Error, Result};

/// `Field.counts`.
const FIELD_COUNTS: usize = blades::FIELD_COUNTS as usize;
/// How far from the world's zero, in m along an axis, the eye may be: the lattice names its
/// tiles in i32, and the window reaches past the eye's.
const LATTICE_REACH: f64 = (1_u64 << 30) as f64 * TILE as f64;
/// Radians per s of the wind's gusts.
const GUST_RATE: f64 = 0.25;

/// The pipelines of the field's kernels. A renderer keeps every pipeline it makes, so an
/// application makes these once and gives them to every field it makes.
#[derive(Clone, Copy, Debug)]
pub struct Pipelines {
    clear: PipelineId,
    list: PipelineId,
    size: PipelineId,
    casters: PipelineId,
    draw: MeshPipelineId,
    /// The site they are linked with.
    site: &'static str,
}

impl Pipelines {
    /// The pipelines on `renderer`, over the site that its kernels
    /// ([`RendererDesc::kernels`](orr::scene::RendererDesc::kernels)) have linked, or level ground
    /// grown all over where they have none.
    pub fn new(renderer: &mut Renderer) -> Result<Self> {
        let draw = renderer.mesh_pipeline(
            &blade_draw::MODULE,
            &MeshStages {
                task: Some("task"),
                pixel: Some("pixel"),
                ..MeshStages::new("mesh")
            },
        )?;
        let mut compute =
            |module, entry| renderer.compute_pipeline(module, entry, SpecData::default());
        Ok(Self {
            clear: compute(&blade_items::MODULE, "clear")?,
            list: compute(&blade_items::MODULE, "tiles")?,
            size: compute(&blade_items::MODULE, "args")?,
            casters: compute(&blade_casters::MODULE, "main")?,
            draw,
            site: renderer.kernels().site,
        })
    }
}

/// A record that a linked site reads; `TYPE` is the Slang type that reads it.
pub trait SiteData: 'static {
    /// The Slang type's name.
    const TYPE: &'static str;
    /// `TYPE` is safe on a null pointer, as it reads no data or checks for null, so
    /// [`FrameInput::site`] may be one.
    const NULL_SAFE: bool = false;
}

/// Level ground, which a field grows on where the kernels link no site, reads no record.
impl SiteData for () {
    const TYPE: &'static str = DEFAULT_SITE;
    const NULL_SAFE: bool = true;
}

/// What a field is made with.
#[derive(Clone, Copy)]
pub struct GrassDesc {
    /// The scene the field grows in.
    pub scene: SceneId,
    /// The scene's producer the field is, which no other of the application's is.
    pub producer: ProducerId,
    /// The id `BladeSurface` is linked under, which shades the blades the eye sees.
    pub surface: u8,
    /// The id `TracedBladeSurface` is linked under, which shades those that rays meet, or `None` for
    /// them to look as they do to the eye. A reference view's camera rays find the blades, and the
    /// light that passes through them shows only so.
    pub traced_surface: Option<u8>,
    /// The id `BladeGeometry` is linked under as a drawn geometry.
    pub drawn: u8,
    /// The pipelines of the field's kernels.
    pub pipelines: Pipelines,
    /// What the field draws and traces.
    pub settings: GrassSettings,
    /// The renderer's frames in flight.
    pub frames_in_flight: u32,
    /// Floats the clearing profile table holds: the profiles registered at once times two
    /// more than the samples of the largest.
    pub profile_capacity: u32,
}

/// What a frame's field takes from the application, whose site reads an `S`.
#[derive(Clone, Copy, Debug)]
pub struct FrameInput<S: 'static> {
    /// orr's id of the frame (`Frame::id`).
    pub frame: u64,
    /// The eye the field thins by and is culled for, in the world.
    pub eye: DVec3,
    /// The view's direction.
    pub forward: Vec3,
    /// The view's clip space from the world about the eye: its projection times its
    /// rotation, with reverse Z, and no translation.
    pub clip_from_eye: Mat4,
    /// The wind's clock in seconds. Hold it to still the grass.
    pub time: f64,
    /// The wind over the field this frame.
    pub wind: Wind,
    /// The sun that lights grass too far off for rays to trace.
    pub sun: Sun,
    /// What every call of the site gets as its data.
    pub site: GpuPtr<S>,
}

/// The sun as grass that rays don't trace is shaded by: blades past the cast range, and the ground
/// where it carries those the field leaves undrawn.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sun {
    /// The unit direction to the sun; zero for no sun.
    pub direction: Vec3,
    /// The sun's beam illuminance over the sky's on level ground.
    pub over_sky: f32,
}

/// The wind over the field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wind {
    /// Where the wind blows to, on the ground plane (x, z); its length does not count.
    pub direction: Vec2,
    /// A factor on [`Look::sway`]; 0 stills the grass.
    pub speed: f32,
    /// How much slow gusts swell and slacken the sway, 0 to 1.
    pub gustiness: f32,
    /// Radians of sway phase per m along the wind: crests of sway travel downwind this close
    /// together. 0 sways the whole field in step.
    pub crest_wavenumber: f32,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            direction: Vec2::X,
            speed: 1.0,
            gustiness: 0.5,
            crest_wavenumber: 0.3,
        }
    }
}

/// What a completed frame listed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Draw items the frame asked for; past [`Capacity::items`] the rest were not drawn.
    pub items: u32,
    /// Caster items the frame asked for; past [`Capacity::caster_items`] the rest were not
    /// traced.
    pub caster_items: u32,
    /// Blades the first of the raster's passes drew: all of them but those behind what the
    /// frame before drew, which the second pass draws.
    pub blades: u32,
}

/// The sway of a field's blades in the last frame written, which the next one's motion vectors are
/// from.
#[derive(Clone, Copy)]
struct Sway {
    /// The wind's clock.
    time: f64,
    /// Radians at `origin`.
    phase: f64,
    origin: DVec3,
    /// Radians the phase falls by per m, in x and z.
    crest: DVec2,
    /// How far a tip slides at the most, in x and z, over its blade's height.
    slide: Vec2,
    gust: f32,
}

impl Sway {
    /// The sway of `wind` under `look` at `time`, given at `origin`. At `eye` the phase runs on from
    /// `was` whatever of the wind has changed, so a turn of the wind far from the world's zero does
    /// not jump it; under an unchanged wind that holds at every point, wherever the origin goes.
    fn new(
        was: Option<&Self>,
        time: f64,
        wind: &Wind,
        look: &Look,
        eye: DVec3,
        origin: DVec3,
    ) -> Self {
        let along = wind.direction.normalize_or_zero();
        let mut next = Self {
            time,
            phase: 0.0,
            origin,
            crest: along.as_dvec2() * f64::from(wind.crest_wavenumber),
            slide: along * (look.sway * wind.speed).max(0.0),
            gust: wind.gustiness.clamp(0.0, 1.0),
        };
        if let Some(was) = was {
            let turned = (time - was.time) * TAU / f64::from(look.sway_period);
            next.phase = was.at(eye) + turned - next.at(eye);
        }
        next
    }

    /// The phase at the world point `at`.
    fn at(&self, at: DVec3) -> f64 {
        self.phase - (at - self.origin).xz().dot(self.crest)
    }

    /// What the kernels read, in a space about `origin`.
    fn wind(&self, origin: DVec3) -> FieldWind {
        FieldWind {
            slide: self.slide.to_array(),
            crest: self.crest.as_vec2().to_array(),
            phase: self.at(origin).rem_euclid(TAU) as f32,
            gust: self.gust,
            gust_phase: (self.time * GUST_RATE).rem_euclid(TAU) as f32,
        }
    }
}

/// The field's place in its scene.
#[derive(Clone, Copy)]
struct Placed {
    space: Space,
    /// By `MATERIAL_TRACED` and `MATERIAL_DRAWN`.
    materials: [MaterialId; 2],
}

/// A field of grass around the eye in one scene.
///
/// Each frame the scene is updated, call [`write`](Self::write) in the frame's write phase,
/// [`record`](Self::record) at the scene's turn in `update_scenes`, and [`draw`](Self::draw)
/// from the view's opaque hook. Drop the field once the frames that used it have completed, after
/// [`remove`](Self::remove).
pub struct Grass {
    desc: GrassDesc,
    /// How the field moves and thins; read by each [`write`](Self::write).
    pub look: Look,
    traced: Traced,
    capacity: Capacity,
    pipelines: Pipelines,
    /// Tiles the window reaches to each side of the eye's.
    half: u32,
    items: Allocation<u32>,
    rejected: Allocation<u32>,
    draw_tiles: Allocation<DrawTile>,
    caster_items: Allocation<u32>,
    counts: Allocation<u32>,
    args: Allocation<u32>,
    tile_ranks: Allocation<u32>,
    /// One per frame in flight and one more, and as many palette tables.
    fields: Allocation<Field>,
    tables: Allocation<[PaletteEntry; PALETTE_CAPACITY]>,
    readback: Allocation<[u32; FIELD_COUNTS]>,
    topologies: Vec<(u32, Vec<[u8; 3]>)>,
    palettes: Vec<Palette>,
    clearings: Clearings,
    clearing_tables: Tables,
    placed: Option<Placed>,
    sway: Option<Sway>,
    /// The frame `write` prepared, until `record` has recorded it.
    written: Option<GpuPtr<Field>>,
    /// The scene's root and the field as of the last frame recorded, for `draw`.
    recorded: Option<(GpuPtr<SceneRoot>, GpuPtr<Field>)>,
}

/// The vertices of triangle `t` of a ribbon of `steps` pieces (`ribbon_triangle`).
fn ribbon_triangle(t: u32, steps: u32) -> [u32; 3] {
    let j = t & !1;
    match t & 1 {
        1 => [j, j + 3, j + 2],
        _ if t == 2 * steps - 2 => [j, j + 1, j + 2],
        _ => [j, j + 1, j + 3],
    }
}

/// The vertex count and the triangles of a cluster of `blades` ribbons of `steps` pieces.
fn ribbons(blades: u32, steps: u32) -> (u32, Vec<[u8; 3]>) {
    let vertices = 2 * steps + 1;
    let triangles = (0..blades)
        .flat_map(|b| {
            (0..2 * steps - 1)
                .map(move |t| ribbon_triangle(t, steps).map(|k| (b * vertices + k) as u8))
        })
        .collect();
    (blades * vertices, triangles)
}

impl Grass {
    /// A field for `desc`, with one default palette entry and no clearings.
    pub fn new(gpu: &Device, desc: &GrassDesc) -> Result<Self> {
        let s = &desc.settings;
        s.check()?;
        let tiles = s.tiles();
        let traced = s.traced();
        let capacity = capacity(s, &traced).ok_or(Error::Capacity {
            what: "items or caster vertices of one frame",
            capacity: u32::MAX,
        })?;
        // A draw of more than a row of task workgroups launches whole rows.
        let launched = match capacity.items {
            n if n > GRID_X => n.div_ceil(GRID_X) * GRID_X,
            n => n,
        };
        if launched > gpu.caps().limits.max_mesh_draw_groups {
            return Err(Error::Capacity {
                what: "task workgroups of one mesh draw",
                capacity: gpu.caps().limits.max_mesh_draw_groups,
            });
        }
        let buffer = |n: u32, name| {
            gpu.gpu_malloc::<u32>(MemoryKind::DeviceLocal, u64::from(n.max(1)), name)
        };
        let slots = u64::from(desc.frames_in_flight) + 1;
        let full = (1..=CASTER_SLICE_EXACT).map(|n| ribbons(n, FULL_STEPS));
        let chords = (1..=CASTER_SLICE_CHORD).map(|n| ribbons(n, 1));
        let clearings = Clearings::new(tiles, desc.profile_capacity);
        let mut readback = gpu.gpu_malloc::<[u32; FIELD_COUNTS]>(
            MemoryKind::Readback,
            slots,
            "grass counts readback",
        )?;
        readback
            .as_mut_slice()
            .expect("readback memory is mapped")
            .fill([0; FIELD_COUNTS]);
        Ok(Self {
            desc: *desc,
            look: Look::default(),
            traced,
            capacity,
            pipelines: desc.pipelines,
            half: tiles / 2,
            items: buffer(capacity.items, "grass items")?,
            rejected: buffer(capacity.items, "grass occluded windows")?,
            draw_tiles: gpu.gpu_malloc(
                MemoryKind::DeviceLocal,
                u64::from(tiles * tiles),
                "grass draw tiles",
            )?,
            caster_items: buffer(capacity.caster_items, "grass caster items")?,
            counts: buffer(FIELD_COUNTS as u32, "grass counts")?,
            args: buffer(8, "grass args")?,
            tile_ranks: buffer(tiles * tiles, "grass tile ranks")?,
            fields: gpu.gpu_malloc(MemoryKind::Upload, slots, "grass fields")?,
            tables: gpu.gpu_malloc(MemoryKind::Upload, slots, "grass palettes")?,
            readback,
            topologies: full.chain(chords).collect(),
            palettes: vec![Palette::default()],
            clearing_tables: Tables::new(gpu, clearings.side(), desc.profile_capacity)?,
            clearings,
            placed: None,
            sway: None,
            written: None,
            recorded: None,
        })
    }

    /// The settings the field was made with.
    pub fn settings(&self) -> &GrassSettings {
        &self.desc.settings
    }

    /// What a frame lists at most: what the field's lists and its producer entry hold.
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    /// The draw's pipeline, to look up each frame (`Frame::mesh_pipeline`) for
    /// [`draw`](Self::draw).
    pub fn pipeline(&self) -> MeshPipelineId {
        self.pipelines.draw
    }

    /// Takes the field out of its scene, in a frame's write phase. The next [`write`](Self::write)
    /// puts it back.
    pub fn remove(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        scene: &mut SceneWriter<'_>,
    ) -> Result<()> {
        self.written = None;
        self.recorded = None;
        if let Some(placed) = self.placed.take() {
            scene.set_producer(self.desc.producer, None)?;
            scene.remove_transform_group(placed.space.group);
            for id in placed.materials {
                materials.remove(id);
            }
        }
        Ok(())
    }

    /// The origin of the field's space that [`write`](Self::write) uses for an eye at `eye`:
    /// the world point the site's positions and heights are relative to. It sits on a 64 m
    /// grid and steps when the eye has moved 96 m from it along an axis.
    pub fn origin(&self, eye: DVec3) -> DVec3 {
        origin(self.placed.map(|p| p.space.origin), eye)
    }

    /// Replaces the palette table: entry `i` is what a site's `Cover.palette` of `i` picks.
    /// Fails for an empty table or one of more than [`PALETTE_CAPACITY`] entries.
    pub fn set_palettes(&mut self, palettes: &[Palette]) -> Result<()> {
        if palettes.is_empty() || palettes.len() > PALETTE_CAPACITY {
            return Err(Error::Input(
                "a palette table holds 1 to PALETTE_CAPACITY entries",
            ));
        }
        self.palettes.clear();
        self.palettes.extend_from_slice(palettes);
        Ok(())
    }

    /// Replaces the clearings of the tile `tile` of the field's lattice
    /// ([`tile_of`](super::tile_of)): every clearing that reaches it
    /// ([`Clearing::tiles`]). A tile keeps the first
    /// [`TILE_CLEARINGS`](super::TILE_CLEARINGS) of them, so put first the ones that matter
    /// most; the call returns how many it left out. The field keeps a tile's clearings until
    /// they are replaced, wherever the eye is, so empty the tiles of ground that is unloaded.
    /// Clearings reach the kernels a number of tiles a frame, the ones nearest the eye first.
    pub fn set_clearings(&mut self, tile: IVec2, clearings: &[Clearing]) -> usize {
        self.clearings.set(tile, clearings)
    }

    /// Whether every clearing set so far has reached the kernels: the tiles they write a number
    /// of a frame are all written.
    pub fn clearings_settled(&self) -> bool {
        self.clearings.settled()
    }

    /// Replaces the clearing profiles, from the next [`write`](Self::write) on, and returns
    /// their ids, in order. Clearings laid with earlier ids then cap nothing: set them
    /// again with the new ones. Fails for a profile whose
    /// samples do not fit its rings and sectors, and for more than
    /// [`GrassDesc::profile_capacity`] holds.
    pub fn set_profiles(&mut self, profiles: &[ClearingProfile]) -> Result<Vec<ProfileId>> {
        self.clearings.set_profiles(profiles)
    }

    /// Makes the field the scene's producer: drawn through the linked geometry, with room for what
    /// rays trace of it.
    fn produce(&self, scene: &mut SceneWriter<'_>, placed: &Placed) -> Result<()> {
        let topologies: Vec<_> = self
            .topologies
            .iter()
            .map(|(vertex_count, triangles)| ClusterTopology {
                vertex_count: *vertex_count,
                triangles,
            })
            .collect();
        let desc = ProducerDesc {
            max_clusters: self.capacity.caster_items,
            max_vertices: self.capacity.vertices,
            max_direct_clusters: self.capacity.caster_items,
            update: ProducerUpdate::EveryFrame,
            topologies: &topologies,
            materials: &placed.materials,
            transform: (placed.space.group, 0),
            vertex_user: true,
            flags: if self.capacity.caster_items > 0 {
                InstanceFlags::RASTER | InstanceFlags::RAY
            } else {
                InstanceFlags::RASTER
            },
            drawn: self.desc.drawn,
            ..ProducerDesc::default()
        };
        scene.set_producer(self.desc.producer, Some(&desc))?;
        Ok(())
    }

    /// The blades' materials for a frame's `field`, by `MATERIAL_TRACED` and `MATERIAL_DRAWN`.
    fn materials(&self, field: GpuPtr<Field>) -> [MaterialGpu; 2] {
        // To the eye they are thin walls that light passes through, and else solid.
        let drawn = (self.desc.surface, 1);
        [self.desc.traced_surface.map_or(drawn, |s| (s, 0)), drawn].map(|(surface, thin_walled)| {
            let material = Material {
                double_sided: 1,
                thin_walled,
                surface,
                ..Material::default()
            };
            MaterialGpu {
                data: field.address().0,
                ..MaterialGpu::new(&material, &[BoundTexture::NONE; slot::COUNT])
            }
        })
    }

    /// Puts the field in `scene` about an eye at `eye`, with its materials for the frame's `field`, or
    /// moves it after the eye where it is there.
    fn place(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        scene: &mut SceneWriter<'_>,
        eye: DVec3,
        field: GpuPtr<Field>,
    ) -> Result<Placed> {
        let records = self.materials(field);
        if let Some(placed) = &mut self.placed {
            for (&id, record) in placed.materials.iter().zip(&records) {
                materials.update(id, record)?;
            }
            placed.space.follow(scene, eye)?;
            return Ok(*placed);
        }
        let traced = materials.create(&records[0])?;
        let drawn = materials
            .create(&records[1])
            .inspect_err(|_| materials.remove(traced))?;
        let ids = [traced, drawn];
        let placed = Space::new(scene, eye).and_then(|space| {
            let placed = Placed {
                space,
                materials: ids,
            };
            self.produce(scene, &placed)
                .inspect_err(|_| scene.remove_transform_group(space.group))?;
            Ok(placed)
        });
        let placed = placed.inspect_err(|_| ids.iter().for_each(|&id| materials.remove(id)))?;
        self.placed = Some(placed);
        Ok(placed)
    }

    /// The frame's write phase: puts the field in `scene` if it is not there, keeps it about
    /// `input.eye`, and writes the frame's field, which it returns: what the application's ground
    /// takes to show the grass where no blades are drawn.
    ///
    /// On an error the frame has no field: [`record`](Self::record) then does nothing and
    /// [`draw`](Self::draw) draws nothing until a later `write` succeeds. Fails for a
    /// [`Look`] with a sway period or clump size of 0 or less, and for an input that is not
    /// finite or an eye farther from the world's zero than the lattice's i32 tiles reach.
    ///
    /// Panics unless the kernels link the site that reads `S`, and on a null `input.site` unless
    /// `S` is [`NULL_SAFE`](SiteData::NULL_SAFE).
    pub fn write<S: SiteData>(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        scene: &mut SceneWriter<'_>,
        input: &FrameInput<S>,
    ) -> Result<GpuPtr<Field>> {
        let linked = self.desc.pipelines.site;
        check_data(LinkPoint::Site, linked, S::TYPE, S::NULL_SAFE, input.site);
        self.written = None;
        self.recorded = None;
        let look = self.look;
        let usable = look.sway_period > 0.0
            && look.clump_size > 0.0
            && look.sway.is_finite()
            && look.clumpiness.is_finite();
        if !usable {
            return Err(Error::Input(
                "the look needs a sway period and a clump size above 0, and a finite sway and clumpiness",
            ));
        }
        let w = input.wind;
        let finite = input.eye.abs().max_element() < LATTICE_REACH
            && input.forward.is_finite()
            && input.clip_from_eye.is_finite()
            && w.direction.is_finite()
            && input.sun.direction.is_finite()
            && input.sun.over_sky.is_finite()
            && input.time.is_finite()
            && [w.speed, w.gustiness, w.crest_wavenumber]
                .iter()
                .all(|v| v.is_finite());
        if !finite {
            return Err(Error::Input(
                "the frame's input is not finite, or its eye is past the lattice's reach",
            ));
        }
        let slot = input.frame % self.fields.len();
        let field = self.fields.gpu().offset(slot);
        let placed = self.place(materials, scene, input.eye, field)?;
        let origin = placed.space.origin;

        let s = self.desc.settings;
        let t = self.traced;
        let window = Window::about(input.eye, self.half);
        self.clearings.move_window(window);
        let eye = (input.eye - origin).as_vec3();
        let corner = (window.first.as_dvec2() * f64::from(TILE) - origin.xz()).as_vec2();
        let ahead = Vec2::new(input.forward.x, input.forward.z).normalize_or_zero();
        let m = input.clip_from_eye * Mat4::from_translation(-eye);
        // The sides, then the near plane, which reverse Z puts at z = w.
        let planes = [
            m.row(3) + m.row(0),
            m.row(3) - m.row(0),
            m.row(3) + m.row(1),
            m.row(3) - m.row(1),
            m.row(3) - m.row(2),
        ]
        .map(|p| (p / p.truncate().length()).to_array());

        let table =
            &mut self.tables.as_mut_slice().expect("upload memory is mapped")[slot as usize];
        for (out, palette) in table.iter_mut().zip(&self.palettes) {
            *out = palette.entry();
        }
        let variance = self
            .palettes
            .iter()
            .map(Palette::variance)
            .fold(0.0, f32::max);
        let was = self.sway.as_ref();
        let sway = Sway::new(was, input.time, &input.wind, &look, input.eye, origin);
        let wind_before = was.unwrap_or(&sway).wind(origin);
        self.sway = Some(sway);
        let (profile_rows, profile_stride, profile_table) = self.clearings.begin_frame();
        let sun = input.sun.direction.normalize_or_zero();
        self.fields.as_mut_slice().expect("upload memory is mapped")[slot as usize] = Field {
            site: input.site.address().0,
            items: self.items.gpu(),
            rejected: self.rejected.gpu(),
            draw_tiles: self.draw_tiles.gpu(),
            caster_items: self.caster_items.gpu(),
            counts: self.counts.gpu(),
            draw_args: self.args.gpu(),
            tile_ranks: self.tile_ranks.gpu(),
            palettes: self.tables.gpu().offset(slot).cast(),
            clearings: self.clearing_tables.tiles.gpu(),
            profiles: self.clearing_tables.profiles.gpu(),
            planes,
            tile_x: window.first.x,
            tile_z: window.first.y,
            corner_x: corner.x,
            corner_z: corner.y,
            world_x: origin.x as f32,
            world_y: origin.y as f32,
            world_z: origin.z as f32,
            tiles: window.side,
            tile_size: TILE,
            ranks: s.ranks(),
            strata: s.strata(),
            strata_step: s.strata_step(),
            item_capacity: self.capacity.items,
            caster_capacity: self.capacity.caster_items,
            full: s.full,
            tuft_start: s.tuft_start,
            height_fade: s.height_fade,
            range: s.range,
            tuft_far: s.tuft_far_share(),
            exact: if look.traced { t.exact } else { 0.0 },
            cast_fade: if look.traced { s.cast_fade } else { 0.0 },
            cast_range: if look.traced { t.range } else { 0.0 },
            cast_budget: t.budget,
            forward_x: ahead.x,
            forward_z: ahead.y,
            cast_cone: t.cone,
            cast_stretch: t.stretch,
            height_min: s.height[0],
            height_span: s.height[1] - s.height[0],
            width_min: s.width[0],
            width_span: s.width[1] - s.width[0],
            height_max: s.height_most(variance),
            wind: sway.wind(origin),
            wind_before,
            survival_scale: look.clump_size.recip(),
            clumpiness: look.clumpiness,
            tuft_least: s.tuftedness[0],
            tuft_most: s.tuftedness[1],
            tuft_scale: s.tuft_wander.recip(),
            tuft_stray: s.stray(),
            translucency: look.translucency.max(0.0),
            tuft_likeness: s.tuft_likeness,
            sun_x: sun.x,
            sun_y: sun.y,
            sun_z: sun.z,
            sun_over_sky: input.sun.over_sky.max(0.0),
            palette_count: self.palettes.len() as u32,
            clearing_side: self.clearings.side(),
            profile_rows,
            profile_stride,
            profile_table,
            eye_x: eye.x,
            eye_y: eye.y,
            eye_z: eye.z,
            producer: scene
                .producer_entry(self.desc.producer)
                .expect("write sets the field's producer"),
            group: placed.space.group.0,
            height_mean: s.mean_height(),
            depth_per_height: s.depth_per_height(),
            soil: look.soil.map(|c| c.max(0.0)),
            _pad0: 0,
        };
        self.written = Some(field);
        Ok(field)
    }

    /// The frame's kernels, from the turn of the field's scene in `update_scenes`: writes
    /// the clearings that changed, lists the frame's draw and caster items, and emits what
    /// rays trace. Does nothing at another scene's turn or in a frame whose
    /// [`write`](Self::write) failed or was not called.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>) -> Result<()> {
        if cx.scene != self.desc.scene {
            return Ok(());
        }
        let Some(field) = self.written.take() else {
            self.recorded = None;
            return Ok(());
        };
        let mut upload = FrameUpload {
            tiles: self.clearing_tables.tiles.gpu(),
            profiles: self.clearing_tables.profiles.gpu(),
            copies: 0,
            cx: &mut *cx,
        };
        self.clearings.flush(&mut upload)?;
        let copies = upload.copies;
        if copies > 0 {
            cx.cmd
                .barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        }

        let root = cx.put_root(&blade_items::Root { field, _pad0: 0 })?;
        let casters = cx.put_root(&blade_casters::Root {
            scene: cx.root,
            field,
        })?;
        let compute = |list: &mut CommandList<'_>, hazards| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, hazards);
        };
        let tiles = 2 * self.half + 1;
        let p = self.pipelines;
        cx.cmd.begin_pass("grass items", false);
        cx.cmd.dispatch(cx.pipeline(p.clear), root, [1, 1, 1]);
        compute(cx.cmd, Hazards::empty());
        let groups = (tiles * tiles).div_ceil(64);
        cx.cmd.dispatch(cx.pipeline(p.list), root, [groups, 1, 1]);
        compute(cx.cmd, Hazards::empty());
        cx.cmd.dispatch(cx.pipeline(p.size), root, [1, 1, 1]);
        cx.cmd.end_pass();
        compute(cx.cmd, Hazards::DRAW_ARGUMENTS);
        if self.capacity.caster_items > 0 {
            cx.cmd.begin_pass("grass casters", false);
            cx.cmd.dispatch_indirect(
                cx.pipeline(p.casters),
                casters,
                self.args.gpu().offset(3).cast(),
            );
            cx.cmd.end_pass();
        }
        self.recorded = Some((cx.root, field));
        Ok(())
    }

    /// Draws the field with the frame's `pipeline` of [`pipeline`](Self::pipeline) in a pass
    /// of a view's raster: the view's opaque hook. Draws nothing in a pass of another scene
    /// or in a frame [`record`](Self::record) recorded nothing for.
    pub fn draw(&self, pass: &mut OpaquePass<'_, '_>, pipeline: &MeshPipeline) -> Result<()> {
        let Some((_, field)) = self.recorded.filter(|(scene, _)| *scene == pass.scene) else {
            return Ok(());
        };
        let root = pass.put_root(&blade_draw::Root {
            scene: pass.scene,
            view: pass.view,
            raster: pass.raster,
            field,
            second: u32::from(pass.second),
            _pad0: 0,
            _pad1: 0,
        })?;
        let args = self.args.gpu();
        pass.cmd
            .draw_mesh_tasks_indirect_count(pipeline, root, args.cast(), args.offset(6), 1);
        Ok(())
    }

    /// Copies frame `frame`'s counts for [`counts`](Self::counts), after its view rendered.
    /// A frame [`record`](Self::record) recorded nothing for lists nothing, and counts zeros.
    pub fn read_counts(&mut self, list: &mut CommandList<'_>, frame: u64) {
        let slot = frame % self.readback.len();
        if self.recorded.is_none() {
            self.readback.as_mut_slice().expect("readback is mapped")[slot as usize] =
                [0; FIELD_COUNTS];
            return;
        }
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        list.copy(
            self.readback.gpu().offset(slot).cast(),
            self.counts.gpu().cast(),
            (FIELD_COUNTS * 4) as u64,
        );
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    }

    /// What completed frame `frame` listed, where [`read_counts`](Self::read_counts) copied
    /// it; zeros before any frame of its slot has.
    pub fn counts(&self, frame: u64) -> Counts {
        let slot = frame % self.readback.len();
        let c = self.readback.as_slice().expect("readback is mapped")[slot as usize];
        Counts {
            items: c[0],
            caster_items: c[1],
            blades: c[2],
        }
    }

    /// Bytes of the field's own memory: its lists, tables and per-frame blocks.
    pub fn bytes(&self) -> u64 {
        4 * (self.items.len()
            + self.rejected.len()
            + self.caster_items.len()
            + self.counts.len()
            + self.args.len()
            + self.tile_ranks.len()
            + self.clearing_tables.profiles.len())
            + size_of::<DrawTile>() as u64 * self.draw_tiles.len()
            + (size_of::<Field>() + size_of::<[PaletteEntry; PALETTE_CAPACITY]>()) as u64
                * self.fields.len()
            + size_of::<crate::gpu::ClearingTile>() as u64 * self.clearing_tables.tiles.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::GRID;

    /// Radians between two phases, around the circle.
    fn apart(a: f64, b: f64) -> f64 {
        let d = (a - b).rem_euclid(TAU);
        d.min(TAU - d)
    }

    /// Far from the world's zero the sway's phase advances by the frame's share at every
    /// point while the origin steps under an unchanged wind, and when the wind turns it
    /// runs on at the eye. The frame before's, read about the new origin, stays what it was.
    #[test]
    fn sway_phase_runs_on_through_origin_steps_and_wind_turns() {
        let eye = DVec3::new(2.0e7 + 3.0, 80.0, -1.5e7 + 40.0);
        let point = eye + DVec3::new(-35.0, 2.0, 61.0);
        let look = Look {
            sway_period: 4.0,
            ..Look::default()
        };
        // Two fifths of a second turn the phase by a tenth of a circle.
        let (step, turn) = (0.4, TAU / 10.0);
        let wind = Wind {
            direction: Vec2::new(0.6, 0.8),
            ..Wind::default()
        };
        let origin = (eye / GRID).round() * GRID;
        let first = Sway::new(None, 9.0, &wind, &look, eye, origin);

        let moved = eye + DVec3::new(130.0, 0.0, -70.0);
        let stepped = (moved / GRID).round() * GRID;
        assert_ne!(stepped, origin);
        let second = Sway::new(Some(&first), 9.0 + step, &wind, &look, moved, stepped);
        assert!(apart(second.at(point), first.at(point) + turn) < 1e-6);
        assert!(apart(second.at(moved), first.at(moved) + turn) < 1e-6);
        let before = first.wind(stepped);
        let along = (point - stepped).xz().dot(first.crest);
        assert!(apart(f64::from(before.phase) - along, first.at(point)) < 1e-4);

        let turned = Wind {
            direction: Vec2::new(0.8, -0.6),
            crest_wavenumber: 0.5,
            ..wind
        };
        let third = Sway::new(
            Some(&second),
            9.0 + 2.0 * step,
            &turned,
            &look,
            moved,
            stepped,
        );
        assert!(apart(third.at(moved), second.at(moved) + turn) < 1e-6);
    }
}
