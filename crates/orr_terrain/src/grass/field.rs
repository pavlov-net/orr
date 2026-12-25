//! The field: its tables, its frame's settings and the kernel that places its patches.

use orr::gpu::{Allocation, GpuAddress, GpuPtr, Hazards, MemoryKind, SpecData, Stages};
use orr::pack::AssetId;
use orr::pack::material::Material;
use orr::scene::{
    GroupKind, GroupWriter, MountId, PipelineId, PixelSwitch, SceneCompute, SceneId,
    TransformGroupDesc, TransformGroupId,
};
use orr::{Renderer, SceneWriter};
use orr_math::{DVec2, DVec3, IVec2, Vec2, Vec3Swizzles};
use orr_shaders::ShaderModule;

use super::clearing::{
    Clearing, ClearingProfile, Clearings, FrameUpload, ProfileId, Tables, Window, tile_of,
};
use super::levels::{LEVELS, Reach};
use super::palette::{PALETTE_CAPACITY, Palette};
use super::patches::{PIECE, name, reach, variants};
use super::settings::{GrassSettings, Look};
use super::tiles::{CELL, Tiles};
use crate::gpu::{Breeze, Field, PaletteEntry, Tile};
use crate::shaders::grass::bends::{self, Ground};
use crate::shaders::grass::blades::CLEARING_TILE;
use crate::shaders::grass::noise::GUST_PERIOD;
use crate::shaders::grass::placement;
use crate::{Error, Result};

/// The origin sits on a grid of this many meters: a whole number of the clearing table's tiles,
/// and every move of it is a distance f32 holds exactly.
const GRID: f64 = 64.0;
/// How far along an axis the eye moves from the origin before the origin follows.
const REACH: f64 = 1.5 * GRID;
/// The ripples in the gusts: how many fit in a gust, and how much faster they travel.
const RIPPLES: f64 = 2.7;
const RIPPLE_SPEED: f64 = 1.6;
/// How far from the world's zero, in m along an axis, the eye may be: the lattices name their
/// tiles in i32.
const LATTICE_REACH: f64 = (1_u64 << 30) as f64;

/// The cells of ground a frame measures at most.
const MEASURED: usize = 1024;

/// The kernels that measure the ground and place a field's patches on it, compiled over the
/// application's site: the modules of its build of this crate's kernel sources (see
/// [the module](super)), or [`Kernels::FLAT`].
#[derive(Clone, Copy)]
pub struct Kernels {
    /// `bends`.
    pub bends: &'static ShaderModule,
    /// `placement`.
    pub placement: &'static ShaderModule,
}

impl Kernels {
    /// The crate's own build of the kernels, over level ground at the height of the field's
    /// origin with grass everywhere.
    pub const FLAT: Self = Self {
        bends: &bends::MODULE,
        placement: &placement::MODULE,
    };
}

/// The pipelines of a build of the field's kernels. A renderer keeps every pipeline it makes,
/// so an application makes these once and gives them to every field it makes.
#[derive(Clone, Copy, Debug)]
pub struct Pipelines {
    bends: PipelineId,
    placement: PipelineId,
}

impl Pipelines {
    /// The pipelines of `kernels` on `renderer`.
    pub fn new(renderer: &mut Renderer, kernels: &Kernels) -> Result<Self> {
        let mut pipeline = |module| renderer.compute_pipeline(module, "main", SpecData::default());
        Ok(Self {
            bends: pipeline(kernels.bends)?,
            placement: pipeline(kernels.placement)?,
        })
    }
}

/// What a field is made with.
#[derive(Clone, Copy)]
pub struct GrassDesc {
    /// The scene the field grows in.
    pub scene: SceneId,
    /// The mounted pack that holds the field's patches, cooked for the same
    /// [`settings`](Self::settings) and ready.
    pub mount: MountId,
    /// The pipelines of the field's kernels, compiled over the application's site.
    pub pipelines: Pipelines,
    /// What the field grows.
    pub settings: GrassSettings,
    /// The renderer's frames in flight.
    pub frames_in_flight: u32,
    /// Floats the clearing profile table holds: the profiles registered at once times two
    /// more than the samples of the largest.
    pub profile_capacity: u32,
}

/// What a frame's field takes from the application.
#[derive(Clone, Copy, Debug)]
pub struct FrameInput {
    /// orr's id of the frame (`Frame::id`).
    pub frame: u64,
    /// The eye the patches are chosen about, in the world.
    pub eye: DVec3,
    /// The wind's clock in seconds this frame. Hold it to still the grass.
    pub time: f64,
    /// The wind over the field this frame.
    pub wind: Wind,
    /// The address every call of the site gets as its data.
    pub site: GpuAddress,
}

/// The wind over the field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wind {
    /// Where the wind blows to, on the ground plane (x, z); its length does not count.
    pub direction: Vec2,
    /// How hard it blows, m/s: [`Look::lean`] is what that does to a blade, and its gusts travel
    /// this fast. 0 stills the grass.
    pub speed: f32,
    /// How far gusts swell and slacken the wind, as a share of its speed, 0 to 1.
    pub gustiness: f32,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            direction: Vec2::X,
            speed: 2.0,
            gustiness: 0.6,
        }
    }
}

/// The wind of the last frame written.
#[derive(Clone, Copy)]
struct Blown {
    /// The wind's clock.
    time: f64,
    /// How far in m the wind has carried the gusts, x and z.
    carried: DVec2,
    /// m a blade leans in x and z per m of its height.
    lean: Vec2,
    gustiness: f32,
}

impl Blown {
    /// The wind `wind` at `time`, after `was`. The gusts drift on from where they were whatever of
    /// the wind has changed.
    fn after(was: Option<Self>, time: f64, wind: &Wind, look: &Look) -> Self {
        let toward = wind.direction.normalize_or_zero();
        let since = was.map_or(0.0, |w| time - w.time);
        let carried = was.map_or(DVec2::ZERO, |w| w.carried);
        Self {
            time,
            carried: carried + toward.as_dvec2() * (f64::from(wind.speed) * since),
            lean: toward * (look.lean * wind.speed),
            gustiness: wind.gustiness.clamp(0.0, 1.0),
        }
    }

    /// The wind as the kernels read it, for a field at `origin` with gusts of `size` m.
    fn breeze(&self, origin: DVec3, size: f32) -> Breeze {
        let period = DVec2::splat(f64::from(GUST_PERIOD));
        let at = |cells: f64, speed: f64| {
            let p = (origin.xz() - self.carried * speed) * cells;
            p.rem_euclid(period).as_vec2().to_array()
        };
        let cells = f64::from(size).recip();
        Breeze {
            lean: self.lean.to_array(),
            gusts: at(cells, 1.0),
            ripples: at(RIPPLES * cells, RIPPLE_SPEED),
            gustiness: self.gustiness,
        }
    }
}

/// The origin a field at `current` uses for an eye at `eye`: `current` while the eye is within its
/// reach, else the grid point nearest the eye.
fn origin(current: Option<DVec3>, eye: DVec3) -> DVec3 {
    match current {
        Some(o) if (eye - o).abs().max_element() <= REACH => o,
        _ => (eye / GRID).round() * GRID,
    }
}

/// A field of grass around the eye in one scene.
///
/// Each frame the scene is updated, call [`write`](Self::write) in the frame's write phase and
/// [`record`](Self::record) at the scene's turn in `update_scenes`. Its patches are copies in the
/// scene: every view draws them and every ray meets them like the scene's other copies. Drop the
/// field once the frames that used it have completed, after [`remove`](Self::remove).
pub struct Grass {
    desc: GrassDesc,
    /// How the field moves and how uneven it stands; read by each [`write`](Self::write).
    pub look: Look,
    tiles: Tiles,
    /// The clearing table's tiles the window reaches to each side of the eye's.
    half: u32,
    /// One per frame in flight and one more, as many palette tables, lists of tiles and lists of
    /// measured cells.
    fields: Allocation<Field>,
    tables: Allocation<[PaletteEntry; PALETTE_CAPACITY]>,
    lists: Allocation<Tile>,
    grounds: Allocation<Ground>,
    /// The cells each list of measured ones is of, once its frame was recorded.
    measured: Vec<Vec<IVec2>>,
    palettes: Vec<Palette>,
    clearings: Clearings,
    clearing_tables: Tables,
    /// The patches' transforms, and the origin they are relative to.
    group: Option<(TransformGroupId, DVec3)>,
    blown: Option<Blown>,
    /// The frame `write` prepared, until `record` has recorded it.
    written: Option<Written>,
}

/// A frame a field was written for.
struct Written {
    slot: u64,
    field: GpuPtr<Field>,
    /// The cells of ground it measures, and their first corners in the field's space.
    cells: Vec<IVec2>,
    corners: Vec<[f32; 2]>,
}

impl Grass {
    /// A field for `desc`, with one default palette entry and no clearings. Its patches
    /// switch to their cooked far forms by their size on screen ([`Renderer::set_pixel_chain`]).
    /// Fails for a pack that is not ready or does not hold the patches.
    pub fn new(renderer: &mut Renderer, desc: &GrassDesc) -> Result<Self> {
        let s = &desc.settings;
        s.check()?;
        let mut chains = |level, variant| {
            let mut chained = |piece| {
                let name = name(level, variant, piece);
                let find = |name: &str| renderer.model(desc.mount, AssetId::from_name(name));
                let model = find(&name)?;
                let steps = [
                    find(&format!("{name}/cards"))?,
                    find(&format!("{name}/proxy"))?,
                ];
                renderer.set_pixel_chain(model, &steps, PixelSwitch::default())?;
                Ok::<_, Error>(model)
            };
            let [a, b, c, d, e] = PIECE.each_ref().map(&mut chained);
            Ok::<_, Error>([a?, b?, c?, d?, e?])
        };
        let models = (0..LEVELS)
            .map(|level| (0..variants(level)).map(|v| chains(level, v)).collect())
            .collect::<Result<_>>()?;
        let tiles = Tiles::new(s.range, s.patches, models);
        let gpu = renderer.device();
        let slots = u64::from(desc.frames_in_flight) + 1;
        // A blade in range may be rooted a little outside its tile.
        let half = (s.range / CLEARING_TILE as f32).ceil() as u32 + 1;
        let clearings = Clearings::new(2 * half + 1, desc.profile_capacity);
        Ok(Self {
            desc: *desc,
            look: Look::default(),
            half,
            fields: gpu.gpu_malloc(MemoryKind::Upload, slots, "grass fields")?,
            tables: gpu.gpu_malloc(MemoryKind::Upload, slots, "grass palettes")?,
            lists: gpu.gpu_malloc(
                MemoryKind::Upload,
                slots * u64::from(tiles.most()),
                "grass tiles",
            )?,
            grounds: gpu.gpu_malloc(
                MemoryKind::Readback,
                slots * MEASURED as u64,
                "grass ground",
            )?,
            measured: vec![Vec::new(); slots as usize],
            tiles,
            palettes: vec![Palette::default()],
            clearing_tables: Tables::new(gpu, clearings.side(), desc.profile_capacity)?,
            clearings,
            group: None,
            blown: None,
            written: None,
        })
    }

    /// The blades' material, shaded by the surface linked under the id `surface`
    /// (`BladeSurface`), which colors each blade: opaque, rough and two-sided, with no
    /// transmission.
    pub fn material(surface: u8) -> Material {
        Material {
            base_color: [0.25, 0.45, 0.15],
            specular_roughness: 0.85,
            double_sided: 1,
            surface,
            ..Material::default()
        }
    }

    /// The settings the field was made with.
    pub fn settings(&self) -> &GrassSettings {
        &self.desc.settings
    }

    /// The patches that stand around the eye.
    pub fn patches(&self) -> usize {
        self.tiles.len()
    }

    /// Takes the field's patches out of its scene, in the frame's write phase. The field stands
    /// again from the next [`write`](Self::write) on.
    pub fn remove(&mut self, scene: &mut SceneWriter<'_>) {
        self.written = None;
        self.tiles.clear(scene);
        if let Some((group, _)) = self.group.take() {
            scene.remove_transform_group(group);
        }
    }

    /// The origin of the field's space that [`write`](Self::write) uses for an eye at `eye`:
    /// the world point the site's positions and heights are relative to. It sits on a 64 m
    /// grid and steps when the eye has moved 96 m from it along an axis.
    pub fn origin(&self, eye: DVec3) -> DVec3 {
        origin(self.group.map(|(_, at)| at), eye)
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

    /// Replaces the clearings of the tile `tile` of the clearings' lattice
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

    /// The group of the patches' transforms, anchored at the origin for an eye at `eye`.
    fn group(
        &mut self,
        scene: &mut SceneWriter<'_>,
        eye: DVec3,
    ) -> Result<(TransformGroupId, DVec3)> {
        let origin = self.origin(eye);
        let group = match self.group {
            Some((group, at)) if at == origin => group,
            Some((group, _)) => {
                scene.move_transform_group(group, origin)?;
                group
            }
            None => scene.create_transform_group(&TransformGroupDesc {
                count: self.tiles.transforms(),
                writer: GroupWriter::Gpu,
                kind: GroupKind::Placements,
                anchor: origin,
            })?,
        };
        self.group = Some((group, origin));
        Ok((group, origin))
    }

    /// The frame's write phase: brings the copies of the field's patches to the ones about
    /// `input.eye` and writes the frame's field, which it returns. The linked surface reads the
    /// field as its consumer data: give its address to the scene (`set_surface_data`).
    ///
    /// On an error the frame has no field, and [`record`](Self::record) does nothing until a later
    /// `write` succeeds. Fails for a [`Look`] with a size of 0 or less, and for an input that is
    /// not finite or an eye farther from the world's zero than the lattices' i32 tiles reach.
    pub fn write(
        &mut self,
        scene: &mut SceneWriter<'_>,
        input: &FrameInput,
    ) -> Result<GpuPtr<Field>> {
        self.written = None;
        let look = self.look;
        let usable = [look.near, look.gust_size, look.uneven_size]
            .iter()
            .all(|&size| size > 0.0)
            && look.lean.is_finite()
            && look.unevenness.is_finite();
        if !usable {
            return Err(Error::Input(
                "the look needs sizes above 0 and a finite lean and unevenness",
            ));
        }
        let w = input.wind;
        let finite = input.eye.abs().max_element() < LATTICE_REACH
            && w.direction.is_finite()
            && input.time.is_finite()
            && w.speed.is_finite()
            && w.gustiness.is_finite();
        if !finite {
            return Err(Error::Input(
                "the frame's input is not finite, or its eye is past the lattices' reach",
            ));
        }
        let (group, origin) = self.group(scene, input.eye)?;
        let slot = input.frame % self.fields.len();
        // The last frame of the slot has completed.
        let grounds = self.grounds.as_slice().expect("readback memory is mapped");
        let of_slot = &grounds[slot as usize * MEASURED..];
        for (cell, ground) in std::mem::take(&mut self.measured[slot as usize])
            .into_iter()
            .zip(of_slot)
        {
            self.tiles.measured(cell, ground);
        }
        let s = &self.desc.settings;
        let reach_to = Reach {
            near: look.near,
            range: s.range,
        };
        self.tiles.select(scene, input.eye.xz(), reach_to, group)?;
        let cells = self.tiles.to_measure(MEASURED);
        let corner = |cell: &IVec2| (cell.as_dvec2() * CELL - origin.xz()).as_vec2().to_array();
        let corners = cells.iter().map(corner).collect();

        let first = slot * u64::from(self.tiles.most());
        let list = &mut self.lists.as_mut_slice().expect("upload memory is mapped")
            [first as usize..][..self.tiles.most() as usize];
        let rooted: Vec<f32> = (0..LEVELS).map(|level| reach(s, level)).collect();
        self.tiles.write(list, origin.xz(), &rooted);
        let table =
            &mut self.tables.as_mut_slice().expect("upload memory is mapped")[slot as usize];
        for (out, palette) in table.iter_mut().zip(&self.palettes) {
            *out = palette.entry();
        }

        self.clearings.move_window(Window {
            first: tile_of(input.eye.xz()) - IVec2::splat(self.half as i32),
            side: 2 * self.half + 1,
        });
        let blown = Blown::after(self.blown, input.time, &w, &look);
        let before = self.blown.replace(blown).unwrap_or(blown);
        let (profile_rows, profile_stride, profile_table) = self.clearings.begin_frame();
        self.fields.as_mut_slice().expect("upload memory is mapped")[slot as usize] = Field {
            site: input.site.0,
            tiles: self.lists.gpu().offset(first),
            palettes: self.tables.gpu().offset(slot).cast(),
            clearings: self.clearing_tables.tiles.gpu(),
            profiles: self.clearing_tables.profiles.gpu(),
            group: group.0,
            tile_count: self.tiles.most(),
            origin_x: origin.x as i32,
            origin_z: origin.z as i32,
            world_y: origin.y as f32,
            wind: blown.breeze(origin, look.gust_size),
            wind_before: before.breeze(origin, look.gust_size),
            gust_scale: look.gust_size.recip(),
            ripple_scale: RIPPLES as f32 / look.gust_size,
            unevenness: look.unevenness.clamp(0.0, 1.0),
            uneven_scale: look.uneven_size.recip(),
            palette_count: self.palettes.len() as u32,
            clearing_side: self.clearings.side(),
            profile_rows,
            profile_stride,
            profile_table,
            tallest: self.desc.settings.height[1],
            _pad0: 0,
        };
        let field = self.fields.gpu().offset(slot);
        self.written = Some(Written {
            slot,
            field,
            cells,
            corners,
        });
        Ok(field)
    }

    /// The frame's kernels, from the turn of the field's scene in `update_scenes`: writes the
    /// clearings that changed, measures ground and places the patches. Does nothing at another
    /// scene's turn or in a frame whose [`write`](Self::write) failed or was not called.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>) -> Result<()> {
        if cx.scene != self.desc.scene {
            return Ok(());
        }
        let Some(Written {
            slot,
            field,
            cells,
            corners,
        }) = self.written.take()
        else {
            return Ok(());
        };
        let mut upload = FrameUpload {
            tiles: self.clearing_tables.tiles.gpu(),
            profiles: self.clearing_tables.profiles.gpu(),
            copies: 0,
            cx: &mut *cx,
        };
        self.clearings.flush(&mut upload)?;
        if upload.copies > 0 {
            cx.cmd
                .barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        }
        let root = cx.put_root(&placement::Root {
            scene: cx.root,
            field,
        })?;
        cx.cmd.begin_pass("grass placement", false);
        cx.cmd.dispatch(
            cx.pipeline(self.desc.pipelines.placement),
            root,
            [self.tiles.most().div_ceil(64), 1, 1],
        );
        cx.cmd.end_pass();
        if cells.is_empty() {
            return Ok(());
        }
        let count = cells.len() as u32;
        let root = cx.put_root(&bends::Root {
            field,
            corners: cx.put_slice(&corners)?,
            measured: self.grounds.gpu().offset(slot * MEASURED as u64),
            count,
            _pad0: 0,
        })?;
        cx.cmd.begin_pass("grass ground", false);
        cx.cmd.dispatch(
            cx.pipeline(self.desc.pipelines.bends),
            root,
            [count.div_ceil(64), 1, 1],
        );
        cx.cmd.end_pass();
        cx.cmd
            .barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        self.measured[slot as usize] = cells;
        Ok(())
    }

    /// Bytes of the field's own memory: its tables and per-frame blocks. Its patches are the
    /// pack's and its copies the scene's.
    pub fn bytes(&self) -> u64 {
        4 * self.clearing_tables.profiles.len()
            + (size_of::<Field>() + size_of::<[PaletteEntry; PALETTE_CAPACITY]>()) as u64
                * self.fields.len()
            + size_of::<Tile>() as u64 * self.lists.len()
            + size_of::<Ground>() as u64 * self.grounds.len()
            + size_of::<crate::gpu::ClearingTile>() as u64 * self.clearing_tables.tiles.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far from the world's zero the gusts over a point drift downwind by the frame's share while
    /// the origin steps, and a turn of the wind does not jump them.
    #[test]
    fn gusts_drift_on_through_origin_steps_and_wind_turns() {
        const SIZE: f32 = 9.0;
        let look = Look::default();
        let eye = DVec3::new(2.0e7 + 3.0, 80.0, -1.5e7 + 40.0);
        let point = eye + DVec3::new(-35.0, 2.0, 61.0);
        // The point's place on the gusts' lattice as the kernels find it.
        let place = |b: &Blown, origin: DVec3| {
            let off = (point - origin).as_vec3().xz();
            Vec2::from(b.breeze(origin, SIZE).gusts) + off / SIZE
        };
        let drifted = |from: Vec2, to: Vec2, by: Vec2| {
            let period = GUST_PERIOD as f32;
            let d = (to - from + by / SIZE).rem_euclid(Vec2::splat(period));
            d.min(period - d).max_element() < 1e-3
        };
        let blow = |x: f32, z: f32| Wind {
            direction: Vec2::new(x, z),
            speed: 5.0,
            ..Wind::default()
        };
        let near = origin(None, eye);
        let stepped = origin(Some(near), eye + DVec3::new(130.0, 0.0, -70.0));
        assert_ne!(stepped, near);
        let first = Blown::after(None, 10.0, &blow(0.6, 0.8), &look);
        let second = Blown::after(Some(first), 10.1, &blow(0.6, 0.8), &look);
        let third = Blown::after(Some(second), 10.2, &blow(0.8, -0.6), &look);
        let [a, b, c] =
            [(first, near), (second, stepped), (third, stepped)].map(|(w, o)| place(&w, o));
        assert!(drifted(a, b, Vec2::new(0.3, 0.4)), "{a} {b}");
        assert!(drifted(b, c, Vec2::new(0.4, -0.3)), "{b} {c}");
    }
}
