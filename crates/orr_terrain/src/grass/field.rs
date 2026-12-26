//! The field: its tables, its frame's settings and the kernels that choose and place its patches.

use orr::gpu::{
    Allocation, DispatchArgs, GpuAddress, GpuPtr, Hazards, MemoryKind, SpecData, Stages,
};
use orr::pack::AssetId;
use orr::pack::material::Material;
use orr::scene::{
    ChosenInstancesDesc, GroupKind, GroupWriter, InstanceFlags, InstanceRange, ModelId, MountId,
    PipelineId, PixelSwitch, SceneCompute, SceneId, TransformGroupDesc, TransformGroupId,
};
use orr::{Renderer, SceneWriter};
use orr_math::{DVec2, DVec3, IVec2, UVec2, Vec2, Vec3Swizzles};
use orr_shaders::ShaderModule;
use orr_shaders::bytemuck::Zeroable;

use super::clearing::{
    Clearing, ClearingProfile, Clearings, FrameUpload, ProfileId, Tables, Window, tile_of,
};
use super::levels::{LEVELS, biggest, first, sides};
use super::palette::{PALETTE_CAPACITY, Palette};
use super::patches::{has_far_forms, name, pieces, reach, shares, variants};
use super::settings::{GrassSettings, Look};
use crate::gpu::{Breeze, Field, Level, PaletteEntry, Patch, Selection, Split, Stand};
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

/// How far in m along an axis from the eye clearings show: past it a trunk hides its own.
const CLEARED: f32 = 128.0;

/// The kernels that choose a field's patches and place them, compiled over the application's site:
/// the module of its build of this crate's kernel sources (see [the module](super)), or
/// [`Kernels::FLAT`].
#[derive(Clone, Copy)]
pub struct Kernels {
    /// `placement`.
    pub placement: &'static ShaderModule,
}

impl Kernels {
    /// The crate's own build of the kernels, over level ground at the height of the field's
    /// origin with grass everywhere.
    pub const FLAT: Self = Self {
        placement: &placement::MODULE,
    };
}

/// The pipelines of a build of the field's kernels. A renderer keeps every pipeline it makes,
/// so an application makes these once and gives them to every field it makes.
#[derive(Clone, Copy, Debug)]
pub struct Pipelines {
    begin: PipelineId,
    biggest: PipelineId,
    refine: PipelineId,
    arrive: PipelineId,
    hide: PipelineId,
}

impl Pipelines {
    /// The pipelines of `kernels` on `renderer`.
    pub fn new(renderer: &mut Renderer, kernels: Kernels) -> Result<Self> {
        let mut pipeline =
            |entry| renderer.compute_pipeline(kernels.placement, entry, SpecData::default());
        Ok(Self {
            begin: pipeline("begin")?,
            biggest: pipeline("biggest")?,
            refine: pipeline("refine")?,
            arrive: pipeline("arrive")?,
            hide: pipeline("hide")?,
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
    /// The biggest patches' level.
    biggest: u32,
    /// The levels as the kernels read them, but for where their windows lie.
    levels: [Level; LEVELS as usize],
    /// What a copy may show.
    models: Vec<ModelId>,
    /// The patches that may stand at once, and the copies there are for them.
    most: u32,
    slots: u32,
    /// The clearing table's tiles the window reaches to each side of the eye's.
    half: u32,
    /// One per frame in flight and one more, and as many palette tables.
    fields: Allocation<Field>,
    tables: Allocation<[PaletteEntry; PALETTE_CAPACITY]>,
    /// The kernels' own, and the models they choose from.
    patches: Allocation<Patch>,
    left: Allocation<f32>,
    split: Allocation<[i32; 2]>,
    arrivals: Allocation<Stand>,
    selection: Allocation<Selection>,
    model_ids: Allocation<u32>,
    palettes: Vec<Palette>,
    clearings: Clearings,
    clearing_tables: Tables,
    placed: Option<Placed>,
    blown: Option<Blown>,
    /// The frames recorded.
    frame: u32,
    /// The frame `write` prepared, until `record` has recorded it.
    written: Option<GpuPtr<Field>>,
}

/// The field's patches in its scene.
#[derive(Clone, Copy)]
struct Placed {
    group: TransformGroupId,
    /// What the group's transforms are relative to.
    origin: DVec3,
    copies: InstanceRange,
}

impl Grass {
    /// A field for `desc`, with one default palette entry and no clearings. Its patches
    /// switch to their cooked far forms by their size on screen ([`Renderer::set_pixel_chain`]).
    /// Fails for a pack that is not ready or does not hold the patches.
    pub fn new(renderer: &mut Renderer, desc: &GrassDesc) -> Result<Self> {
        let s = &desc.settings;
        s.check()?;
        let biggest = biggest(s);
        let mut levels = [Level::zeroed(); LEVELS as usize];
        let mut models = Vec::new();
        let mut cells = 0;
        for (level, out) in (0..=biggest).zip(&mut levels) {
            // The smallest leave no ground.
            let side = if level > 0 {
                sides(s, level)
            } else {
                UVec2::ZERO
            };
            *out = Level {
                side_x: side.x,
                side_z: side.y,
                cells,
                models: models.len() as u32,
                variants: variants(level),
                steps: shares(level),
                pieces: pieces(level).count() as u32,
                reach: reach(s, level),
                ..Level::zeroed()
            };
            cells += side.element_product();
            for (variant, piece) in
                (0..variants(level)).flat_map(|v| pieces(level).map(move |p| (v, p)))
            {
                let name = name(level, variant, piece);
                let find = |name: &str| renderer.model(desc.mount, AssetId::from_name(name));
                let model = find(&name)?;
                if has_far_forms(level, piece) {
                    let steps = [
                        find(&format!("{name}/cards"))?,
                        find(&format!("{name}/proxy"))?,
                    ];
                    renderer.set_pixel_chain(model, &steps, PixelSwitch::default())?;
                }
                models.push(model);
            }
        }
        let top = &levels[biggest as usize];
        let most = s.patches.max(top.side_x * top.side_z);
        // A third more than stand, so that a patch soon finds a free one, and a prime number of them,
        // so that it tries them all.
        let slots = prime(most.saturating_add(most / 3 + 1));
        let gpu = renderer.device();
        let blocks = u64::from(desc.frames_in_flight) + 1;
        let mut model_ids =
            gpu.gpu_malloc::<u32>(MemoryKind::Upload, models.len() as u64, "grass models")?;
        let ids = model_ids.as_mut_slice().expect("upload memory is mapped");
        for (out, model) in ids.iter_mut().zip(&models) {
            *out = model.0;
        }
        // A blade in range may be rooted a little outside its tile.
        let half = (s.range.min(CLEARED) / CLEARING_TILE as f32).ceil() as u32 + 1;
        let clearings = Clearings::new(2 * half + 1, desc.profile_capacity);
        let own = MemoryKind::DeviceLocal;
        Ok(Self {
            desc: *desc,
            look: Look::default(),
            biggest,
            levels,
            models,
            most,
            slots,
            half,
            fields: gpu.gpu_malloc(MemoryKind::Upload, blocks, "grass fields")?,
            tables: gpu.gpu_malloc(MemoryKind::Upload, blocks, "grass palettes")?,
            patches: gpu.gpu_malloc(own, u64::from(slots), "grass patches")?,
            left: gpu.gpu_malloc(own, u64::from(cells), "grass ground left")?,
            split: gpu.gpu_malloc(own, u64::from(cells), "grass patches split")?,
            arrivals: gpu.gpu_malloc(own, u64::from(slots), "grass patches arriving")?,
            selection: gpu.gpu_malloc(own, 1, "grass selection")?,
            model_ids,
            palettes: vec![Palette::default()],
            clearing_tables: Tables::new(gpu, clearings.side(), desc.profile_capacity)?,
            clearings,
            placed: None,
            blown: None,
            frame: 0,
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

    /// Takes the field's patches out of its scene, in the frame's write phase. The field stands
    /// again from the next [`write`](Self::write) on.
    pub fn remove(&mut self, scene: &mut SceneWriter<'_>) {
        self.written = None;
        if let Some(placed) = self.placed.take() {
            scene.remove(placed.copies);
            scene.remove_transform_group(placed.group);
        }
    }

    /// The origin of the field's space that [`write`](Self::write) uses for an eye at `eye`:
    /// the world point the site's positions and heights are relative to. It sits on a 64 m
    /// grid and steps when the eye has moved 96 m from it along an axis.
    pub fn origin(&self, eye: DVec3) -> DVec3 {
        origin(self.placed.as_ref().map(|p| p.origin), eye)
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

    /// The field's copies in `scene`, their transforms relative to the origin for an eye at `eye`.
    fn place(&mut self, scene: &mut SceneWriter<'_>, eye: DVec3) -> Result<Placed> {
        let origin = self.origin(eye);
        if let Some(placed) = &mut self.placed {
            if placed.origin != origin {
                scene.move_transform_group(placed.group, origin)?;
                placed.origin = origin;
            }
            return Ok(*placed);
        }
        let group = scene.create_transform_group(&TransformGroupDesc {
            count: self.slots,
            writer: GroupWriter::Gpu,
            kind: GroupKind::Placements,
            anchor: origin,
        })?;
        let copies = scene.add_chosen_instances(&ChosenInstancesDesc {
            models: &self.models,
            copies: self.slots,
            transforms: group,
            first: 0,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: f32::MAX,
            user_tag: 0,
        });
        match copies {
            Ok(copies) => Ok(*self.placed.insert(Placed {
                group,
                origin,
                copies,
            })),
            Err(e) => {
                scene.remove_transform_group(group);
                Err(e.into())
            }
        }
    }

    /// The frame's write phase: puts the field's copies in the scene if they are not, and writes
    /// the frame's field about `input.eye`, which it returns. The linked surface reads the
    /// field as its consumer data: give its address to the scene (`set_surface_data`).
    ///
    /// On an error the frame has no field: its patches leave the scene, and
    /// [`record`](Self::record) does nothing until a later `write` succeeds. Fails for a [`Look`]
    /// with a size of 0 or less, and for an input that is not finite or an eye farther from the
    /// world's zero than the lattices' i32 tiles reach.
    pub fn write(
        &mut self,
        scene: &mut SceneWriter<'_>,
        input: &FrameInput,
    ) -> Result<GpuPtr<Field>> {
        let field = self.prepare(scene, input);
        if field.is_err() {
            // Copies whose transforms no kernel writes would swing between their last two places.
            self.remove(scene);
        }
        field
    }

    /// [`write`](Self::write), but for what an error leaves in the scene.
    fn prepare(
        &mut self,
        scene: &mut SceneWriter<'_>,
        input: &FrameInput,
    ) -> Result<GpuPtr<Field>> {
        self.written = None;
        let look = self.look;
        let usable = [look.gust_size, look.uneven_size]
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
        let Placed {
            group,
            origin,
            copies,
        } = self.place(scene, input.eye)?;
        let slot = input.frame % self.fields.len();
        let mut levels = self.levels;
        for (level, out) in (0..=self.biggest).zip(&mut levels) {
            let at = first(level, UVec2::new(out.side_x, out.side_z), input.eye.xz());
            (out.first_x, out.first_z) = (at.x, at.y);
        }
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
        let s = &self.desc.settings;
        let eye = (input.eye - origin).as_vec3();
        let (profile_rows, profile_stride, profile_table) = self.clearings.begin_frame();
        self.fields.as_mut_slice().expect("upload memory is mapped")[slot as usize] = Field {
            site: input.site.0,
            patches: self.patches.gpu(),
            left: self.left.gpu(),
            split: self.split.gpu(),
            arrivals: self.arrivals.gpu(),
            selection: self.selection.gpu(),
            models: self.model_ids.gpu(),
            palettes: self.tables.gpu().offset(slot).cast(),
            clearings: self.clearing_tables.tiles.gpu(),
            profiles: self.clearing_tables.profiles.gpu(),
            group: group.0,
            copies: copies.first,
            slots: self.slots,
            most: self.most,
            // A slot of zeroes held nothing in the frame before the first.
            frame: self.frame + 2,
            cells: self.left.len() as u32,
            origin_x: origin.x as i32,
            origin_z: origin.z as i32,
            world_y: origin.y as f32,
            eye_x: eye.x,
            eye_y: eye.y,
            eye_z: eye.z,
            near: s.near,
            range: s.range,
            levels,
            wind: blown.breeze(origin, look.gust_size),
            wind_before: before.breeze(origin, look.gust_size),
            gust_scale: look.gust_size.recip(),
            ripple_scale: RIPPLES as f32 / look.gust_size,
            unevenness: look.unevenness.clamp(0.0, 1.0),
            uneven_scale: look.uneven_size.recip(),
            thinnest: s.density[0] / s.density[1],
            tallest: s.height[1],
            palette_count: self.palettes.len() as u32,
            clearing_side: self.clearings.side(),
            profile_rows,
            profile_stride,
            profile_table,
            _pad0: 0,
        };
        let field = self.fields.gpu().offset(slot);
        self.written = Some(field);
        Ok(field)
    }

    /// The frame's kernels, from the turn of the field's scene in `update_scenes`: writes the
    /// clearings that changed, and chooses the patches that stand and places them. Does nothing at
    /// another scene's turn or in a frame whose [`write`](Self::write) failed or was not called.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>) -> Result<()> {
        if cx.scene != self.desc.scene {
            return Ok(());
        }
        let Some(field) = self.written.take() else {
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
        let root = |cx: &mut SceneCompute<'_, '_>, level, fresh| {
            cx.put_root(&placement::Root {
                scene: cx.root,
                field,
                level,
                fresh,
                _pad0: 0,
            })
        };
        let p = self.desc.pipelines;
        let threads = |n: u32| [n.div_ceil(64), 1, 1];
        let chosen = |cx: &mut SceneCompute<'_, '_>| {
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
        };
        cx.cmd.begin_pass("grass patches", false);
        let first = root(cx, self.biggest, u32::from(self.frame == 0))?;
        let entries = self.slots.max(self.left.len() as u32);
        let begin = threads(entries.div_ceil(placement::EMPTIED));
        cx.cmd.dispatch(cx.pipeline(p.begin), first, begin);
        chosen(cx);
        let top = &self.levels[self.biggest as usize];
        let count = top.side_x * top.side_z;
        cx.cmd
            .dispatch(cx.pipeline(p.biggest), first, threads(count));
        // The levels' dispatches, then the arrivals'.
        let args = |k: u32| {
            let split = self.selection.gpu().cast::<Split>();
            split.offset(u64::from(k)).cast::<DispatchArgs>()
        };
        for level in (0..self.biggest).rev() {
            chosen(cx);
            let root = root(cx, level, 0)?;
            cx.cmd
                .dispatch_indirect(cx.pipeline(p.refine), root, args(level + 1));
        }
        chosen(cx);
        cx.cmd
            .dispatch_indirect(cx.pipeline(p.arrive), first, args(LEVELS));
        chosen(cx);
        cx.cmd
            .dispatch(cx.pipeline(p.hide), first, threads(self.slots));
        cx.cmd.end_pass();
        self.frame += 1;
        Ok(())
    }

    /// Bytes of the field's own memory: its tables and per-frame blocks. Its patches are the
    /// pack's and its copies the scene's.
    pub fn bytes(&self) -> u64 {
        fn of<T>(a: &Allocation<T>) -> u64 {
            size_of::<T>() as u64 * a.len()
        }
        of(&self.fields)
            + of(&self.tables)
            + of(&self.patches)
            + of(&self.left)
            + of(&self.split)
            + of(&self.arrivals)
            + of(&self.selection)
            + of(&self.model_ids)
            + of(&self.clearing_tables.tiles)
            + of(&self.clearing_tables.profiles)
    }
}

/// The least prime from `n` on, which is at least 2.
fn prime(n: u32) -> u32 {
    let is_prime = |&n: &u32| {
        let n = u64::from(n);
        (2..)
            .take_while(|d| d * d <= n)
            .all(|d| !n.is_multiple_of(d))
    };
    (n..).find(is_prime).expect("a prime this large")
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
