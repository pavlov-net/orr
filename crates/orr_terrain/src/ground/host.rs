//! The ground: its tables, its frame's settings and the entry whose patches it emits.

use orr::gpu::{
    Allocation, DEFAULT_LAND, GpuAddress, GpuPtr, Hazards, LinkPoint, MemoryKind, SpecData, Stages,
    check_data,
};
use orr::pack::material::{Material, slot};
use orr::scene::{
    BoundTexture, InstanceFlags, MaterialGpu, MaterialId, MaterialWriter, PipelineId, ProducerDesc,
    ProducerId, SceneCompute, SceneId, tessellation,
};
use orr::{Renderer, SceneWriter};
use orr_math::{DVec2, DVec3, Vec2, Vec3Swizzles};
use orr_shaders::bytemuck::Zeroable;

use super::{Relief, rings};
use crate::gpu::{self, Field, GroundGpu, GroundLayer, GroundRing};
use crate::shaders::ground::detail::{DETAIL_ENTRIES, DETAIL_HALF, DETAIL_SIDE};
use crate::shaders::ground::layers::{GROUND_RINGS, MAX_LAYERS};
use crate::shaders::ground::measure;
use crate::shaders::ground::patches::{self, RING_SIDE, SQUARE_CORNERS, SQUARE_TRIANGLES};
use crate::space::{Space, origin};
use crate::{Chart, Error, Result};

/// How far from the world's zero, in m along an axis, the eye may be: the layers' lattices count
/// whole meters in i32.
const LATTICE_REACH: f64 = (1_u64 << 30) as f64;
/// How coarsely the land is read for what stands off it, by how far that stands off at most. Over less,
/// what stands off a bend of the land would cross itself.
const BROAD: f32 = 4.0;
/// How far under all of them the ground may lie where several layers, sides and corners of a lattice meet
/// at a point (`Contest.surface`), in standard deviations of their heights: sqrt(6) / pi times the
/// logarithm of how many there are at most, 36.
const SINKS: f32 = 2.8;

/// The pipelines of the ground's kernels. A renderer keeps every pipeline it makes, so an
/// application makes these once and gives them to every ground it makes.
#[derive(Clone, Copy, Debug)]
pub struct Pipelines {
    patches: PipelineId,
    strays: PipelineId,
    grade: PipelineId,
    halve: PipelineId,
    /// The land they are linked with.
    land: &'static str,
}

impl Pipelines {
    /// The pipelines on `renderer`, over the land that its kernels
    /// ([`RendererDesc::kernels`](orr::scene::RendererDesc::kernels)) have linked, or level ground
    /// where they have none.
    pub fn new(renderer: &mut Renderer) -> Result<Self> {
        let land = renderer.kernels().land;
        let mut pipeline =
            |module, entry| renderer.compute_pipeline(module, entry, SpecData::default());
        Ok(Self {
            patches: pipeline(&patches::MODULE, "main")?,
            strays: pipeline(&measure::MODULE, "strays")?,
            grade: pipeline(&measure::MODULE, "grade")?,
            halve: pipeline(&measure::MODULE, "halve")?,
            land,
        })
    }
}

/// A record that a linked land reads; `TYPE` is the Slang type that reads it.
pub trait LandData: 'static {
    /// The Slang type's name.
    const TYPE: &'static str;
    /// `TYPE` is safe on a null pointer, as it reads no data or checks for null, so
    /// [`FrameInput::land`] may be one.
    const NULL_SAFE: bool = false;
}

/// Level ground, which is shown where the kernels link no land, reads no record.
impl LandData for () {
    const TYPE: &'static str = DEFAULT_LAND;
    const NULL_SAFE: bool = true;
}

/// How the ground is shaped and what it may take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundSettings {
    /// m from the eye along x and z the ground reaches at least.
    pub range: f32,
    /// m: how wide the patches about the eye are, a power of two. Farther ones double with the
    /// distance. orr's tessellator dices them all to the screen, so this only has to be about as
    /// wide as the land is smooth there.
    pub patch: f32,
    /// m: how close in height two layers mix. 0.005 lets stones stand out of soil sharply; more
    /// blurs them into it.
    pub soft: f32,
    /// Clusters of up to 128 triangles that a frame's ground takes at most. Near that the
    /// tessellator dices it coarser.
    pub clusters: u32,
}

impl Default for GroundSettings {
    fn default() -> Self {
        Self {
            range: 8000.0,
            patch: 1.0,
            soft: 0.01,
            clusters: 1 << 15,
        }
    }
}

impl GroundSettings {
    fn check(&self) -> Result<()> {
        let sizes = [self.range, self.patch, self.soft];
        if !sizes.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Error::Input("a ground's sizes are above 0"));
        }
        if self.patch.log2().fract() != 0.0 {
            return Err(Error::Input("a ground's patches are a power of two wide"));
        }
        if rings::reach(self.patch, GROUND_RINGS - 1) < f64::from(self.range) {
            return Err(Error::Input(
                "a ground's range takes too many rings of its patches",
            ));
        }
        Ok(())
    }
}

/// One of the materials that lie on the ground, and how it is laid out over it. The material is an
/// ordinary one of the application's, opaque and solid, whose textures repeat. The heights of its
/// displacement texture, where it has one, make its relief and decide what stands out where layers
/// meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// The material.
    pub material: MaterialId,
    /// m: how wide one repeat of its textures is.
    pub size: f32,
    /// m: how far apart the points are at which its textures are shifted and turned anew, so that
    /// no repeat shows. About half of [`size`](Self::size) hides it best; several times what the
    /// textures show keeps that whole. 0 repeats them plainly, for bricks and tiles.
    pub patch: f32,
    /// How far they are turned to each side at most where the ground is seen from above, in rad.
    /// Half a turn for what has no direction, less for ripples and furrows.
    pub turn: f32,
    /// As [`turn`](Self::turn) where the ground is seen from the side, such as on a cliff: 0 keeps
    /// what is up in the textures up in the world.
    pub side_turn: f32,
    /// What the heights in its material's displacement texture amount to. Without it the layer is
    /// flat, whatever the texture holds.
    pub relief: Option<Relief>,
    /// How ragged its borders with other layers are, 0 for as smooth as the land gives them.
    pub breakup: f32,
    /// How much its brightness varies over the ground, in stops.
    pub variation: f32,
    /// How it breaks into blocks, for bedrock.
    pub beds: Option<Beds>,
    /// What stones lie in it, for scree and stony soil.
    pub stones: Option<Stones>,
}

/// Loose stones that lie in a layer, each a piece of another layer's rock that has fallen on it.
/// They are part of the ground's surface: they stand half out of it, and soil or gravel gathers about
/// their feet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stones {
    /// The layer whose material they show, by its index.
    pub of: u32,
    /// m: how wide the largest are. There are ones down to a tenth as wide, more of them the smaller.
    pub size: f32,
    /// How much of the layer lies under them, about, 0 to 1.
    pub share: f32,
}

impl Stones {
    fn check(&self, layers: usize) -> Result<()> {
        if !(self.size.is_finite() && self.size > 0.0 && (0.0..=1.0).contains(&self.share)) {
            return Err(Error::Input(
                "a layer's stones have a size above 0 and a share of 0 to 1",
            ));
        }
        if self.of as usize >= layers {
            return Err(Error::Input(
                "a layer's stones are of a layer the ground has",
            ));
        }
        Ok(())
    }
}

/// How a layer's bedrock breaks: into beds that lie over each other through the whole land, each cut
/// across by joints into blocks. Some of the blocks stand out of a cliff and some have fallen out of
/// it, so a cliff has ledges and cracks however smooth the land gives it. The land is asked what lies
/// on the blocks as it is of the land itself, by a normal that is a block's own at the back of a ledge,
/// where soil gathers and grass grows, and the whole slope's toward its edge, where nothing stays.
///
/// There are blocks about four times as large as these say and about a quarter as large too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beds {
    /// m: how thick a bed is on average.
    pub thickness: f32,
    /// m: how far apart its joints are on average.
    pub joints: f32,
    /// m: how far apart the deepest of the blocks and those that stand out farthest are.
    pub depth: f32,
    /// m: how wide the blocks' worn edges are.
    pub worn: f32,
    /// How much the beds rise per m along the world's x and z.
    pub dip: Vec2,
    /// How much the brightness varies from bed to bed, in stops.
    pub bands: f32,
}

impl Default for Beds {
    fn default() -> Self {
        Self {
            thickness: 1.1,
            joints: 1.9,
            depth: 0.8,
            worn: 0.06,
            dip: Vec2::new(0.09, 0.05),
            bands: 0.5,
        }
    }
}

impl Beds {
    fn check(&self) -> Result<()> {
        let sizes = [self.thickness, self.joints, self.depth, self.worn];
        if !(sizes.iter().all(|v| v.is_finite() && *v > 0.0)
            && self.dip.is_finite()
            && self.bands.is_finite()
            && self.bands >= 0.0)
        {
            return Err(Error::Input("a layer's beds have sizes above 0"));
        }
        Ok(())
    }
}

impl Layer {
    /// `material` laid out as soil, sand or gravel is, one repeat being `size` m wide.
    pub fn new(material: MaterialId, size: f32) -> Self {
        Self {
            material,
            size,
            patch: 0.5 * size,
            turn: std::f32::consts::PI,
            side_turn: 0.2,
            relief: None,
            breakup: 1.5,
            variation: 0.25,
            beds: None,
            stones: None,
        }
    }

    fn check(&self, layers: usize) -> Result<()> {
        let all = [
            self.patch,
            self.turn,
            self.side_turn,
            self.breakup,
            self.variation,
        ];
        if !(all.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.size.is_finite()
            && self.size > 0.0)
        {
            return Err(Error::Input(
                "a layer's size is above 0, its other lengths and shares 0 or more",
            ));
        }
        self.relief.as_ref().map_or(Ok(()), Relief::check)?;
        self.stones.as_ref().map_or(Ok(()), |s| s.check(layers))?;
        self.beds.as_ref().map_or(Ok(()), Beds::check)
    }

    fn gpu(&self) -> GroundLayer {
        let beds = self.beds.map_or_else(gpu::Beds::zeroed, |b| gpu::Beds {
            per_meter: b.thickness.recip(),
            joints: b.joints.recip(),
            depth: b.depth,
            worn: b.worn,
            dip: b.dip.to_array(),
        });
        GroundLayer {
            material: self.material.0,
            repeats: self.size.recip(),
            cells: if self.patch > 0.0 {
                self.patch.recip()
            } else {
                0.0
            },
            turn: self.turn,
            side_turn: self.side_turn,
            scale: self.relief.map_or(0.0, |r| r.scale),
            offset: self.relief.map_or(0.0, |r| r.lowest()),
            rise: self.relief.map_or(0.0, |r| r.rise),
            spread: self.relief.map_or(0.0, |r| r.spread),
            grain: self.relief.map_or(1.0, |r| r.grain),
            breakup: self.breakup,
            variation: self.variation,
            beds,
            bands: self.beds.map_or(0.0, |b| b.bands),
            stones: self.stones.map_or(0.0, |s| s.share),
            stone_size: self.stones.map_or(0.0, |s| s.size),
            stone_layer: self.stones.map_or(0, |s| s.of),
        }
    }
}

/// What a ground is made with.
#[derive(Clone, Copy)]
pub struct GroundDesc {
    /// The scene the ground lies in.
    pub scene: SceneId,
    /// The scene's producer the ground is, which no other of the application's is.
    pub producer: ProducerId,
    /// The pipelines of the ground's kernels.
    pub pipelines: Pipelines,
    /// The id of `GroundSurface` among the renderer's linked surfaces.
    pub surface: u8,
    /// The id of `GroundHeight` among its linked displacements.
    pub displacement: u8,
    /// Where the land's points lie in the world: the world's own by [`default`](Chart::default), or
    /// around a planet.
    pub chart: Chart,
    /// The ground's shape and budget.
    pub settings: GroundSettings,
    /// The renderer's frames in flight.
    pub frames_in_flight: u32,
}

/// What a frame's ground takes from the application, whose land reads an `L`.
#[derive(Clone, Copy, Debug)]
pub struct FrameInput<L: 'static> {
    /// orr's id of the frame (`Frame::id`).
    pub frame: u64,
    /// The eye the patches lie about, in the world.
    pub eye: DVec3,
    /// What every call of the land gets as its data.
    pub land: GpuPtr<L>,
    /// The frame's grass on it, which `GrownGroundSurface` shows where the field draws no blades.
    pub grass: Option<GpuPtr<Field>>,
}

/// The ground about the eye in one scene.
///
/// Each frame the scene is updated, call [`write`](Self::write) in the frame's write phase and
/// [`record`](Self::record) at the scene's turn in `update_scenes`. Every view draws the ground and
/// every ray meets it as the same triangles. Drop it once the frames that used it have completed,
/// after [`remove`](Self::remove).
pub struct Ground {
    desc: GroundDesc,
    rings: u32,
    layers: Vec<Layer>,
    /// The layers were replaced since `write` last named the materials the ground's hits may show.
    relaid: bool,
    /// One per frame in flight and one more, and as many tables of layers.
    blocks: Allocation<GroundGpu>,
    tables: Allocation<GroundLayer>,
    /// How finely each ring needs dicing where (`detail.slang`), and the kernels' scratch for it.
    detail: Allocation<[u32; 2]>,
    /// The corners of each square's patches (`patches.slang`), rewritten every frame.
    triangles: Allocation<[u8; 3]>,
    raw: Allocation<[u32; 2]>,
    /// The world's x and z of each ring's corner when it was last measured.
    measured: Vec<Option<DVec2>>,
    /// The ring to measure again next though it hasn't moved, as its land may have changed.
    turn: u32,
    placed: Option<Placed>,
    /// The frame `write` has prepared that `record` has not recorded yet.
    written: Option<Written>,
}

/// A frame's ground, ready to record.
struct Written {
    ground: GpuPtr<GroundGpu>,
    eye: DVec2,
}

/// The ground's entry in its scene.
#[derive(Clone, Copy)]
struct Placed {
    space: Space,
    /// The ground's own material, whose data is the frame's ground.
    material: MaterialId,
    /// The entry of the scene's producer table.
    entry: u32,
}

impl Ground {
    /// A ground for `desc` on which `layers` lie, which the application's land names by index.
    pub fn new(renderer: &Renderer, desc: &GroundDesc, layers: &[Layer]) -> Result<Self> {
        desc.settings.check()?;
        desc.chart.check()?;
        check_layers(layers)?;
        let gpu = renderer.device();
        let frames = u64::from(desc.frames_in_flight) + 1;
        let upload = MemoryKind::Upload;
        let device = MemoryKind::DeviceLocal;
        let rings = rings::count(desc.settings.range, desc.settings.patch);
        let blocks = u64::from(DETAIL_SIDE * DETAIL_SIDE * rings);
        let entries = u64::from(DETAIL_ENTRIES * rings);
        let triangles = u64::from(SQUARE_TRIANGLES * RING_SIDE * RING_SIDE * rings);
        Ok(Self {
            desc: *desc,
            rings,
            layers: layers.to_vec(),
            relaid: false,
            blocks: gpu.gpu_malloc(upload, frames, "grounds")?,
            tables: gpu.gpu_malloc(upload, frames * layers.len() as u64, "ground layers")?,
            detail: gpu.gpu_malloc(device, entries, "ground detail")?,
            triangles: gpu.gpu_malloc(device, triangles, "ground patch triangles")?,
            raw: gpu.gpu_malloc(device, blocks, "ground detail scratch")?,
            measured: vec![None; rings as usize],
            turn: 0,
            placed: None,
            written: None,
        })
    }

    /// Replaces the layers, as many as there were, from the next [`write`](Self::write) on.
    pub fn set_layers(&mut self, layers: &[Layer]) -> Result<()> {
        check_layers(layers)?;
        if layers.len() != self.layers.len() {
            return Err(Error::Input(
                "a ground keeps as many layers as it was made with",
            ));
        }
        self.layers.copy_from_slice(layers);
        self.relaid = true;
        self.measured.fill(None);
        Ok(())
    }

    /// The origin of the ground's space that [`write`](Self::write) uses for an eye at `eye` in the
    /// world: the point the land's positions and heights are relative to, as [`Chart::land`] gives them,
    /// which is a point of the world for a land laid out over that. It sits on a 64 m grid and
    /// steps when the eye has moved 96 m from it along an axis.
    pub fn origin(&self, eye: DVec3) -> DVec3 {
        self.origin_at(self.desc.chart.land(eye))
    }

    /// [`Self::origin`] for an eye at `eye` of the land.
    fn origin_at(&self, eye: DVec3) -> DVec3 {
        origin(self.placed.map(|p| p.space.origin), eye)
    }

    /// Where [`write`](Self::write) puts the ground of frame `frame`: a `GroundGpu` of
    /// `orr_terrain.ground.layers`, of which the site of a field on it asks what grows where.
    pub fn address(&self, frame: u64) -> GpuAddress {
        self.block(frame).address()
    }

    fn block(&self, frame: u64) -> GpuPtr<GroundGpu> {
        self.blocks.gpu().offset(frame % self.blocks.len())
    }

    /// The frame's write phase: puts the ground in the scene if it is not, and writes the frame's
    /// ground about `input.eye`.
    ///
    /// On an error the frame has no ground, and [`record`](Self::record) does nothing until a later
    /// `write` succeeds. Fails for an eye that is not finite or farther from the world's zero than
    /// the layers' lattices reach.
    ///
    /// Panics unless the kernels link the land that reads `L`, and on a null `input.land` unless
    /// `L` is [`NULL_SAFE`](LandData::NULL_SAFE).
    pub fn write<L: LandData>(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        scene: &mut SceneWriter<'_>,
        input: &FrameInput<L>,
    ) -> Result<()> {
        let linked = self.desc.pipelines.land;
        check_data(LinkPoint::Land, linked, L::TYPE, L::NULL_SAFE, input.land);
        self.written = None;
        if !input.eye.is_finite() {
            return Err(Error::Input("the ground's eye is not finite"));
        }
        let chart = self.desc.chart;
        let land_eye = chart.land(input.eye);
        if land_eye.abs().max_element() >= LATTICE_REACH {
            return Err(Error::Input("the ground's eye is past its lattices' reach"));
        }
        let origin = self.origin_at(land_eye);
        let frames = self.blocks.len();
        let at = input.frame % frames;
        let layers = self.layers.len();
        let table = &mut self.tables.as_mut_slice().expect("upload memory is mapped")
            [at as usize * layers..][..layers];
        for (out, layer) in table.iter_mut().zip(&self.layers) {
            *out = layer.gpu();
        }
        let s = &self.desc.settings;
        let eye = (land_eye - origin).as_vec3();
        let center = origin.xz() * chart.curvature();
        let [along_x, up, along_z] = chart.axes(origin.xz()).map(DVec3::as_vec3);
        let mut patches = [GroundRing::zeroed(); GROUND_RINGS as usize];
        for (ring, out) in (0..self.rings).zip(&mut patches) {
            *out = rings::ring(s.patch, ring, land_eye, origin);
        }
        self.blocks.as_mut_slice().expect("upload memory is mapped")[at as usize] = GroundGpu {
            land: input.land.address().0,
            layers: self.tables.gpu().offset(at * layers as u64),
            origin_x: origin.x as i32,
            origin_y: origin.y as i32,
            origin_z: origin.z as i32,
            detail: self.detail.gpu().cast(),
            triangles: self.triangles.gpu().cast(),
            grass: input.grass.map_or(0, |g| g.address().0),
            ring_count: self.rings,
            eye_x: eye.x,
            eye_z: eye.z,
            soft: s.soft,
            broad: BROAD * (self.stands() + self.relief()),
            relief: self.relief(),
            stands: self.stands(),
            bent: u32::from(!chart.is_world()),
            curvature: chart.curvature() as f32,
            center_x: center.x as f32,
            center_z: center.y as f32,
            along_x: along_x.extend(0.0).to_array(),
            up: up.extend(0.0).to_array(),
            along_z: along_z.extend(0.0).to_array(),
            rings: patches,
        };
        let ground = self.block(input.frame);
        let material = MaterialGpu {
            surface: self.desc.surface.into(),
            data: ground.address().0,
            ..MaterialGpu::new(&Material::default(), &[BoundTexture::NONE; slot::COUNT])
        };
        if let Some(mut placed) = self.placed {
            materials.update(placed.material, &material)?;
            if self.relaid {
                materials.set_picks(placed.material, &self.materials())?;
            }
            // Each change holds from here on, whether what comes after it succeeds or not.
            let moved = placed.space.follow(scene, &chart, land_eye);
            self.placed = Some(placed);
            moved?;
        } else {
            let id = materials.create(&material)?;
            let placed = materials
                .set_picks(id, &self.materials())
                .map_err(Error::from)
                .and_then(|()| self.place(scene, id, land_eye))
                .inspect_err(|_| materials.remove(id))?;
            self.placed = Some(placed);
        }
        self.relaid = false;
        self.written = Some(Written {
            ground,
            eye: land_eye.xz(),
        });
        Ok(())
    }

    /// The ground's entry, new in `scene`.
    fn place(
        &self,
        scene: &mut SceneWriter<'_>,
        material: MaterialId,
        eye: DVec3,
    ) -> Result<Placed> {
        let space = Space::new(scene, &self.desc.chart, eye)?;
        let entry = self
            .produce(scene, material, &space)
            .inspect_err(|_| scene.remove_transform_group(space.group))?;
        Ok(Placed {
            space,
            material,
            entry,
        })
    }

    /// The materials the ground's hits may show.
    fn materials(&self) -> Vec<MaterialId> {
        self.layers.iter().map(|l| l.material).collect()
    }

    /// m: how far blocks of rock and stones may stand off the land: blocks no farther than the
    /// deepest and the farthest are apart, and stones no higher than they are wide.
    fn stands(&self) -> f32 {
        let most = |of: fn(&Layer) -> f32| self.layers.iter().map(of).fold(0.0, f32::max);
        most(|l| l.beds.map_or(0.0, |b| b.depth)) + most(|l| l.stones.map_or(0.0, |s| s.size))
    }

    /// m: how far the layers' relief reaches, up or down.
    fn relief(&self) -> f32 {
        let most = |of: fn(&Relief) -> f32| {
            (self.layers.iter())
                .filter_map(|l| l.relief.as_ref())
                .map(of)
                .fold(0.0, f32::max)
        };
        let down = most(|r| -r.lowest()) + SINKS * most(|r| r.spread);
        down.max(most(|r| r.lowest() + r.scale))
    }

    /// Makes the ground the scene's producer and returns its entry.
    fn produce(
        &self,
        scene: &mut SceneWriter<'_>,
        material: MaterialId,
        space: &Space,
    ) -> Result<u32> {
        let s = &self.desc.settings;
        let squares = rings::squares(self.rings);
        scene.set_producer(
            self.desc.producer,
            Some(&ProducerDesc {
                max_clusters: s.clusters,
                max_vertices: tessellation::MAX_VERTICES * s.clusters,
                tessellated: true,
                max_patch_clusters: squares,
                max_patch_vertices: SQUARE_CORNERS * squares,
                displacement: self.desc.displacement,
                displaced_by_place: true,
                displaced_words: true,
                materials: &[material],
                transform: (space.group, 0),
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                ..ProducerDesc::default()
            }),
        )?;
        Ok(scene
            .producer_entry(self.desc.producer)
            .expect("the producer was just set"))
    }

    /// Takes the ground out of `scene`. The next [`write`](Self::write) puts it back.
    pub fn remove(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        scene: &mut SceneWriter<'_>,
    ) -> Result<()> {
        self.written = None;
        if let Some(placed) = self.placed.take() {
            scene.set_producer(self.desc.producer, None)?;
            scene.remove_transform_group(placed.space.group);
            materials.remove(placed.material);
        }
        Ok(())
    }

    /// The rings to measure where their corners lie at `corners`, a bit each: those that moved, and one
    /// more in turn.
    fn unmeasured(&self, corners: &[Option<DVec2>]) -> u32 {
        let moved = (0..).zip(corners).zip(&self.measured);
        moved.fold(1 << self.turn, |out, ((ring, corner), last)| {
            out | u32::from(corner != last) << ring
        })
    }

    /// The frame's kernels, from the turn of the ground's scene in `update_scenes`: they measure how
    /// finely the ground needs dicing and emit its patches. Does nothing at another scene's turn or
    /// in a frame whose [`write`](Self::write) failed or was not called.
    pub fn record(&mut self, cx: &mut SceneCompute<'_, '_>) -> Result<()> {
        if cx.scene != self.desc.scene {
            return Ok(());
        }
        let (Some(Written { ground, eye }), Some(placed)) = (self.written.take(), self.placed)
        else {
            return Ok(());
        };
        let p = self.desc.pipelines;
        let corners: Vec<_> = (0..self.rings)
            .map(|ring| Some(rings::corner(self.desc.settings.patch, ring, eye)))
            .collect();
        let rings = self.unmeasured(&corners);
        let count = rings.count_ones();
        let root = cx.put_root(&measure::Root {
            ground,
            raw: self.raw.gpu().cast(),
            detail: self.detail.gpu().cast(),
            rings,
            _pad: 0,
        })?;
        cx.cmd.begin_pass("ground detail", false);
        for (pipeline, groups) in [
            (p.strays, RING_SIDE * RING_SIDE),
            (p.grade, DETAIL_SIDE),
            (p.halve, DETAIL_HALF * DETAIL_HALF / 64),
        ] {
            cx.cmd
                .dispatch(cx.pipeline(pipeline), root, [groups, count, 1]);
            cx.cmd
                .barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        cx.cmd.end_pass();
        self.measured = corners;
        self.turn = (self.turn + 1) % self.rings;
        let root = cx.put_root(&patches::Root {
            scene: cx.root,
            ground,
            producer: placed.entry,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        })?;
        cx.cmd.begin_pass("ground patches", false);
        cx.cmd.dispatch(
            cx.pipeline(p.patches),
            root,
            [RING_SIDE * RING_SIDE, self.rings, 1],
        );
        cx.cmd.end_pass();
        Ok(())
    }

    /// Bytes of the ground's own memory: its per-frame blocks and tables, how finely each ring needs
    /// dicing and its patches. Its triangles are the scene's.
    pub fn bytes(&self) -> u64 {
        size_of::<GroundGpu>() as u64 * self.blocks.len()
            + size_of::<GroundLayer>() as u64 * self.tables.len()
            + size_of::<[u32; 2]>() as u64 * (self.detail.len() + self.raw.len())
            + size_of::<[u8; 3]>() as u64 * self.triangles.len()
    }
}

fn check_layers(layers: &[Layer]) -> Result<()> {
    if layers.is_empty() {
        return Err(Error::Input("a ground has at least one layer"));
    }
    if layers.len() > MAX_LAYERS as usize {
        return Err(Error::Input("a ground has at most 256 layers"));
    }
    layers.iter().try_for_each(|l| l.check(layers.len()))
}
