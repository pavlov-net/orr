use std::iter;

use bytemuck::Pod;
use jolt::{DebugDrawSettings, DebugFrame, Real};
use orr::gpu::{
    Allocation, ClearColor, ColorAttachment, ColorLoad, ColorTarget, CompareOp, ComputePipeline,
    DepthAttachment, DepthLoad, DepthTarget, Device, Format, Hazards, MemoryKind, Rendering,
    ShaderStage, SpecData, Stages, StoreOp, Texture, TextureDesc, TextureIndex, TextureMemory,
    TextureUsage, VertexPipeline, VertexPipelineDesc, ViewDesc,
};
use orr::math::{DVec3, Mat4, Quat, UVec2, Vec3};
use orr::output::HookPass;
use orr::{Frame, LitView};

use crate::{Result, Simulation};
use shaders::debug::{self, Draw, Line, Triangle};
use shaders::overlay::{self, Overlay};

mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

const COLOR: Format = Format::Rgba8Unorm;
const DEPTH: Format = Format::D32Float;

/// Draws the world of a [`Simulation`] over a view: collision shapes half transparent and lit from
/// the camera, lines such as joints over them, and both faint where the scene hides them.
///
/// Bodies show where [`Simulation::write`] shows their models. Joints and soft bodies are up to a
/// step ahead. Labels are left out; [`World::debug_draw`](jolt::World::debug_draw) captures them.
///
/// A painter draws over one view. Each frame, [`Self::draw`] comes before the view renders, and
/// [`Self::overlay`] runs in its [`display_linear`](orr::ViewHooks::display_linear) hook.
///
/// ```no_run
/// # fn example(
/// #     f: &mut orr::Frame<'_>,
/// #     view: &orr::LitView<'_>,
/// #     lighting: &orr::lighting::ViewLighting,
/// #     output: &orr::output::ViewOutput,
/// #     simulation: &mut orr_jolt::Simulation,
/// #     painter: &mut orr_jolt::DebugPainter,
/// # ) -> orr_jolt::Result<()> {
/// use orr_jolt::jolt::DebugDrawSettings;
///
/// let settings = DebugDrawSettings {
///     joints: true,
///     ..DebugDrawSettings::default()
/// };
/// painter.draw(f, view, simulation, &settings)?;
/// let mut overlay = |pass: &mut orr::output::HookPass<'_, '_>| painter.overlay(pass);
/// let mut hooks = orr::ViewHooks {
///     display_linear: Some(&mut overlay),
///     ..Default::default()
/// };
/// f.render_view(view, lighting, output, &mut hooks)?;
/// # Ok(())
/// # }
/// ```
pub struct DebugPainter {
    device: Device,
    triangles: VertexPipeline,
    lines: VertexPipeline,
    overlay: ComputePipeline,
    /// What Jolt drew last, kept for its memory.
    shapes: DebugFrame,
    targets: Option<Targets>,
    /// Whether the targets hold this frame's geometry.
    drawn: bool,
}

struct Targets {
    color: Target,
    depth: Target,
}

struct Target {
    texture: Texture,
    index: TextureIndex,
    device: Device,
}

impl Target {
    fn new(gpu: &Device, format: Format, extent: [u32; 2], usage: TextureUsage) -> Result<Self> {
        let desc = TextureDesc::d2(format, extent[0], extent[1], TextureUsage::SAMPLED | usage);
        let texture = gpu.create_texture(&desc, TextureMemory::Dedicated, "physics shapes")?;
        let slot = gpu.alloc_image_slot()?;
        Ok(Self {
            index: gpu.write_sampled(slot, &texture, &ViewDesc::default()),
            texture,
            device: gpu.clone(),
        })
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        self.device.free_image_slot_after_submitted(self.index.0);
    }
}

impl DebugPainter {
    /// Compiles the painter's pipelines.
    pub fn new(gpu: &Device) -> Result<Self> {
        let stage = |entry| ShaderStage::new(gpu, &debug::MODULE, entry, SpecData::default());
        let pipeline = |vertex, compare, name| {
            gpu.create_vertex_pipeline(
                &VertexPipelineDesc {
                    pixel: Some(stage("pixel")?),
                    colors: &[ColorTarget::new(COLOR)],
                    depth: Some(DepthTarget {
                        format: DEPTH,
                        compare,
                        write: true,
                    }),
                    ..VertexPipelineDesc::new(stage(vertex)?)
                },
                name,
            )
        };
        let main = ShaderStage::new(gpu, &overlay::MODULE, "main", SpecData::default())?;
        Ok(Self {
            device: gpu.clone(),
            triangles: pipeline("triangle_vertex", CompareOp::Greater, "physics shapes")?,
            // Over the shapes, which would hide the joints inside them.
            lines: pipeline("line_vertex", CompareOp::Always, "physics lines")?,
            overlay: gpu.create_compute_pipeline(&main, "physics overlay")?,
            shapes: DebugFrame::default(),
            targets: None,
            drawn: false,
        })
    }

    /// Draws what `settings` ask for as `view` will see it, into the painter's own targets, for
    /// [`Self::overlay`] to put over the view. Records into [`Frame::list`], so the frame's scenes
    /// must have been written.
    pub fn draw(
        &mut self,
        f: &mut Frame<'_>,
        view: &LitView<'_>,
        simulation: &mut Simulation,
        settings: &DebugDrawSettings,
    ) -> Result<()> {
        let extent = f.output_extent(view)?;
        let list = f.list()?;
        let fits = |t: &Targets| t.color.texture.desc().extent[..2] == extent;
        if !self.targets.as_ref().is_some_and(fits) {
            let target = |format, usage| Target::new(&self.device, format, extent, usage);
            let targets = Targets {
                color: target(COLOR, TextureUsage::COLOR)?,
                depth: target(DEPTH, TextureUsage::DEPTH)?,
            };
            list.discard(&targets.color.texture);
            list.discard(&targets.depth.texture);
            self.targets = Some(targets);
        }
        let targets = self.targets.as_ref().expect("made above");

        self.shapes.capture(simulation.world_mut(), settings);
        let (triangles, lines) = (self.shapes.triangles(), self.shapes.lines());
        let mut triangle_memory = self.upload(triangles.len())?;
        let mut line_memory = self.upload(lines.len())?;
        let mut root_memory = self.upload(1)?;
        let triangles_out = triangle_memory.as_mut_slice().expect("mapped");
        let lines_out = line_memory.as_mut_slice().expect("mapped");
        // The rest comes before the bodies.
        let bodies = self.shapes.bodies();
        let rest = bodies.first().map_or([triangles.len(), lines.len()], |b| {
            [b.triangles.start, b.lines.start]
        });
        let rest = (0..rest[0], 0..rest[1], Shift::still(view.position));
        let bodies = bodies.iter().map(|body| {
            let shift = Shift::of(simulation, body.body, view.position);
            (body.triangles.clone(), body.lines.clone(), shift)
        });
        for (of_triangles, of_lines, shift) in iter::once(rest).chain(bodies) {
            let out = triangles_out[of_triangles.clone()].iter_mut();
            for (out, triangle) in out.zip(&triangles[of_triangles]) {
                *out = Triangle {
                    vertices: triangle.vertices.map(|p| shift.apply(p)),
                    color: u32::from_le_bytes(triangle.color),
                };
            }
            let out = lines_out[of_lines.clone()].iter_mut();
            for (out, line) in out.zip(&lines[of_lines]) {
                *out = Line {
                    ends: [line.from, line.to].map(|p| shift.apply(p)),
                    color: u32::from_le_bytes(line.color),
                };
            }
        }
        let clip_from_view = view.projection.clip_from_view(UVec2::from(extent));
        let clip_from_world = clip_from_view * Mat4::from_quat(view.rotation.inverse());
        root_memory.as_mut_slice().expect("mapped")[0] = Draw {
            clip_from_world: clip_from_world.transpose().to_cols_array_2d(),
            triangles: triangle_memory.gpu(),
            lines: line_memory.gpu(),
            width: extent[0] as f32,
            height: extent[1] as f32,
            _pad0: 0,
            _pad1: 0,
        };
        let root = root_memory.gpu();

        list.begin_pass("physics_shapes", false);
        list.begin_rendering(&Rendering {
            extent,
            colors: &[ColorAttachment {
                texture: &targets.color.texture,
                load: ColorLoad::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            }],
            depth: Some(DepthAttachment {
                texture: &targets.depth.texture,
                load: DepthLoad::Clear(0.0),
                store: StoreOp::Store,
            }),
        });
        list.draw(&self.triangles, root, 3 * triangles.len() as u32, 1);
        list.draw(&self.lines, root, 6 * lines.len() as u32, 1);
        list.end_rendering();
        list.end_pass();
        list.barrier(
            Stages::COLOR_OUT | Stages::DEPTH,
            Stages::COMPUTE,
            Hazards::empty(),
        );
        self.drawn = true;
        Ok(())
    }

    /// Puts what [`Self::draw`] drew this frame over the view, and nothing if it drew nothing.
    pub fn overlay(&mut self, pass: &mut HookPass<'_, '_>) {
        if !std::mem::take(&mut self.drawn) {
            return;
        }
        let targets = self.targets.as_ref().expect("drawn into");
        let [width, height] = pass.extent;
        let root = Overlay {
            color: targets.color.index,
            depth: targets.depth.index,
            scene_depth: pass.depth,
            source: pass.source,
            image: pass.image,
            width,
            height,
            primaries: pass.primaries.id().into(),
            view: pass.view,
            _pad0: 0,
            _pad1: 0,
        };
        pass.cmd.begin_pass("physics_overlay", false);
        let groups = [width.div_ceil(8), height.div_ceil(8), 1];
        pass.cmd.dispatch_inline(&self.overlay, &root, groups);
        pass.cmd.end_pass();
    }
    /// Memory for `count` items of this frame, which goes away once the GPU has read it.
    fn upload<T: Pod>(&self, count: usize) -> Result<Allocation<T>> {
        let room = count.max(1) as u64;
        let memory = self
            .device
            .gpu_malloc(MemoryKind::Upload, room, "physics shapes");
        Ok(memory?)
    }
}

/// Takes what is drawn of a body from where the world has it to where it is shown, relative to the
/// camera.
struct Shift {
    from: DVec3,
    turn: Quat,
    to: Vec3,
}

impl Shift {
    fn still(camera: DVec3) -> Self {
        Self {
            from: camera,
            turn: Quat::IDENTITY,
            to: Vec3::ZERO,
        }
    }

    /// For the body with these [`BodyId::bits`](jolt::BodyId::bits).
    fn of(simulation: &Simulation, body: u32, camera: DVec3) -> Self {
        let Some([current, shown]) = simulation.shown_from(body) else {
            return Self::still(camera);
        };
        Self {
            from: current.position,
            turn: shown.rotation * current.rotation.inverse(),
            to: (shown.position - camera).as_vec3(),
        }
    }

    fn apply(&self, point: [Real; 3]) -> [f32; 3] {
        let point = DVec3::from_array(point.map(f64::from)) - self.from;
        (self.turn * point.as_vec3() + self.to).to_array()
    }
}
