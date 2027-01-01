//! The window's view: the device, the display, the sky and the overlay, and the one scene it shows
//! at a time, from packs and kernels the app ships with.

use std::f32::consts::FRAC_PI_2;
use std::time::Duration;

use orr::gpu::{
    DebugInfo, Device, DeviceDesc, QueueKind, QueueRequest, TimelinePoint, Variant, add_store,
};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, EulerRot, Quat, Vec3};
use orr::output::{
    Display, DisplayRequest, MetalFx, Reconstruction, ResolvedDisplay, UiPass, ViewOutput,
};
use orr::scene::{
    DirectionalLight, FrameStats, FrameTime, Lens, Light, LoadState, ModelId, MountId, PackSource,
    Projection, RendererDesc, SceneDesc, SceneId, TextureFilter, ViewHistoryId,
};
use orr::{FrameDesc, LitView, RenderedView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::{Atmosphere, AtmosphereState};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

use crate::forest::Forest;
use crate::linked::KERNELS;
use crate::{device, forest, sponza};

const NEAR: f32 = 0.05;
/// Radians the view turns, and meters it moves, per pixel of a drag.
const LOOK_SCALE: f32 = 0.0012;
const WALK_SCALE: f32 = 0.004;

/// The scenes the app ships with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Which {
    Sponza,
    Forest,
}

/// Where a scene's pack is, and how it is lit and looked at.
pub(crate) struct Place {
    pub(crate) pack: &'static str,
    pub(crate) eye: DVec3,
    pub(crate) at: DVec3,
    pub(crate) fov_y: f32,
    pub(crate) atmosphere: Atmosphere,
    pub(crate) sun: DirectionalLight,
    pub(crate) scene: SceneDesc,
    pub(crate) output: ViewOutput,
}

/// What a scene shows.
enum Content {
    Sponza(ModelId),
    Forest(Forest),
}

/// A mounted pack and the scene made of it once it has loaded.
struct Stage {
    mount: MountId,
    sky: AtmosphereState,
    scene: Option<(SceneId, Content)>,
    /// Whether the next image is the scene's first.
    cut: bool,
}

pub(crate) struct View {
    // Before the renderer, whose device it draws with.
    display: Display,
    overlay: Overlay,
    which: Which,
    place: Place,
    stage: Option<Stage>,
    /// Frames to end before the last scene's memory is free and the next scene's pack mounts.
    clearing: u32,
    renderer: Renderer,
    history: ViewHistoryId,
    /// Why the forest's packs don't mount.
    pub(crate) failed: Option<String>,
    /// The last frame's end on the render queue.
    last: Option<TimelinePoint>,
    time: f64,
    eye: DVec3,
    yaw: f32,
    pitch: f32,
}

impl View {
    pub(crate) fn new(window: &Window, which: Which) -> Self {
        add_store(&device::resources().join("kernels"));
        let gpu = &Device::new(&DeviceDesc {
            name: "orr-phone",
            pipeline_store: Some(&device::home("Library/Caches/pipelines")),
            queues: QueueRequest {
                render_compute: true,
                async_compute: true,
                copy: true,
                present: true,
            },
            // What `ios/build.sh` compiles the kernels as.
            kernels: Some(Variant {
                micromaps: true,
                debug: DebugInfo::Off,
                ..Variant::PLAIN
            }),
            ..DeviceDesc::from_env().expect("device settings")
        })
        .expect("device");
        let desc = RendererDesc {
            kernels: &KERNELS,
            ..RendererDesc::default()
        };
        let display = Display::new(
            gpu,
            window.window_handle().expect("window handle").as_raw(),
            window.display_handle().expect("display handle").as_raw(),
            &DisplayRequest::default(),
            desc.frames_in_flight,
        )
        .expect("display");
        let mut renderer = Renderer::new(gpu, desc).expect("renderer");
        lend_threads(&renderer);
        let history = renderer.create_view_history().expect("view history");
        if !renderer.set_reconstruction(MetalFx::new(gpu)) {
            log::warn!("no MetalFX denoiser here, so the view shows every path's noise");
        }
        let mut view = Self {
            display,
            overlay: Overlay::new(gpu, desc.frames_in_flight),
            which,
            place: place(which),
            stage: None,
            clearing: 0,
            renderer,
            history,
            failed: None,
            last: None,
            time: 0.0,
            eye: DVec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
        };
        view.look_at_place();
        view
    }

    fn look_at_place(&mut self) {
        let d = (self.place.at - self.place.eye).as_vec3().normalize();
        self.eye = self.place.eye;
        self.yaw = (-d.x).atan2(-d.z);
        self.pitch = d.y.asin();
    }

    pub(crate) fn which(&self) -> Which {
        self.which
    }

    /// Takes the scene away and shows `which` once its memory is free.
    pub(crate) fn show(&mut self, which: Which) {
        self.wait_idle();
        if let Some(stage) = self.stage.take() {
            if let Some((scene, content)) = stage.scene {
                self.renderer.destroy_scene(scene);
                if let Content::Forest(mut forest) = content {
                    forest.unmount(&mut self.renderer);
                }
            }
            self.renderer.unmount(stage.mount);
        }
        self.failed = None;
        self.clearing = CLEARING_FRAMES;
        self.which = which;
        self.place = place(which);
        self.look_at_place();
    }

    pub(crate) fn gpu_name(&self) -> String {
        self.renderer.device().caps().device_name.clone()
    }

    pub(crate) fn stats(&self) -> &FrameStats {
        self.renderer.stats()
    }

    /// The forest, while it is shown.
    pub(crate) fn forest(&mut self) -> Option<&mut Forest> {
        match &mut self.stage.as_mut()?.scene.as_mut()?.1 {
            Content::Forest(f) => Some(f),
            Content::Sponza(_) => None,
        }
    }

    /// Whether the trees wanted of the forest are planted and loaded.
    pub(crate) fn forest_loaded(&self) -> bool {
        let scene = self.stage.as_ref().and_then(|s| s.scene.as_ref());
        matches!(scene, Some((_, Content::Forest(f))) if f.loaded(&self.renderer))
    }

    /// Why [`Self::frame`] draws no image yet.
    pub(crate) fn waits_for(&self) -> String {
        let scene = self.stage.as_ref().and_then(|s| s.scene.as_ref());
        match self.renderer.paths_outstanding() {
            _ if scene.is_none() => "loading the scene".into(),
            0 => "starting".into(),
            n => format!("compiling {n} path tracing pipelines"),
        }
    }

    fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// Turns the view by a drag of `x`, `y` pixels.
    pub(crate) fn look(&mut self, x: f32, y: f32) {
        self.yaw += x * LOOK_SCALE;
        self.pitch = (self.pitch + y * LOOK_SCALE).clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    /// Moves the view by a drag of `x`, `y` pixels, which pulls the scene along.
    pub(crate) fn walk(&mut self, x: f32, y: f32) {
        let by = self.rotation() * Vec3::new(-x, 0.0, -y) * WALK_SCALE;
        self.eye += by.as_dvec3();
    }

    /// Waits until the GPU is done with every frame.
    pub(crate) fn wait_idle(&self) {
        self.display.wait_idle();
        if let Some(last) = self.last {
            let queue = self.renderer.device().queue(QueueKind::Render);
            queue
                .expect("render queue")
                .wait(last, Duration::from_secs(4))
                .expect("wait");
        }
    }

    fn time(&self, delta: f64) -> FrameTime {
        FrameTime {
            absolute: self.time,
            delta: delta as f32,
        }
    }

    /// Mounts the scene's pack once the scene before it is gone, and puts the scene in place once
    /// the pack has loaded.
    fn load(&mut self) -> Result<(), orr::Error> {
        let Some(stage) = &mut self.stage else {
            if self.clearing > 0 {
                self.clearing -= 1;
                return Ok(());
            }
            let jobs = self.renderer.pipeline_jobs();
            let mut sky =
                AtmosphereState::new(&jobs, &self.place.atmosphere, 0).expect("atmosphere");
            // The sun is in the sky from the first frame that records it.
            sky.skip_fades();
            let pack = device::resources().join(self.place.pack);
            self.stage = Some(Stage {
                mount: self.renderer.mount(PackSource::File(pack)),
                sky,
                scene: None,
                cut: true,
            });
            return Ok(());
        };
        if let Some((_, content)) = &mut stage.scene {
            if let Content::Forest(forest) = content {
                self.failed = forest.mount(&mut self.renderer).err();
            }
            return Ok(());
        }
        match self.renderer.mount_state(stage.mount) {
            LoadState::Ready => {}
            LoadState::Pending => return Ok(()),
            LoadState::Failed(e) => panic!("{}: {e}", self.place.pack),
        }
        let mut content = match self.which {
            Which::Sponza => Content::Sponza(sponza::model(&self.renderer, stage.mount)),
            Which::Forest => Content::Forest(Forest::new(&mut self.renderer, stage.mount)),
        };
        let scene = self
            .renderer
            .create_scene(&self.place.scene, &SceneLightingSettings::default())?;
        let time = FrameTime {
            absolute: self.time,
            delta: 0.0,
        };
        match fill(
            &mut self.renderer,
            scene,
            time,
            &self.place,
            &mut content,
            &mut stage.sky,
        ) {
            Ok(end) => {
                self.last = Some(end);
                stage.scene = Some((scene, content));
                Ok(())
            }
            Err(e) => {
                self.renderer.destroy_scene(scene);
                Err(e)
            }
        }
    }

    /// Draws a frame `seconds` after the last with `text` over it. Returns none while there is no
    /// image to show.
    pub(crate) fn frame(
        &mut self,
        size: [u32; 2],
        reconstruction: Reconstruction,
        seconds: f64,
        text: &str,
    ) -> Result<Option<(RenderedView, ResolvedDisplay)>, orr::Error> {
        self.time += seconds;
        let time = self.time(seconds);
        self.load()?;
        let rotation = self.rotation();
        let Some(Stage {
            sky,
            cut,
            scene: Some((scene, content)),
            ..
        }) = &mut self.stage
        else {
            // Loading goes on in frames, even in empty ones.
            let f = self.renderer.begin_frame(FrameDesc {
                time,
                scenes: &[],
                display: None,
            })?;
            self.last = Some(f.end()?);
            return Ok(None);
        };
        let scene = *scene;
        let extent = self.display.window_extent().expect("a window's display");
        extent.set(size);
        let listed = [scene];
        let mut f = self.renderer.begin_frame(FrameDesc {
            time,
            scenes: &listed,
            display: Some(&mut self.display),
        })?;
        let id = f.id();
        let Some((resolved, extent)) = f.display() else {
            self.last = Some(f.end()?);
            return Ok(None);
        };
        self.overlay.layout(extent, time, text);
        let view = LitView {
            scene,
            history: self.history,
            position: self.eye,
            rotation,
            projection: Projection::Centered {
                fov_y: self.place.fov_y,
                near: NEAR,
            },
            lens: Lens::default(),
            camera_cut: *cut,
            not_rendering_scene: false,
            screenshot: None,
            texture_filter: TextureFilter::Hardware,
            target: ViewTarget::Display,
        };
        let lighting = ViewLighting::default();
        let output = ViewOutput {
            reconstruction,
            ..self.place.output.clone()
        };
        f.prepare_view(&view, &lighting, &output)?;
        let sways = match content {
            Content::Forest(forest) => {
                forest.plant(&mut f.scene(scene)?)?;
                forest.sways()
            }
            Content::Sponza(_) => Vec::new(),
        };
        let mut swayed = Ok(());
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            swayed = c.sway(&sways, None);
        })?;
        swayed?;
        let mut ui = |pass: &mut UiPass<'_, '_>| self.overlay.paint(pass, id);
        let mut hooks = ViewHooks {
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        let rendered = f.render_view(&view, &lighting, &output, &mut hooks)?;
        self.last = Some(f.end()?);
        *cut = false;
        Ok((!rendered.compiling).then_some((rendered, resolved)))
    }
}

/// Puts `content` in the new `scene` of `place`, under its sun and `sky`, in a frame at `time`, whose
/// end it returns.
fn fill(
    renderer: &mut Renderer,
    scene: SceneId,
    time: FrameTime,
    place: &Place,
    content: &mut Content,
    sky: &mut AtmosphereState,
) -> Result<TimelinePoint, orr::Error> {
    let listed = [scene];
    let f = renderer.begin_frame(FrameDesc {
        time,
        scenes: &listed,
        display: None,
    })?;
    let mut w = f.scene(scene)?;
    match content {
        Content::Sponza(model) => sponza::stand(&mut w, *model, 1000.0)?,
        Content::Forest(forest) => forest.lay(&mut w)?,
    }
    let sun = w.add_light(&Light::Directional(place.sun))?;
    sky.set_lights(&[sun]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.end()
}

/// Empty frames after which the renderer has let go of a scene that no frame on the GPU shows.
const CLEARING_FRAMES: u32 = 4;

fn place(which: Which) -> Place {
    match which {
        Which::Sponza => sponza::place(),
        Which::Forest => forest::place(),
    }
}

/// Gives the renderer's loading, pipeline compiles among it, a thread per core but the one that
/// draws. They run until the process ends.
fn lend_threads(renderer: &Renderer) {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    for i in 0..cores.saturating_sub(1).max(2) {
        let loading = renderer.loading();
        std::thread::Builder::new()
            .name(format!("loading worker {i}"))
            .spawn(move || loading.run_worker())
            .expect("spawning a loading worker");
    }
}

/// Text in the top left corner of the view.
struct Overlay {
    ctx: egui::Context,
    painter: orr_egui::Painter,
    textures: egui::TexturesDelta,
    primitives: Vec<egui::ClippedPrimitive>,
    pixels_per_point: f32,
}

impl Overlay {
    fn new(gpu: &Device, frames_in_flight: u32) -> Self {
        Self {
            ctx: egui::Context::default(),
            painter: orr_egui::Painter::new(gpu, frames_in_flight).expect("painter"),
            textures: egui::TexturesDelta::default(),
            primitives: Vec::new(),
            pixels_per_point: 1.0,
        }
    }

    fn layout(&mut self, extent: [u32; 2], time: FrameTime, text: &str) {
        use egui::{Align2, Area, Color32, Frame, Id, Pos2, RawInput, Rect, RichText, vec2};
        let [w, h] = extent.map(|n| n as f32);
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w, h))),
            time: Some(time.absolute),
            predicted_dt: time.delta,
            ..RawInput::default()
        };
        // The margin clears the camera cutout, at a side of a phone held flat.
        let margin = vec2(0.08 * w, 0.03 * h);
        let out = self.ctx.run_ui(input, |ui| {
            Area::new(Id::unique("figures"))
                .anchor(Align2::LEFT_TOP, margin)
                .show(ui.ctx(), |ui| {
                    Frame::new()
                        .fill(Color32::from_black_alpha(160))
                        .inner_margin(0.01 * h)
                        .show(ui, |ui| {
                            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                            let size = 0.028 * h;
                            ui.label(RichText::new(text).size(size).color(Color32::WHITE));
                        });
                });
        });
        self.primitives = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        self.pixels_per_point = out.pixels_per_point;
        self.textures.append(out.textures_delta);
    }

    fn paint(&mut self, pass: &mut UiPass<'_, '_>, frame: u64) {
        self.painter
            .update_textures(pass.cmd, frame, std::mem::take(&mut self.textures))
            .expect("egui textures");
        self.painter
            .paint(
                pass.cmd,
                frame,
                &mut pass.layer,
                &self.primitives,
                self.pixels_per_point,
            )
            .expect("egui paint");
    }
}
