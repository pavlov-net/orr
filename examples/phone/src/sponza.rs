//! Sponza under a sun and `orr_atmosphere`'s sky, set up as the `sponza` example has it, from a
//! pack and kernels the app ships with.

use std::f32::consts::FRAC_PI_2;
use std::time::Duration;

use orr::gpu::{
    DebugInfo, Device, DeviceDesc, QueueKind, QueueRequest, TimelinePoint, Variant, add_store,
};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec3, EulerRot, Quat, Vec3};
use orr::output::{
    AutoExposure, Display, DisplayRequest, Exposure, Gt7Params, LocalExposure, MetalFx,
    MeterWeights, Reconstruction, ResolvedDisplay, UiPass, ViewOutput,
};
use orr::pack::AssetId;
use orr::scene::{
    FrameStats, FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, Light,
    LoadState, MountId, PackSource, Projection, RendererDesc, SceneDesc, SceneId, TextureFilter,
    TransformGroupDesc, ViewHistoryId,
};
use orr::{FrameDesc, LitView, RenderedView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

use crate::device;
use crate::linked::KERNELS;

const PACK: &str = "Sponza.orr";
const MODEL: &str = "Sponza";
/// The scene's lowest vertex, m, where the atmosphere's ground plane sits.
const FLOOR: f64 = -1.012;
/// The direction of the sun, down the court's long axis so it reaches the narrow court's floor.
const SUN: Vec3 = Vec3::new(0.321_394, 0.939_693, -0.116_978);
const METER: MeterWeights = MeterWeights {
    histogram: 0.75,
    dome: 0.0,
    directional: 0.25,
};
const LOCAL_EXPOSURE: LocalExposure = LocalExposure { strength: 0.5 };
const TONEMAP: Gt7Params = Gt7Params {
    blend_ratio: 0.4,
    fade_start: 0.98,
    fade_end: 1.16,
    alpha: 0.25,
    mid_point: 0.7,
    linear_section: 0.3,
    toe_strength: 1.6,
};
const FOV_Y: f32 = 60.0;
const NEAR: f32 = 0.05;
/// Radians the view turns, and meters it moves, per pixel of a drag.
const LOOK_SCALE: f32 = 0.0012;
const WALK_SCALE: f32 = 0.004;

pub(crate) struct Sponza {
    // Before the renderer, whose device it draws with.
    display: Display,
    overlay: Overlay,
    sky: AtmosphereState,
    renderer: Renderer,
    mount: MountId,
    scene: Option<SceneId>,
    history: ViewHistoryId,
    /// The last frame's end on the render queue.
    last: Option<TimelinePoint>,
    time: f64,
    eye: DVec3,
    yaw: f32,
    pitch: f32,
}

impl Sponza {
    pub(crate) fn new(window: &Window) -> Self {
        let resources = device::resources();
        add_store(&resources.join("kernels"));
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
        let mut sky = AtmosphereState::new(
            &renderer.pipeline_jobs(),
            &Atmosphere::earth(DVec3::new(0.0, FLOOR, 0.0), Vec3::Y),
            0,
        )
        .expect("atmosphere");
        // The sun is in the sky from the first frame that records it.
        sky.skip_fades();
        let mount = renderer.mount(PackSource::File(resources.join(PACK)));
        let (eye, at) = (Vec3::new(6.0, 1.0, -0.4), Vec3::new(-10.0, 2.1, -0.4));
        let d = (at - eye).normalize();
        Self {
            display,
            overlay: Overlay::new(gpu, desc.frames_in_flight),
            sky,
            renderer,
            mount,
            scene: None,
            history,
            last: None,
            time: 0.0,
            eye: eye.as_dvec3(),
            yaw: (-d.x).atan2(-d.z),
            pitch: d.y.asin(),
        }
    }

    pub(crate) fn gpu_name(&self) -> String {
        self.renderer.device().caps().device_name.clone()
    }

    pub(crate) fn stats(&self) -> &FrameStats {
        self.renderer.stats()
    }

    /// Why [`Self::frame`] draws no image yet.
    pub(crate) fn waits_for(&self) -> String {
        match self.renderer.paths_outstanding() {
            _ if self.scene.is_none() => "loading the scene".into(),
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

    /// Puts the scene in place once its pack has loaded.
    fn place(&mut self) -> Option<SceneId> {
        match self.renderer.mount_state(self.mount) {
            LoadState::Ready => {}
            LoadState::Pending => return None,
            LoadState::Failed(e) => panic!("{PACK}: {e}"),
        }
        let model = self
            .renderer
            .model(self.mount, AssetId::from_name(MODEL))
            .expect("the scene's model");
        let desc = SceneDesc {
            global_instances: 1,
            ..SceneDesc::default()
        };
        let scene = self
            .renderer
            .create_scene(&desc, &SceneLightingSettings::default())
            .expect("scene");
        let listed = [scene];
        let f = self
            .renderer
            .begin_frame(FrameDesc {
                time: self.time(0.0),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("transform group");
        w.transforms(group, 0, 1).expect("transforms")[0] = Affine3::IDENTITY.into();
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
        let sun = w
            .add_light(&Light::Directional(solar_disc(SUN.normalize())))
            .expect("sun");
        self.sky.set_lights(&[sun]);
        w.set_environment(self.sky.data());
        w.set_medium(self.sky.data());
        drop(w);
        f.end().expect("end frame");
        Some(scene)
    }

    fn time(&self, delta: f64) -> FrameTime {
        FrameTime {
            absolute: self.time,
            delta: delta as f32,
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
    ) -> Option<(RenderedView, ResolvedDisplay)> {
        self.time += seconds;
        let time = self.time(seconds);
        if self.scene.is_none() {
            self.scene = self.place();
        }
        let Some(scene) = self.scene else {
            // Loading goes on in frames, even in empty ones.
            let f = self
                .renderer
                .begin_frame(FrameDesc {
                    time,
                    scenes: &[],
                    display: None,
                })
                .expect("begin frame");
            self.last = Some(f.end().expect("end frame"));
            return None;
        };
        let extent = self.display.window_extent().expect("a window's display");
        extent.set(size);
        let listed = [scene];
        let rotation = self.rotation();
        let mut f = self
            .renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: Some(&mut self.display),
            })
            .expect("begin frame");
        let id = f.id();
        let Some((resolved, extent)) = f.display() else {
            self.last = Some(f.end().expect("end frame"));
            return None;
        };
        self.overlay.layout(extent, time, text);
        let view = LitView {
            scene,
            history: self.history,
            position: self.eye,
            rotation,
            projection: Projection::Centered {
                fov_y: FOV_Y.to_radians(),
                near: NEAR,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: None,
            texture_filter: TextureFilter::Hardware,
            target: ViewTarget::Display,
        };
        let lighting = ViewLighting::default();
        let output = ViewOutput {
            exposure: Exposure::Auto(AutoExposure {
                references: Some(METER),
                ..AutoExposure::default()
            }),
            reconstruction,
            local_exposure: Some(LOCAL_EXPOSURE),
            gt7: TONEMAP,
            ..ViewOutput::default()
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| self.sky.record(c, &[]).expect("sky passes"))
            .expect("update scenes");
        let mut ui = |pass: &mut UiPass<'_, '_>| self.overlay.paint(pass, id);
        let mut hooks = ViewHooks {
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        let rendered = f
            .render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        self.last = Some(f.end().expect("end frame"));
        (!rendered.compiling).then_some((rendered, resolved))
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
