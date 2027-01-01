//! A scene on the GPU, and its frames.

use std::time::{Duration, Instant};

use orr::gpu::{
    Device, Format, QueueKind, Texture, TextureDesc, TextureMemory, TextureUsage, TimelinePoint,
};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, Vec3};
use orr::output::{
    Accumulator, Display, ExposureTelemetry, HookPass, Reconstruction, ScreenshotRequest, UiPass,
    ViewOutput,
};
use orr::pack::instance::InstancePageInfo;
use orr::pack::{AssetId, Class};
use orr::scene::{
    DirectionalLight, FrameTime, Lens, Light, LightId, PackSource, Projection, RendererDesc,
    SceneDesc, SceneId, TextureFilter, ViewHistoryId,
};
use orr::{FrameDesc, LitView, Renderer, SceneWriter, ViewHooks, ViewTarget};
use orr_atmosphere::{Aerosol, Atmosphere, AtmosphereState, MAX_SKY_LIGHTS, Ozone, Rayleigh};
use orr_cook::{Source, TextureSettings, Usage};
use orr_examples::fly::Camera;
use orr_examples::linked::KERNELS;
use orr_examples::scene::{direction, sun};
use orr_examples::{
    StartingReconstruction, Workers, entries, fixed_time, try_device, try_mount_all_at,
    try_read_blob,
};

use crate::args::Look;
use crate::look::Picture;
use crate::play::{Cast, Clock, Player};
use crate::scene::Scene;
use crate::sound::Sound;
use crate::{Result, cook, stop};

/// The frame id the scene is created after, so that renders repeat.
const FIRST_FRAME: u64 = 60;
const DOME: &str = "dome";
/// How long loading may take before the log says why.
const LONG_LOAD: Duration = Duration::from_secs(5);
/// The most frames that a render waits for what streams in.
const LOADING_FRAMES: u32 = 1200;
/// How long the GPU may take for the frames that are under way.
const PATIENCE: Duration = Duration::from_secs(120);

// Dropped in this order: what the renderer's frames use goes before it, and it before its workers.
pub(crate) struct Session {
    pub(crate) player: Player,
    /// Whether the scene has a sky.
    pub(crate) skies: bool,
    pub(crate) sky: AtmosphereState,
    pub(crate) atmosphere: Atmosphere,
    pub(crate) suns: Vec<Sun>,
    pub(crate) mean: Accumulator,
    /// What plays in each frame, where anything does.
    pub(crate) sound: Option<Sound>,
    pub(crate) renderer: Renderer,
    _workers: Workers,
    pub(crate) gpu: &'static Device,
    /// What frames without a display render into.
    image: Option<Texture>,
    /// The last frame.
    last: Option<TimelinePoint>,
    pub(crate) stage: SceneId,
    pub(crate) history: ViewHistoryId,
    pub(crate) clock: Clock,
    /// Whether anything in the scene may move.
    pub(crate) moves: bool,
    /// Whether frames can be denoised.
    pub(crate) denoises: bool,
    pub(crate) frames_in_flight: u32,
    /// Seconds on the renderer's clock.
    now: f64,
    /// The exposure of the newest completed frame.
    pub(crate) exposure: Option<ExposureTelemetry>,
}

/// A distant light that shows in the sky.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Sun {
    /// None until a frame has added it.
    pub(crate) id: Option<LightId>,
    /// Whether it is the scene's own.
    pub(crate) scene: bool,
    pub(crate) light: DirectionalLight,
}

/// Draws over a frame's image, given the frame's id.
type DrawUi<'a> = dyn FnMut(&mut UiPass<'_, '_>, u64) + 'a;

/// One frame.
pub(crate) struct Shot<'a> {
    pub(crate) eye: Camera,
    pub(crate) near: f32,
    pub(crate) lens: Lens,
    pub(crate) lighting: &'a ViewLighting,
    pub(crate) output: &'a ViewOutput,
    /// Seconds after the start of the scene.
    pub(crate) seconds: f64,
    /// How often that was moved by hand.
    pub(crate) seeks: u32,
    /// Seconds since the last frame, by which exposure adapts.
    pub(crate) delta: f32,
    /// How many seconds of the scene pass in one: 0 while it is paused.
    pub(crate) speed: f32,
    /// Whether nothing carries over from the last frame.
    pub(crate) cut: bool,
    pub(crate) screenshot: Option<ScreenshotRequest>,
    pub(crate) probe: Option<[u32; 2]>,
    pub(crate) ui: Option<&'a mut DrawUi<'a>>,
}

impl<'a> Shot<'a> {
    pub(crate) fn of(picture: &'a Picture, seconds: f64, delta: f32) -> Self {
        Self {
            eye: picture.eye,
            near: picture.near,
            lens: picture.lens,
            lighting: &picture.lighting,
            output: &picture.output,
            seconds,
            seeks: 0,
            delta,
            speed: 1.0,
            cut: false,
            screenshot: None,
            probe: None,
            ui: None,
        }
    }
}

/// The GPU, or why there is none to use.
pub(crate) fn gpu() -> Result<&'static Device> {
    let gpu = try_device().map_err(|e| format!("{e}; `orr doctor` says what is missing"))?;
    Ok(gpu)
}

impl Session {
    /// Loads `scene`. Without a window it waits until every kernel has compiled, so that each frame
    /// has its light.
    pub(crate) fn new(scene: &Scene, look: &Look, picture: &Picture, window: bool) -> Result<Self> {
        let light = &look.light;
        let dome = match &light.dome {
            Some(path) => {
                let settings = TextureSettings {
                    usage: Usage::Environment {
                        light_threshold: None,
                        max_lights: 0,
                    },
                    ..TextureSettings::default()
                };
                let path = path.clone();
                Some(cook::one(DOME, Source::Texture { path, settings })?)
            }
            None => None,
        };
        let gpu = gpu()?;
        // A window can turn it on later.
        let denoiser = (window || picture.output.reconstruction != Reconstruction::Off)
            .then(StartingReconstruction::new);
        let mut desc = RendererDesc {
            kernels: &KERNELS,
            ..RendererDesc::default()
        };
        if let Some(page) = entries(&scene.archive, Class::InstancePage).next() {
            let page = InstancePageInfo::parse(&try_read_blob(&scene.archive, page, 0)?)?;
            desc.cell_log2 = page.header.cell_log2;
        }
        stop::check()?;
        // Goes after the renderer if this fails.
        let _finished = Finished(gpu);
        let mut renderer = Renderer::new(gpu, desc)?;
        let workers = Workers::machine(renderer.loading());
        let dome = dome.map(PackSource::Memory);
        // Which starts to compile the kernels.
        let history = renderer.create_view_history()?;
        let sources = std::iter::once(scene.source.clone()).chain(dome).collect();
        let started = Instant::now();
        let mut said = false;
        let mut waiting = || {
            if !said && started.elapsed() > LONG_LOAD {
                log::info!("still loading; the first time, compiling the kernels takes minutes");
                said = true;
            }
            stop::check().map_err(|e| e.to_string())
        };
        // Before the mount, which would take a different number of frames each time beside them.
        if !window {
            while renderer.paths_outstanding() > 0 {
                waiting()?;
                std::thread::sleep(Duration::from_millis(10));
            }
            renderer.wait_paths()?;
        }
        let (mounts, frame) = try_mount_all_at(&mut renderer, sources, FIRST_FRAME, &mut waiting)?;
        let denoises = denoiser.is_some_and(|d| d.enable(&mut renderer));
        let mut cast = Cast::new(&renderer, mounts[0], scene, &look.motion, picture.size)?;
        let dome = match mounts.get(1) {
            Some(&mount) => Some(renderer.dome(mount, AssetId::from_name(DOME))?),
            None => None,
        };
        if dome.is_some() {
            cast.remove_domes();
        }
        let stage =
            renderer.create_scene(&SceneDesc::default(), &SceneLightingSettings::default())?;
        let skies = !(light.no_sky || dome.is_some() || cast.has_domes());
        let atmosphere = Atmosphere {
            height_fog: light.fog,
            ..match skies {
                true => clear_day(),
                false => no_air(),
            }
        };
        let mut sky = AtmosphereState::new(&renderer.pipeline_jobs(), &atmosphere, 0)?;
        sky.skip_fades();

        let frame = frame + 1;
        let listed = [stage];
        let f = renderer.begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })?;
        let mut w = f.scene(stage)?;
        let (player, lights) = cast.place(&mut w)?;
        let mut suns: Vec<Sun> = (lights.suns.into_iter())
            .map(|(id, light)| Sun {
                id: Some(id),
                scene: true,
                light,
            })
            .collect();
        if let Some(dome) = &dome {
            w.add_dome(dome);
        }
        if suns.is_empty() && (light.sun.is_some() || (lights.dark && skies)) {
            log::info!("the scene has no sun, so it gets one");
            let light = sun();
            suns.push(Sun {
                id: Some(w.add_light(&Light::Directional(light))?),
                scene: false,
                light,
            });
        }
        if let (Some(angles), Some(sun)) = (light.sun, suns.first_mut()) {
            sun.light.direction_to_light = direction(angles.map(|a| a as f32));
            if let Some(id) = sun.id {
                w.set_light(id, &Light::Directional(sun.light))?;
            }
        }
        if suns.len() > MAX_SKY_LIGHTS {
            log::warn!("the sky shows {MAX_SKY_LIGHTS} of {} suns", suns.len());
            suns.truncate(MAX_SKY_LIGHTS);
        }
        // Without a sky they still light its fog.
        sky.set_lights(&sun_ids(&suns));
        w.set_environment(sky.data());
        w.set_medium(sky.data());
        drop(w);
        f.end()?;

        let frames_in_flight = desc.frames_in_flight;
        let length = scene.seconds;
        let image = match window {
            true => None,
            false => {
                let [w, h] = picture.size;
                let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
                let desc = TextureDesc::d2(Format::Rgba8Unorm, w, h, usage);
                Some(gpu.create_texture(&desc, TextureMemory::Dedicated, "orr image")?)
            }
        };
        Ok(Self {
            image,
            last: None,
            moves: length > 0.0 || player.moves(),
            player,
            skies,
            sky,
            atmosphere,
            suns,
            mean: Accumulator::new(gpu, frames_in_flight, 0)?,
            sound: None,
            renderer,
            _workers: workers,
            gpu,
            stage,
            history,
            clock: Clock {
                length,
                looping: look.motion.looping,
            },
            denoises,
            frames_in_flight,
            now: fixed_time(frame).absolute,
            exposure: None,
        })
    }

    /// Renders a frame, into the session's own image without a display, and returns its id.
    pub(crate) fn frame(&mut self, display: Option<&mut Display>, shot: Shot<'_>) -> Result<u64> {
        self.frame_with(display, shot, |_, _| Ok(()))
    }

    /// The same, after `edit` has changed the scene.
    pub(crate) fn frame_with(
        &mut self,
        display: Option<&mut Display>,
        shot: Shot<'_>,
        edit: impl FnOnce(&mut SceneWriter<'_>, &mut AtmosphereState) -> Result<()>,
    ) -> Result<u64> {
        stop::check()?;
        self.now += f64::from(shot.delta);
        let listed = [self.stage];
        let offscreen = display.is_none();
        let mut f = self.renderer.begin_frame(FrameDesc {
            time: FrameTime {
                absolute: self.now,
                delta: shot.delta,
            },
            scenes: &listed,
            display,
        })?;
        let id = f.id();
        self.exposure = f.exposure_telemetry(self.history);
        let mut w = f.scene(self.stage)?;
        edit(&mut w, &mut self.sky)?;
        self.player.play(&mut w, shot.seconds, self.clock)?;
        drop(w);
        let (extent, target) = match (f.display(), &self.image) {
            (Some((_, extent)), _) => (extent, ViewTarget::Display),
            (None, Some(image)) if offscreen => {
                let [w, h, _] = image.desc().extent;
                ([w, h], ViewTarget::Texture(image))
            }
            // A window that shows nothing now.
            _ => {
                if let Some(sound) = &mut self.sound {
                    sound.update(&mut f, self.stage, &shot, self.clock)?;
                }
                self.last = Some(f.end()?);
                return Ok(id);
            }
        };
        let view = LitView {
            scene: self.stage,
            history: self.history,
            position: shot.eye.position,
            rotation: shot.eye.rotation(),
            projection: Projection::Centered {
                fov_y: shot.eye.fov_y,
                near: shot.near,
            },
            lens: shot.lens,
            camera_cut: shot.cut,
            not_rendering_scene: false,
            screenshot: shot.screenshot,
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let mut output = shot.output.clone();
        if !self.denoises {
            output.reconstruction = Reconstruction::Off;
        }
        f.prepare_view(&view, shot.lighting, &output)?;
        if let Some(pixel) = shot.probe {
            f.probe(self.history, pixel);
        }
        let mut recorded = Ok(());
        f.update_scenes(&mut |c| recorded = self.sky.record(c, &[]))?;
        recorded?;
        if let Some(sound) = &mut self.sound {
            sound.update(&mut f, self.stage, &shot, self.clock)?;
        }
        let mut mean = match shot.lighting.reference {
            Some(_) => Some(self.mean.hook(id, extent, false)?),
            None => None,
        };
        let mut shown = shot.ui;
        let mut ui = |pass: &mut UiPass<'_, '_>| {
            if let Some(ui) = shown.as_mut() {
                ui(pass, id);
            }
        };
        let mut hooks = ViewHooks {
            scene_referred: (mean.as_mut()).map(|m| m as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        f.render_view(&view, shot.lighting, &output, &mut hooks)?;
        self.last = Some(f.end()?);
        if let Some(sound) = &mut self.sound {
            sound.mix(&mut self.renderer)?;
        }
        Ok(id)
    }

    /// Renders `frames` frames that nobody sees, and more while what they show still streams in, the
    /// `i`th as `shot(i)`. Calls `after` after each.
    pub(crate) fn settle<'a>(
        &mut self,
        frames: u32,
        shot: impl Fn(u32) -> Shot<'a>,
        mut after: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<()> {
        // One at least, which asks for what it shows.
        let frames = frames.max(1);
        for i in 0..frames + LOADING_FRAMES {
            if i >= frames && !self.renderer.residency().busy() {
                return Ok(());
            }
            self.frame(None, shot(i))?;
            after(self)?;
        }
        log::warn!("not all of the scene has streamed in; it may not fit the GPU's memory");
        Ok(())
    }

    /// The id of the last frame that the GPU is known to have finished.
    pub(crate) fn completed(&self) -> u64 {
        self.renderer.stats().frame
    }

    /// Waits for the last frame. Fails if it did not run whole.
    pub(crate) fn wait(&self) -> Result<()> {
        if let Some(point) = self.last {
            let queue = self.gpu.queue(QueueKind::Render);
            let queue = queue.ok_or("the device has no render queue")?;
            queue.wait(point, PATIENCE)?;
        }
        Ok(())
    }
}

/// Waits for what the GPU has to do when it goes, however that is.
struct Finished(&'static Device);

impl Drop for Finished {
    fn drop(&mut self) {
        if let Err(e) = self.0.wait_submitted(PATIENCE) {
            log::warn!("{e}");
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // Before what its frames use goes.
        drop(Finished(self.gpu));
    }
}

/// The ids of the suns that a frame has added.
pub(crate) fn sun_ids(suns: &[Sun]) -> Vec<LightId> {
    suns.iter().filter_map(|s| s.id).collect()
}

pub(crate) fn clear_day() -> Atmosphere {
    Atmosphere {
        // The sky away from the sun stays blue at dusk.
        aerosol: Aerosol::clean_continental(),
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    }
}

/// An atmosphere that neither shows nor takes any light.
fn no_air() -> Atmosphere {
    let earth = Atmosphere::earth(DVec3::ZERO, Vec3::Y);
    Atmosphere {
        ground_albedo: Vec3::ZERO,
        rayleigh: Rayleigh {
            density: 0.0,
            ..earth.rayleigh
        },
        aerosol: Aerosol {
            optical_depth_550: 0.0,
            ..earth.aerosol
        },
        ozone: Ozone {
            column: 0.0,
            ..earth.ozone
        },
        night_background: false,
        ..earth
    }
}
