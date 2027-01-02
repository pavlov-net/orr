//! What the options about the picture ask of the renderer.

use orr::lighting::{
    GuideKind, LightingDebugView, ReferenceSettings, ThinLens, TracedKind, ViewLighting,
};
use orr::math::camera::rh::view as looking;
use orr::math::{Quat, Vec3};
use orr::output::{
    AutoWhiteBalance, Exposure, OutputDebug, Reconstruction, UpscaleMode, UpscaleQuality,
    ViewOutput, ev100_from_exposure,
};
use orr::pack::Aabb;
use orr::pack::layout::{CameraFrame, CameraSource};
use orr::scene::{DepthOfField, Focus, Lens, Projection};
use orr_examples::fly::Camera;
use orr_examples::scene::FOV_Y;

use crate::Result;
use crate::args::{Level, Look, Pass};
use crate::scene::Scene;

const WIDTH: u32 = 1920;
/// The image's width over its height where the camera leaves it open.
const ASPECT: f32 = 16.0 / 9.0;
/// The direction from a scene without a camera to the one that frames it.
const FRAMING_VIEW: Vec3 = Vec3::new(0.5, 0.35, 1.0);
/// m
const NEAR: f32 = 0.05;
/// Frames of the reference that its mean leaves out, while exposure settles.
pub(crate) const REFERENCE_SETTLE: u32 = 30;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;
/// Real-time depth of field's largest circle of confusion, as a share of the image's height.
const MAX_COC: f32 = 0.04;

/// What is seen, and how it renders.
pub(crate) struct Picture {
    pub(crate) eye: Camera,
    pub(crate) near: f32,
    /// The middle of the scene, if the camera frames it.
    pub(crate) center: Vec3,
    pub(crate) size: [u32; 2],
    pub(crate) lens: Lens,
    pub(crate) lighting: ViewLighting,
    pub(crate) output: ViewOutput,
}

impl Picture {
    /// The picture that the options ask for. `framing` looks at the whole scene, whatever cameras it
    /// has.
    pub(crate) fn new(
        scene: &Scene,
        look: &Look,
        pass: Option<Pass>,
        framing: bool,
    ) -> Result<Self> {
        let mut picture = Self::real_time(scene, look, framing)?;
        if look.quality.quality == Level::Reference {
            picture = picture.reference(look);
        }
        if let Some(pass) = pass {
            picture.lighting.debug_view = pass.into();
            match picture.lighting.debug_view {
                LightingDebugView::Guide(_) => picture.show_values(),
                LightingDebugView::Traced(kind) => {
                    picture.output = orr_examples::traced_output(kind);
                    picture.lens.shutter = 0.0;
                }
                _ => {}
            }
        }
        Ok(picture)
    }

    /// The same in real time, whatever quality the options ask for.
    pub(crate) fn real_time(scene: &Scene, look: &Look, framing: bool) -> Result<Self> {
        let quality = &look.quality;
        let named = look.lens.camera.as_deref();
        let picked = match look.lens.view {
            None if !framing => pick_camera(scene, named)?,
            _ => None,
        };
        let mut center = Vec3::ZERO;
        let (eye, near) = match (look.lens.view, picked) {
            (Some(eye), _) => (eye, NEAR),
            (None, Some(c)) => {
                log::info!("camera {}", c.name);
                let eye = Camera::placed("scene", c.position, c.rotation, c.frame.fov_y());
                (eye, c.near)
            }
            (None, None) => {
                let bounds = scene.bounds()?;
                let (lo, hi) = match bounds == Aabb::EMPTY {
                    true => (Vec3::NEG_ONE, Vec3::ONE),
                    false => (Vec3::from(bounds.min), Vec3::from(bounds.max)),
                };
                center = (lo + hi) * 0.5;
                frame(center, ((hi - lo).length() * 0.5).max(0.01))
            }
        };
        let frame = picked.map(|c| c.frame);
        let lens = lens(look, frame)?;
        let aspect = frame.and_then(CameraFrame::aspect).unwrap_or(ASPECT);
        // A video's sides are even.
        let height = ((WIDTH as f32 / aspect).round() as u32).next_multiple_of(2);
        let default = ViewLighting::default();
        Ok(Self {
            eye,
            near,
            center,
            size: look.size.unwrap_or([WIDTH, height]),
            lens,
            lighting: ViewLighting {
                seed: quality.seed,
                max_bounces: quality.bounces.unwrap_or(default.max_bounces),
                ..default
            },
            output: output(look),
        })
    }

    /// Shows values of the surfaces, which nothing should light, expose or blur.
    fn show_values(&mut self) {
        self.lighting.reference = None;
        self.output = ViewOutput {
            reconstruction: Reconstruction::Off,
            exposure: Exposure::Manual {
                ev100: ev100_from_exposure(1.0),
            },
            debug: OutputDebug::Linear,
            ..ViewOutput::default()
        };
        self.lens = Lens {
            shutter: 0.0,
            glare: None,
            ..Lens::default()
        };
    }

    /// This picture as the reference renders it.
    pub(crate) fn reference(&self, look: &Look) -> Self {
        let projection = Projection::Centered {
            fov_y: self.eye.fov_y,
            near: self.near,
        };
        Self {
            lens: Lens {
                shutter: 0.0,
                ..self.lens
            },
            lighting: ViewLighting {
                reference: Some(reference(look, &self.lens, projection)),
                max_bounces: look.quality.bounces.unwrap_or(REFERENCE_DEPTH),
                dielectric_depth: REFERENCE_DEPTH,
                ..self.lighting
            },
            output: ViewOutput {
                reconstruction: Reconstruction::Off,
                ..self.output.clone()
            },
            ..*self
        }
    }
}

impl From<Pass> for LightingDebugView {
    fn from(pass: Pass) -> Self {
        match pass {
            Pass::Edges => Self::Traced(TracedKind::Wireframe),
            Pass::Lit => Self::Traced(TracedKind::Lit),
            Pass::Clusters => Self::Traced(TracedKind::Clusters),
            Pass::ViewNormal => Self::Traced(TracedKind::ViewNormal),
            Pass::Albedo => Self::Traced(TracedKind::BaseColor),
            Pass::DiffuseAlbedo => Self::Guide(GuideKind::DiffuseAlbedo),
            Pass::SpecularAlbedo => Self::Guide(GuideKind::SpecularAlbedo),
            Pass::Normal => Self::Guide(GuideKind::Normal),
            Pass::Roughness => Self::Guide(GuideKind::Roughness),
            Pass::Direct => Self::DirectOnly,
            Pass::Indirect => Self::IndirectOnly,
            Pass::Media => Self::Media,
            Pass::Subsurface => Self::Subsurface,
            Pass::Caustics => Self::Caustics,
        }
    }
}

/// A camera that sees the whole of a sphere, and its near plane.
fn frame(center: Vec3, radius: f32) -> (Camera, f32) {
    let distance = radius / (FOV_Y * 0.5).sin();
    let from = center + FRAMING_VIEW.normalize() * distance;
    let rotation: Quat = looking::look_at_quat(from, center, Vec3::Y).inverse();
    let eye = Camera::placed("framing", from.as_dvec3(), rotation, FOV_Y);
    // Near enough to fly up to what a large scene places.
    (eye, (distance * 1e-3).min(NEAR))
}

/// The scene's camera `name`, by its name or the end of its path, or the first.
fn pick_camera<'a>(scene: &'a Scene, name: Option<&str>) -> Result<Option<&'a CameraSource>> {
    let cameras: Vec<&CameraSource> = (scene.layout.partitions.iter())
        .flat_map(|p| &p.cameras)
        .collect();
    let Some(name) = name else {
        return Ok(cameras.first().copied());
    };
    if let Some(exact) = cameras.iter().find(|c| c.name == name) {
        return Ok(Some(exact));
    }
    let names = |of: &[&CameraSource]| of.iter().map(|c| c.name.clone()).collect::<Vec<_>>();
    let end = format!("/{name}");
    let ending: Vec<_> = (cameras.iter().copied())
        .filter(|c| c.name.ends_with(&end))
        .collect();
    match ending.as_slice() {
        [one] => Ok(Some(one)),
        [] => Err(format!("no camera {name} among {:?}", names(&cameras)).into()),
        several => Err(format!("{name} names several cameras: {:?}", names(several)).into()),
    }
}

fn lens(look: &Look, frame: Option<CameraFrame>) -> Result<Lens> {
    let mut lens = Lens {
        shutter: look.lens.shutter,
        ..Lens::default()
    };
    let (mut f_number, mut distance) = (look.lens.f_stop, look.lens.focus);
    if let Some(CameraFrame::Film {
        aperture,
        f_stop,
        focus_distance,
        ..
    }) = frame
    {
        lens.sensor_height_mm = aperture[1] * 1000.0;
        f_number = f_number.or(Some(f_stop));
        distance = distance.or(Some(focus_distance));
    }
    if let Some(f_number) = f_number.filter(|f| *f > 0.0) {
        let distance_m = distance.filter(|d| *d > 0.0);
        lens.depth_of_field = Some(DepthOfField {
            f_number,
            focus: Focus::Manual {
                distance_m: distance_m
                    .ok_or("--f-stop needs --focus, as the camera focuses nowhere")?,
            },
            blades: 0,
            round_at_f_number: 0.0,
            max_coc: MAX_COC,
        });
    }
    Ok(lens)
}

fn reference(look: &Look, lens: &Lens, projection: Projection) -> ReferenceSettings {
    let default = ReferenceSettings::default();
    ReferenceSettings {
        lens: match lens.depth_of_field.map(|d| d.focus) {
            Some(Focus::Manual { distance_m }) => {
                (lens.aperture_radius(projection)).map(|aperture_radius| ThinLens {
                    aperture_radius,
                    focus_distance: distance_m,
                })
            }
            _ => None,
        },
        photons: look.quality.photons.unwrap_or(default.photons),
        ..default
    }
}

fn output(look: &Look) -> ViewOutput {
    let draft = Reconstruction::Upscale(UpscaleQuality::Fixed(UpscaleMode::Performance));
    let mut output = ViewOutput {
        reconstruction: match look.quality.quality {
            Level::Draft => look.quality.reconstruction.unwrap_or(draft),
            Level::Realtime | Level::Reference => look.quality.reconstruction.unwrap_or_default(),
        },
        exposure: look
            .light
            .ev100
            .map_or_else(Exposure::default, |ev100| Exposure::Manual { ev100 }),
        white_balance: look.light.white_balance.then(AutoWhiteBalance::default),
        ..ViewOutput::default()
    };
    output.grade.exposure_ev = look.light.exposure_offset;
    output
}
