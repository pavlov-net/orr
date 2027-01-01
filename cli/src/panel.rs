//! The panel over a window's view: what plays, and the view's light and quality.

use std::ops::RangeInclusive;
use std::time::Instant;

use orr::math::Vec3;
use orr::output::{Exposure, ExposureTelemetry};
use orr::scene::FrameStats;
use orr_atmosphere::{Aerosol, Atmosphere, HeightFog, MAX_FOLDED_LIGHTS, MAX_SKY_LIGHTS};
use orr_examples::overlay::Overlay;
use orr_examples::perf::Perf;
use orr_examples::scene::{angles, direction, sun};

use crate::session::Sun;

/// Height fog's droplets and albedo, and the density and falloff that the panel turns on.
pub(crate) const FOG: HeightFog = HeightFog {
    density: 0.003,
    falloff_height: 3.0,
    base_height: 0.0,
    albedo: Vec3::splat(0.95),
    droplet_diameter: 10.0,
};

/// What the panel changes in the picture.
#[derive(Clone, PartialEq)]
pub(crate) struct Settings {
    pub(crate) atmosphere: Atmosphere,
    /// The sky's suns, at most [`MAX_SKY_LIGHTS`].
    pub(crate) suns: Vec<Sun>,
    pub(crate) exposure: Exposure,
    /// Ray reconstruction while not the reference.
    pub(crate) reconstruction: bool,
    pub(crate) reference: bool,
}

/// What plays, and how.
#[derive(Clone, Copy)]
pub(crate) struct Playback {
    /// Seconds after the start of the scene.
    pub(crate) seconds: f64,
    /// How many times someone moved it to another.
    pub(crate) seeks: u32,
    /// Seconds until its animation ends, 0 without any.
    pub(crate) length: f64,
    pub(crate) paused: bool,
    /// How many times as fast it plays.
    pub(crate) speed: f32,
}

/// The panel over a window's view.
pub(crate) struct Panel {
    pub(crate) overlay: Overlay,
    /// The height fog the panel turns on.
    pub(crate) fog: HeightFog,
    /// The fixed exposure the panel switches to while it has read none from the view.
    pub(crate) ev100: f32,
    pub(crate) reconstruction_available: bool,
    /// Whether the scene has a sky.
    pub(crate) skies: bool,
    /// How fast the keys move, in m/s.
    pub(crate) speed: f32,
    pub(crate) hidden: bool,
    perf: Perf,
    /// When the last frame was counted.
    shown: Option<Instant>,
}

/// The aerosol presets the panel offers.
fn aerosols() -> [(&'static str, Aerosol); 6] {
    [
        ("clean continental", Aerosol::clean_continental()),
        ("continental average", Aerosol::continental_average()),
        ("urban", Aerosol::urban()),
        ("desert", Aerosol::desert()),
        ("maritime clean", Aerosol::maritime_clean()),
        ("global mean", Aerosol::default()),
    ]
}

impl Panel {
    pub(crate) fn new(
        overlay: Overlay,
        fog: Option<HeightFog>,
        exposure: &Exposure,
        speed: f32,
        [reconstruction_available, skies]: [bool; 2],
    ) -> Self {
        Self {
            overlay,
            fog: fog.unwrap_or(FOG),
            ev100: match exposure {
                Exposure::Manual { ev100 } => *ev100,
                Exposure::Auto(auto) => auto.reference_ev100,
            },
            reconstruction_available,
            skies,
            speed,
            hidden: false,
            perf: Perf::default(),
            shown: None,
        }
    }

    /// Counts a frame, with `stats` the last completed frame's, and returns the seconds since the one
    /// before, 0 at the first.
    pub(crate) fn count_frame(&mut self, stats: &FrameStats) -> f32 {
        let now = Instant::now();
        let Some(last) = self.shown.replace(now) else {
            return 0.0;
        };
        let dt = now - last;
        self.perf.add(dt.as_secs_f64(), stats);
        dt.as_secs_f32()
    }

    /// Lays the panel out for `input`, changing `playback` and `settings`, with `mean_frames` frames
    /// in the reference's mean, and returns what it asks of the window.
    pub(crate) fn show(
        &mut self,
        input: egui::RawInput,
        playback: &mut Playback,
        settings: &mut Settings,
        telemetry: Option<&ExposureTelemetry>,
        mean_frames: u32,
    ) -> egui::PlatformOutput {
        let Self {
            overlay,
            fog,
            ev100,
            reconstruction_available,
            skies,
            speed,
            hidden,
            perf,
            shown: _,
        } = self;
        overlay.run(input, |ui| {
            if *hidden {
                return;
            }
            egui::Window::new("orr")
                .default_pos([16.0, 16.0])
                .default_width(320.0)
                .vscroll(true)
                .show(ui.ctx(), |ui| {
                    playback_controls(ui, playback);
                    egui::CollapsingHeader::new("Timing").show(ui, |ui| ui.label(perf.figures()));
                    egui::CollapsingHeader::new("View")
                        .default_open(true)
                        .show(ui, |ui| {
                            view_controls(
                                ui,
                                settings,
                                ev100,
                                *reconstruction_available,
                                telemetry,
                                mean_frames,
                            );
                            ui.add(log_slider(speed, 0.01..=1000.0, "move speed (m/s)"));
                        });
                    egui::CollapsingHeader::new("Suns")
                        .default_open(false)
                        .show(ui, |ui| sun_controls(ui, &mut settings.suns));
                    if *skies {
                        egui::CollapsingHeader::new("Atmosphere")
                            .default_open(false)
                            .show(ui, |ui| {
                                atmosphere_controls(ui, &mut settings.atmosphere, fog);
                            });
                    }
                });
        })
    }
}

/// Plays, pauses and moves along the scene's time.
fn playback_controls(ui: &mut egui::Ui, playback: &mut Playback) {
    ui.horizontal(|ui| {
        let play = if playback.paused { "play" } else { "pause" };
        if ui.button(play).clicked() {
            playback.paused = !playback.paused;
        }
        if ui.button("restart").clicked() {
            playback.seconds = 0.0;
            playback.seeks += 1;
        }
        ui.label(format!("{:.2} s", playback.seconds));
    });
    if playback.length > 0.0 {
        let was = playback.seconds.rem_euclid(playback.length);
        let mut at = was;
        let slider = egui::Slider::new(&mut at, 0.0..=playback.length)
            .show_value(false)
            .text("time");
        if ui.add(slider).changed() {
            // Within the same round, as going back starts the bodies over.
            playback.seconds += at - was;
            playback.seeks += 1;
        }
    }
    ui.add(log_slider(
        &mut playback.speed,
        0.01..=10.0,
        "times as fast",
    ));
}

/// The exposure and how the view renders.
fn view_controls(
    ui: &mut egui::Ui,
    settings: &mut Settings,
    ev100: &mut f32,
    reconstruction_available: bool,
    telemetry: Option<&ExposureTelemetry>,
    mean_frames: u32,
) {
    ui.horizontal(|ui| {
        ui.radio_value(&mut settings.reference, false, "real time");
        ui.radio_value(&mut settings.reference, true, "reference");
    });
    if settings.reference {
        ui.label(format!("{mean_frames} frames in the mean"));
    } else {
        ui.add_enabled(
            reconstruction_available,
            egui::Checkbox::new(&mut settings.reconstruction, "ray reconstruction"),
        );
    }
    let mut auto = matches!(settings.exposure, Exposure::Auto(_));
    if ui.checkbox(&mut auto, "automatic exposure").changed() {
        settings.exposure = if auto {
            Exposure::default()
        } else {
            // Fixed where the automatic exposure was.
            if let Some(t) = telemetry {
                *ev100 = t.adapted_ev100;
            }
            Exposure::Manual { ev100: *ev100 }
        };
    }
    match &mut settings.exposure {
        Exposure::Manual { ev100: fixed } => {
            if ui
                .add(
                    egui::Slider::new(fixed, -6.0..=20.0)
                        .clamping(egui::SliderClamping::Edits)
                        .text("EV100"),
                )
                .changed()
            {
                *ev100 = *fixed;
            }
        }
        Exposure::Auto(_) => {
            if let Some(t) = telemetry {
                ui.label(format!("EV100 {:.2}", t.adapted_ev100));
            }
        }
    }
}

/// The sky's suns: the direction to each, its illuminance and its disc, and suns to add and
/// remove.
fn sun_controls(ui: &mut egui::Ui, suns: &mut Vec<Sun>) {
    let mut remove = None;
    for (i, sun) in suns.iter_mut().enumerate() {
        let name = if sun.scene {
            format!("scene light {i}")
        } else {
            format!("sun {i}")
        };
        ui.push_id(i, |ui| {
            ui.horizontal(|ui| {
                ui.strong(name);
                if !sun.scene && ui.small_button("remove").clicked() {
                    remove = Some(i);
                }
            });
            let light = &mut sun.light;
            let [mut elevation, mut azimuth] = angles(light.direction_to_light);
            let elevation_changed = ui
                .add(egui::Slider::new(&mut elevation, -90.0..=90.0).text("elevation °"))
                .changed();
            let azimuth_changed = ui
                .add(egui::Slider::new(&mut azimuth, -180.0..=180.0).text("azimuth °"))
                .changed();
            if elevation_changed || azimuth_changed {
                light.direction_to_light = direction([elevation, azimuth]);
            }
            let lux = orr_color::luminance(light.illuminance) as f32;
            let mut set = lux;
            if ui.add(log_slider(&mut set, 1e-3..=2e5, "lux")).changed() {
                // The light keeps its color; one without light is white.
                light.illuminance = if lux > 0.0 {
                    light.illuminance * (set / lux)
                } else {
                    Vec3::splat(set)
                };
            }
            let mut radius = light.angular_radius.to_degrees();
            if ui
                .add(log_slider(&mut radius, 0.01..=20.0, "disc radius °"))
                .changed()
            {
                light.angular_radius = radius.to_radians();
            }
        });
        ui.separator();
    }
    if let Some(i) = remove {
        suns.remove(i);
    }
    if ui
        .add_enabled(suns.len() < MAX_SKY_LIGHTS, egui::Button::new("add a sun"))
        .clicked()
    {
        suns.push(Sun {
            id: None,
            scene: false,
            light: sun(),
        });
    }
}

/// The atmosphere's aerosol, air, ground, height fog and night sky. `fog` is the height fog
/// the panel turns on.
fn atmosphere_controls(ui: &mut egui::Ui, atmosphere: &mut Atmosphere, fog: &mut HeightFog) {
    let presets = aerosols();
    let preset = presets
        .iter()
        .find(|(_, a)| *a == atmosphere.aerosol)
        .map_or("custom", |(name, _)| name);
    egui::ComboBox::from_label("aerosol")
        .selected_text(preset)
        .show_ui(ui, |ui| {
            for (name, aerosol) in presets {
                ui.selectable_value(&mut atmosphere.aerosol, aerosol, name);
            }
        });
    ui.add(log_slider(
        &mut atmosphere.aerosol.optical_depth_550,
        0.0..=5.0,
        "aerosol optical depth",
    ));
    ui.add(log_slider(
        &mut atmosphere.rayleigh.density,
        0.0..=10.0,
        "air density",
    ));
    // The panel's ground is gray.
    let mut ground = atmosphere.ground_albedo.x;
    if ui
        .add(egui::Slider::new(&mut ground, 0.0..=1.0).text("ground albedo"))
        .changed()
    {
        atmosphere.ground_albedo = Vec3::splat(ground);
    }
    ui.add(
        egui::Slider::new(&mut atmosphere.sky_lights, 1..=MAX_FOLDED_LIGHTS)
            .text("suns in the sky"),
    );
    ui.checkbox(&mut atmosphere.night_background, "night sky");
    let mut fogged = atmosphere.height_fog.is_some();
    if ui.checkbox(&mut fogged, "height fog").changed() {
        atmosphere.height_fog = fogged.then_some(*fog);
    }
    if let Some(f) = &mut atmosphere.height_fog {
        ui.add(log_slider(&mut f.density, 1e-6..=1.0, "density /m"));
        ui.add(log_slider(
            &mut f.falloff_height,
            0.1..=10_000.0,
            "falloff m",
        ));
        ui.add(
            egui::Slider::new(&mut f.base_height, -1000.0..=1000.0)
                .clamping(egui::SliderClamping::Edits)
                .text("base m"),
        );
        ui.add(egui::Slider::new(&mut f.droplet_diameter, 5.0..=50.0).text("droplets µm"));
        *fog = *f;
    }
}

/// A logarithmic slider over `range` that clamps what is entered, not the value it starts at.
fn log_slider<'a>(value: &'a mut f32, range: RangeInclusive<f32>, text: &str) -> egui::Slider<'a> {
    egui::Slider::new(value, range)
        .logarithmic(true)
        .clamping(egui::SliderClamping::Edits)
        .text(text)
}
