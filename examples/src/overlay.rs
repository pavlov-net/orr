//! egui drawn over the view: a text readout, or any ui the example lays out.

use orr::math::Vec2;
use orr::output::UiPass;
use orr::scene::FrameTime;

use crate::Options;

pub struct Overlay {
    /// Whether it draws nothing.
    hidden: bool,
    ctx: egui::Context,
    painter: orr_egui::Painter,
    pending: egui::TexturesDelta,
    primitives: Vec<egui::ClippedPrimitive>,
    pixels_per_point: f32,
}

impl Overlay {
    pub fn new(frames_in_flight: u32) -> Self {
        Self {
            hidden: false,
            ctx: egui::Context::default(),
            painter: orr_egui::Painter::new(crate::device(), frames_in_flight).expect("painter"),
            pending: egui::TexturesDelta::default(),
            primitives: Vec::new(),
            pixels_per_point: 1.0,
        }
    }

    /// The overlay of a run with `options`, which leaves its text out of a film.
    pub fn for_run(options: &Options, frames_in_flight: u32) -> Self {
        Self {
            hidden: options.record.is_some(),
            ..Self::new(frames_in_flight)
        }
    }

    /// The context, to attach to the window whose input it takes.
    pub fn context(&self) -> egui::Context {
        self.ctx.clone()
    }

    /// Lays `text` out in the top-left corner of a `w` x `h` window.
    pub fn layout(&mut self, [w, h]: [u32; 2], time: FrameTime, text: &str) {
        use egui::{Color32, Pos2, RawInput, Rect, RichText, vec2};
        if self.hidden {
            return;
        }
        self.run(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w as f32, h as f32))),
                time: Some(time.absolute),
                predicted_dt: time.delta,
                ..RawInput::default()
            },
            |ui| {
                egui::Frame::new()
                    .fill(Color32::from_black_alpha(200))
                    .inner_margin(8)
                    .show(ui, |ui| {
                        ui.label(RichText::new(text).size(16.0).color(Color32::WHITE));
                    });
            },
        );
    }

    /// Lays out `ui` for `input`, to draw at the next [`Overlay::paint`], and returns what it
    /// asks of the window.
    pub fn run(
        &mut self,
        input: egui::RawInput,
        ui: impl FnMut(&mut egui::Ui),
    ) -> egui::PlatformOutput {
        let out = self.ctx.run_ui(input, ui);
        self.primitives = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        self.pixels_per_point = out.pixels_per_point;
        self.pending.append(out.textures_delta);
        out.platform_output
    }

    /// Draws a white dot centered at `x`, 24 px above the bottom of the layer.
    pub fn paint_cursor(&mut self, pass: &mut UiPass<'_, '_>, frame: u64, x: f32) {
        let [_, h] = pass.layer.extent();
        let center = egui::Pos2::new(x, h as f32 / self.pixels_per_point - 24.0);
        let dot = egui::Shape::circle_filled(center, 10.0, egui::Color32::WHITE);
        self.paint_shape(pass, frame, dot);
    }

    /// Draws a white line between two points in pixels, with a dot at its start.
    pub fn paint_line(&mut self, pass: &mut UiPass<'_, '_>, frame: u64, ends: [Vec2; 2]) {
        use egui::{Color32, Pos2, Shape};
        let ends = ends.map(|p| Pos2::from((p / self.pixels_per_point).to_array()));
        let line = Shape::line_segment(ends, (2.0, Color32::WHITE));
        let dot = Shape::circle_filled(ends[0], 4.0, Color32::WHITE);
        self.paint_shape(pass, frame, Shape::Vec(vec![line, dot]));
    }

    fn paint_shape(&mut self, pass: &mut UiPass<'_, '_>, frame: u64, shape: egui::Shape) {
        let clipped = egui::epaint::ClippedShape::new(egui::Rect::EVERYTHING, shape);
        let primitives = self.ctx.tessellate(vec![clipped], self.pixels_per_point);
        self.painter
            .paint(
                pass.cmd,
                frame,
                &mut pass.layer,
                &primitives,
                self.pixels_per_point,
            )
            .expect("egui paint");
    }

    /// Draws the last layout into the frame's UI layer.
    pub fn paint(&mut self, pass: &mut UiPass<'_, '_>, frame: u64) {
        self.painter
            .update_textures(pass.cmd, frame, std::mem::take(&mut self.pending))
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
