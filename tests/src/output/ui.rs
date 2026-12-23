//! An egui frame for the output tests to draw.

use egui::{
    Button, Checkbox, Color32, ProgressBar, RichText, ScrollArea, Slider, Stroke, TextEdit, Ui,
    Window, pos2, vec2,
};

/// Overlapping windows with what an app's UI draws: text of several sizes and colors, widgets,
/// a list its scroll area clips, antialiased curves and translucent fills.
pub fn windows(ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    Window::new("Widgets")
        .default_pos([40.0, 40.0])
        .show(&ctx, |ui| {
            ui.heading("Heading");
            ui.label("The quick brown fox jumps over the lazy dog.");
            ui.label(
                RichText::new("Small and yellow")
                    .small()
                    .color(Color32::YELLOW),
            );
            ui.monospace("0123456789 {}[]()");
            ui.separator();
            ui.horizontal(|ui| {
                let _ = ui.button("Button");
                ui.add_enabled(false, Button::new("Disabled"));
                ui.add(Checkbox::new(&mut true, "Checked"));
            });
            ui.add(Slider::new(&mut 0.3, 0.0..=1.0).text("Slider"));
            ui.add(ProgressBar::new(0.6).show_percentage());
            ui.add(TextEdit::singleline(&mut "Editable text".to_owned()));
            ui.color_edit_button_srgba(&mut Color32::from_rgba_unmultiplied(200, 80, 20, 128));
        });
    Window::new("List")
        .default_pos([420.0, 60.0])
        .show(&ctx, |ui| {
            ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                for i in 0..100 {
                    ui.label(format!("Row {i}"));
                }
            });
        });
    Window::new("Painting")
        .default_pos([240.0, 260.0])
        .show(&ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(vec2(400.0, 300.0), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            for (i, color) in [Color32::RED, Color32::GREEN, Color32::BLUE]
                .into_iter()
                .enumerate()
            {
                let center = rect.center() + vec2(60.0 * i as f32 - 60.0, 0.0);
                painter.circle_filled(center, 70.0, color.gamma_multiply(0.4));
                painter.circle_stroke(center, 70.0, Stroke::new(2.0, color));
            }
            let wave = (0..=200).map(|i| {
                let t = i as f32 / 200.0;
                let y = 0.5 + 0.4 * (t * 25.0).sin();
                pos2(
                    rect.left() + t * rect.width(),
                    rect.top() + y * rect.height(),
                )
            });
            painter.line(wave.collect(), Stroke::new(1.5, Color32::WHITE));
        });
}
