use eframe::egui::{self, Color32 as C, FontId, RichText, Stroke, TextStyle, Ui, pos2, vec2};

pub const BG: C = C::from_rgb(16, 19, 23);
pub const PANEL: C = C::from_rgb(21, 25, 30);
pub const RAISED: C = C::from_rgb(34, 40, 47);
pub const LINE: C = C::from_rgb(48, 55, 63);
pub const INK: C = C::from_rgb(232, 237, 241);
pub const MUTED: C = C::from_rgb(162, 174, 186);
pub const MINT: C = C::from_rgb(127, 216, 196);
pub const WARN: C = C::from_rgb(255, 183, 115);

/// The three triangles from the web project's favicon, at window-icon size.
pub fn icon() -> egui::IconData {
    let mut rgba = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64 {
        for x in 0_i32..64 {
            let mark = [(32, 8), (20, 31), (44, 31)].iter().any(|&(cx, cy)| {
                (0..22).contains(&(y - cy)) && (x - cx).abs() * 11 <= (y - cy) * 6
            });
            rgba.extend_from_slice(if mark {
                &[127, 216, 196, 255]
            } else {
                &[16, 19, 23, 255]
            });
        }
    }
    egui::IconData {
        rgba,
        width: 64,
        height: 64,
    }
}

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|s| {
        s.text_styles
            .insert(TextStyle::Body, FontId::proportional(14.));
        s.text_styles
            .insert(TextStyle::Button, FontId::proportional(14.));
        s.text_styles
            .insert(TextStyle::Monospace, FontId::monospace(13.));
        s.text_styles
            .insert(TextStyle::Small, FontId::proportional(12.));
        s.spacing.item_spacing = vec2(8., 6.);
        s.spacing.button_padding = vec2(10., 5.);
        s.spacing.interact_size = vec2(34., 28.);
        s.spacing.slider_width = 124.;
        s.spacing.combo_width = 168.;
        s.spacing.indent = 12.;
        let v = &mut s.visuals;
        v.panel_fill = PANEL;
        v.window_fill = PANEL;
        v.window_stroke = Stroke::new(1., LINE);
        v.extreme_bg_color = BG;
        v.hyperlink_color = MINT;
        v.selection.bg_fill = C::from_rgb(36, 72, 70);
        v.selection.stroke = Stroke::new(1., MINT);
        v.weak_text_color = Some(MUTED);
        v.slider_trailing_fill = true;
        v.interact_cursor = Some(egui::CursorIcon::PointingHand);
        for w in [
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
            &mut v.widgets.noninteractive,
        ] {
            w.corner_radius = 6.into();
            w.fg_stroke = Stroke::new(1.3, INK);
            w.bg_stroke = Stroke::new(1., LINE);
            w.bg_fill = RAISED;
            w.weak_bg_fill = RAISED;
            w.expansion = 0.;
        }
        v.widgets.noninteractive.fg_stroke.color = C::from_rgb(204, 213, 220);
        v.widgets.hovered.bg_stroke = Stroke::new(1., C::from_rgb(86, 118, 119));
        v.widgets.hovered.weak_bg_fill = C::from_rgb(43, 54, 61);
        v.widgets.active.bg_stroke = Stroke::new(1., MINT);
        v.widgets.active.weak_bg_fill = C::from_rgb(49, 71, 75);
    });
}

pub fn logo(ui: &mut Ui) {
    let (area, _) = ui.allocate_exact_size(vec2(28., 28.), egui::Sense::hover());
    let p = ui.painter_at(area);
    for (x, y) in [(14., 2.), (8., 13.5), (20., 13.5)] {
        let a = area.min + vec2(x, y);
        p.add(egui::Shape::convex_polygon(
            vec![a, a + vec2(-5.5, 10.5), a + vec2(5.5, 10.5)],
            MINT,
            Stroke::NONE,
        ));
    }
}
pub fn muted(s: impl Into<String>) -> RichText {
    RichText::new(s).size(12.5).color(MUTED)
}
pub fn section(ui: &mut Ui, title: &str) {
    ui.add_space(5.);
    ui.label(RichText::new(title).size(16.).strong().color(INK));
    ui.add_space(1.);
}
pub fn label(ui: &mut Ui, title: &str) {
    ui.allocate_ui_with_layout(
        vec2(91., 26.),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.set_min_width(91.);
            ui.label(title);
        },
    );
}
pub fn divider(ui: &mut Ui) {
    ui.add_space(5.);
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.), egui::Sense::hover());
    ui.painter()
        .hline(r.x_range(), r.center().y, Stroke::new(1., LINE));
    ui.add_space(4.);
}
pub fn primary<'a>(label: &'a str, width: f32) -> egui::Button<'a> {
    egui::Button::new(RichText::new(label).color(BG).strong())
        .min_size(vec2(width, 32.))
        .fill(MINT)
        .stroke(Stroke::NONE)
}
pub fn select(ui: &mut Ui, active: bool, label: &str, width: f32) -> bool {
    segment(ui, active, label, width).clicked()
}
pub fn segment(ui: &mut Ui, active: bool, label: &str, width: f32) -> egui::Response {
    let text = RichText::new(label).color(if active { MINT } else { MUTED });
    let button = egui::Button::new(text)
        .selected(active)
        .min_size(vec2(width, 29.));
    ui.add(button)
}
pub fn gradient(ui: &mut Ui, p: &crate::settings::Palette) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 10.), egui::Sense::hover());
    let mut mesh = egui::Mesh::default();
    for (i, c) in p.colors.iter().enumerate() {
        let x = r.left() + r.width() * p.stops[i];
        let color = C::from_rgb(c[0], c[1], c[2]);
        mesh.colored_vertex(pos2(x, r.top()), color);
        mesh.colored_vertex(pos2(x, r.bottom()), color);
        if i > 0 {
            let n = i as u32 * 2;
            mesh.add_triangle(n - 2, n - 1, n);
            mesh.add_triangle(n, n - 1, n + 1);
        }
    }
    ui.painter().add(mesh);
}
pub fn short(v: u64) -> String {
    if v >= 1_000_000_000 {
        format!("{:.2}B", v as f64 / 1e9)
    } else if v >= 1_000_000 {
        format!("{:.2}M", v as f64 / 1e6)
    } else if v >= 1000 {
        format!("{:.0}K", v as f64 / 1e3)
    } else {
        v.to_string()
    }
}
