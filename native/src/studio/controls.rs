use super::*;
use egui::{
    Align, Button, ComboBox, DragValue, Frame, Layout, Panel, ScrollArea, Slider, TextEdit,
};

fn slider(ui: &mut Ui, name: &str, value: &mut f32, range: std::ops::RangeInclusive<f32>) {
    ui.horizontal(|ui| {
        label(ui, name);
        ui.add(Slider::new(value, range).fixed_decimals(2));
    });
}

fn transform_count(ui: &mut Ui, count: &mut usize) -> (egui::Response, egui::Response) {
    // Only slider interactions use the short range. Leave larger typed or
    // imported values intact until the user actually picks a stop.
    let standard = *count <= 4;
    let slider = ui
        .add(
            Slider::new(count, 2..=4)
                .clamping(egui::SliderClamping::Edits)
                .handle_shape(egui::style::HandleShape::Circle)
                .trailing_fill(standard)
                .show_value(false),
        )
        .on_hover_text(
            "Slide between 2, 3 and 4. Click the number on the right to enter up to 32.",
        );
    let number = ui
        .add_sized(
            [45., 28.],
            DragValue::new(count)
                .range(2..=32)
                .update_while_editing(false),
        )
        .on_hover_text("Click to type a transform count from 2 to 32.");

    // Label each stop on the rail. A custom value leaves all three unselected.
    let radius = slider.rect.height() * 0.4;
    let rail = slider.rect.shrink2(vec2(radius, 0.));
    for (n, center) in [
        (2, rail.left_center()),
        (3, rail.center()),
        (4, rail.right_center()),
    ] {
        let (fill, ink) = if *count == n {
            (MINT, BG)
        } else {
            (RAISED, MUTED)
        };
        ui.painter().circle_filled(center, radius + 2., fill);
        ui.painter().text(
            center,
            egui::Align2::CENTER_CENTER,
            n,
            egui::FontId::monospace(13.),
            ink,
        );
    }
    if slider.has_focus() {
        ui.painter().rect_stroke(
            slider.rect.expand(3.),
            8.,
            egui::Stroke::new(1., MINT),
            egui::StrokeKind::Inside,
        );
    }
    (slider, number)
}

fn combo(name: &str, selected: impl Into<egui::WidgetText>) -> ComboBox {
    ComboBox::from_id_salt(name)
        .width(177.)
        .selected_text(selected)
}

impl Studio {
    pub(super) fn toolbar(&mut self, ui: &mut Ui) {
        let width = ui.available_width();
        let modes = [
            (
                Mode::Interactive,
                "Interactive",
                "Explore with one batch and a smaller lighting grid.",
            ),
            (
                Mode::Progressive,
                "Progressive",
                "Refine the image when the camera stops moving.",
            ),
            (
                Mode::Cinematic,
                "Cinematic",
                "Preview the framing and batch count of the final image.",
            ),
        ];
        Panel::top("bar")
            .resizable(false)
            .exact_size(60.)
            .frame(
                Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(17, 0)),
            )
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    logo(ui);
                    ui.label(RichText::new("Particles").size(21.).strong().color(INK));
                    ui.add_space(9.);
                    ui.separator();
                    ui.add_space(5.);
                    if ui
                        .button("Open")
                        .on_hover_text("Open scene or web transforms  ·  Ctrl+O")
                        .clicked()
                    {
                        self.open();
                    }
                    if ui
                        .button("Save")
                        .on_hover_text("Save a scene  ·  Ctrl+S")
                        .clicked()
                    {
                        self.save(false);
                    }
                    ui.add_space(if width > 1140. { 36. } else { 6. });
                    let button_width = if width > 1120. { 106. } else { 84. };
                    for (mode, name, hint) in modes {
                        if segment(ui, self.mode == mode, name, button_width)
                            .on_hover_text(hint)
                            .clicked()
                        {
                            self.mode = mode;
                            if mode == Mode::Cinematic {
                                self.playback = Playback::Still;
                                self.tab = Tab::Output;
                            }
                            if mode == Mode::Interactive {
                                self.tab = Tab::Scene;
                            }
                            self.freeze = false;
                        }
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if self.task.is_some() {
                            self.progress(ui);
                            return;
                        }
                        if ui
                            .add(primary("Export image", 116.))
                            .on_hover_text("View export settings and framing")
                            .clicked()
                        {
                            self.tab = Tab::Output;
                            self.mode = Mode::Cinematic;
                            self.playback = Playback::Still;
                            self.freeze = false;
                        }
                        if width > 1020. && ui.button("Controls").on_hover_text("F1").clicked() {
                            self.show_help = !self.show_help;
                        }
                        if width > 1120.
                            && ui
                                .button("Hide UI")
                                .on_hover_text("H  ·  Esc to restore")
                                .clicked()
                        {
                            self.hide = true;
                        }
                    });
                });
            });
    }

    pub(super) fn footer(&mut self, ui: &mut Ui) {
        Panel::bottom("stats")
            .exact_size(34.)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(17, 0)),
            )
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let Some(s) = &self.session else {
                        return;
                    };
                    let [w, h] = s.size().image;
                    let target = self.target();
                    let active = s.batches < target && !self.freeze;
                    let status = if self.playback.active() {
                        "Morphing"
                    } else if self.freeze {
                        "On hold"
                    } else if active {
                        "Refining"
                    } else {
                        "Ready"
                    };
                    let points = s
                        .batches
                        .saturating_mul(s.size().chains as u64)
                        .saturating_mul(self.job.scene.count() as u64);
                    ui.label(RichText::new(status).color(MINT).size(13.).strong());
                    ui.separator();
                    ui.label(muted(format!("{w} × {h}")));
                    ui.separator();
                    ui.label(muted(format!("{} projected", short(points))));
                    ui.separator();
                    ui.label(muted(if target == u64::MAX {
                        format!("Batch {}", s.batches)
                    } else {
                        format!("Batch {} / {}", s.batches, target)
                    }));
                    let ms = self.last_timing.iter().map(|(_, ms)| ms).sum::<f64>();
                    if ms > 0. {
                        ui.separator();
                        ui.label(muted(format!("GPU {ms:.2} ms")))
                            .on_hover_ui(|ui| {
                                ui.label("Last measured GPU passes");
                                for (k, v) in &self.last_timing {
                                    ui.monospace(format!("{k:12} {v:6.3} ms"));
                                }
                                ui.label(muted("Excludes copies, gaps and presentation."));
                            });
                    }
                    if ui.available_width() > 300. {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(muted(&self.gpu.name));
                        });
                    }
                });
            });
    }

    pub(super) fn panel(&mut self, ui: &mut Ui) {
        Panel::right("inspector")
            .exact_size(332.)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::symmetric(18, 16)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (tab, title) in [
                        (Tab::Scene, "Scene"),
                        (Tab::Light, "Lighting"),
                        (Tab::Output, "Export"),
                    ] {
                        if select(ui, self.tab == tab, title, 91.) {
                            self.tab = tab;
                        }
                    }
                });
                divider(ui);
                ScrollArea::vertical()
                    .id_salt(format!("tab{}", self.tab as usize))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_max_width(286.);
                        match self.tab {
                            Tab::Scene => self.scene_ui(ui),
                            Tab::Light => self.light_ui(ui),
                            Tab::Output => self.output_ui(ui),
                        }
                        ui.add_space(12.);
                    });
            });
    }

    fn scene_ui(&mut self, ui: &mut Ui) {
        section(ui, "Fractal");
        let mut preset = self.job.scene.preset;
        let mut count = self.job.scene.count();
        ui.horizontal(|ui| {
            label(ui, "Shape");
            combo("preset", preset.label()).show_ui(ui, |ui| {
                for p in Preset::ALL {
                    ui.selectable_value(&mut preset, p, p.label());
                }
            });
        });
        if preset != self.job.scene.preset {
            self.job.scene = Scene::new(preset, 3, self.job.scene.seed);
            self.playback = Playback::Still;
            self.reset_view();
            count = self.job.scene.count();
        }
        if preset == Preset::Procedural {
            ui.horizontal(|ui| {
                label(ui, "Transforms");
                transform_count(ui, &mut count);
                if count != self.job.scene.count() {
                    self.job.scene = Scene::new(preset, count, self.job.scene.seed);
                    if matches!(self.playback, Playback::Once(_)) {
                        self.playback = Playback::Still;
                    }
                    self.reset_view();
                }
            });
            ui.horizontal(|ui| {
                label(ui, "Seed");
                let font_size = if self.seed.len() > 16 { 10.5 } else { 13. };
                let r = ui.add(
                    TextEdit::singleline(&mut self.seed)
                        .desired_width(131.)
                        .char_limit(20)
                        .font(egui::FontId::monospace(font_size)),
                );
                if ui.button("Set").clicked()
                    || (r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)))
                {
                    if let Ok(seed) = self.seed.parse::<u64>() {
                        self.job.scene = Scene::new(preset, count, seed);
                        self.playback = Playback::Still;
                        self.reset_view();
                    } else {
                        self.error(anyhow::anyhow!("Enter an unsigned 64-bit seed"));
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add_sized(
                        [136., 31.],
                        Button::new(if self.playback.active() {
                            "Pause morph"
                        } else {
                            "Play morph"
                        }),
                    )
                    .on_hover_text("Space")
                    .clicked()
                {
                    self.toggle_morph();
                }
                let randomize = ui
                    .add_sized([136., 31.], Button::new("Randomize"))
                    .on_hover_text("Morph once to a new shape, then refine  ·  F");
                #[cfg(feature = "ui-smoke")]
                {
                    self.probe.randomize = Some(randomize.rect.center());
                }
                if randomize.clicked() {
                    self.randomize();
                }
            });
            ui.collapsing("Motion settings", |ui| {
                ui.horizontal(|ui| {
                    label(ui, "Curve");
                    combo("morph", self.morph.label())
                        .width(151.)
                        .show_ui(ui, |ui| {
                            for m in Morph::ALL {
                                ui.selectable_value(&mut self.morph, m, m.label());
                            }
                        });
                });
                ui.horizontal(|ui| {
                    label(ui, "Speed");
                    ui.add(Slider::new(&mut self.speed, 0.1..=6.).fixed_decimals(1));
                });
                if ui.button("Save web transforms").clicked() {
                    self.save(true);
                }
            });
        } else if planar(preset) {
            self.lens_ui(ui);
        }
        divider(ui);
        section(ui, "Color");
        self.palette_ui(ui, false);
        divider(ui);
        section(ui, "Sampling");
        self.sampling_ui(ui);
        divider(ui);
        section(ui, "Camera");
        let c = &mut self.job.camera;
        ui.horizontal(|ui| {
            label(ui, "Zoom");
            let text = if let Some(lens) = &c.lens {
                let a = self.job.scene.maps()[0].matrix3.x_axis.x;
                let exponent = c.zoom.log10() - lens.address.len() as f64 * a.log10();
                format!("10^{exponent:.2}×")
            } else if c.zoom >= 1e5 {
                format!("{:.2e}×", c.zoom)
            } else {
                format!("{:.3}×", c.zoom)
            };
            ui.label(RichText::new(text).monospace().color(MINT));
        });
        ui.horizontal(|ui| {
            ui.add_enabled(
                self.job.camera.lens.is_none(),
                egui::Checkbox::new(&mut self.job.camera.perspective, "Perspective"),
            );
            if ui.button("Reset view").on_hover_text("R").clicked() {
                self.reset_view();
            }
        });
    }

    fn lens_ui(&mut self, ui: &mut Ui) {
        let mut active = self.job.camera.lens.is_some();
        if ui.checkbox(&mut active, "Deep zoom microscope").changed() {
            self.reset_view();
            if active {
                self.job.camera.lens = Some(Lens::default());
            }
        }
        let count = self.job.scene.count() as u8;
        if let Some(l) = &mut self.job.camera.lens {
            ui.label(muted(format!(
                "Level {}  ·  Map digits 0–{}  ·  Scroll to descend",
                l.address.len(),
                count - 1
            )));
            ui.horizontal(|ui| {
                let r = ui.add(
                    TextEdit::singleline(&mut self.address)
                        .desired_width(212.)
                        .char_limit(microscope::MAX_ADDRESS)
                        .hint_text("Branch address"),
                );
                if ui.button("Go").clicked()
                    || (r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)))
                {
                    self.address
                        .retain(|d| d.is_ascii_digit() && (d as u8 - b'0') < count);
                    l.address = self.address.bytes().map(|d| d - b'0').collect();
                    l.offset = DVec2::ZERO;
                    self.job.camera.zoom = 1.;
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Parent").clicked() {
                    l.address.pop();
                    self.address = l.address.iter().map(|d| (d + b'0') as char).collect();
                    l.offset = DVec2::ZERO;
                    self.job.camera.zoom = 1.;
                }
                if ui.button("Jump 100 levels").clicked() {
                    for i in 0..100 {
                        if l.address.len() < microscope::MAX_ADDRESS {
                            l.address.push(i % count);
                        }
                    }
                    self.address = l.address.iter().map(|d| (d + b'0') as char).collect();
                    l.offset = DVec2::ZERO;
                    self.job.camera.zoom = 1.;
                }
            });
        }
    }

    fn sampling_ui(&mut self, ui: &mut Ui) {
        let s = &mut self.job.sampling;
        let was = s.clone();
        let microscope = self.job.camera.lens.is_some();
        ui.horizontal(|ui| {
            label(ui, "Distribution");
            ui.add_enabled_ui(!microscope, |ui| {
                if select(ui, !s.focus && !microscope, "Global", 83.) {
                    s.focus = false;
                }
                if select(ui, s.focus || microscope, "Focus", 83.) {
                    s.focus = true;
                }
            });
        });
        let chain_hint =
            "Each chain draws one point per transform. Batches reuse the same storage.";
        ui.horizontal(|ui| {
            label(ui, "Chains");
            combo("chains", short(s.chains as u64))
                .show_ui(ui, |ui| {
                    for pow in 15..=23 {
                        let n = 1_u32 << pow;
                        let memory = n as f64 * 12. / 1_048_576.;
                        let title = format!("{}   ·   {memory:.2} MiB", short(n as u64));
                        ui.selectable_value(&mut s.chains, n, title);
                    }
                })
                .response
                .on_hover_text(chain_hint);
        });
        if self.mode == Mode::Progressive {
            ui.horizontal(|ui| {
                label(ui, "Refinement");
                combo(
                    "passes",
                    if self.continuous {
                        "Continuous".to_string()
                    } else {
                        format!("{} batches", self.passes)
                    },
                )
                .show_ui(ui, |ui| {
                    for n in [1, 4, 8, 16, 32, 64, 128, 256, 1024, 4096] {
                        if ui
                            .selectable_label(
                                !self.continuous && self.passes == n,
                                format!("{n} batches"),
                            )
                            .clicked()
                        {
                            self.passes = n;
                            self.continuous = false;
                            self.playback = Playback::Still;
                            self.freeze = false;
                            if let Some(session) = &mut self.session {
                                session.restart();
                            }
                        }
                    }
                    if ui.selectable_label(self.continuous, "Continuous").clicked() {
                        self.continuous = true;
                        self.playback = Playback::Still;
                        self.freeze = false;
                    }
                });
            });
        }
        if self.mode == Mode::Interactive {
            ui.label(muted("Preview capped at 1M chains and a 256³ grid."));
        }
        if self.mode == Mode::Cinematic {
            ui.label(muted("Batch count follows the export settings."));
        }
        ui.collapsing("Advanced sampling", |ui| {
            ui.checkbox(&mut s.reuse, "Reuse particle chains")
                .on_hover_text("Off restarts every batch from fixed points.");
            ui.checkbox(&mut s.adaptive, "Prioritize visible gaps")
                .on_hover_text("The GPU probes the depth image before allocating the next batch.");
            ui.horizontal(|ui| {
                label(ui, "Max branches");
                combo("leaves", s.leaves.to_string())
                    .width(150.)
                    .show_ui(ui, |ui| {
                        for n in [128, 256, 512, 1024, 2048, 4096, 8192] {
                            ui.selectable_value(&mut s.leaves, n, n.to_string());
                        }
                    });
            });
        });
        if was != *s {
            self.playback = Playback::Still;
            self.freeze = false;
        }
        if let Some(ss) = &self.session {
            let p = &ss.plan;
            if matches!(self.playback, Playback::Once(_)) {
                ui.label(muted("Refinement resumes at the new shape."));
            } else if self.playback.active() {
                ui.label(muted("Refinement resumes when morphing pauses."));
            } else if s.focus
                && !p.certified
                && self.mode != Mode::Interactive
                && Instant::now() >= self.motion_until
            {
                ui.label(
                    RichText::new("Using Global · bounds unavailable")
                        .color(WARN)
                        .size(12.),
                );
            } else {
                ui.label(muted(format!(
                    "{} branches   ·   Depth {}   ·   {} visited",
                    p.leaves.len(),
                    p.depth,
                    p.visited
                )));
            }
        }
        if self.mode != Mode::Interactive {
            ui.horizontal(|ui| {
                if ui
                    .add_sized(
                        [136., 27.],
                        Button::new(if self.freeze { "Resume" } else { "Hold" }),
                    )
                    .on_hover_text("P")
                    .clicked()
                {
                    self.freeze = !self.freeze;
                    self.playback = Playback::Still;
                }
                if ui.add_sized([136., 27.], Button::new("Restart")).clicked() {
                    self.freeze = false;
                    self.playback = Playback::Still;
                    if let Some(session) = &mut self.session {
                        session.restart();
                    }
                }
            });
        }
    }

    fn palette_ui(&mut self, ui: &mut Ui, edit: bool) {
        let style = &mut self.job.style;
        let theme = PALETTES
            .iter()
            .find(|(_, p)| p == &style.palette)
            .map_or("Custom", |(name, _)| *name);
        ui.horizontal(|ui| {
            label(ui, "Palette");
            combo("palette", theme).show_ui(ui, |ui| {
                for (name, palette) in PALETTES {
                    ui.selectable_value(&mut style.palette, palette, name);
                }
            });
        });
        gradient(ui, &style.palette);
        if edit {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.;
                for (i, c) in style.palette.colors.iter_mut().enumerate() {
                    ui.color_edit_button_srgb(c).on_hover_text(format!(
                        "Stop {} · {:.0}%",
                        i + 1,
                        style.palette.stops[i] * 100.
                    ));
                }
                ui.separator();
                ui.color_edit_button_srgb(&mut style.palette.background)
                    .on_hover_text("Background");
            });
        }
        slider(ui, "Exposure", &mut style.exposure, 0.1..=4.);
    }

    fn light_ui(&mut self, ui: &mut Ui) {
        section(ui, "Color");
        self.palette_ui(ui, true);
        divider(ui);
        section(ui, "Volume");
        ui.horizontal(|ui| {
            label(ui, "Grid");
            let g = &mut self.job.sampling.grid;
            combo("grid", format!("{g}³")).show_ui(ui, |ui| {
                for grid in [128, 256, 512, 1024] {
                    let label = if grid > 256 {
                        format!("{grid}³  ·  Sparse bricks")
                    } else {
                        format!("{grid}³  ·  Packed")
                    };
                    ui.selectable_value(g, grid, label);
                }
            });
        });
        let t = &mut self.job.style;
        slider(ui, "Occlusion", &mut t.ambient, 0.0..=3.);
        slider(ui, "Falloff", &mut t.falloff, 0.05..=4.);
        slider(ui, "Fine detail", &mut t.detail, 0.0..=2.);
        divider(ui);
        section(ui, "Diffuse light");
        slider(ui, "Key light", &mut t.key, 0.0..=2.);
        ui.horizontal(|ui| {
            label(ui, "Direction");
            ui.add(
                Slider::new(&mut t.azimuth, 0.0..=360.)
                    .fixed_decimals(0)
                    .suffix("°"),
            );
        });
        slider(ui, "Bounce", &mut t.bounce, 0.0..=2.);
        ui.label(muted("Secondary light refines when the view is still."));
        divider(ui);
        section(ui, "Finish");
        slider(ui, "Bloom", &mut t.bloom, 0.0..=4.);
        ui.checkbox(&mut t.filmic, "Roll off highlights");
        ui.checkbox(&mut t.kuwahara, "Kuwahara filter");
        if t.kuwahara {
            ui.horizontal(|ui| {
                label(ui, "Brush size");
                ui.add(Slider::new(&mut t.brush, 2..=28).step_by(2.0));
            });
            slider(ui, "Sharpness", &mut t.sharpness, 1.0..=8.);
        }
        if ui.button("Reset lighting and color").clicked() {
            *t = Default::default();
        }
    }

    fn output_ui(&mut self, ui: &mut Ui) {
        section(ui, "Image export");
        ui.horizontal(|ui| {
            label(ui, "Format");
            if select(ui, !self.exr, "PNG", 83.) {
                self.exr = false;
            }
            if select(ui, self.exr, "EXR", 83.) {
                self.exr = true;
            }
        });
        ui.label(muted(if self.exr {
            "Half-float linear HDR · no highlight roll-off"
        } else {
            "8-bit sRGB · display colors and effects"
        }));
        ui.horizontal(|ui| {
            label(ui, "Resolution");
            let [w, h] = self.export.size;
            combo("resolution", format!("{w} × {h}")).show_ui(ui, |ui| {
                for (name, size) in [
                    ("Full HD", [1920, 1080]),
                    ("QHD", [2560, 1440]),
                    ("4K", [3840, 2160]),
                    ("8K", [7680, 4320]),
                    ("16K", [15360, 8640]),
                    ("Square", [4096, 4096]),
                    ("Portrait", [2160, 3840]),
                ] {
                    if ui
                        .selectable_value(
                            &mut self.export.size,
                            size,
                            format!("{} × {}   ·   {name}", size[0], size[1]),
                        )
                        .clicked()
                        && size.iter().any(|&v| v > 8192)
                    {
                        self.export.supersample = false;
                    }
                }
            });
        });
        ui.horizontal(|ui| {
            label(ui, "Custom");
            ui.add(
                DragValue::new(&mut self.export.size[0])
                    .speed(4.)
                    .range(1..=16384),
            );
            ui.label("×");
            ui.add(
                DragValue::new(&mut self.export.size[1])
                    .speed(4.)
                    .range(1..=16384),
            );
        });
        if self.mode != Mode::Cinematic && ui.button("Preview export framing").clicked() {
            self.mode = Mode::Cinematic;
            self.playback = Playback::Still;
        }
        divider(ui);
        section(ui, "Render budget");
        ui.horizontal(|ui| {
            label(ui, "Batches");
            ui.add(
                DragValue::new(&mut self.export.passes)
                    .speed(1.)
                    .range(1..=1_000_000),
            );
        });
        ui.horizontal(|ui| {
            label(ui, "Light rays");
            ui.add(
                DragValue::new(&mut self.export.rays)
                    .speed(1.)
                    .range(0..=4096)
                    .suffix(" / px"),
            );
        });
        ui.checkbox(&mut self.export.supersample, "2× supersampling per axis");
        let n = self.job.scene.count() as u64 * self.job.sampling.chains as u64;
        ui.label(muted(format!(
            "{} projected points   ·   {}³ grid",
            short(n * self.export.passes as u64),
            self.job.sampling.grid
        )));
        ui.label(muted(
            "The render uses a snapshot of the current scene. You can keep exploring during export.",
        ));
        ui.add_space(5.);
        let valid = self.export.validate();
        if let Err(ref e) = valid {
            ui.label(RichText::new(e.to_string()).color(WARN));
        }
        if self.task.is_some() {
            self.progress(ui);
        } else if ui
            .add_enabled(
                valid.is_ok(),
                primary("Render to file…", ui.available_width()),
            )
            .clicked()
        {
            self.start_export();
        }
        ui.label(muted(
            "Choose a new filename. Existing files are preserved.",
        ));
        divider(ui);
        section(ui, "Scene files");
        if ui.button("Save editable scene").clicked() {
            self.save(false);
        }
        if ui.button("Save web transforms").clicked() {
            self.save(true);
        }
        ui.label(muted(
            "Drop a scene or web transform JSON onto the window to open it.",
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, RawInput, Rect};

    #[test]
    fn transform_slider_has_three_stops_and_accepts_larger_typed_counts() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        let mut count = 8;
        let mut frame = |events| {
            let mut bounds = (Rect::NOTHING, Rect::NOTHING);
            let _ = ctx.run_ui(
                RawInput {
                    events,
                    ..Default::default()
                },
                |ui| {
                    ui.horizontal(|ui| {
                        let (rail, number) = transform_count(ui, &mut count);
                        bounds = (rail.rect, number.rect);
                    });
                },
            );
            (count, bounds.0, bounds.1)
        };
        let pointer = |pos, pressed| {
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ]
        };
        let (loaded, rail, number) = frame(vec![]);
        assert_eq!(loaded, 8);
        let right = rail.right_center() - vec2(4., 0.);
        let left = rail.left_center() + vec2(4., 0.);
        assert_eq!(frame(pointer(right, true)).0, 4);
        assert_eq!(frame(vec![Event::PointerMoved(rail.center())]).0, 3);
        assert_eq!(frame(vec![Event::PointerMoved(left)]).0, 2);
        assert_eq!(frame(pointer(left, false)).0, 2);
        frame(pointer(number.center(), true));
        frame(pointer(number.center(), false));
        assert_eq!(frame(vec![Event::Text("1".into())]).0, 2);
        assert_eq!(frame(vec![Event::Text("2".into())]).0, 2);
        let enter = Event::Key {
            key: Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        assert_eq!(frame(vec![enter]).0, 12);
        assert_eq!(frame(vec![]).0, 12);

        frame(pointer(number.center(), true));
        frame(pointer(number.center(), false));
        assert_eq!(frame(vec![Event::Text("32".into())]).0, 12);
        let away = number.center() + vec2(0., 80.);
        frame(pointer(away, true));
        frame(pointer(away, false));
        assert_eq!(frame(vec![]).0, 32);
        assert_eq!(frame(pointer(right, true)).0, 4);
    }
}
