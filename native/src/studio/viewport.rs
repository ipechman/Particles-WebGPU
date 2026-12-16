use super::*;
use egui::{Align2, CursorIcon, PointerButton, Rect, Sense};

impl Studio {
    fn navigate(&mut self, ui: &Ui, r: &egui::Response, rect: Rect) -> Result<()> {
        let height = f64::from(rect.height().max(1.));
        let anchor = |p: egui::Pos2| {
            DVec2::new(
                f64::from(p.x - rect.center().x),
                f64::from(rect.center().y - p.y),
            ) / height
        };
        let mut changed = false;
        if r.dragged() {
            let d = r.drag_delta();
            let pan = r.dragged_by(PointerButton::Secondary)
                || r.dragged_by(PointerButton::Middle)
                || ui.input(|i| i.modifiers.shift)
                || self.job.camera.lens.is_some();
            let c = &mut self.job.camera;
            if pan {
                c.pan(DVec2::new(-f64::from(d.x), f64::from(d.y)) / height);
            } else {
                c.yaw -= f64::from(d.x) * 0.005;
                c.pitch = (c.pitch + f64::from(d.y) * 0.005).clamp(-1.569, 1.569);
            }
            changed = d.length_sq() > 0.;
        }
        if let Some(p) = r.hover_pos() {
            let a = anchor(p);
            let factor = ui.input(|i| {
                (f64::from(i.smooth_scroll_delta.y) * 0.0035).exp() * f64::from(i.zoom_delta())
            });
            if (factor - 1.).abs() > 1e-7 {
                self.job.camera.zoom_at(factor.clamp(0.25, 4.), a);
                changed = true;
            }
            if r.double_clicked()
                && let Some(s) = &self.session
            {
                let [w, h] = s.size().image;
                let uv = (p - rect.min) / rect.size();
                let (x, y) = ((uv.x * w as f32) as u32, (uv.y * h as f32) as u32);
                if let Some((ix, iy, z)) = s.pick(x.min(w - 1), y.min(h - 1))? {
                    let hit = DVec2::new(
                        ix as f64 + 0.5 - w as f64 / 2.,
                        h as f64 / 2. - iy as f64 - 0.5,
                    ) / (h as f64);
                    self.job.camera.pick(hit, z);
                    self.job.camera.zoom_at(2., DVec2::ZERO);
                    self.playback = Playback::Still;
                    changed = true;
                } else {
                    self.note("No point here. Double-click a lit particle.".to_owned());
                }
            }
        }
        if changed {
            self.playback.release_camera();
            let c = &mut self.job.camera;
            if let Some(lens) = &mut c.lens {
                microscope::rebase(
                    &self.job.scene.maps(),
                    &mut lens.address,
                    &mut lens.offset,
                    &mut c.zoom,
                )?;
                self.sync_inputs();
            }
            self.motion_until = Instant::now() + Duration::from_millis(100);
            self.freeze = false;
        }
        Ok(())
    }

    fn draw_frame(&mut self, ctx: &egui::Context, image: [u32; 2]) -> Result<()> {
        let once = matches!(self.playback, Playback::Once(_)) && self.mode != Mode::Interactive;
        let moving = self.playback.active() || Instant::now() < self.motion_until;
        // While orbiting, reduce CPU planning work but keep the cached
        // points available for reprojection and the viewport at full size.
        let mut job = self.job.clone();
        if self.mode == Mode::Interactive || self.playback.active() {
            job.sampling.chains = job
                .sampling
                .chains
                .min(1 << 20)
                .min(8_388_608 / job.scene.count() as u32);
            job.sampling.grid = job.sampling.grid.min(256);
        }
        if (moving || self.mode == Mode::Interactive) && job.camera.lens.is_none() {
            job.sampling.leaves = job.sampling.leaves.min(256);
            if moving && !once && job.camera.zoom < 1.3 {
                job.sampling.focus = false;
            }
        }
        let size = Size::preview(image, &job.sampling);
        if self.session.as_ref().is_none_or(|s| s.size() != size) {
            let s = Session::new(&self.gpu, size)?;
            let mut renderer = self.state.renderer.write();
            if let Some(id) = self.texture {
                renderer.update_egui_texture_from_wgpu_texture(
                    &self.gpu.device,
                    s.view(),
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                self.texture = Some(renderer.register_native_texture(
                    &self.gpu.device,
                    s.view(),
                    wgpu::FilterMode::Linear,
                ));
            }
            self.session = Some(s);
        }
        let target = if moving && !once { 1 } else { self.target() };
        let s = self.session.as_mut().unwrap();
        let changed = s.configure(&job)?;
        if let Some(t) = s.timings().pop() {
            self.last_timing = t;
        }
        let desired = if once {
            1
        } else if moving || self.mode == Mode::Interactive {
            0
        } else if self.mode == Mode::Cinematic {
            self.export.rays.min(128)
        } else {
            self.passes.min(32) as u32
        };
        // A lower pass target or a switch to direct lighting invalidates
        // the previous accumulation even when the camera has not moved.
        if (s.batches > target && !moving) || (desired == 0 && s.light_samples > 0) {
            s.restart();
        }
        let sample =
            s.batches == 0 || (!self.freeze && s.batches < target && !s.plan.leaves.is_empty());
        let relight = desired > s.light_samples && !self.freeze && !s.plan.leaves.is_empty();
        if changed || sample || relight {
            let rays = if desired == 0 {
                0
            } else if !sample {
                desired.saturating_sub(s.light_samples).clamp(1, 4)
            } else {
                1
            };
            // Project extra samples into the same depth buffer and only
            // shade once. The next pose replaces this frame's geometry.
            if once && sample && !s.plan.leaves.is_empty() {
                while s.batches + 1 < target {
                    s.run(true, None)?;
                }
            }
            s.run(sample, Some(Band::preview(image[1], rays)))?;
            ctx.request_repaint();
        }
        if moving && !self.playback.active() {
            ctx.request_repaint_after(self.motion_until.saturating_duration_since(Instant::now()));
        }
        Ok(())
    }

    pub(super) fn viewport(&mut self, ui: &mut Ui) {
        let area = ui.available_rect_before_wrap();
        ui.painter().rect_filled(area, 0, Color32::BLACK);
        let mut rect = area;
        if self.mode == Mode::Cinematic {
            let ratio = self.export.size[0] as f32 / self.export.size[1] as f32;
            let w = area.width().min(area.height() * ratio);
            rect = Rect::from_center_size(area.center(), vec2(w, w / ratio));
            ui.painter().rect_filled(area, 0, BG);
        }
        if rect.width() < 1. || rect.height() < 1. {
            return;
        }
        let r = ui
            .allocate_rect(rect, Sense::click_and_drag())
            .on_hover_cursor(CursorIcon::Grab);
        if r.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        }
        if let Err(e) = self.navigate(ui, &r, rect) {
            self.error(e);
        }
        let sz = rect.size() * ui.ctx().pixels_per_point();
        let image = [sz.x.round().max(1.) as u32, sz.y.round().max(1.) as u32];
        self.render_error = self
            .draw_frame(ui.ctx(), image)
            .err()
            .map(|e| format!("{e:#}"));
        let painter = ui.painter_at(rect);
        if let Some(id) = self.texture {
            painter.image(
                id,
                rect,
                Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
                Color32::WHITE,
            );
        }
        let empty = self
            .session
            .as_ref()
            .is_some_and(|s| s.plan.leaves.is_empty());
        let warning = self
            .render_error
            .as_deref()
            .or_else(|| empty.then_some("Outside the fractal   ·   Press R to reset the view"));
        if let Some(warning) = warning {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                warning,
                egui::FontId::proportional(15.),
                WARN,
            );
        }
        if !self.hide && rect.width() > 590. {
            let help = if self.job.camera.lens.is_some() {
                "Drag to pan    ·    Scroll through levels    ·    R to reset"
            } else {
                "Drag to orbit    ·    Right-drag to pan    ·    Scroll to zoom    ·    Double-click to focus"
            };
            let at = pos2(rect.center().x, rect.bottom() - 19.);
            let galley =
                painter.layout_no_wrap(help.to_owned(), egui::FontId::proportional(12.), MUTED);
            let line = Rect::from_center_size(at, galley.size());
            painter.rect_filled(
                line.expand2(vec2(10., 5.)),
                5,
                Color32::from_black_alpha(185),
            );
            painter.galley(line.min, galley, MUTED);
        }
    }

    pub(super) fn overlay(&mut self, ctx: &egui::Context) {
        if let Some((text, t, err)) = &self.notice {
            let duration = Duration::from_secs(if *err { 9 } else { 5 });
            if t.elapsed() < duration {
                ctx.request_repaint_after(duration.saturating_sub(t.elapsed()));
                egui::Area::new("notification".into())
                    .order(egui::Order::Foreground)
                    .anchor(Align2::CENTER_TOP, vec2(0., 70.))
                    .show(ctx, |ui| {
                        egui::Frame::popup(ui.style())
                            .inner_margin(14.)
                            .show(ui, |ui| {
                                ui.set_max_width(500.);
                                ui.label(RichText::new(text).color(if *err { WARN } else { MINT }));
                            });
                    });
            }
        }
        if self.show_help {
            egui::Window::new("Controls")
                .open(&mut self.show_help)
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, vec2(0., 0.))
                .show(ctx, |ui| {
                    egui::Grid::new("keys").spacing([28., 9.]).show(ui, |ui| {
                        for (k, v) in [
                            ("Left drag", "Orbit the shape"),
                            ("Right / middle drag", "Pan the view"),
                            ("Wheel", "Zoom about the pointer on the focus plane"),
                            ("Double-click", "Center and zoom to a visible point"),
                            ("Space", "Play or pause procedural morphing"),
                            ("F", "Morph once to a new procedural shape"),
                            ("R", "Reset camera and leave the microscope"),
                            ("P", "Hold or resume refinement"),
                            ("H  /  Esc", "Hide or restore controls"),
                            ("F11", "Toggle fullscreen"),
                            ("Ctrl + O  /  S", "Open or save scene JSON"),
                            ("Ctrl + E", "Export an image"),
                        ] {
                            ui.label(RichText::new(k).monospace().color(MINT));
                            ui.label(v);
                            ui.end_row();
                        }
                    });
                });
        }
    }
}
