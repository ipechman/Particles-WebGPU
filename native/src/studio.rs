//! Desktop studio. The scene texture never leaves the GPU during navigation.
mod controls;
mod motion;
mod output;
#[cfg(feature = "ui-smoke")]
mod smoke;
mod theme;
mod viewport;
use crate::{
    export::Export,
    gpu::{self, Backend, Band, Gpu, Session, Size},
    microscope,
    scene::{Morph, Preset, Scene},
    settings::{Camera, Job, Lens, PALETTES, planar},
};
use anyhow::Result;
use eframe::{
    egui::{self, Color32, Key, RichText, Ui, pos2, vec2},
    egui_wgpu,
};
use glam::DVec2;
use motion::Playback;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use theme::*;

pub fn launch(job: Job, backend: Backend, export: Export) -> Result<()> {
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.instance_descriptor.backends = backend.flags();
    setup.native_adapter_selector = Some(Arc::new(gpu::select_adapter));
    setup.device_descriptor = Arc::new(gpu::descriptor);
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Particles  ·  Point Cloud Fractals")
            .with_inner_size([1392., 894.])
            .with_min_inner_size([880., 610.])
            .with_icon(theme::icon()),
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: setup.into(),
            ..Default::default()
        },
        centered: true,
        ..Default::default()
    };
    eframe::run_native(
        "Particles",
        opts,
        Box::new(move |cc| {
            let state = cc.wgpu_render_state.clone().ok_or("Missing GPU context")?;
            let gpu = Gpu::new(&state.adapter, state.device.clone(), state.queue.clone())?;
            Ok(Box::new(Studio::new(
                cc.egui_ctx.clone(),
                gpu,
                state,
                job,
                export,
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Interactive,
    Progressive,
    Cinematic,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Scene,
    Light,
    Output,
}

struct Studio {
    #[cfg(feature = "ui-smoke")]
    probe: smoke::Probe,
    state: egui_wgpu::RenderState,
    gpu: Gpu,
    session: Option<Session>,
    texture: Option<egui::TextureId>,
    job: Job,
    mode: Mode,
    tab: Tab,
    passes: u64,
    continuous: bool,
    playback: Playback,
    morph: Morph,
    speed: f64,
    seed: String,
    address: String,
    export: Export,
    exr: bool,
    task: Option<output::Task>,
    notice: Option<(String, Instant, bool)>,
    last_frame: Instant,
    motion_until: Instant,
    last_timing: Vec<(&'static str, f64)>,
    hide: bool,
    show_help: bool,
    freeze: bool,
    render_error: Option<String>,
}

impl Studio {
    fn new(
        ctx: egui::Context,
        gpu: Gpu,
        state: egui_wgpu::RenderState,
        job: Job,
        export: Export,
    ) -> Self {
        theme::apply(&ctx);
        let now = Instant::now();
        let mut app = Self {
            #[cfg(feature = "ui-smoke")]
            probe: smoke::Probe::default(),
            job,
            gpu,
            state,
            session: None,
            texture: None,
            mode: Mode::Progressive,
            tab: Tab::Scene,
            passes: 32,
            continuous: false,
            playback: Playback::Still,
            morph: Morph::Smooth,
            speed: 1.6,
            seed: String::new(),
            address: String::new(),
            export,
            exr: false,
            task: None,
            notice: None,
            last_frame: now,
            motion_until: now,
            last_timing: Vec::new(),
            hide: false,
            show_help: false,
            freeze: false,
            render_error: None,
        };
        app.sync_inputs();
        app
    }

    fn sync_inputs(&mut self) {
        self.seed = self.job.scene.seed.to_string();
        self.address = self
            .job
            .camera
            .lens
            .as_ref()
            .map(|l| l.address.iter().map(|&b| (b + b'0') as char).collect())
            .unwrap_or_default();
        self.freeze = false;
    }

    fn note(&mut self, msg: String) {
        self.notice = Some((msg, Instant::now(), false));
    }
    fn error(&mut self, err: anyhow::Error) {
        self.notice = Some((format!("{err:#}"), Instant::now(), true));
    }

    fn reset_view(&mut self) {
        self.playback.release_camera();
        self.job.camera = Camera::framed(&self.job.scene);
        self.sync_inputs();
    }

    fn randomize(&mut self) {
        if self.playback.randomize(&mut self.job, self.morph) {
            self.sync_inputs();
            self.last_frame = Instant::now();
        }
    }

    fn toggle_morph(&mut self) {
        if self.job.scene.preset == Preset::Procedural {
            self.playback = if self.playback.active() {
                Playback::Still
            } else {
                Playback::Loop
            };
            self.freeze = false;
            if self.playback.active() && self.mode == Mode::Cinematic {
                self.mode = Mode::Progressive;
            }
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.hide = false;
            self.show_help = false;
            self.notice = None;
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let key = |k| ctx.input(|i| i.key_pressed(k));
        if ctx.input(|i| i.modifiers.command) {
            if key(Key::O) {
                self.open();
            }
            if key(Key::S) {
                self.save(false);
            }
            if key(Key::E) {
                self.start_export();
            }
            return;
        }
        if key(Key::H) {
            self.hide = !self.hide;
        }
        if ctx.input(|i| {
            i.events.iter().any(|event| {
                matches!(
                    event,
                    egui::Event::Key {
                        key: Key::F,
                        pressed: true,
                        repeat: false,
                        ..
                    }
                )
            })
        }) {
            self.randomize();
        }
        if key(Key::R) {
            self.reset_view();
        }
        if key(Key::Space) {
            self.toggle_morph();
        }
        if key(Key::P) {
            self.freeze = !self.freeze;
            self.playback = Playback::Still;
        }
        if key(Key::F1) {
            self.show_help = !self.show_help;
        }
        if key(Key::F11) {
            let full = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!full));
        }
    }

    fn target(&self) -> u64 {
        if self.mode == Mode::Interactive || matches!(self.playback, Playback::Loop) {
            1
        } else if matches!(self.playback, Playback::Once(_)) {
            // Use the available motion budget on small shapes. One sparse
            // batch can otherwise make a lit fractal go dark on every click.
            let chains = self.job.sampling.chains.min(1 << 20);
            let points = u64::from(chains) * self.job.scene.count() as u64;
            (8_388_608 / points).clamp(1, 4)
        } else if self.mode == Mode::Cinematic {
            self.export.passes as u64
        } else if self.continuous {
            u64::MAX
        } else {
            self.passes
        }
    }

    fn tick(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f64().min(0.05);
        self.last_frame = now;
        if self.playback.active() {
            let old = self.job.scene.seed;
            self.playback
                .advance(&mut self.job, dt, self.speed, self.morph);
            if old != self.job.scene.seed {
                self.seed = self.job.scene.seed.to_string();
            }
            ctx.request_repaint();
        }
        self.export_status(ctx);
        if let Some(path) = ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()))
            && let Err(e) = self.load(&path)
        {
            self.error(e);
        }
    }
}

impl eframe::App for Studio {
    #[cfg(feature = "ui-smoke")]
    fn raw_input_hook(&mut self, _ctx: &egui::Context, input: &mut egui::RawInput) {
        self.probe.inject(input);
    }

    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.keys(&ctx);
        self.tick(&ctx);
        if !self.hide {
            self.toolbar(ui);
            self.footer(ui);
            self.panel(ui);
        }
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui));
        self.overlay(&ctx);
        #[cfg(feature = "ui-smoke")]
        self.smoke(&ctx);
    }
    fn on_exit(&mut self) {
        self.task = None;
    }
}
