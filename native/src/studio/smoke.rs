//! Optional self-closing test run. Only captures this app's own swapchain.
use super::*;
#[derive(Default)]
pub(super) struct Probe {
    frame: u32,
    stage: usize,
    waiting: bool,
    pub(super) randomize: Option<egui::Pos2>,
    expected: Option<Scene>,
}

impl Probe {
    // Feed the actual button and shortcut through egui without moving the
    // system pointer or sending input to any other window.
    pub(super) fn inject(&self, input: &mut egui::RawInput) {
        if self.stage == 5 && (2..=3).contains(&self.frame) {
            let pos = self.randomize.expect("Randomize button is visible");
            input.events.push(egui::Event::PointerMoved(pos));
            input.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: self.frame == 2,
                modifiers: egui::Modifiers::NONE,
            });
        }
        if self.stage == 7 && (3..=5).contains(&self.frame) {
            input.events.push(egui::Event::Key {
                key: Key::F,
                physical_key: Some(Key::F),
                pressed: self.frame != 5,
                repeat: self.frame == 4,
                modifiers: egui::Modifiers::NONE,
            });
        }
    }
}

impl Studio {
    pub(super) fn smoke(&mut self, ctx: &egui::Context) {
        let Some(dir) = std::env::var_os("PARTICLES_SMOKE_DIR") else {
            return;
        };
        let names = [
            "studio",
            "light",
            "export",
            "microscope",
            "motion",
            "randomizing",
            "settled",
            "small",
        ];
        let p = &mut self.probe;
        p.frame += 1;
        ctx.request_repaint();
        assert!(p.frame < 360, "Did not receive a UI capture");
        assert!(self.render_error.is_none(), "{:?}", self.render_error);
        let ready = match p.stage {
            5 => {
                if p.frame > 6 {
                    assert!(matches!(self.playback, Playback::Once(_)));
                    assert_eq!(self.job.scene.seed, p.expected.as_ref().unwrap().seed);
                }
                // Advance the test clock at least 16ms per frame.
                self.last_frame = Instant::now() - Duration::from_millis(16);
                p.frame >= 21
            }
            6 | 7 => {
                self.last_frame = Instant::now() - Duration::from_millis(16);
                let done = p.frame > 8
                    && !self.playback.active()
                    && self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.batches == self.passes);
                if done && !p.waiting {
                    assert_eq!(&self.job.scene, p.expected.as_ref().unwrap());
                    eprintln!(
                        "One morph settled at seed {} with {} batches",
                        self.job.scene.seed, self.passes
                    );
                }
                done
            }
            _ => p.frame > 40,
        };
        if ready && !p.waiting {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            p.waiting = true;
        }
        if let Some(im) = ctx.input(|i| {
            i.events.iter().find_map(|event| match event {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        }) {
            let dest = std::path::PathBuf::from(dir).join(format!("{}.png", names[p.stage]));
            let file = std::fs::File::create_new(dest).unwrap();
            let mut png = png::Encoder::new(
                std::io::BufWriter::new(file),
                im.width() as u32,
                im.height() as u32,
            );
            png.set_color(png::ColorType::Rgba);
            let bytes = im
                .pixels
                .iter()
                .flat_map(|c| c.to_array())
                .collect::<Vec<_>>();
            png.write_header()
                .unwrap()
                .write_image_data(&bytes)
                .unwrap();
            eprintln!("Captured {} on {}", names[p.stage], self.gpu.name);
            p.frame = 0;
            p.stage += 1;
            p.waiting = false;
            match p.stage {
                1 => self.tab = Tab::Light,
                2 => {
                    self.mode = Mode::Cinematic;
                    self.tab = Tab::Output;
                }
                3 => {
                    self.job = Job::new(Preset::Carpet2d, 8, 0);
                    self.job.camera.lens = Some(Lens {
                        address: [0, 1, 2, 4].repeat(125),
                        offset: DVec2::ZERO,
                    });
                    self.mode = Mode::Progressive;
                    self.tab = Tab::Scene;
                    self.sync_inputs();
                }
                4 => {
                    self.job = Job::default();
                    self.playback = Playback::Loop;
                    self.sync_inputs();
                }
                5 => {
                    self.playback = Playback::Still;
                    self.job = Job::default();
                    p.expected = self.job.scene.random_target();
                    self.sync_inputs();
                }
                6 => (),
                7 => {
                    p.expected = self.job.scene.random_target();
                    self.reset_view();
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(vec2(880., 610.)));
                }
                _ => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            }
        }
    }
}
