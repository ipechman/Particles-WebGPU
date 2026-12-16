//! Optional self-closing test run. Only captures this app's own swapchain.
use super::*;
#[derive(Default)]
pub(super) struct Probe {
    frame: u32,
    stage: usize,
    waiting: bool,
}
impl Studio {
    pub(super) fn smoke(&mut self, ctx: &egui::Context) {
        let Some(dir) = std::env::var_os("PARTICLES_SMOKE_DIR") else {
            return;
        };
        let names = ["studio", "light", "export", "microscope", "motion", "small"];
        let p = &mut self.probe;
        p.frame += 1;
        ctx.request_repaint();
        assert!(p.frame < 360, "Did not receive a UI capture");
        assert!(self.render_error.is_none(), "{:?}", self.render_error);
        if p.frame > 40 && !p.waiting {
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
                    self.animate = true;
                    self.sync_inputs();
                }
                5 => {
                    self.animate = false;
                    self.reset_view();
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(vec2(880., 610.)));
                }
                _ => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            }
        }
    }
}
