use super::*;
use crate::{export::Report, settings::Project};
use anyhow::{Context as _, ensure};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

pub(super) struct Task {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<(f32, String)>>,
    worker: Option<JoinHandle<Result<Report>>>,
}

impl Task {
    fn start(gpu: Gpu, job: Job, render: Export, path: PathBuf) -> Result<Self> {
        let status = Arc::new(Mutex::new((0., String::from("Preparing"))));
        let stop = Arc::new(AtomicBool::new(false));
        let (target, cancel, data) = (path.clone(), stop.clone(), status.clone());
        let worker = thread::Builder::new()
            .name("Offline render".into())
            .spawn(move || {
                render.run(&gpu, &job, &target, |progress, label| {
                    ensure!(!cancel.load(Ordering::Relaxed), "Export cancelled");
                    let mut state = data.lock().unwrap();
                    if state.1 != label {
                        state.1 = label.to_owned();
                    }
                    state.0 = progress;
                    Ok(())
                })
            })?;
        Ok(Self {
            path,
            stop,
            status,
            worker: Some(worker),
        })
    }
    fn finish(&mut self) -> Result<String> {
        let r = self
            .worker
            .take()
            .context("Missing export worker")?
            .join()
            .map_err(|_| anyhow::anyhow!("Export failed"))??;
        let warning = if r.bricks.0 > r.bricks.1 {
            " · Coarse fallback for excess bricks"
        } else {
            ""
        };
        Ok(format!(
            "Saved {}  ·  {:.1} s{warning}",
            self.path.display(),
            r.duration.as_secs_f64()
        ))
    }
}
impl Drop for Task {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Studio {
    pub(super) fn load(&mut self, path: &Path) -> Result<()> {
        let project = Project::load(path)?;
        self.job = project.job;
        self.export = project.export;
        self.playback = Playback::Still;
        self.sync_inputs();
        self.tab = Tab::Scene;
        self.note(format!("Opened {}", path.display()));
        Ok(())
    }

    pub(super) fn open(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Fractal scene", &["json"])
            .pick_file()
            && let Err(e) = self.load(&path)
        {
            self.error(e);
        }
    }

    pub(super) fn save(&mut self, web: bool) {
        let name = if web { "transforms.json" } else { "scene.json" };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(name)
            .add_filter("JSON", &["json"])
            .save_file()
        {
            match Project::new(self.job.clone(), self.export).save(&path, web) {
                Ok(()) => self.note(format!("Saved {}", path.display())),
                Err(e) => self.error(e),
            }
        }
    }

    pub(super) fn start_export(&mut self) {
        if self.task.is_some() {
            return;
        }
        if let Err(e) = self.export.validate() {
            self.error(e);
            return;
        }
        self.playback = Playback::Still;
        let ext = if self.exr { "exr" } else { "png" };
        let name = format!(
            "particles-{}-{}x{}.{}",
            self.job.scene.seed, self.export.size[0], self.export.size[1], ext
        );
        let Some(mut path) = rfd::FileDialog::new()
            .set_title("Export a new image")
            .set_file_name(name)
            .add_filter(if self.exr { "OpenEXR" } else { "PNG" }, &[ext])
            .save_file()
        else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension(ext);
        }
        match Task::start(self.gpu.clone(), self.job.clone(), self.export, path) {
            Ok(t) => self.task = Some(t),
            Err(e) => self.error(e),
        }
    }

    pub(super) fn export_status(&mut self, ctx: &egui::Context) {
        let Some(task) = self.task.as_mut() else {
            return;
        };
        if task.worker.as_ref().is_some_and(|w| w.is_finished()) {
            let result = task.finish();
            self.task = None;
            match result {
                Ok(msg) => self.note(msg),
                Err(e) => self.error(e),
            }
        } else {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }

    pub(super) fn progress(&mut self, ui: &mut Ui) {
        if let Some(task) = &self.task {
            let (v, stage) = task.status.lock().unwrap().clone();
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(v)
                        .desired_width(155.)
                        .text(format!("{stage}  {:.0}%", v * 100.)),
                );
                if ui.button("Cancel").clicked() {
                    task.stop.store(true, Ordering::Relaxed);
                }
            });
        }
    }
}
