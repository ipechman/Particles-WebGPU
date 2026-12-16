//! Repeatable throughput/coverage test aligned with tests/benchmark-web.mjs.
//! Timing is offscreen, serialized and includes neither a window nor vsync.
use crate::{
    focus,
    gpu::{Band, Gpu, Session, Size},
    scene::Preset,
    settings::*,
};
use anyhow::{Result, ensure};
use glam::DVec3;
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

/// Match the exact camera from the browser's 1M or 8M reduction. Keep the
/// normal native fit and express the difference as a camera translation.
pub fn reference(distance: f64, chains: u32) -> Job {
    let mut job = Job::new(Preset::Procedural, 3, 31047);
    let (center, radius) = focus::fit(&job.scene.maps());
    let (scale, offset) = if chains == 1 << 20 {
        (
            0.38843464851379395,
            DVec3::new(1.1127599477767944, 0.5447455644607544, -0.22886699438095093),
        )
    } else {
        (
            0.38512831926345825,
            DVec3::new(1.102655053138733, 0.540239155292511, -0.22707542777061462),
        )
    };
    let web_center = offset / scale;
    job.camera.target = (web_center - center) / radius;
    job.camera.zoom = 2.25 * radius * scale / distance;
    job.sampling.chains = chains;
    job.sampling.grid = 128;
    job.sampling.focus = false;
    job.style.palette = PALETTES[0].1;
    job.style.bloom = 0.25;
    job.style.key = 0.;
    job.style.bounce = 0.;
    job
}

fn stats(mut v: Vec<f64>) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    json!({"median":(v[n/2]+v[(n-1)/2])*0.5,"p90":v[(n*9).div_ceil(10)-1]})
}

#[derive(Default)]
struct Times {
    wall: Vec<f64>,
    gpu: Vec<f64>,
    passes: BTreeMap<&'static str, Vec<f64>>,
}
impl Times {
    fn record(&mut self, wall: f64, gpu: f64, capture: &[(&'static str, f64)]) {
        self.wall.push(wall);
        if gpu > 0. {
            self.gpu.push(gpu);
        }
        for &(k, v) in capture {
            self.passes.entry(k).or_default().push(v);
        }
    }
    fn summarize(self) -> Value {
        let per_pass = self
            .passes
            .into_iter()
            .map(|(k, v)| (k, stats(v)))
            .collect::<BTreeMap<_, _>>();
        json!({"count":self.wall.len(),"wallMs":stats(self.wall),"gpuMs":stats(self.gpu),"gpuPassMs":per_pass})
    }
}

pub fn run(gpu: &Gpu, job: &Job, size: [u32; 2], cycles: u32) -> Result<Value> {
    ensure!(
        (1..=1000).contains(&cycles),
        "Use 1 to 1000 benchmark cycles"
    );
    let mut s = Session::new(gpu, Size::preview(size, &job.sampling))?;
    let mut redraw = job.clone();
    redraw.camera.yaw += 0.01;
    let mut times = BTreeMap::<&str, Times>::new();
    let mut totals = Times::default();
    let mut coverage = [0_u64; 2];
    let mut planning_ms = vec![];
    for cycle in 0..cycles + 2 {
        let (mut total_wall, mut total_gpu) = (0., 0.);
        for i in 1..=9 {
            let name = match i {
                1 => "compute",
                4 | 8 => "refineVisible",
                9 => "redraw",
                _ => "refineHidden",
            };
            let visible = matches!(i, 1 | 4 | 8 | 9);
            let t = Instant::now();
            if i == 1 {
                s.configure(job)?;
                s.restart();
                ensure!(!s.plan.leaves.is_empty(), "No visible branches");
                if cycle >= 2 {
                    planning_ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
            } else if i == 9 {
                s.configure(&redraw)?;
            }
            let id = s.run(true, visible.then(|| Band::preview(size[1], 0)))?;
            gpu.wait(Some(id))?;
            let wall = t.elapsed().as_secs_f64() * 1e3;
            let capture = s.timings().pop().unwrap_or_default();
            let ms = capture.iter().map(|(_, v)| v).sum::<f64>();
            if cycle >= 2 {
                times.entry(name).or_default().record(wall, ms, &capture);
            }
            if i <= 8 {
                total_gpu += ms;
                total_wall += wall;
            }
            if cycle == 0 && (i == 1 || i == 8) {
                coverage[(i == 8) as usize] = s.coverage()?;
            }
        }
        if cycle >= 2 {
            totals.record(total_wall, total_gpu, &[]);
        }
    }
    ensure!(
        coverage[0] > 0 && coverage[1] >= coverage[0],
        "Empty or regressing coverage {coverage:?}"
    );
    let modes = times
        .into_iter()
        .map(|(k, v)| (k, v.summarize()))
        .collect::<BTreeMap<_, _>>();
    Ok(json!({
        "adapter":gpu.name,"size":size,"cycles":cycles,
        "seed":job.scene.seed,"preset":job.scene.preset,
        "sampling":job.sampling,"camera":job.camera,
        "projectedPointsPerBatch":job.sampling.chains as u64*job.scene.count() as u64,
        "modes":modes,"planningMs":stats(planning_ms),
        "eightBatchesGpuMs":stats(totals.gpu),"eightBatchesWallMs":stats(totals.wall),
        "foregroundPixels":{"oneBatch":coverage[0],"eightBatches":coverage[1]},
        "note":"Serial offscreen wall time includes planning and queue waits. GPU sums exclude clears, copies, gaps and presentation. Lighting and compositing run on batches 1, 4 and 8 and redraw."
    }))
}
