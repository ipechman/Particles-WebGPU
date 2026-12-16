//! Offline projection first, then bounded strips of lighting and compression.
use crate::{
    gpu::{Band, Gpu, Session, Size},
    settings::{Job, MAX_DIM},
    writer::ImageWriter,
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::{
    path::Path,
    time::{Duration, Instant},
};

pub(crate) const HALO: u32 = 28;
const PIXELS_PER_STRIP: u32 = 2 * 1024 * 1024;

#[derive(Copy, Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct Export {
    pub size: [u32; 2],
    pub passes: u32,
    pub rays: u32,
    pub supersample: bool,
}

pub struct Report {
    pub duration: Duration,
    pub projected: u64,
    pub leaves: usize,
    pub depth: usize,
    pub certified: bool,
    pub bricks: (u32, u32),
}

impl Default for Export {
    fn default() -> Self {
        Self {
            size: [3840, 2160],
            passes: 64,
            rays: 16,
            supersample: false,
        }
    }
}

impl Export {
    pub fn scale(self) -> u32 {
        if self.supersample { 2 } else { 1 }
    }
    pub fn validate(self) -> Result<()> {
        ensure!(
            (1..=1_000_000).contains(&self.passes),
            "Use 1 to 1,000,000 batches"
        );
        ensure!(self.rays <= 4096, "Use 0 to 4096 light samples");
        let lim = MAX_DIM / self.scale();
        ensure!(
            self.size.iter().all(|v| (1..=lim).contains(v)),
            "Dimensions must be 1 to {lim} with this supersampling level"
        );
        Ok(())
    }

    pub fn run(
        &self,
        gpu: &Gpu,
        job: &Job,
        path: &Path,
        mut progress: impl FnMut(f32, &str) -> Result<()>,
    ) -> Result<Report> {
        self.validate()?;
        job.validate()?;
        let start = Instant::now();
        let [w, h] = self.size;
        let scale = self.scale();
        let image = [w * scale, h * scale];
        let rows = (PIXELS_PER_STRIP / image[0] / scale).clamp(1, h);
        let capacity = (rows * scale + 2 * HALO).min(image[1]);
        let hdr = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("exr"));
        let mut file = ImageWriter::new(path, w, h)?;
        progress(0., "Planning")?;
        let mut s = Session::new(gpu, Size::export(image, capacity, &job.sampling))?;
        s.configure(job)?;
        ensure!(
            !s.plan.leaves.is_empty(),
            "No branches in view. Reset the camera or select another address"
        );
        let mut pending = None;
        for pass in 0..self.passes {
            progress(0.65 * pass as f32 / self.passes as f32, "Projecting")?;
            let id = s.run(true, None)?;
            // Limit the queue to two outstanding frames so cancel and UI
            // repaint stay responsive during very long renders.
            if let Some(old) = pending.replace(id) {
                gpu.wait(Some(old))?;
            }
        }
        gpu.wait(pending)?;
        let bricks = s.bricks()?;
        for y in (0..h).step_by(rows as usize) {
            let n = rows.min(h - y);
            let first = (y * scale).saturating_sub(HALO);
            let last = ((y + n) * scale + HALO).min(image[1]);
            let mut left = self.rays;
            loop {
                let fraction = (self.rays - left) as f32 / self.rays.max(1) as f32;
                progress(
                    0.65 + 0.34 * (y as f32 + fraction * n as f32) / h as f32,
                    "Lighting",
                )?;
                let rays = left.min(8);
                let id = s.light_strip(
                    Band {
                        start: first,
                        rows: last - first,
                        rays,
                        hdr,
                    },
                    rays == left,
                )?;
                left -= rays;
                if left == 0 {
                    break;
                }
                gpu.wait(Some(id))?;
            }
            let pixels = s.pixels(y * scale - first, n * scale)?;
            let downsampled;
            let output = if scale == 2 {
                downsampled = downsample(&pixels, w as usize);
                &downsampled
            } else {
                &pixels
            };
            file.write_rows(output)
                .context("Could not stream image rows")?;
        }
        progress(0.995, "Finishing")?;
        file.finish()?;
        Ok(Report {
            duration: start.elapsed(),
            bricks,
            projected: self.passes as u64 * job.sampling.chains as u64 * job.scene.count() as u64,
            leaves: s.plan.leaves.len(),
            depth: s.plan.depth,
            certified: s.plan.certified,
        })
    }
}

// Average in linear light, before the PNG encoder applies its sRGB transfer.
fn downsample(input: &[[f32; 4]], width: usize) -> Vec<[f32; 4]> {
    let mut out = vec![[0.; 4]; input.len() / 4];
    out.par_chunks_exact_mut(width)
        .zip(input.par_chunks_exact(4 * width))
        .for_each(|(dest, src)| {
            for (i, pixel) in dest.iter_mut().enumerate() {
                let a = 2 * i;
                let b = a + 2 * width;
                *pixel = std::array::from_fn(|j| {
                    (src[a][j] + src[a + 1][j] + src[b][j] + src[b + 1][j]) * 0.25
                });
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn downsample_centroids() {
        let p = (0..24).map(|v| [v as f32; 4]).collect::<Vec<_>>();
        let q = downsample(&p, 3);
        assert_eq!(q.len(), 6);
        assert_eq!(q[0][0], 3.5);
        assert_eq!(q[5][0], 19.5);
    }
    #[test]
    fn check_resolutions() {
        let mut x = Export {
            size: [15360, 8640],
            ..Default::default()
        };
        x.validate().unwrap();
        x.supersample = true;
        assert!(x.validate().is_err());
        x.size = [7680, 4320];
        x.validate().unwrap();
        x.size = [u32::MAX, 0];
        assert!(x.validate().is_err());
    }
}
