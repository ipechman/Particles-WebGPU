use super::{
    Gpu, Size,
    buffers::Buffers,
    params::{self, Params},
};
use crate::{focus::Plan, profiler::Profiler, settings::*};
use anyhow::{Result, ensure};
use bytemuck::Zeroable;
use wgpu::*;

#[derive(Clone, Copy, Debug)]
pub struct Band {
    pub start: u32,
    pub rows: u32,
    pub rays: u32,
    pub hdr: bool,
}

impl Band {
    pub fn preview(rows: u32, rays: u32) -> Self {
        Self {
            start: 0,
            rows,
            rays,
            hdr: false,
        }
    }
}

pub struct Session {
    pub gpu: Gpu,
    pub(super) buf: Buffers,
    uniform: Params,
    profiler: Profiler,
    job: Option<Job>,
    pub plan: Plan,
    pub batches: u64,
    pub light_samples: u32,
    seed: u64,
    cached: bool,
    initial_hops: u32,
    band_start: u32,
}

impl Session {
    pub fn new(gpu: &Gpu, size: Size) -> Result<Self> {
        let buf = Buffers::new(gpu, size)?;
        Ok(Self {
            gpu: gpu.clone(),
            buf,
            uniform: Params::zeroed(),
            profiler: Profiler::new(&gpu.device, &gpu.queue),
            job: None,
            plan: Plan {
                leaves: Vec::new(),
                certified: false,
                visited: 0,
                depth: 0,
            },
            batches: 0,
            light_samples: 0,
            seed: 0,
            cached: false,
            initial_hops: 0,
            band_start: 0,
        })
    }
    pub fn size(&self) -> Size {
        self.buf.size
    }
    pub fn view(&self) -> &TextureView {
        &self.buf.view
    }

    /// Retain the untransformed chain buffer across camera motion. Palette
    /// and exposure changes only need another lighting/composite operation.
    pub fn configure(&mut self, job: &Job) -> Result<bool> {
        if self.job.as_ref() == Some(job) {
            return Ok(false);
        }
        job.validate()?;
        ensure!(
            job.sampling.grid == self.size().grid && job.sampling.chains == self.size().chains,
            "Reallocate buffers after changing the sample or voxel budget"
        );
        let same = self.job.as_ref().is_some_and(|j| j.scene == job.scene);
        let geometry = same
            && self
                .job
                .as_ref()
                .is_some_and(|j| j.camera == job.camera && j.sampling == job.sampling);
        if geometry {
            self.uniform.style(&job.style);
        } else {
            let maps = job.scene.maps();
            let s = &job.sampling;
            let plan = job
                .camera
                .build_plan(&maps, self.size().image, s.leaf_budget(), s.focus)?;
            let (frames, schedule) = params::pack(&plan, s.chains.div_ceil(RUN))?;
            let q = &self.gpu.queue;
            if !frames.is_empty() {
                q.write_buffer(&self.buf.frames, 0, bytemuck::cast_slice(&frames));
                q.write_buffer(&self.buf.schedule, 0, bytemuck::cast_slice(&schedule));
            }
            self.initial_hops =
                ((s.chains as f64).log(maps.len() as f64).ceil() as u32 + 8).clamp(12, 40);
            self.uniform = Params::new(job, self.size().image, &maps, &plan);
            self.cached = same && !self.plan.leaves.is_empty() && (self.batches > 0 || self.cached);
            if !self.cached {
                self.seed = 0;
            }
            self.plan = plan;
            self.batches = 0;
        }
        self.job = Some(job.clone());
        self.light_samples = 0;
        Ok(true)
    }

    pub fn restart(&mut self) {
        self.batches = 0;
        self.light_samples = 0;
        self.cached = false;
        self.seed = 0;
    }

    pub fn timings(&mut self) -> Vec<Vec<(&'static str, f64)>> {
        let _ = self.gpu.device.poll(PollType::Poll);
        self.profiler.poll()
    }

    /// Encode one projected batch and/or a lighting pass. Offline rendering
    /// can accumulate billions of points before running its first shade.
    pub fn run(&mut self, sample: bool, band: Option<Band>) -> Result<SubmissionIndex> {
        self.submit(sample, band, true)
    }

    pub fn light_strip(&mut self, band: Band, finish: bool) -> Result<SubmissionIndex> {
        self.submit(false, Some(band), finish)
    }

    fn submit(
        &mut self,
        sample: bool,
        band: Option<Band>,
        finish: bool,
    ) -> Result<SubmissionIndex> {
        let job = self
            .job
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("No scene loaded"))?;
        ensure!(
            sample || (band.is_some() && self.batches > 0),
            "No data to shade"
        );
        let size = self.size();
        let u = &mut self.uniform;
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Particles"),
            });
        let b = &self.buf;
        let k = &self.gpu.kernels;
        self.profiler.begin();
        let mut dispatch = |enc: &mut CommandEncoder,
                            name: &'static str,
                            p: &ComputePipeline,
                            group: &BindGroup,
                            x: u32,
                            y: u32| {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: self.profiler.stamp(name),
            });
            pass.set_pipeline(p);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        if sample {
            let s = &job.sampling;
            if self.batches == 0 {
                encoder.clear_buffer(&b.depth, 0, None);
                encoder.clear_buffer(&b.bits, 0, None);
                encoder.clear_buffer(&b.coarse, 0, None);
                if s.grid > 256 {
                    encoder.clear_buffer(&b.pages, 0, None);
                }
            } else {
                self.seed = self.seed.wrapping_add(1);
            }
            u.batch_lo = self.seed as u32;
            u.batch_hi = (self.seed >> 32) as u32;
            u.advance = (s.reuse && self.batches > 0) as u32;
            u.hops = if self.cached {
                0
            } else if u.advance != 0 {
                4
            } else {
                self.initial_hops
            };
            self.cached = false;
            // Populate the volume over a bounded initial sample window.
            // The point/depth pass always continues, even after it fills.
            let attempts = u64::from(u.chains) * u64::from(u.count);
            let budget = u64::from(s.grid).pow(2) * 32;
            u.write_grid = (self.batches.saturating_mul(attempts) < budget) as u32;
            u.adapt = (s.adaptive && u.leaves > 1 && self.batches > 0) as u32;
            let gx = u.groups_x;
            let gy = s.groups().div_ceil(gx);
            if u.leaves > 0 {
                if u.adapt != 0 {
                    dispatch(&mut encoder, "Feedback", &k.gaps, &b.gaps, u.leaves, 1);
                }
                dispatch(&mut encoder, "Points", &k.sample, &b.sample, gx, gy);
                if u.write_grid != 0 && s.grid > 256 {
                    dispatch(
                        &mut encoder,
                        "Pages",
                        &k.reserve,
                        &b.reserve,
                        size.brick_count().div_ceil(128),
                        1,
                    );
                    dispatch(&mut encoder, "Voxels", &k.fill, &b.fill, gx, gy);
                }
            }
            self.batches = self.batches.saturating_add(1);
        }
        if let Some(band) = band {
            ensure!(
                band.rows > 0
                    && band.rows <= size.rows
                    && band.start.saturating_add(band.rows) <= size.image[1]
                    && band.rays <= 16,
                "Invalid shading pass"
            );
            if self.band_start != band.start {
                self.band_start = band.start;
                self.light_samples = 0;
            }
            u.start = band.start;
            u.rows = band.rows;
            u.rays = band.rays;
            u.light_index = self.light_samples;
            u.filmic = if band.hdr { 2 } else { job.style.filmic as u32 };
            self.light_samples = self.light_samples.wrapping_add(band.rays);
            let gx = u.width.div_ceil(8);
            let gy = band.rows.div_ceil(8);
            dispatch(&mut encoder, "Lighting", &k.shade, &b.shade, gx, gy);
            if finish {
                dispatch(
                    &mut encoder,
                    "Composite",
                    if size.offline { &k.export } else { &k.display },
                    &b.post,
                    gx,
                    gy,
                );
            }
        }
        self.gpu
            .queue
            .write_buffer(&b.uniform, 0, bytemuck::bytes_of(u));
        self.profiler.resolve(&mut encoder);
        Ok(self.gpu.queue.submit([encoder.finish()]))
    }
}
