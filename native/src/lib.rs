mod benchmark;
mod export;
mod focus;
mod gpu;
mod microscope;
mod profiler;
mod scene;
mod settings;
mod studio;
mod writer;

use anyhow::{Result, ensure};
use clap::Parser;
use export::Export;
use glam::{DVec2, DVec3};
use gpu::{Backend, Gpu};
use scene::Preset;
use settings::{Job, Lens, PALETTES, Project};
use std::{path::PathBuf, time::Instant};

#[derive(Parser, Debug)]
#[command(
    version,
    about = "Point Cloud Fractals · Launch the studio, export an image, or profile the GPU."
)]
struct Options {
    /// Render to a new .png or .exr file instead of opening a window
    #[arg(short, long, conflicts_with = "benchmark")]
    output: Option<PathBuf>,
    /// Measure the reproducible 8-batch sequence and output JSON
    #[arg(long)]
    benchmark: bool,
    #[arg(long, default_value_t = 40)]
    cycles: u32,
    /// Use the browser reference camera and sample budget at this distance
    #[arg(long)]
    web_distance: Option<f64>,
    #[arg(long,value_enum,default_value_t=Backend::Auto)]
    backend: Backend,
    /// Open studio scene JSON or transforms exported by the website
    #[arg(long,conflicts_with_all=["preset","count","seed","web_distance"])]
    scene: Option<PathBuf>,
    /// procedural, triangle2d, vicsek2d, carpet2d, triangle3d, vicsek3d, carpet3d
    #[arg(long)]
    preset: Option<String>,
    #[arg(long)]
    seed: Option<u64>,
    /// Number of procedural maps (2 to 32)
    #[arg(long)]
    count: Option<usize>,
    /// Output size, e.g. 3840x2160
    #[arg(long,value_parser=parse_size)]
    size: Option<[u32; 2]>,
    /// Chains per batch. Each is projected once per transform.
    #[arg(long)]
    chains: Option<u32>,
    /// Offline batches (default 64 or saved value)
    #[arg(long)]
    passes: Option<u32>,
    /// Offline light samples per pixel (default 16 or saved value, 0 for direct shading)
    #[arg(long)]
    rays: Option<u32>,
    /// Project at twice the width and height before downsampling
    #[arg(long)]
    supersample: bool,
    /// Disable supersampling stored in a scene
    #[arg(long, conflicts_with = "supersample")]
    no_supersample: bool,
    /// Lighting cells per side (128, 256, 512 or 1024)
    #[arg(long)]
    grid: Option<u32>,
    /// Render the full attractor instead of using view-dependent branches
    #[arg(long,conflicts_with_all=["focus","address"])]
    global: bool,
    /// Enable view-dependent sampling, including on the reference camera
    #[arg(long)]
    focus: bool,
    /// Disable GPU gap feedback
    #[arg(long)]
    no_feedback: bool,
    /// Restart the chaos game from fixed points on every batch
    #[arg(long)]
    independent: bool,
    #[arg(long)]
    leaves: Option<usize>,
    /// Palette name, e.g. "Amber Fern"
    #[arg(long)]
    theme: Option<String>,
    #[arg(long)]
    exposure: Option<f32>,
    /// Camera angles in degrees
    #[arg(long, allow_negative_numbers = true)]
    yaw: Option<f64>,
    #[arg(long, allow_negative_numbers = true)]
    pitch: Option<f64>,
    /// Normalized orbit target as x,y,z (or x,y microscope offset)
    #[arg(long, allow_negative_numbers = true)]
    target: Option<String>,
    #[arg(long)]
    zoom: Option<f64>,
    #[arg(long)]
    ortho: bool,
    /// Zero-based branch digits for a planar microscope view
    #[arg(long)]
    address: Option<String>,
    /// Save a reproducible studio scene to a new JSON file
    #[arg(long)]
    save_scene: Option<PathBuf>,
}
fn parse_size(s: &str) -> std::result::Result<[u32; 2], String> {
    let parse = || {
        let (w, h) = s.split_once(['x', 'X', '×'])?;
        Some([w.parse().ok()?, h.parse().ok()?])
    };
    parse().ok_or_else(|| "Use WIDTHxHEIGHT".into())
}

impl Options {
    fn project(&self) -> Result<Project> {
        let mut export = Export::default();
        let mut job = if let Some(path) = &self.scene {
            let saved = Project::load(path)?;
            export = saved.export;
            saved.job
        } else if self.web_distance.is_some()
            || (self.benchmark
                && self.preset.is_none()
                && self.seed.is_none()
                && self.count.is_none())
        {
            ensure!(
                self.seed.is_none() && self.preset.is_none() && self.count.is_none(),
                "Web reference uses a fixed scene"
            );
            benchmark::reference(
                self.web_distance.unwrap_or(4.5),
                self.chains.unwrap_or(1 << 23),
            )
        } else {
            let defaults = Job::default();
            let preset = if let Some(name) = &self.preset {
                Preset::ALL
                    .into_iter()
                    .find(|p| format!("{p:?}").eq_ignore_ascii_case(name))
                    .ok_or_else(|| anyhow::anyhow!("Unknown preset {name}"))?
            } else {
                defaults.scene.preset
            };
            let count = self.count.unwrap_or(defaults.scene.count());
            ensure!((2..=32).contains(&count), "Choose 2–32 procedural maps");
            Job::new(preset, count, self.seed.unwrap_or(defaults.scene.seed))
        };
        let s = &mut job.sampling;
        if let Some(n) = self.chains {
            s.chains = n;
        }
        if let Some(n) = self.grid {
            s.grid = n;
        }
        if let Some(n) = self.leaves {
            s.leaves = n;
        }
        if self.global {
            ensure!(
                job.camera.lens.is_none(),
                "A microscope view requires Focus"
            );
            s.focus = false;
        }
        if self.focus {
            s.focus = true;
        }
        if self.no_feedback {
            s.adaptive = false;
        }
        if self.independent {
            s.reuse = false;
        }
        if let Some(name) = &self.theme {
            job.style.palette = PALETTES
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .ok_or_else(|| anyhow::anyhow!("Unknown theme {name}"))?
                .1;
        }
        if let Some(v) = self.exposure {
            job.style.exposure = v;
        }
        let c = &mut job.camera;
        if self.ortho {
            c.perspective = false;
        }
        if let Some(v) = self.yaw {
            c.yaw = v.to_radians();
        }
        if let Some(v) = self.pitch {
            c.pitch = v.to_radians();
        }
        if let Some(v) = self.zoom {
            c.zoom = v;
        }
        if let Some(address) = &self.address {
            ensure!(
                address.is_ascii() && address.bytes().all(|d| d.is_ascii_digit()),
                "Address must contain branch digits only"
            );
            c.lens = Some(Lens {
                address: address.bytes().map(|d| d - b'0').collect(),
                offset: DVec2::ZERO,
            });
            c.perspective = false;
        }
        if let Some(target) = &self.target {
            let v = target
                .split(',')
                .map(|n| n.trim().parse::<f64>())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if let Some(lens) = &mut c.lens {
                ensure!(v.len() == 2, "Microscope offset needs x,y");
                lens.offset = DVec2::from_slice(&v);
            } else {
                ensure!(v.len() == 3, "Orbit target needs x,y,z");
                c.target = DVec3::from_slice(&v);
            }
        }
        job.validate()?;
        export.size = self.size.unwrap_or(export.size);
        export.passes = self.passes.unwrap_or(export.passes);
        export.rays = self.rays.unwrap_or(export.rays);
        export.supersample = self.supersample || (export.supersample && !self.no_supersample);
        export.validate()?;
        Ok(Project::new(job, export))
    }
}

pub fn run() -> Result<()> {
    let opt = Options::parse();
    let project = opt.project()?;
    if let Some(path) = &opt.save_scene {
        project.save(path, false)?;
        if opt.output.is_none() && !opt.benchmark {
            return Ok(());
        }
    }
    let Project { job, export } = project;
    if opt.benchmark {
        let gpu = Gpu::headless(opt.backend)?;
        let report = benchmark::run(&gpu, &job, opt.size.unwrap_or([1920, 1080]), opt.cycles)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    if let Some(path) = opt.output {
        let gpu = Gpu::headless(opt.backend)?;
        eprintln!("{}", gpu.name);
        let mut last = Instant::now();
        let report = export.run(&gpu, &job, &path, |v, msg| {
            if last.elapsed().as_secs_f32() >= 1.0 {
                eprintln!("{msg} {:.0}%", v * 100.);
                last = Instant::now();
            }
            Ok(())
        })?;
        if report.bricks.0 > report.bricks.1 {
            eprintln!("Voxel pool full. Excess bricks used coarse occupancy.");
        }
        if !report.certified && job.sampling.focus {
            eprintln!("Bounds uncertified. Used global sampling.");
        }
        println!(
            "{} · {}×{} · {} projected points · {} branches · depth {} · {} bricks · {:.3} s",
            path.display(),
            export.size[0],
            export.size[1],
            report.projected,
            report.leaves,
            report.depth,
            report.bricks.0,
            report.duration.as_secs_f64()
        );
        Ok(())
    } else {
        studio::launch(job, opt.backend, export)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cli_overrides_only_the_selected_render_parameters() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("project.json");
        let recipe = Export {
            size: [3778, 2448],
            passes: 64,
            rays: 0,
            supersample: true,
        };
        Project::new(Job::default(), recipe).save(&path, false)?;
        let opt = Options::try_parse_from([
            "particles",
            "--scene",
            path.to_str().unwrap(),
            "--passes",
            "16",
            "--no-supersample",
        ])?;
        assert_eq!(
            opt.project()?.export,
            Export {
                passes: 16,
                supersample: false,
                ..recipe
            }
        );
        Ok(())
    }

    #[test]
    fn parse_cli() {
        use clap::CommandFactory;
        Options::command().debug_assert();
        let o = Options::try_parse_from([
            "particles",
            "--preset",
            "triangle2d",
            "--address",
            "012",
            "--size",
            "800x500",
        ])
        .unwrap();
        assert_eq!(o.size, Some([800, 500]));
        assert_eq!(
            o.project().unwrap().job.camera.lens.unwrap().address,
            [0, 1, 2]
        );
        assert!(
            Options::try_parse_from(["particles", "--preset", "vicsek2d", "--address", "7"])
                .unwrap()
                .project()
                .is_err()
        );
    }
}
