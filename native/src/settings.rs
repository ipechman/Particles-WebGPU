//! Serializable scene, camera and render controls. No window or GPU state here.
use crate::{
    export::Export,
    focus, microscope,
    scene::{Preset, Scene},
};
use anyhow::{Context, Result, ensure};
use glam::{DAffine3, DMat3, DVec2, DVec3};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

pub const TAN: f64 = 0.5773502691896258;
pub const MAX_CHAINS: u32 = 8_388_608;
pub const GROUP: u32 = 128;
/// Lanes sharing an IFS prefix. Multiple coherent runs in a workgroup
/// reduce weight quantization for small allocations.
pub const RUN: u32 = 32;
pub const MAX_LEAVES: usize = 8192;
pub const MAX_DIM: u32 = 16384;
pub use crate::microscope::MAX_ADDRESS;

pub fn planar(p: Preset) -> bool {
    matches!(p, Preset::Triangle2d | Preset::Vicsek2d | Preset::Carpet2d)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct Lens {
    pub address: Vec<u8>,
    pub offset: DVec2,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub target: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub zoom: f64,
    pub perspective: bool,
    pub lens: Option<Lens>,
    /// Optional raw-to-normalized IFS fit [center, radius], e.g. a measured web frame.
    pub fit: Option<(DVec3, f64)>,
}

impl Camera {
    pub fn home(preset: Preset) -> Self {
        let flat = planar(preset);
        Self {
            target: DVec3::ZERO,
            zoom: 1.0,
            perspective: !flat,
            lens: None,
            fit: None,
            yaw: if flat {
                std::f64::consts::FRAC_PI_2
            } else {
                0.6
            },
            pitch: if flat { 0.0 } else { 0.45 },
        }
    }

    pub fn framed(scene: &Scene) -> Self {
        let mut camera = Self::home(scene.preset);
        if camera.perspective {
            let (target, distance) = focus::frame(&scene.maps(), camera.basis(), TAN);
            camera.target = target;
            camera.zoom = 2.25 / distance;
        }
        camera
    }

    pub fn basis(&self) -> DMat3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let back = DVec3::new(cp * cy, sp, cp * sy);
        let right = DVec3::new(sy, 0.0, -cy);
        DMat3::from_cols(right, back.cross(right), -back)
    }

    pub fn distance(&self) -> f64 {
        2.25 / self.zoom
    }

    pub fn transform(&self, maps: &[DAffine3]) -> DAffine3 {
        let (center, radius) = self.fit.unwrap_or_else(|| focus::fit(maps));
        let rot = self.basis().transpose() * (1.0 / self.distance());
        let linear = rot * (1.0 / radius.max(1e-15));
        DAffine3::from_mat3_translation(linear, DVec3::Z - rot * self.target - linear * center)
    }

    /// Movement expressed in viewport heights with +Y up, not physical pixels.
    pub fn pan(&mut self, delta: DVec2) {
        if let Some(lens) = &mut self.lens {
            lens.offset += delta / (microscope::FILL * self.zoom);
        } else {
            self.target += self.basis() * delta.extend(0.) * (2.0 * TAN * self.distance());
        }
    }

    pub fn zoom_at(&mut self, factor: f64, cursor: DVec2) {
        let (min, max) = if self.lens.is_some() {
            (0.25, 16.)
        } else {
            (0.04, 1e11)
        };
        let old = self.zoom;
        self.zoom = (self.zoom * factor).clamp(min, max);
        self.pan(cursor * (self.zoom / old - 1.));
    }

    /// Reframe an actual visible particle from its eye-space depth.
    pub fn pick(&mut self, cursor: DVec2, depth: f64) {
        if self.lens.is_some() {
            self.pan(cursor);
        } else {
            let xy = cursor * (2.0 * TAN * if self.perspective { depth } else { 1.0 });
            self.target += self.basis() * xy.extend(depth - 1.0) * self.distance();
        }
    }

    pub fn build_plan(
        &self,
        maps: &[DAffine3],
        size: [u32; 2],
        budget: usize,
        focused: bool,
    ) -> Result<focus::Plan> {
        if let Some(lens) = &self.lens {
            return microscope::microscope(
                maps,
                &lens.address,
                lens.offset,
                self.zoom,
                size,
                TAN,
                budget,
            );
        }
        let eye = self.transform(maps);
        if !focused {
            return Ok(focus::Plan {
                leaves: vec![focus::Leaf {
                    transform: eye,
                    weight: 1.0,
                }],
                visited: 1,
                depth: 0,
                certified: false,
            });
        }
        Ok(focus::plan(maps, eye, size, TAN, self.perspective, budget))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    /// Independent Markov chains. Each draws every child map once in a batch.
    pub chains: u32,
    pub grid: u32,
    pub focus: bool,
    pub leaves: usize,
    pub adaptive: bool,
    pub reuse: bool,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            chains: 1 << 20,
            grid: 256,
            focus: true,
            leaves: 2048,
            adaptive: true,
            reuse: true,
        }
    }
}

impl Sampling {
    pub fn groups(&self) -> u32 {
        self.chains.div_ceil(GROUP)
    }
    pub fn leaf_budget(&self) -> usize {
        self.leaves
            .min(self.groups() as usize)
            .min((self.groups() as usize / 4).max(32))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Style {
    pub palette: Palette,
    pub exposure: f32,
    pub ambient: f32,
    pub falloff: f32,
    pub detail: f32,
    pub bloom: f32,
    pub kuwahara: bool,
    pub brush: u32,
    pub sharpness: f32,
    pub key: f32,
    pub bounce: f32,
    pub azimuth: f32,
    pub filmic: bool,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            palette: PALETTES[8].1,
            exposure: 1.0,
            ambient: 1.0,
            falloff: 1.0,
            detail: 0.85,
            bloom: 0.20,
            kuwahara: false,
            brush: 6,
            sharpness: 4.0,
            key: 0.48,
            bounce: 0.24,
            azimuth: 135.,
            filmic: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub scene: Scene,
    pub camera: Camera,
    pub sampling: Sampling,
    pub style: Style,
}

impl Default for Job {
    fn default() -> Self {
        Self::new(Preset::Procedural, 2, 6)
    }
}

impl Job {
    pub fn new(preset: Preset, count: usize, seed: u64) -> Self {
        let scene = Scene::new(preset, count, seed);
        Self {
            camera: Camera::framed(&scene),
            scene,
            sampling: Sampling::default(),
            style: Style::default(),
        }
    }
}

/// A scene and its offline render recipe. Keeping this outside Job prevents
/// edits to the output size or ray count from invalidating the GPU point cache.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    #[serde(flatten)]
    pub job: Job,
    #[serde(default)]
    pub export: Export,
}

impl Project {
    pub fn new(job: Job, export: Export) -> Self {
        Self { job, export }
    }

    pub fn save(&self, path: &Path, web: bool) -> Result<()> {
        use std::io::Write;
        self.job.validate()?;
        if !web {
            self.export.validate()?;
        }
        let target = std::path::absolute(path)?;
        let data = if web {
            self.job.scene.to_web()
        } else {
            serde_json::to_string_pretty(self)?
        };
        let mut f = tempfile::NamedTempFile::new_in(target.parent().context("Missing directory")?)?;
        f.write_all(data.as_bytes())?;
        f.persist_noclobber(&target)
            .context("Choose a new filename for the scene")?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        ensure!(
            path.metadata()?.len() <= 4 * 1024 * 1024,
            "Scene exceeds 4 MiB"
        );
        let s = fs::read_to_string(path)?;
        let s = s.trim_start_matches('\u{feff}');
        let project = match serde_json::from_str::<Project>(s) {
            Ok(job) => job,
            Err(err) => {
                let scene = Scene::from_web(s)
                    .with_context(|| format!("Invalid studio scene ({err}) or web transforms"))?;
                Self::new(
                    Job {
                        camera: Camera::framed(&scene),
                        scene,
                        ..Job::default()
                    },
                    Export::default(),
                )
            }
        };
        project.job.validate()?;
        project.export.validate()?;
        Ok(project)
    }
}

impl Job {
    pub fn validate(&self) -> Result<()> {
        self.scene.validate()?;
        let c = &self.camera;
        ensure!(
            c.target.is_finite()
                && c.target.abs().max_element() < 1e8
                && c.yaw.is_finite()
                && c.pitch.abs() <= 1.571
                && (0.04..=1e11).contains(&c.zoom),
            "Invalid camera coordinates"
        );
        if let Some((center, r)) = c.fit {
            ensure!(
                center.is_finite()
                    && center.abs().max_element() < 1e9
                    && (1e-12..=1e12).contains(&r),
                "Invalid scene fit"
            );
        }
        if let Some(lens) = &c.lens {
            ensure!(
                planar(self.scene.preset)
                    && !c.perspective
                    && lens.offset.is_finite()
                    && lens.offset.abs().max_element() <= 1e12
                    && lens.address.len() <= MAX_ADDRESS
                    && lens
                        .address
                        .iter()
                        .all(|&d| (d as usize) < self.scene.count())
                    && (0.25..=16.0).contains(&c.zoom),
                "Invalid planar microscope settings"
            );
        }
        let s = &self.sampling;
        ensure!(
            (GROUP..=MAX_CHAINS).contains(&s.chains),
            "Batch must contain {GROUP}–{MAX_CHAINS} chains"
        );
        ensure!(
            matches!(s.grid, 128 | 256 | 512 | 1024),
            "Grid must be 128, 256, 512 or 1024"
        );
        ensure!(
            (1..=MAX_LEAVES).contains(&s.leaves),
            "Invalid branch budget"
        );
        let t = &self.style;
        ensure!(
            [
                t.ambient, t.falloff, t.detail, t.bloom, t.key, t.bounce, t.exposure
            ]
            .into_iter()
            .all(|v| (0.0..=16.0).contains(&v))
                && (2..=28).contains(&t.brush)
                && (1.0..=8.).contains(&t.sharpness)
                && t.falloff >= 0.01
                && t.azimuth.is_finite(),
            "Invalid lighting controls"
        );
        ensure!(
            t.palette.stops[0] == 0.
                && t.palette.stops[5] == 1.
                && t.palette.stops.windows(2).all(|pair| pair[0] <= pair[1]),
            "Invalid palette stops"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Palette {
    pub colors: [[u8; 3]; 6],
    pub stops: [f32; 6],
    pub background: [u8; 3],
}

const fn rgb(v: u32) -> [u8; 3] {
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}
const fn ramp(c: [u32; 6], stops: [f32; 6]) -> Palette {
    Palette {
        colors: [
            rgb(c[0]),
            rgb(c[1]),
            rgb(c[2]),
            rgb(c[3]),
            rgb(c[4]),
            rgb(c[5]),
        ],
        stops,
        background: [0; 3],
    }
}
const fn gradient(a: u32, b: u32, bg: u32) -> Palette {
    let (lo, hi) = (rgb(a), rgb(b));
    let mut colors = [[0u8; 3]; 6];
    let mut i = 0;
    while i < 6 {
        let mut c = 0;
        while c < 3 {
            colors[i][c] = ((lo[c] as usize * (5 - i) + hi[c] as usize * i + 2) / 5) as u8;
            c += 1;
        }
        i += 1;
    }
    Palette {
        colors,
        stops: [0., 0.2, 0.4, 0.6, 0.8, 1.],
        background: rgb(bg),
    }
}

// web/js/themes.js colors in display space. Shading and compositing use linear light.
pub const PALETTES: [(&str, Palette); 11] = [
    ("Ivory", gradient(0x1b0404, 0xedeff5, 0)),
    ("Acerola", gradient(0x1b0404, 0xdaffe4, 0)),
    ("Ember", gradient(0x290500, 0xffbd61, 0x080200)),
    ("Ice", gradient(0x000d29, 0xc7ebff, 0x03050d)),
    ("Neon", gradient(0x1a0033, 0xff80f2, 0x08000f)),
    ("Gold", gradient(0x240f00, 0xffdb80, 0x050400)),
    ("Viridis", gradient(0x1f0038, 0xb3ff8c, 0x000308)),
    ("Monochrome", gradient(0x0a0a0d, 0xffffff, 0)),
    (
        "Gilded Lagoon",
        ramp(
            [0x071b26, 0x276b79, 0x85b9aa, 0xb67929, 0xead270, 0xfbfcde],
            [0., 0.24, 0.46, 0.60, 0.78, 1.],
        ),
    ),
    (
        "Amber Fern",
        ramp(
            [0x07131a, 0x244650, 0xa35b20, 0xdda443, 0xf8dc79, 0xf9fad0],
            [0., 0.25, 0.43, 0.62, 0.82, 1.],
        ),
    ),
    (
        "Glacial Ember",
        ramp(
            [0x030c1b, 0xbd4c0a, 0xe79b30, 0x1b526b, 0x66a4a8, 0xeef8e8],
            [0., 0.22, 0.36, 0.50, 0.76, 1.],
        ),
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scene_and_render_recipe_round_trip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.json");
        let mut j = Job::new(Preset::Carpet2d, 8, 7);
        j.camera.lens = Some(Lens {
            address: [0, 2, 1, 4].repeat(256),
            offset: DVec2::new(0.0000000192814, -0.1),
        });
        j.style.kuwahara = true;
        let project = Project::new(
            j,
            Export {
                size: [3851, 2031],
                passes: 173,
                rays: 27,
                supersample: true,
            },
        );
        project.save(&path, false)?;
        let contents = fs::read(&path)?;
        assert!(project.save(&path, true).is_err());
        assert_eq!(fs::read(&path)?, contents);
        assert_eq!(Project::load(&path)?, project);
        Ok(())
    }

    #[test]
    fn web_and_legacy_scenes_supply_default_export_settings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let web = dir.path().join("web.json");
        let legacy = dir.path().join("legacy.json");
        let p = Project::new(Job::default(), Export::default());
        p.save(&web, true)?;
        let loaded = Project::load(&web)?;
        assert_eq!(loaded.job.scene.maps(), p.job.scene.maps());
        assert_eq!(loaded.export, Export::default());
        fs::write(
            &legacy,
            format!("\u{feff}{}", serde_json::to_string(&p.job)?),
        )?;
        assert_eq!(Project::load(&legacy)?, p);
        Ok(())
    }

    #[test]
    fn stable_zoom_anchor() {
        let mut c = Camera::home(Preset::Procedural);
        let p = DVec2::new(0.23, -0.15);
        let anchor = |c: &Camera| c.target + c.basis() * p.extend(0.) * 2. * TAN * c.distance();
        let before = anchor(&c);
        c.zoom_at(34., p);
        assert!((anchor(&c) - before).length() < 1e-12);
    }
    #[test]
    fn orbit_camera_center() {
        let mut job = Job::default();
        job.camera = Camera::home(job.scene.preset);
        let maps = job.scene.maps();
        let (center, _) = focus::fit(&maps);
        assert!((job.camera.transform(&maps).transform_point3(center) - DVec3::Z).length() < 1e-10);
    }
    #[test]
    fn validation_rejects_oversized_batches() {
        let mut job = Job::default();
        job.validate().unwrap();
        job.sampling.chains = u32::MAX;
        assert!(job.validate().is_err());
    }
}
