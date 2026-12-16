//! Native equivalent of web/js/{presets,blender,animcurve}.js. Keep the
//! instructions in f64 until the view has been factored into local branches.
use anyhow::{Context, Result, ensure};
use glam::{DAffine3, DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Preset {
    Procedural,
    Triangle2d,
    Vicsek2d,
    Carpet2d,
    Triangle3d,
    Vicsek3d,
    Carpet3d,
}

impl Preset {
    pub const ALL: [Self; 7] = [
        Self::Procedural,
        Self::Triangle2d,
        Self::Vicsek2d,
        Self::Carpet2d,
        Self::Triangle3d,
        Self::Vicsek3d,
        Self::Carpet3d,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Procedural => "Procedural",
            Self::Triangle2d => "Sierpinski Triangle (2D)",
            Self::Vicsek2d => "Vicsek (2D)",
            Self::Carpet2d => "Sierpinski Carpet (2D)",
            Self::Triangle3d => "Sierpinski Triangle (3D)",
            Self::Vicsek3d => "Vicsek (3D)",
            Self::Carpet3d => "Sierpinski Carpet (3D)",
        }
    }

    fn generate(self, count: usize, seed: u64) -> Vec<Instruction> {
        // Preserve map order as well as geometry for deterministic sampling.
        const SQUARE: [[f64; 3]; 8] = [
            [-0.5, -0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, -0.5, 0.0],
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
        ];
        const CUBE: [[f64; 3]; 20] = [
            [-0.5, -0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, 0.5, 0.5],
            [0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.0, 0.5, -0.5],
            [0.0, 0.5, 0.5],
            [0.0, -0.5, -0.5],
            [0.0, -0.5, 0.5],
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.0, -0.5],
            [-0.5, 0.0, 0.5],
        ];
        let (scale, offsets): (f64, &[[f64; 3]]) = match self {
            Self::Procedural => {
                let mut rng = Random(seed);
                return (0..count).map(|_| rng.instruction(count)).collect();
            }
            Self::Triangle2d => (
                0.5,
                &[[-0.5, -0.5, 0.0], [0.0, 0.36, 0.0], [0.5, -0.5, 0.0]],
            ),
            Self::Triangle3d => (
                0.5,
                &[
                    [-0.5, -0.5, 0.5],
                    [-0.5, -0.5, -0.5],
                    [0.5, -0.5, 0.5],
                    [0.5, -0.5, -0.5],
                    [0.0, 0.36, 0.0],
                ],
            ),
            Self::Vicsek2d => (0.33, &SQUARE[..4]),
            Self::Vicsek3d => (0.33, &CUBE[..8]),
            Self::Carpet2d => (0.33, &SQUARE),
            Self::Carpet3d => (0.33, &CUBE),
        };
        let mut maps: Vec<_> = offsets
            .iter()
            .map(|&t| Instruction::fixed(scale, t))
            .collect();
        if matches!(self, Self::Vicsek2d | Self::Vicsek3d) {
            maps.push(Instruction::fixed(scale, [0.0; 3]));
        }
        maps
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Morph {
    Smooth,
    Linear,
    Smoothstep,
    Spring,
}

impl Morph {
    pub const ALL: [Self; 4] = [Self::Smooth, Self::Linear, Self::Smoothstep, Self::Spring];

    pub fn label(self) -> &'static str {
        match self {
            Self::Smooth => "Lerp Smoothing",
            Self::Linear => "Linear",
            Self::Smoothstep => "Smoothstep",
            Self::Spring => "Spring",
        }
    }
}

// The web save format uses quaternion components [x,y,z,w] and shearX/Y/Z.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Instruction {
    scale: DVec3,
    #[serde(default)]
    shear_x: DVec3,
    #[serde(default)]
    shear_y: DVec3,
    #[serde(default)]
    shear_z: DVec3,
    #[serde(default)]
    rot: DQuat,
    #[serde(default)]
    translate: DVec3,
}

impl Instruction {
    fn fixed(scale: f64, translate: [f64; 3]) -> Self {
        Self {
            scale: DVec3::splat(scale),
            shear_x: DVec3::ZERO,
            shear_y: DVec3::ZERO,
            shear_z: DVec3::ZERO,
            rot: DQuat::IDENTITY,
            translate: translate.into(),
        }
    }

    fn affine(self) -> DAffine3 {
        let mut sx = DMat3::IDENTITY;
        sx.y_axis.x = self.shear_x.y;
        sx.z_axis.x = self.shear_x.z;
        let mut sy = DMat3::IDENTITY;
        sy.x_axis.y = self.shear_y.x;
        sy.z_axis.y = self.shear_y.z;
        let mut sz = DMat3::IDENTITY;
        sz.x_axis.z = self.shear_z.x;
        sz.y_axis.z = self.shear_z.y;
        // Translation is applied first, so it too is sheared, rotated and scaled.
        let matrix3 = DMat3::from_diagonal(self.scale) * DMat3::from_quat(self.rot) * sz * sy * sx;
        DAffine3 {
            matrix3,
            translation: matrix3 * self.translate,
        }
    }

    fn channels(self) -> [DVec3; 5] {
        [
            self.scale,
            self.shear_x,
            self.shear_y,
            self.shear_z,
            self.translate,
        ]
    }

    fn validate(self) -> Result<()> {
        ensure!(
            self.channels().iter().all(|v| v.is_finite()),
            "Non-finite transform"
        );
        ensure!(
            (self.rot.length_squared() - 1.0).abs() < 1e-10,
            "Invalid rotation quaternion"
        );
        let map = self.affine();
        ensure!(map.as_affine3a().is_finite(), "Transform exceeds GPU range");
        let system = DMat3::IDENTITY - map.matrix3;
        ensure!(
            system.determinant().abs() > 1e-24,
            "Transform has no unique fixed point"
        );
        ensure!(
            (system.inverse() * map.translation).as_vec3().is_finite(),
            "Fixed point exceeds GPU range"
        );
        // Imported shapes can be hand-edited. Catch individually explosive
        // maps without ruling out the renderer's global sampling fallback
        // for systems lacking certified bounds.
        let mut repeated = map;
        for _ in 0..6 {
            repeated *= repeated;
            ensure!(
                repeated.as_affine3a().is_finite(),
                "Repeated transform exceeds GPU range"
            );
        }
        Ok(())
    }
}

// Same PCG counter and channel sequence as tests/helpers/sampling.mjs for
// 32-bit seeds. Mix in the high bits for reproducible 64-bit scene seeds.
struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        fn pcg(v: u32) -> u32 {
            let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
            let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
            (w >> 22) ^ w
        }
        let x = self.0;
        self.0 = x.wrapping_add(1);
        let key = pcg((x >> 32) as u32) ^ pcg(0);
        f64::from(pcg(x as u32 ^ key)) / 4294967296.0
    }

    fn vector(&mut self, lo: f64, hi: f64) -> DVec3 {
        DVec3::new(self.next(), self.next(), self.next()) * (hi - lo) + lo
    }

    fn instruction(&mut self, count: usize) -> Instruction {
        // Hold total volume approximately constant as more copies are added.
        let factor = (3.0 / count as f64).cbrt().min(1.0);
        let scale = self.vector(0.75, 0.85) * factor;
        let x = self.vector(-0.1, 0.1);
        let shear_x = DVec3::new(0.0, x.x, x.y);
        let shear_y = DVec3::new(self.next() * 0.2 - 0.1, 0.0, self.next() * 0.2 - 0.1);
        let z = self.vector(-0.1, 0.1);
        let shear_z = DVec3::new(z.x, z.y, 0.0);
        let e = self.vector(-40.0, 40.0) * std::f64::consts::PI / 180.0;
        let rot =
            DQuat::from_rotation_y(e.y) * DQuat::from_rotation_x(e.x) * DQuat::from_rotation_z(e.z);
        Instruction {
            scale,
            shear_x,
            shear_y,
            shear_z,
            rot,
            translate: self.vector(0.0, 1.0),
        }
    }
}

// Cubic Hermite interpolation of the original rate curve, clamped at its end.
fn ramp(seconds: f64) -> f64 {
    const KEYS: [(f64, f64, f64); 4] = [
        (0.0, 0.0, 0.58119947),
        (0.11869369, 0.16560625, 1.8865476),
        (0.59942836, 0.95321834, 0.736799),
        (0.99731445, 1.0000011, 0.0),
    ];
    for [(a, y, m), (b, z, n)] in KEYS.array_windows() {
        if seconds < *b {
            let d = b - a;
            let t = (seconds - a) / d;
            let s = 1.0 - t;
            return y * s * s * (1.0 + 2.0 * t)
                + z * t * t * (1.0 + 2.0 * s)
                + d * t * s * (m * s - n * t);
        }
    }
    KEYS[3].1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Track {
    current: Instruction,
    start: Instruction,
    target: Instruction,
    velocity: [DVec3; 5],
}

impl Track {
    fn advance(&mut self, mode: Morph, delta: f64, blend: f64) {
        let source = if mode == Morph::Smoothstep {
            self.start
        } else {
            self.current
        };
        let mut channels = source.channels();
        let targets = self.target.channels();
        for (i, x) in channels.iter_mut().enumerate() {
            let diff = targets[i] - *x;
            match mode {
                Morph::Linear => *x += diff.clamp(DVec3::splat(-delta), DVec3::splat(delta)),
                Morph::Spring => {
                    // Integrate in morph time. Keeping velocity in seconds would
                    // launch the shape past its target when slowing the animation.
                    let steps = (delta * 8.0).ceil().max(1.0);
                    let dt = delta / steps;
                    let v = &mut self.velocity[i];
                    for _ in 0..steps as u32 {
                        *v += (4.0 * (targets[i] - *x) - 1.4 * *v) * dt;
                        *x += *v * dt;
                    }
                }
                _ => *x += diff * blend,
            }
        }
        let t = match mode {
            Morph::Linear => {
                let angle = 2.0 * source.rot.dot(self.target.rot).abs().min(1.0).acos();
                if angle < 1e-5 {
                    1.0
                } else {
                    (delta / angle).min(1.0)
                }
            }
            Morph::Spring => delta.min(1.0),
            _ => blend,
        };
        let rot = source.rot.slerp(self.target.rot, t).normalize();
        // Snap a settled map to stop cache invalidations from tiny drift.
        let settled = channels
            .iter()
            .zip(targets)
            .all(|(p, q)| p.abs_diff_eq(q, 1e-4))
            && rot.dot(self.target.rot).abs() >= 1.0 - 5e-9
            && self.velocity.iter().all(|v| v.abs().max_element() < 1e-3);
        let [scale, shear_x, shear_y, shear_z, translate] = channels;
        self.current = if settled {
            self.target
        } else {
            Instruction {
                scale,
                shear_x,
                shear_y,
                shear_z,
                translate,
                rot,
            }
        };
    }
}

/// A saved native scene includes the current shape and its interpolation state.
/// Pausing simply stops calls to `advance`, preserving spring momentum.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub preset: Preset,
    /// Seed of the static preset or current morph cycle. A mid-morph view
    /// or imported shape also needs its actual transforms to be reproduced.
    pub seed: u64,
    tracks: Vec<Track>,
    phase: f64,
    elapsed: f64,
    progress: f64,
    mode: Morph,
}

const SEED_STEP: u64 = 0x9e37_79b9_7f4a_7c15;

impl Scene {
    pub fn new(preset: Preset, count: usize, seed: u64) -> Self {
        Self::with_source(preset, seed, preset.generate(count.clamp(2, 32), seed))
    }

    fn with_source(preset: Preset, seed: u64, source: Vec<Instruction>) -> Self {
        let target = preset.generate(source.len(), seed.wrapping_add(SEED_STEP));
        let tracks = source
            .into_iter()
            .zip(target)
            .map(|(current, target)| Track {
                current,
                start: current,
                target,
                velocity: [DVec3::ZERO; 5],
            })
            .collect();
        Self {
            preset,
            seed,
            tracks,
            phase: 0.0,
            elapsed: 0.0,
            progress: 0.0,
            mode: Morph::Smooth,
        }
    }

    pub fn count(&self) -> usize {
        self.tracks.len()
    }

    pub fn maps(&self) -> Vec<DAffine3> {
        self.tracks
            .iter()
            .map(|track| track.current.affine())
            .collect()
    }

    /// Pick a new seed exactly once, even when interrupting a running loop.
    /// The loop has already started heading toward seed + SEED_STEP.
    pub fn random_target(&self) -> Option<Self> {
        if self.preset != Preset::Procedural {
            return None;
        }
        let steps = if self.phase > 0. { 2 } else { 1 };
        let seed = self.seed.wrapping_add(SEED_STEP.wrapping_mul(steps));
        Some(Self::new(self.preset, self.count(), seed))
    }

    /// Sample a finite transition from the visible transforms. Start and end
    /// are fixed, so the result at a given fraction is independent of FPS.
    /// Keep the new shape's loop targets ready if the user presses Play later.
    pub fn blend_to(&self, end: &Self, fraction: f64) -> Self {
        debug_assert_eq!(self.count(), end.count());
        let mut frame = end.clone();
        for (from, to) in self.tracks.iter().zip(&mut frame.tracks) {
            let (a, b) = (from.current, to.current);
            to.current = if fraction == 0. {
                a
            } else {
                Instruction {
                    scale: a.scale.lerp(b.scale, fraction),
                    shear_x: a.shear_x.lerp(b.shear_x, fraction),
                    shear_y: a.shear_y.lerp(b.shear_y, fraction),
                    shear_z: a.shear_z.lerp(b.shear_z, fraction),
                    translate: a.translate.lerp(b.translate, fraction),
                    rot: a.rot.slerp(b.rot, fraction).normalize(),
                }
            };
            to.start = to.current;
        }
        frame
    }

    fn next_cycle(&mut self) {
        self.seed = self.seed.wrapping_add(SEED_STEP);
        let targets = self
            .preset
            .generate(self.count(), self.seed.wrapping_add(SEED_STEP));
        for (track, target) in self.tracks.iter_mut().zip(targets) {
            track.start = track.current;
            track.target = target;
        }
        self.phase = 0.0;
        self.elapsed = 0.0;
        self.progress = 0.0;
    }

    pub fn advance(&mut self, dt: f64, speed: f64, mode: Morph) {
        if self.preset != Preset::Procedural
            || !dt.is_finite()
            || dt <= 0.0
            || !speed.is_finite()
            || speed <= 0.0
        {
            return;
        }
        if self.mode != mode {
            self.mode = mode;
            self.progress = 0.0;
            for track in &mut self.tracks {
                track.start = track.current;
                track.velocity = [DVec3::ZERO; 5];
            }
        }
        let delta = (dt * speed).min(3.0);
        self.phase += delta;
        self.elapsed += dt;
        self.progress = (self.progress + delta).min(1.0);
        if self.phase >= 3.0 {
            self.next_cycle();
        }
        let blend = match mode {
            Morph::Smooth => -(-ramp(self.elapsed) * delta).exp_m1(),
            Morph::Smoothstep => self.progress.powi(2) * (3.0 - 2.0 * self.progress),
            _ => 0.0,
        };
        for track in &mut self.tracks {
            track.advance(mode, delta, blend);
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!((2..=32).contains(&self.count()), "A shape needs 2–32 maps");
        ensure!(
            (0.0..3.0).contains(&self.phase)
                && (0.0..=1.0).contains(&self.progress)
                && self.elapsed.is_finite()
                && self.elapsed >= 0.0,
            "Invalid morph timing"
        );
        for (index, t) in self.tracks.iter().enumerate() {
            t.current
                .validate()
                .with_context(|| format!("Current map {}", index + 1))?;
            t.start
                .validate()
                .with_context(|| format!("Source map {}", index + 1))?;
            t.target
                .validate()
                .with_context(|| format!("Target map {}", index + 1))?;
            ensure!(
                t.velocity.iter().all(|v| v.is_finite()),
                "Invalid spring state"
            );
        }
        Ok(())
    }

    /// Read a transform array or one saved shape from pcf.savedShapes.v1.
    pub fn from_web(json: &str) -> Result<Self> {
        let mut value: serde_json::Value = serde_json::from_str(json)?;
        if let Some(list) = value.as_array_mut()
            && list.first().is_some_and(|v| v.get("transforms").is_some())
        {
            ensure!(list.len() == 1, "Select one saved shape to import");
            value = list.remove(0);
        }
        if let Some(transforms) = value.get_mut("transforms") {
            value = transforms.take();
        }
        ensure!(
            value
                .as_array()
                .is_some_and(|v| (2..=32).contains(&v.len())),
            "Expected an array of 2–32 web transforms"
        );
        let mut source: Vec<Instruction> =
            serde_json::from_value(value).context("Invalid web transform")?;
        for map in &mut source {
            // Web quaternion lerp can leave a small norm error.
            ensure!(
                (map.rot.length_squared() - 1.0).abs() < 1e-4,
                "Invalid rotation quaternion"
            );
            if (map.rot.length_squared() - 1.0).abs() > 1e-12 {
                map.rot = map.rot.normalize();
            }
        }
        let scene = Self::with_source(Preset::Procedural, 0, source);
        scene.validate()?;
        Ok(scene)
    }

    /// Snapshot of the visible shape for web/js/blender.js loadShape().
    pub fn to_web(&self) -> String {
        let current: Vec<_> = self.tracks.iter().map(|track| track.current).collect();
        serde_json::to_string_pretty(&current).expect("serializable transform array")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_presets_match_web_geometry_and_order() {
        use Preset::*;
        for (preset, count, offset) in [
            (Triangle2d, 3, [0.25, -0.25, 0.0]),
            (Vicsek2d, 5, [0.0; 3]),
            (Carpet2d, 8, [0.0, -0.165, 0.0]),
            (Triangle3d, 5, [0.0, 0.18, 0.0]),
            (Vicsek3d, 9, [0.0; 3]),
            (Carpet3d, 20, [-0.165, 0.0, 0.165]),
        ] {
            let mut scene = Scene::new(preset, 3, 42);
            let maps = scene.maps();
            assert_eq!(maps.len(), count);
            assert_eq!(maps.last().unwrap().translation, DVec3::from(offset));
            assert!(maps.iter().all(|m| m.matrix3.determinant() > 0.0));
            scene.advance(0.1, 1.6, Morph::Spring);
            assert!(scene.random_target().is_none());
            assert_eq!(scene.maps(), maps);
            scene.validate().unwrap();
        }
    }

    #[test]
    fn seeded_maps_match_web_quality_fixtures() {
        // Matrices from tests/helpers/sampling.mjs (rounded to f32 in JS).
        let maps = Scene::new(Preset::Procedural, 3, 31047).maps();
        let expected = [
            0.79141086,
            0.10109028,
            -0.21960343,
            0.10013829,
            0.63716137,
            0.43923944,
            0.32731727,
            -0.41866142,
            0.60107678,
            0.97193211,
            -0.06833238,
            0.22746560,
        ];
        for (v, e) in maps[0].to_cols_array().into_iter().zip(expected) {
            assert!((v - e).abs() < 2e-7);
        }
        let maps = Scene::new(Preset::Procedural, 8, 89213).maps();
        assert!(
            maps[7]
                .translation
                .abs_diff_eq(DVec3::new(0.63753295, -0.02688031, -0.02456650), 2e-7)
        );
    }

    #[test]
    fn morph_modes_match_web_blender() {
        // First transform of the procedural-3 fixture, four 50 ms frames.
        for (mode, xyz) in [
            (Morph::Smooth, [0.89953321, -0.07686613, 0.24504091]),
            (Morph::Linear, [0.38850433, -0.14678638, 0.26270527]),
            (Morph::Smoothstep, [0.67904729, -0.09195153, 0.28723636]),
            (Morph::Spring, [0.69677204, -0.08209062, 0.30191323]),
        ] {
            let mut scene = Scene::new(Preset::Procedural, 3, 31047);
            scene.tracks[0].target = Instruction::fixed(0.3, [0.25, -0.125, 0.75]);
            for _ in 0..4 {
                scene.advance(0.05, 1.6, mode);
            }
            assert!(
                scene.maps()[0].translation.abs_diff_eq(xyz.into(), 2e-7),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn randomize_keeps_the_seed_replayable_and_skips_an_active_destination() {
        let mut scene = Scene::new(Preset::Procedural, 3, u64::MAX);
        let first = scene.random_target().unwrap();
        assert_eq!(first.seed, u64::MAX.wrapping_add(SEED_STEP));
        assert_ne!(first.maps(), scene.maps());
        scene.advance(0.1, 1.6, Morph::Smooth);
        let target = scene.random_target().unwrap();
        assert_eq!(target, first.random_target().unwrap());
        assert_eq!(target, Scene::new(Preset::Procedural, 3, target.seed));
    }

    #[test]
    fn saving_mid_transition_preserves_state_and_momentum() {
        for mode in Morph::ALL {
            let mut scene = Scene::new(Preset::Procedural, 4, 10);
            for _ in 0..20 {
                scene.advance(1.0 / 60.0, 1.6, mode);
            }
            let native = serde_json::to_string(&scene).unwrap();
            let mut loaded: Scene = serde_json::from_str(&native).unwrap();
            loaded.validate().unwrap();
            scene.advance(0.0, 1.6, mode);
            scene.advance(0.1, 0.0, mode);
            assert_eq!(scene, loaded);
            for _ in 0..100 {
                scene.advance(0.03, 1.6, mode);
                loaded.advance(0.03, 1.6, mode);
            }
            assert_eq!(scene, loaded);
            assert_ne!(scene.seed, 10);
        }
    }

    #[test]
    fn slowing_down_a_spring_keeps_velocity_in_morph_time() {
        let mut variable = Scene::new(Preset::Procedural, 3, 2);
        let mut reference = variable.clone();
        for i in 0..400 {
            let speed = if i < 11 { 6.0 } else { 0.1 };
            let dt = 1.0 / 60.0;
            variable.advance(dt, speed, Morph::Spring);
            reference.advance(dt * speed, 1.0, Morph::Spring);
        }
        assert_eq!(variable.maps(), reference.maps());
        assert!(
            variable
                .maps()
                .iter()
                .all(|m| { m.matrix3.to_cols_array().iter().all(|x| x.abs() < 1.0) })
        );
    }

    #[test]
    fn web_shapes_support_arrays_and_saved_objects() {
        let scene = Scene::new(Preset::Procedural, 5, 1234);
        let json = scene.to_web();
        assert!(json.contains("\"shearX\""));
        let saved = format!(r#"{{"name":"Shape","transforms":{json},"savedAt":10}}"#);
        for text in [&json, &saved, &format!("[{saved}]")] {
            assert_eq!(Scene::from_web(text).unwrap().maps(), scene.maps());
        }
        let short = r#"[{"scale":[0.5,0.5,0.5]},{"scale":[0.5,0.5,0.5],"translate":[1,2,3]}]"#;
        assert_eq!(
            Scene::from_web(short).unwrap().maps()[1].translation,
            DVec3::new(0.5, 1.0, 1.5)
        );
    }

    #[test]
    fn malformed_imports_do_not_enter_the_renderer() {
        for text in [
            "[]",
            "null",
            "[{},{}]",
            r#"{"transforms":42}"#,
            r#"[{"scale":[1,1,1]},{"scale":[0.5,0.5,0.5]}]"#,
            r#"[{"rot":[0,0,0,0],"scale":[0.5,0.5,0.5]},{"scale":[0.5,0.5,0.5]}]"#,
            r#"[{"scale":[1e200,0.5,1]},{"scale":[0.5,0.5,0.5]}]"#,
            r#"[{"scale":[1e20,0.5,0.5]},{"scale":[0.5,0.5,0.5]}]"#,
        ] {
            assert!(Scene::from_web(text).is_err(), "{text}");
        }
        let mut scene = Scene::new(Preset::Procedural, 100, 0);
        assert_eq!(scene.count(), 32);
        scene.tracks[0].velocity[0].x = f64::NAN;
        assert!(scene.validate().is_err());
    }
}
