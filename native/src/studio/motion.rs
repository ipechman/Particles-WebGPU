//! Clicking Randomize has a finite destination, independent of loop playback.
use super::{Camera, Job, Morph, Scene};
use crate::{focus, settings::TAN};

#[derive(Default)]
pub(super) enum Playback {
    #[default]
    Still,
    Loop,
    Once(Box<Transition>),
}

pub(super) struct Transition {
    from: Scene,
    to: Scene,
    camera: Option<(Camera, Camera)>,
    progress: f64,
    curve: Morph,
}

impl Playback {
    pub fn active(&self) -> bool {
        !matches!(self, Self::Still)
    }

    pub fn randomize(&mut self, job: &mut Job, curve: Morph) -> bool {
        let Some(to) = job.scene.random_target() else {
            return false;
        };
        // Keep the user's viewing angle. Ease toward a fitted view of the
        // destination instead of snapping the camera on either endpoint.
        let mut goal = job.camera.clone();
        let (center, distance) = focus::frame(&to.maps(), goal.basis(), TAN);
        goal.target = center;
        goal.zoom = 2.25 / distance;
        goal.fit = None;
        let from = job.scene.clone();
        // Reserve the seed immediately. Another click before the next frame
        // must select another shape, starting at exactly the visible pose.
        job.scene = from.blend_to(&to, 0.);
        *self = Self::Once(Box::new(Transition {
            from,
            to,
            camera: Some((job.camera.clone(), goal)),
            progress: 0.,
            curve,
        }));
        true
    }

    pub fn release_camera(&mut self) {
        if let Self::Once(t) = self {
            t.camera = None;
        }
    }

    pub fn advance(&mut self, job: &mut Job, dt: f64, speed: f64, curve: Morph) {
        match self {
            Self::Still => (),
            Self::Loop => job.scene.advance(dt, speed, curve),
            Self::Once(t) => {
                if !dt.is_finite() || !speed.is_finite() || dt <= 0. || speed <= 0. {
                    return;
                }
                // 1.2 seconds at the default speed of 1.6.
                t.progress = (t.progress + dt * speed / 1.92).min(1.);
                let p = t.progress;
                if p >= 1. {
                    // Land on the exact seeded transforms with no residual
                    // motion. The next frame can resume progressive sampling.
                    job.scene = t.to.clone();
                    if let Some((_, goal)) = t.camera.take() {
                        job.camera = goal;
                    }
                    *self = Self::Still;
                    return;
                }
                let ease = p * p * (3. - 2. * p);
                let blend = match t.curve {
                    Morph::Smooth => p.powi(3) * (10. + p * (6. * p - 15.)),
                    Morph::Smoothstep => ease,
                    Morph::Linear => p,
                    // A small overshoot with zero velocity at both ends.
                    Morph::Spring => ease + 5. * (p * (1. - p)).powi(2),
                };
                job.scene = t.from.blend_to(&t.to, blend);
                if let Some((start, goal)) = &t.camera {
                    job.camera.target = start.target.lerp(goal.target, ease);
                    let distance = start.distance() * (1. - ease) + goal.distance() * ease;
                    job.camera.zoom = 2.25 / distance;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Preset;

    #[test]
    fn randomize_morphs_once_and_lands_on_the_seed_for_every_curve() {
        for curve in Morph::ALL {
            let mut job = Job::default();
            let start = job.clone();
            let goal = job.scene.random_target().unwrap();
            let mut playback = Playback::Still;
            assert!(playback.randomize(&mut job, curve));
            assert_eq!(job.scene.maps(), start.scene.maps());
            assert_eq!(job.camera, start.camera);
            assert_eq!(job.scene.seed, goal.seed);
            for frame in 0..80 {
                playback.advance(&mut job, 1. / 60., 1.6, curve);
                job.validate().unwrap();
                if frame == 35 {
                    assert!(playback.active());
                    assert_ne!(job.scene.maps(), start.scene.maps());
                    assert_ne!(job.scene.maps(), goal.maps());
                }
            }
            assert!(!playback.active());
            assert_eq!(job.scene, goal);
            assert_eq!(job.camera, Camera::framed(&goal));
            let settled = job.clone();
            playback.advance(&mut job, 20., 1.6, curve);
            assert_eq!(job, settled);
            assert_eq!(job.sampling, start.sampling);
            assert_eq!(job.style, start.style);
        }
    }

    #[test]
    fn retargeting_preserves_the_visible_pose_and_manual_camera_input() {
        let mut job = Job::default();
        let mut playback = Playback::Loop;
        playback.advance(&mut job, 0.3, 1.6, Morph::Spring);
        for _ in 0..3 {
            let visible = job.clone();
            let target = job.scene.random_target().unwrap();
            assert!(playback.randomize(&mut job, Morph::Smooth));
            assert_eq!(job.scene.maps(), visible.scene.maps());
            assert_eq!(job.camera, visible.camera);
            assert_eq!(job.scene.seed, target.seed);
            playback.advance(&mut job, 0.4, 1.6, Morph::Smooth);
            assert_ne!(job.scene.maps(), visible.scene.maps());
            assert_ne!(job.scene.maps(), target.maps());
        }
        job.camera.yaw = 2.;
        job.camera.zoom = 5.;
        playback.release_camera();
        let camera = job.camera.clone();
        playback.advance(&mut job, 2., 1.6, Morph::Smooth);
        assert!(!playback.active());
        assert_eq!(job.camera, camera);
        assert_eq!(job.scene, Scene::new(Preset::Procedural, 2, job.scene.seed));
    }

    #[test]
    fn retargets_before_the_first_frame_and_scales_with_motion_speed() {
        let mut a = Job::default();
        let mut slow = Playback::Still;
        let mut fast = Playback::Still;
        slow.randomize(&mut a, Morph::Smooth);
        let seed = a.scene.seed;
        let mut b = a.clone();
        slow.randomize(&mut a, Morph::Smooth);
        fast.randomize(&mut b, Morph::Smooth);
        assert_ne!(a.scene.seed, seed);
        for _ in 0..4 {
            slow.advance(&mut a, 0.125, 0.8, Morph::Smooth);
        }
        fast.advance(&mut b, 0.25, 1.6, Morph::Smooth);
        assert_eq!(a, b);
        fast.advance(&mut b, 1., 1.6, Morph::Smooth);
        slow.advance(&mut a, 1., 0.8, Morph::Smooth);
        assert!(slow.active() && !fast.active());
    }

    #[test]
    fn fixed_presets_ignore_randomize_and_play_still_loops() {
        let mut job = Job::new(Preset::Carpet2d, 8, 17);
        let before = job.clone();
        let mut playback = Playback::Still;
        assert!(!playback.randomize(&mut job, Morph::Smooth));
        assert_eq!(job, before);
        job = Job::default();
        let seed = job.scene.seed;
        playback = Playback::Loop;
        for _ in 0..300 {
            playback.advance(&mut job, 1. / 60., 1.6, Morph::Smooth);
        }
        assert!(playback.active());
        assert_ne!(job.scene.seed, seed);
    }
}
