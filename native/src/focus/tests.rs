use super::*;
use glam::{DMat3, DQuat};

fn triangle() -> [DAffine3; 3] {
    [
        DVec3::new(-0.25, -0.25, 0.0),
        DVec3::new(0.0, 0.18, 0.0),
        DVec3::new(0.25, -0.25, 0.0),
    ]
    .map(|t| DAffine3::from_mat3_translation(0.5 * DMat3::IDENTITY, t))
}

fn procedural() -> [DAffine3; 3] {
    [(0.38, 0.19, 0.77), (0.21, -0.53, 0.42), (-0.62, 0.03, 0.39)].map(|(x, y, z)| {
        let shear = DMat3::from_cols(
            DVec3::new(0.76, 0.03, 0.02),
            DVec3::new(0.04, 0.81, 0.06),
            DVec3::new(0.01, 0.02, 0.79),
        );
        let rotation = DQuat::from_rotation_x(x) * DQuat::from_rotation_y(y);
        DAffine3::from_mat3_translation(DMat3::from_quat(rotation) * shear, DVec3::new(x, y, z))
    })
}

fn view_at(p: DVec3, zoom: f64) -> DAffine3 {
    DAffine3::from_mat3_translation(zoom * DMat3::IDENTITY, DVec3::Z - zoom * p)
}

fn check_weights(plan: &Plan) {
    let total: f64 = plan.leaves.iter().map(|l| l.weight).sum();
    assert!((total - 1.0).abs() < 1e-11);
    for leaf in &plan.leaves {
        assert!(leaf.transform.is_finite());
        assert!(leaf.weight > 0.0);
    }
}

#[test]
fn exact_fit_and_fixed_points() {
    let maps = triangle();
    let (center, radius) = fit(&maps);
    assert!(center.abs_diff_eq(DVec3::new(0.0, -0.07, 0.0), 1e-15));
    assert_eq!(radius, 0.5);
    for maps in [maps, procedural()] {
        let seeds = fixed_points(&maps);
        assert_eq!(seeds.len(), maps.len());
        for (m, p) in maps.iter().zip(seeds) {
            assert!(m.transform_point3(p).abs_diff_eq(p, 1e-12));
        }
    }
    assert_eq!(fit(&procedural()), fit(&procedural()));
}

#[test]
fn enclosure_contains_independent_rotated_samples() {
    for maps in [triangle(), procedural()] {
        let bounds = Bounds::new(&maps, &fixed_points(&maps)).unwrap();
        let mut p = fixed_points(&maps)[2];
        let mut rng = 7_u32;
        for _ in 0..16_384 {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            p = maps[rng as usize % maps.len()].transform_point3(p);
            assert!(((p - bounds.center).abs() - bounds.extent).max_element() <= 1e-12);
        }
    }
}

#[test]
fn uncertified_maps_fall_back_to_the_whole_shape() {
    let eye = view_at(DVec3::ZERO, 1.0);
    for map in [DAffine3::IDENTITY, DAffine3::from_scale(DVec3::splat(1.01))] {
        let p = plan(&[map], eye, [640, 480], 0.5, true, 100);
        assert!(!p.certified);
        assert_eq!(
            p.leaves,
            vec![Leaf {
                transform: eye,
                weight: 1.0
            }]
        );
    }
    assert!(
        plan(&triangle(), eye, [32, 32], 1.0, false, 0)
            .leaves
            .is_empty()
    );
}

#[test]
fn frustum_keeps_near_intersections_and_distinguishes_projection_modes() {
    let view = View {
        width: 512.0,
        height: 512.0,
        half_x: 0.5,
        half_y: 0.5,
        perspective: true,
    };
    let b = Bounds {
        center: DVec3::ZERO,
        extent: DVec3::splat(0.1),
    };
    let translate = |x, z| DAffine3::from_translation(DVec3::new(x, 0.0, z));
    assert!(view.area(&b, translate(0.0, 0.0)).is_some());
    assert!(view.area(&b, translate(0.0, -1.0)).is_none());
    assert!(view.area(&b, translate(2.0, 1.0)).is_none());
    assert!(view.area(&b, translate(2.0, 5.0)).is_some());
    let ortho = View {
        perspective: false,
        ..view
    };
    assert!(ortho.area(&b, translate(2.0, 5.0)).is_none());
}

#[test]
fn frontier_preserves_whole_shape_when_a_split_wont_fit() {
    let maps = triangle();
    let eye = view_at(DVec3::ZERO, 1.0);
    for budget in [1, 2, 3, 32, 127, 512] {
        let p = plan(&maps, eye, [640, 480], 0.6, true, budget);
        assert!(p.certified);
        assert!(p.leaves.len() <= budget);
        assert!(p.visited <= 8 * budget + MAX_DEPTH * maps.len());
        check_weights(&p);
        // Every child has half its parent's scale and a third of its mass.
        let mass: f64 = p
            .leaves
            .iter()
            .map(|l| {
                let depth = -l.transform.matrix3.x_axis.x.log2();
                3.0_f64.powf(-depth)
            })
            .sum();
        assert!((mass - 1.0).abs() < 1e-11);
    }
    let missing = plan(&maps, view_at(DVec3::X, 2.0), [512, 512], 0.5, true, 512);
    assert!(missing.certified && missing.leaves.is_empty());
}

#[test]
fn deep_zoom_composes_before_quantization() {
    let maps = triangle();
    let corner = fixed_points(&maps)[0];
    let eye = view_at(corner, 1e10);
    for perspective in [false, true] {
        for budget in [1, 512] {
            let p = plan(&maps, eye, [1920, 1080], 0.58, perspective, budget);
            assert!(p.certified && p.depth > 30 && p.leaves.len() <= budget);
            check_weights(&p);
            // Even one workgroup follows the corner while all its siblings
            // are provably invisible. Its f32 coordinates stay view-sized.
            for leaf in p.leaves {
                assert!(leaf.transform.matrix3.x_axis.x < 4.0);
                assert!(leaf.transform.translation.abs().max_element() < 4.0);
                for point in fixed_points(&maps) {
                    let local = leaf
                        .transform
                        .as_affine3a()
                        .transform_point3(point.as_vec3());
                    let reference = leaf.transform.transform_point3(point);
                    assert!(local.as_dvec3().abs_diff_eq(reference, 1e-6));
                }
            }
        }
    }
}

#[test]
fn overlapping_branches_follow_a_fixed_point_instead_of_stalling() {
    // Each of these overlapping copies fills the entire viewport for
    // dozens of levels. A breadth-first search would stop after level four.
    let maps = [DVec3::ZERO, DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y]
        .map(|p| DAffine3::from_mat3_translation(0.75 * DMat3::IDENTITY, p * 0.25));
    let eye = view_at(DVec3::ZERO, 1e8);
    let make_plan = || plan(&maps, eye, [800, 600], 0.58, false, 512);
    let p = make_plan();
    assert_eq!(p, make_plan());
    assert!(p.certified && p.depth > 60 && p.depth <= MAX_DEPTH);
    assert!(p.leaves.len() <= 512 && p.visited <= 8 * 512 + MAX_DEPTH * maps.len());
    check_weights(&p);
}

#[test]
fn pilot_favors_visible_copies_without_removing_hidden_branches() {
    let maps: Vec<_> = (0..8)
        .map(|i| {
            let coord = |bit| if i & bit == 0 { -0.25 } else { 0.25 };
            let t = DVec3::new(coord(1), coord(2), coord(4));
            DAffine3::from_mat3_translation(0.25 * DMat3::IDENTITY, t)
        })
        .collect();
    let p = plan(&maps, view_at(DVec3::ZERO, 1.0), [500, 500], 0.5, false, 8);
    assert_eq!(p.leaves.len(), 8);
    check_weights(&p);
    let near: f64 = p
        .leaves
        .iter()
        .filter(|l| l.transform.translation.z < 1.0)
        .map(|l| l.weight)
        .sum();
    assert!(near > 0.60);
}

#[test]
fn focus_resolves_more_pixels_at_equal_sample_count() {
    let maps = procedural();
    let (center, radius) = fit(&maps);
    let eye = view_at(center, 1.5 / radius);
    let focused = plan(&maps, eye, [512, 512], 0.5, false, 128);
    check_weights(&focused);
    let global = [Leaf {
        transform: eye,
        weight: 1.0,
    }];
    // Use a separate chaos-game stream so the CPU test cannot fit the pilot.
    let covered = |leaves: &[Leaf]| {
        let mut rng = 821_u32;
        let mut point = fixed_points(&maps)[1];
        let mut image = vec![false; 512 * 512];
        let mut start = 0;
        let mut sum = 0.0;
        for leaf in leaves {
            sum += leaf.weight;
            let end = (sum * 65536.0).round() as usize;
            let frame = leaf.transform.as_affine3a();
            for _ in start..end {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                point = maps[rng as usize % maps.len()].transform_point3(point);
                let p = frame.transform_point3(point.as_vec3());
                let x = (0.5 + p.x) * 512.0;
                let y = (0.5 - p.y) * 512.0;
                if p.z >= NEAR as f32 && (0.0..512.0).contains(&x) && (0.0..512.0).contains(&y) {
                    image[y as usize * 512 + x as usize] = true;
                }
            }
            start = end;
        }
        assert_eq!(start, 65536);
        image.into_iter().filter(|&on| on).count()
    };
    let before = covered(&global);
    let after = covered(&focused.leaves);
    assert!(
        before > 0 && after > before * 2,
        "{before} global, {after} focused"
    );
}
