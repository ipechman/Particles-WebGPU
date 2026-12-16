//! Orthographic addressing for the upright, equal-scale 2D presets.
//!
//! A prefix produces an affine copy of the entire attractor. We traverse
//! *from the root*, retaining neighboring copies that enter the window.
//! Re-rooting at just the selected address would erase those neighbors.
use crate::focus::{Leaf, Plan};
use anyhow::{Result, ensure};
use glam::{DAffine3, DMat3, DVec2, DVec3};
use num_bigint::BigInt;
use num_traits::{Float, One, Signed, ToPrimitive, Zero};
use std::array::from_fn;

pub const MAX_ADDRESS: usize = 1024;
const MAX_FRONTIER: usize = 8192;
pub const FILL: f64 = 0.85;
type Pair = [BigInt; 2];

// Every finite f64 is an exact dyadic rational, including the *actual*
// value of 0.33 used in the presets. Never replace that value with 1/3.
fn fraction_bits(x: f64) -> usize {
    if x == 0.0 {
        return 0;
    }
    let (n, e, _) = x.integer_decode();
    (-i32::from(e) - n.trailing_zeros() as i32).max(0) as usize
}

fn fixed(x: f64, bits: usize) -> BigInt {
    debug_assert!(bits >= fraction_bits(x));
    let (n, e, sign) = x.integer_decode();
    let mantissa = BigInt::from(n) * sign;
    let shift = e as i32 + bits as i32;
    if shift < 0 {
        mantissa >> -shift
    } else {
        mantissa << shift
    }
}

fn fixed_pair(v: DVec2, bits: usize) -> Pair {
    v.to_array().map(|x| fixed(x, bits))
}

// The viewport or the pan limit bounds this local ratio even when both
// numerator and denominator have tens of thousands of bits.
fn local_ratio(n: &BigInt, d: &BigInt) -> f64 {
    ((n << 96usize) / d).to_f64().unwrap() * 2.0_f64.powi(-96)
}

// For separated maps (0.33), we can cancel an arbitrarily long common
// prefix. In a parent's coordinates the gap between *any* two children is
// at least min_gap. Only skip levels after proving that even the furthest
// viewport corner is closer to the selected copy than this gap. For the
// triangle the children touch, so we retain every address digit.
fn sibling_gap(offsets: &[Pair], span: &Pair, stride: usize, factor: u64) -> BigInt {
    let complement = (1u64 << stride) - factor;
    let mut gap: Option<BigInt> = None;
    for (k, a) in offsets.iter().enumerate() {
        for b in &offsets[..k] {
            // Common denominator 2^stride. A separating axis suffices.
            let sep = |i: usize| (&a[i] - &b[i]).abs() * complement - &span[i] * (2 * factor);
            let pair = sep(0).max(sep(1));
            gap = Some(match gap {
                Some(old) => old.min(pair),
                None => pair,
            });
        }
    }
    gap.unwrap()
}

struct Geometry {
    scale: f64,
    shifts: Vec<DVec2>,
    lo: DVec2,
    hi: DVec2,
}

impl Geometry {
    fn from_maps(maps: &[DAffine3]) -> Result<Self> {
        ensure!(
            matches!(maps.len(), 3 | 5 | 8),
            "Choose a 2D preset for the microscope"
        );
        let scale = maps[0].matrix3.x_axis.x;
        let matrix = DMat3::from_diagonal(DVec3::splat(scale));
        ensure!(
            (0.25..=0.5).contains(&scale)
                && maps.iter().all(|m| m.matrix3 == matrix
                    && m.translation.z == 0.0
                    && m.translation.is_finite()
                    && m.translation.abs().max_element() <= 1.0),
            "Microscope requires upright, equally scaled planar transforms"
        );
        let shifts: Vec<_> = maps.iter().map(|m| m.translation.truncate()).collect();
        let lo = shifts.iter().copied().reduce(DVec2::min).unwrap();
        let hi = shifts.iter().copied().reduce(DVec2::max).unwrap();
        ensure!(
            (hi - lo).min_element() > 1.0e-6,
            "Degenerate planar transform set"
        );
        Ok(Self {
            scale,
            shifts,
            lo,
            hi,
        })
    }

    fn validate(&self, address: &[u8], offset: DVec2, magnification: f64) -> Result<()> {
        ensure!(
            address.len() <= MAX_ADDRESS,
            "Address exceeds {MAX_ADDRESS} levels"
        );
        ensure!(
            address.iter().all(|&d| (d as usize) < self.shifts.len()),
            "Address digit outside this preset"
        );
        ensure!(
            offset.is_finite() && offset.abs().max_element() <= 1.0e12,
            "Invalid microscope pan"
        );
        ensure!(
            (0.25..=16.0).contains(&magnification),
            "Magnification must be 0.25–16"
        );
        Ok(())
    }

    /// Work in r = 2(1-a)p - (lo + hi), where p is the raw position,
    /// p' = a p + b and lo, hi bound the map translations b. The exact
    /// attractor box in r is centered at zero with radii hi - lo.
    /// A child of a size-s copy offsets its center by
    /// (s - s*a) * (2b - lo - hi). All these quantities are dyadic.
    fn visible_copies(
        &self,
        address: &[u8],
        offset: DVec2,
        half_window: DVec2,
        visited: &mut usize,
        track_paths: bool,
    ) -> Result<Vec<(DVec2, Vec<u8>)>> {
        let bits = self
            .shifts
            .iter()
            .flat_map(|v| v.to_array())
            .map(fraction_bits)
            .max()
            .unwrap();
        let lo = fixed_pair(self.lo, bits);
        let hi = fixed_pair(self.hi, bits);
        let span: Pair = from_fn(|i| &hi[i] - &lo[i]);
        let offsets: Vec<Pair> = self
            .shifts
            .iter()
            .map(|v| {
                let b = fixed_pair(*v, bits);
                from_fn(|i| (&b[i] << 1usize) - &lo[i] - &hi[i])
            })
            .collect();

        // Reserve all fractional bits up front. Each multiplication by a
        // consumes exactly stride of them, leaving the camera bits intact.
        let stride = fraction_bits(self.scale);
        let factor = fixed(self.scale, stride).to_u64().unwrap();
        let child_size = |s: &BigInt| (s >> stride) * factor;
        let extra = offset
            .to_array()
            .into_iter()
            .chain(half_window.to_array())
            .map(fraction_bits)
            .max()
            .unwrap();
        let window = fixed_pair(half_window, extra);
        let pan = fixed_pair(offset, extra);
        let longest = span.iter().max().unwrap();
        let mut gap = sibling_gap(&offsets, &span, stride, factor) << extra;
        // All three supported presets have disjoint or touching interiors.
        // Reject malformed saved maps before an overlapping tree expands.
        ensure!(
            !gap.is_negative(),
            "Overlapping planar maps cannot use the microscope"
        );
        let mut skip = 0;
        if gap.is_positive() {
            let reach = |i: usize| (pan[i].abs() << 1usize) + &window[i];
            let mut extent = (reach(0).max(reach(1)) * longest) << stride;
            let mut retained = 0;
            while extent >= gap && retained < address.len() {
                extent *= factor;
                gap <<= stride;
                retained += 1;
            }
            skip = address.len() - retained;
        }
        let (shared, address) = address.split_at(skip);
        let root = BigInt::one() << (address.len() * stride + extra);
        let mut size = root.clone();
        let mut aim: Pair = from_fn(|_| BigInt::zero());
        for &digit in address {
            let next = child_size(&size);
            let step = &size - &next;
            for (v, t) in aim.iter_mut().zip(&offsets[digit as usize]) {
                *v += &step * t;
            }
            size = next;
        }
        let radius = longest * size;
        let unit = &radius >> extra;
        let aperture = window.map(|x| x * &unit);
        for (v, shift) in aim.iter_mut().zip(pan) {
            *v += (shift * &unit) << 1usize;
        }

        let mut size = root;
        let shared = if track_paths {
            shared.to_vec()
        } else {
            Vec::new()
        };
        let mut centers = vec![(aim.map(|x| -x), shared)];
        for _ in address {
            let next = child_size(&size);
            let step = size - &next;
            size = next;
            let limit: Pair = from_fn(|i| &aperture[i] + &span[i] * &size);
            let delta: Vec<Pair> = offsets.iter().map(|o| from_fn(|i| &o[i] * &step)).collect();
            let mut children = Vec::new();
            *visited += centers.len() * delta.len();
            ensure!(*visited <= 500_000, "Microscope branch limit exceeded");
            for ([x, y], prefix) in centers {
                for (index, [dx, dy]) in delta.iter().enumerate() {
                    let cx = &x + dx;
                    if cx.magnitude() > limit[0].magnitude() {
                        continue;
                    }
                    let cy = &y + dy;
                    if cy.magnitude() <= limit[1].magnitude() {
                        ensure!(children.len() < MAX_FRONTIER, "Microscope view is too wide");
                        let mut path = Vec::new();
                        if track_paths {
                            path.reserve_exact(prefix.len() + 1);
                            path.extend_from_slice(&prefix);
                            path.push(index as u8);
                        }
                        children.push(([cx, cy], path));
                    }
                }
            }
            centers = children;
            if centers.is_empty() {
                break;
            }
        }
        Ok(centers
            .into_iter()
            .map(|(pair, path)| {
                (
                    DVec2::from_array(pair.map(|v| local_ratio(&v, &radius))),
                    path,
                )
            })
            .collect())
    }
}

/// Change the address and its local units after wheel zoom, keeping the
/// image fixed. Hysteresis avoids toggling levels on small wheel reversals.
pub fn rebase(
    maps: &[DAffine3],
    address: &mut Vec<u8>,
    offset: &mut DVec2,
    zoom: &mut f64,
) -> Result<()> {
    let g = Geometry::from_maps(maps)?;
    g.validate(address, *offset, *zoom)?;
    let span = g.hi - g.lo;
    let longest = span.max_element();
    // Express the affine zoom about the child's fixed point. At a carpet
    // corner, (offset - center) / 0.33 can drift by one ulp per rebase;
    // later zooms amplify that error until the corner leaves the screen.
    let fixed_point = |i: usize| (g.shifts[i] - (g.hi + g.lo) * 0.5) / longest;
    let distance = |v: DVec2| (v / (span / longest)).abs().max_element();
    while *zoom < 0.5 && !address.is_empty() {
        let i = address.pop().unwrap();
        let p = fixed_point(i as usize);
        *offset = p + (*offset - p) * g.scale;
        *zoom /= g.scale;
    }
    if *zoom > 4.0 && !address.is_empty() && distance(*offset) > 0.5 {
        // A pan can cross into a sibling separated hundreds of levels ago.
        // Ascending and descending that far in f64 would lose the pan.
        let mut visited = 1;
        let nearby = g.visible_copies(address, *offset, DVec2::ONE, &mut visited, true)?;
        if let Some((v, path)) = nearby
            .into_iter()
            .min_by(|a, b| distance(a.0).total_cmp(&distance(b.0)))
        {
            *address = path;
            *offset = v * -0.5;
        }
    }
    while *zoom > 4.0 && address.len() < MAX_ADDRESS {
        let score = |i| distance(*offset - fixed_point(i) * (1.0 - g.scale));
        let i = (0..maps.len())
            .min_by(|&a, &b| score(a).total_cmp(&score(b)))
            .unwrap();
        let p = fixed_point(i);
        let next = p + (*offset - p) / g.scale;
        if next.abs().max_element() > 1.0e12 {
            break;
        }
        address.push(i as u8);
        *offset = next;
        *zoom *= g.scale;
    }
    Ok(())
}

/// Address digits are zero-based, outermost first. Pan offsets measure
/// fractions of the addressed copy's longest side. One such side spans 85%
/// of the viewport height at unit magnification.
pub fn microscope(
    maps: &[DAffine3],
    address: &[u8],
    offset: DVec2,
    magnification: f64,
    viewport: [u32; 2],
    tan_half_fov: f64,
    budget: usize,
) -> Result<Plan> {
    let g = Geometry::from_maps(maps)?;
    g.validate(address, offset, magnification)?;
    ensure!(
        viewport[0] > 0 && viewport[1] > 0 && (1.0e-6..=1.0e6).contains(&tan_half_fov),
        "Invalid microscope viewport"
    );
    ensure!(budget > 0, "Microscope needs at least one leaf");
    let budget = budget.min(MAX_FRONTIER);
    let aspect = f64::from(viewport[0]) / f64::from(viewport[1]);
    let half = DVec2::new(aspect, 1.0) * tan_half_fov;
    let radius = FILL * magnification * tan_half_fov;
    let eps = 4.0e-6 * (half.max_element() + radius);
    let window = (half + eps) / radius;
    let mut visited = 1;
    let mut centers: Vec<_> = g
        .visible_copies(address, offset, window, &mut visited, false)?
        .into_iter()
        .map(|(c, _)| c * radius)
        .collect();
    let raw_center = (g.hi + g.lo) / (2.0 * (1.0 - g.scale));
    let raw_half = (g.hi - g.lo) / (2.0 * (1.0 - g.scale));
    let mut scale = radius / raw_half.max_element();
    let mut depth = address.len();
    centers.retain(|c| c.abs().cmple(half + raw_half * scale + eps).all());
    ensure!(
        centers.len() <= budget,
        "Increase the sampling budget or zoom in to include all visible copies"
    );

    // At the selected scale all surviving centers are now local. Refine in
    // f64 until cells are small on screen or a whole level no longer fits.
    // Never keep a partial level; that would silently drop siblings.
    let target = 32.0 * tan_half_fov / f64::from(viewport[1]);
    'split: while !centers.is_empty() && raw_half.max_element() * scale > target {
        let child_scale = scale * g.scale;
        let limit = half + raw_half * child_scale + eps;
        let mut children = Vec::new();
        for center in &centers {
            for b in &g.shifts {
                visited += 1;
                let c = *center + (*b - (g.hi + g.lo) * 0.5) * scale;
                if c.abs().cmple(limit).all() {
                    if children.len() == budget {
                        break 'split;
                    }
                    children.push(c);
                }
            }
        }
        scale = child_scale;
        depth += 1;
        centers = children;
    }
    let matrix3 = DMat3::from_diagonal(DVec3::new(scale, scale, 1.0));
    let weight = 1.0 / centers.len().max(1) as f64;
    let leaves = centers
        .into_iter()
        .map(|c| Leaf {
            transform: DAffine3 {
                matrix3,
                translation: (c - raw_center * scale).extend(1.0),
            },
            weight,
        })
        .collect();
    Ok(Plan {
        leaves,
        visited,
        depth,
        certified: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{
        Preset::{self, *},
        Scene,
    };

    fn maps(preset: Preset) -> Vec<DAffine3> {
        Scene::new(preset, 3, 0).maps()
    }

    fn center(leaf: &Leaf, raw: DVec2) -> DVec2 {
        let p = leaf.transform.transform_point3(raw.extend(0.0));
        assert_eq!(p.z, 1.0);
        p.truncate()
    }

    #[test]
    fn shallow_views_match_unpruned_world_space_enumeration() {
        for preset in [Triangle2d, Vicsek2d, Carpet2d] {
            let maps = maps(preset);
            let g = Geometry::from_maps(&maps).unwrap();
            let raw = (g.lo + g.hi) / (2.0 * (1.0 - g.scale));
            let extents = (g.hi - g.lo) / (2.0 * (1.0 - g.scale));
            let mut copies = vec![DAffine3::IDENTITY];
            for _ in 0..3 {
                copies = copies
                    .iter()
                    .flat_map(|&p| maps.iter().map(move |&m| p * m))
                    .collect();
            }
            for address in [[0, 1, 2], [2, 0, 0], [1, 1, 1]] {
                let selected = address
                    .iter()
                    .fold(DAffine3::IDENTITY, |p, &digit| p * maps[digit as usize]);
                for pan in [DVec2::ZERO, DVec2::new(-0.41, 0.3), DVec2::new(1.1, -0.7)] {
                    let mag = 0.8;
                    let plan = microscope(&maps, &address, pan, mag, [31, 17], 1.0, 512).unwrap();
                    let width = 2.0 * extents.max_element() * g.scale.powi(3);
                    let aim = selected.transform_point3(raw.extend(0.0)).truncate() + pan * width;
                    let eye_scale = 2.0 * FILL * mag / width;
                    let limit =
                        DVec2::new(31.0 / 17.0, 1.0) + extents * g.scale.powi(3) * eye_scale;
                    let mut expected = Vec::new();
                    for copy in &copies {
                        let p =
                            (copy.transform_point3(raw.extend(0.0)).truncate() - aim) * eye_scale;
                        if p.abs().cmple(limit + 1.0e-10).all() {
                            expected.push(p);
                        }
                    }
                    assert_eq!(
                        plan.leaves.len(),
                        expected.len(),
                        "{preset:?} {address:?} {pan:?}"
                    );
                    for (leaf, point) in plan.leaves.iter().zip(expected) {
                        assert!(center(leaf, raw).abs_diff_eq(point, 1.0e-12));
                    }
                }
            }
        }
    }

    #[test]
    fn triangle_preserves_a_neighbor_that_diverged_at_the_root() {
        let maps = maps(Triangle2d);
        let mut left = [2; MAX_ADDRESS];
        left[0] = 0;
        let mut right = [0; MAX_ADDRESS];
        right[0] = 2;
        // Two views meeting at one mathematical point. Their addresses
        // share no prefix. Even the two centers round to the same f64 y.
        let view = |path: &[u8], x| {
            microscope(&maps, path, DVec2::new(x, 0.0), 1.0, [16, 16], 1.0, 128).unwrap()
        };
        let plan = view(&left, 0.5);
        assert_eq!(plan, view(&right, -0.5));
        assert_eq!(plan.depth, MAX_ADDRESS);
        for x in [-FILL, FILL] {
            assert!(plan.leaves.iter().any(|l| {
                center(l, DVec2::new(0.0, -0.07)).abs_diff_eq(DVec2::new(x, 0.0), 1.0e-12)
            }));
        }
    }

    #[test]
    fn underflowing_scales_still_resolve_the_actual_decimal_gap() {
        assert_eq!(0.33_f64.powi(MAX_ADDRESS as i32), 0.0);
        for preset in [Carpet2d, Vicsek2d] {
            let maps = maps(preset);
            let address = [0; MAX_ADDRESS];
            let plan = microscope(&maps, &address, DVec2::ZERO, 1.0, [16, 16], 1.0, 512).unwrap();
            assert_eq!(plan.depth, MAX_ADDRESS);
            let delta = FILL * (1.0 - 0.33) / 0.33;
            let neighbor = DVec2::new(delta, if preset == Carpet2d { 0.0 } else { delta });
            assert!(
                plan.leaves
                    .iter()
                    .any(|l| center(l, DVec2::ZERO).abs_diff_eq(neighbor, 1.0e-12))
            );
            assert!(
                plan.visited < 100,
                "separated prefix cancellation regressed"
            );
        }
    }

    #[test]
    fn no_partial_level_and_no_samples_outside_the_attractor() {
        let maps = maps(Carpet2d);
        let plan = microscope(&maps, &[], DVec2::ZERO, 1.0, [1920, 1080], 0.5, 63).unwrap();
        assert_eq!(plan.leaves.len(), 8);
        assert_eq!(plan.depth, 1);
        assert_eq!(plan.leaves.iter().map(|l| l.weight).sum::<f64>(), 1.0);
        let empty = microscope(&maps, &[], DVec2::X * 100.0, 1.0, [1920, 1080], 0.5, 512).unwrap();
        assert!(empty.certified && empty.leaves.is_empty());
    }

    fn same_view(before: Plan, after: Plan) {
        assert!(!before.leaves.is_empty());
        assert_eq!(before.depth, after.depth);
        assert_eq!(before.leaves.len(), after.leaves.len());
        for (old, new) in before.leaves.iter().zip(&after.leaves) {
            assert!(old.transform.abs_diff_eq(new.transform, 1.0e-11));
        }
    }

    #[test]
    fn rebase_preserves_screen_coordinates_in_both_directions() {
        for preset in [Triangle2d, Vicsek2d, Carpet2d] {
            let maps = maps(preset);
            let mut address = vec![0; 720];
            let g = Geometry::from_maps(&maps).unwrap();
            let mut pan =
                (g.shifts[0] - (g.lo + g.hi) * 0.5) * (1.0 - g.scale) / (g.hi - g.lo).max_element();
            // Aim inside one further child, away from the central hole.
            pan *= 1.0 + g.scale;
            let view =
                |path: &[u8], p, z| microscope(&maps, path, p, z, [640, 360], 0.577, 2048).unwrap();
            for z in [14.0, 0.35] {
                let mut zoom = z;
                let before = view(&address, pan, zoom);
                rebase(&maps, &mut address, &mut pan, &mut zoom).unwrap();
                assert!((0.5..=4.0).contains(&zoom));
                same_view(before, view(&address, pan, zoom));
            }
        }
    }

    #[test]
    fn rebase_follows_pan_across_a_deep_shared_edge() {
        let maps = maps(Triangle2d);
        let mut address = vec![2; 800];
        address[0] = 0;
        let mut pan = DVec2::new(0.75, -0.215);
        let mut zoom = 7.0;
        let view =
            |path: &[u8], p, z| microscope(&maps, path, p, z, [640, 360], 0.577, 2048).unwrap();
        let before = view(&address, pan, zoom);
        rebase(&maps, &mut address, &mut pan, &mut zoom).unwrap();
        assert_eq!(address.len(), 801);
        assert_eq!(address[0], 2);
        assert!(address[1..].iter().all(|&d| d == 0));
        assert!(pan.length() < 1.0e-14);
        same_view(before, view(&address, pan, zoom));
    }

    #[test]
    fn repeated_zoom_on_a_corner_has_no_drift() {
        let maps = maps(Carpet2d);
        let mut address = Vec::new();
        let mut pan = DVec2::splat(-0.5);
        for _ in 0..MAX_ADDRESS {
            let mut zoom = 6.0;
            rebase(&maps, &mut address, &mut pan, &mut zoom).unwrap();
            assert_eq!(pan, DVec2::splat(-0.5));
        }
        assert_eq!(address, vec![0; MAX_ADDRESS]);
    }

    #[test]
    fn invalid_inputs_fail_before_sampling() {
        let check =
            |p, a: &[u8], m, n| microscope(&maps(p), a, DVec2::ZERO, m, [1920, 1080], 0.5, n);
        assert!(check(Triangle3d, &[1], 1.0, 256).is_err());
        assert!(check(Triangle2d, &[3], 1.0, 256).is_err());
        assert!(check(Carpet2d, &[0; MAX_ADDRESS + 1], 1.0, 256).is_err());
        assert!(check(Carpet2d, &[0], f64::NAN, 256).is_err());
        assert!(check(Carpet2d, &[1], 1.0, 1).is_err());
        let mut bad = maps(Carpet2d);
        bad[1] = bad[0];
        assert!(
            microscope(
                &bad,
                &[0; MAX_ADDRESS],
                DVec2::ZERO,
                1.0,
                [32, 32],
                0.5,
                128
            )
            .is_err()
        );
    }
}
