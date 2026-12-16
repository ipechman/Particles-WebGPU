//! Deterministic fit and conservative attractor enclosures. A finite sample
//! suffices to frame a shape. It is never trusted to discard geometry.

use glam::{DAffine3, DMat3, DVec3};

/// Solve (I - A) x = b. A contractive affine map's fixed point belongs to
/// the attractor, so chaos-game walkers need no arbitrary burn-in interval.
pub fn fixed_points(maps: &[DAffine3]) -> Vec<DVec3> {
    maps.iter()
        .map(|map| {
            let system = DMat3::IDENTITY - map.matrix3;
            if system.determinant().abs() > 1e-24 {
                let p = system.inverse() * map.translation;
                if p.is_finite() {
                    return p;
                }
            }
            DVec3::ZERO
        })
        .collect()
}

fn extrema(points: &[DVec3]) -> (DVec3, DVec3) {
    let mut lo = points[0];
    let mut hi = lo;
    for &p in &points[1..] {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo, hi)
}

fn monotone_diagonal(maps: &[DAffine3]) -> bool {
    maps.iter().all(|m| {
        let a = m.matrix3;
        let diagonal = DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z);
        a == DMat3::from_diagonal(diagonal)
            && diagonal.min_element() >= 0.0
            && diagonal.max_element() < 1.0
    })
}

// PCG hash matches the browser's sampler. The path is fixed across frames,
// so the fit moves continuously with the transforms during a morph.
pub(super) fn pilot(maps: &[DAffine3], mut p: DVec3) -> impl Iterator<Item = DVec3> + '_ {
    (0_u32..).map(move |i| {
        let s = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
        let index = ((w >> 22) ^ w) as usize % maps.len();
        p = maps[index].transform_point3(p);
        p
    })
}

/// Center and half the longest side in raw attractor coordinates. For the
/// six deterministic presets, each coordinate evolves independently and
/// monotonically. Its extremes are exactly the extremes of the fixed points.
pub fn fit(maps: &[DAffine3]) -> (DVec3, f64) {
    if maps.is_empty() {
        return (DVec3::ZERO, 1.0);
    }
    let seeds = fixed_points(maps);
    let (mut lo, mut hi) = extrema(&seeds);
    if !monotone_diagonal(maps) {
        // Include all one-hop images of fixed points to catch sparse tips.
        for map in maps {
            for &p in &seeds {
                let q = map.transform_point3(p);
                lo = lo.min(q);
                hi = hi.max(q);
            }
        }
        for p in pilot(maps, seeds[0]).take(4096) {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    let center = 0.5 * (lo + hi);
    let radius = 0.5 * (hi - lo).max_element();
    if !center.is_finite() || !radius.is_finite() {
        return (DVec3::ZERO, 1.0);
    }
    (center, if radius > 1e-12 { radius } else { 1.0 })
}

/// Upper bound on the spectral norm of A. For B = A^T A, its largest
/// eigenvalue raised to k is bounded by the maximum absolute row sum of B^k.
/// Three squarings tighten the bound considerably for anisotropic maps.
fn norm_bound(a: DMat3) -> f64 {
    let mut b = a.transpose() * a;
    for _ in 0..3 {
        b = b * b;
    }
    let row_sums = b.x_axis.abs() + b.y_axis.abs() + b.z_axis.abs();
    row_sums.max_element().sqrt().sqrt().sqrt().sqrt() * (1.0 + 1e-12)
}

pub(super) struct Bounds {
    pub center: DVec3,
    pub extent: DVec3,
}

impl Bounds {
    pub fn new(maps: &[DAffine3], seeds: &[DVec3]) -> Option<Self> {
        if maps.is_empty()
            || maps.len() > 32
            || maps.iter().any(|map| {
                !map.is_finite() || (DMat3::IDENTITY - map.matrix3).determinant().abs() <= 1e-24
            })
        {
            return None;
        }
        if monotone_diagonal(maps) {
            let (lo, hi) = extrema(seeds);
            return Some(Self {
                center: 0.5 * (lo + hi),
                extent: 0.5 * (hi - lo),
            });
        }
        let center = seeds.iter().copied().sum::<DVec3>() / seeds.len() as f64;
        let mut radius: f64 = 0.0;
        for m in maps {
            let q = norm_bound(m.matrix3);
            if q >= 1.0 || !q.is_finite() {
                return None;
            }
            // Every map sends the ball into itself when d + q*r <= r.
            let displacement = (m.transform_point3(center) - center).length();
            radius = radius.max(displacement / (1.0 - q));
        }
        if !radius.is_finite() {
            return None;
        }
        let margin = (1.0 + radius + center.abs().max_element()) * 1e-12;
        Some(tighten(maps, center, radius + margin, margin))
    }

    /// Interval image of an axis-aligned box, including a relative margin
    /// for roundoff in compositions and the final f32 evaluation on the GPU.
    pub fn image(&self, m: DAffine3) -> (DVec3, DVec3) {
        let c = m.transform_point3(self.center);
        let a = m.matrix3;
        let abs_m = DMat3::from_cols(a.x_axis.abs(), a.y_axis.abs(), a.z_axis.abs());
        let scale = abs_m * (self.center.abs() + self.extent) + m.translation.abs();
        let r = abs_m * self.extent + 2e-6 * scale + DVec3::splat(1e-12);
        (c - r, c + r)
    }
}

// h(n) is an upper bound on max_p dot(n, p-center) over the attractor.
// Sample the 98 directions on the faces of a 5×5×5 lattice. The direction
// n has index 62 + n.x + 5*n.y + 25*n.z. Any v is a nonnegative combination
// of three adjacent directions, so h(v) <= sum_i weight_i h(n_i).
struct Term {
    index: [usize; 3],
    weights: DVec3,
    offset: f64,
}

impl Term {
    fn new(v: DVec3, offset: f64) -> Self {
        let mut a = [
            (v.x.abs(), if v.x < 0.0 { -1 } else { 1 }),
            (v.y.abs(), if v.y < 0.0 { -5 } else { 5 }),
            (v.z.abs(), if v.z < 0.0 { -25 } else { 25 }),
        ];
        // Rotate the dominant component to the front. On the resulting
        // cube face, locate the cell containing v / step and interpolate
        // within the triangle determined by ordering the two residuals.
        if a[0].0 < a[1].0 {
            a.swap(0, 1);
        }
        if a[0].0 < a[2].0 {
            a.swap(0, 2);
        }
        let [(x, i), (mut y, mut j), (mut z, mut k)] = a;
        let step = x * 0.5;
        let mut base = 62 + 2 * i;
        if y >= step {
            y -= step;
            base += j;
        }
        if z >= step {
            z -= step;
            base += k;
        }
        if y < z {
            std::mem::swap(&mut y, &mut z);
            std::mem::swap(&mut j, &mut k);
        }
        Self {
            index: [base as usize, (base + j) as usize, (base + j + k) as usize],
            weights: DVec3::new(step - y, y - z, z),
            offset,
        }
    }

    fn eval(&self, support: &[f64; 125]) -> f64 {
        let [i, j, k] = self.index;
        self.offset
            + self
                .weights
                .dot(DVec3::new(support[i], support[j], support[k]))
    }
}

fn direction(i: usize) -> DVec3 {
    DVec3::new((i % 5) as f64, (i / 5 % 5) as f64, (i / 25) as f64) - DVec3::splat(2.0)
}

#[test]
fn interpolation_uses_only_positive_combinations_of_cube_face_directions() {
    // Nonnegative weights are essential. A negative weight on even one
    // upper bound could turn a conservative enclosure into a false cull.
    for i in 0..11 * 11 * 11 {
        let v =
            DVec3::new((i % 11) as f64, (i / 11 % 11) as f64, (i / 121) as f64) - DVec3::splat(5.0);
        let term = Term::new(v, 0.0);
        let mut sum = DVec3::ZERO;
        for (j, w) in term.index.into_iter().zip(term.weights.to_array()) {
            let d = direction(j);
            assert_eq!(d.abs().max_element(), 2.0);
            assert!(w >= 0.0);
            sum += d * w;
        }
        assert_eq!(v, sum);
    }
}

/// Tighten an enclosing ball by repeatedly bounding the union of its images.
/// Axis-only intervals often fail to shrink under rotation. Diagonal support
/// directions keep those correlations without enumerating exponential paths.
fn tighten(maps: &[DAffine3], center: DVec3, radius: f64, margin: f64) -> Bounds {
    let mut support = [0.0; 125];
    let mut terms = Vec::with_capacity(98 * maps.len());
    let mut directions = Vec::with_capacity(98);
    for (i, h) in support.iter_mut().enumerate() {
        let n = direction(i);
        if n.abs().max_element() < 2.0 {
            continue;
        }
        directions.push(i);
        *h = radius * n.length();
        for m in maps {
            // The support of F(K) in direction n is its displacement
            // along n plus the support of K in direction A^T n.
            let d = m.transform_point3(center) - center;
            terms.push(Term::new(m.matrix3.transpose() * n, d.dot(n)));
        }
    }
    for _ in 0..32 {
        let old = support;
        for (&i, row) in directions.iter().zip(terms.chunks_exact(maps.len())) {
            let hi = row.iter().map(|term| term.eval(&old)).fold(0.0, f64::max);
            support[i] = old[i].min(hi + margin);
        }
    }
    let hi = 0.5 * DVec3::new(support[64], support[72], support[112]);
    let lo = -0.5 * DVec3::new(support[60], support[52], support[12]);
    Bounds {
        center: center + 0.5 * (hi + lo),
        extent: 0.5 * (hi - lo),
    }
}
