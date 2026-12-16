//! View-dependent sampling of affine iterated function systems.
//!
//! The GPU generates attractor points in a *local* coordinate system. A leaf
//! maps these directly into eye space. We compose the camera and successive
//! prefixes in f64, cancelling large translations before the upload to f32.

mod bounds;
#[cfg(test)]
mod tests;

use std::{cmp::Ordering, collections::BinaryHeap};

use bounds::{Bounds, pilot};
pub use bounds::{fit, fixed_points};

/// Find a camera target and distance that fit a representative cloud. In
/// eye space, every coordinate must satisfy |x - target| <= k * (z + d).
/// Intersect these intervals independently on the two axes to solve for d.
/// Only used when opening or resetting a view. Never used to cull points.
pub fn frame(maps: &[DAffine3], basis: glam::DMat3, tan: f64) -> (DVec3, f64) {
    let seeds = fixed_points(maps);
    let (center, radius) = fit(maps);
    let k = glam::DVec2::new(1.04, 0.81) * tan;
    let mut left = glam::DVec2::splat(f64::NEG_INFINITY);
    let mut right = glam::DVec2::splat(f64::INFINITY);
    let mut front = 0.0_f64;
    for p in seeds
        .iter()
        .copied()
        .chain(pilot(maps, seeds[0]).take(16384))
    {
        let q = basis.transpose() * ((p - center) / radius);
        left = left.max(q.truncate() - k * q.z);
        right = right.min(q.truncate() + k * q.z);
        front = front.max(-q.z);
    }
    let d = ((left - right) / (2. * k)).max_element().max(front + 0.4);
    let mid = (left + right) * 0.5;
    if !d.is_finite() || !mid.is_finite() || d > 100. {
        return (DVec3::ZERO, 2.25);
    }
    (basis * mid.extend(0.), d.clamp(1.4, 5.))
}
use glam::{DAffine3, DVec3};

use crate::settings::MAX_LEAVES;
const MAX_DEPTH: usize = 128;
const NEAR: f64 = 0.004;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaf {
    /// Eye-from-world times the IFS prefix, applied to raw attractor points.
    pub transform: DAffine3,
    /// Share of the point budget. All surviving leaves have positive weight.
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub leaves: Vec<Leaf>,
    pub visited: usize,
    /// Deepest prefix retained in the frontier.
    pub depth: usize,
    /// False when no conservative enclosure could be established.
    pub certified: bool,
}

struct View {
    width: f64,
    height: f64,
    half_x: f64,
    half_y: f64,
    perspective: bool,
}

impl View {
    /// Project the eye-space enclosing box. Clip z before dividing, including
    /// when the box straddles the eye or the near plane. A positive lower x
    /// bound projects furthest left at the far side, a negative one at near.
    fn area(&self, bounds: &Bounds, transform: DAffine3) -> Option<f64> {
        let (lo, hi) = bounds.image(transform);
        if hi.z < NEAR {
            return None;
        }
        let (front, back) = if self.perspective {
            (lo.z.max(NEAR), hi.z)
        } else {
            (1.0, 1.0)
        };
        if lo.x > self.half_x * back
            || -hi.x > self.half_x * back
            || lo.y > self.half_y * back
            || -hi.y > self.half_y * back
        {
            return None;
        }
        let span = |a: f64, b: f64, half: f64, pixels: f64| {
            let left = a / if a < 0.0 { front } else { back };
            let right = b / if b < 0.0 { back } else { front };
            let extent = right.min(half) - left.max(-half);
            (0.5 * pixels * extent / half).max(1.0)
        };
        let area =
            span(lo.x, hi.x, self.half_x, self.width) * span(lo.y, hi.y, self.half_y, self.height);
        // Avoid spending the whole frontier on distant copies of a near
        // feature (especially when looking through many layers of a sponge).
        Some(area * (0.15 + 0.85 / (1.0 + lo.z.max(0.0))))
    }
}

struct Branch {
    transform: DAffine3,
    priority: f64,
    depth: usize,
    id: usize,
}

// A deterministic tie-break prevents complete overlaps from sending every
// subdivision down a single address. Earlier siblings get served first.
impl Ord for Branch {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for Branch {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Branch {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Branch {}

/// Build a bounded, prefix-free frontier. A branch is replaced only when *all*
/// surviving children fit. Budget exhaustion can reduce detail, never cut a
/// hole in the fractal. Even one leaf can follow a long isolated address.
pub fn plan(
    maps: &[DAffine3],
    world_to_eye: DAffine3,
    viewport: [u32; 2],
    tan_half_fov: f64,
    perspective: bool,
    budget: usize,
) -> Plan {
    let mut result = Plan {
        leaves: Vec::new(),
        visited: 0,
        depth: 0,
        certified: false,
    };
    if budget == 0 || maps.is_empty() || viewport.contains(&0) {
        return result;
    }
    let seeds = fixed_points(maps);
    let Some(bounds) = Bounds::new(maps, &seeds) else {
        result.leaves.push(Leaf {
            transform: world_to_eye,
            weight: 1.0,
        });
        return result;
    };
    let [width, height] = viewport.map(f64::from);
    let view = View {
        width,
        height,
        half_x: tan_half_fov * width / height,
        half_y: tan_half_fov,
        perspective,
    };
    result.certified = true;
    result.visited = 1;
    let Some(priority) = view.area(&bounds, world_to_eye) else {
        return result;
    };
    let limit = budget.min(MAX_LEAVES);
    let max_visits = 8 * limit + MAX_DEPTH * maps.len();
    let mut pending = BinaryHeap::with_capacity(limit);
    let mut done = Vec::with_capacity(limit);
    let mut children = Vec::with_capacity(maps.len());
    let pixels = width * height;
    pending.push(Branch {
        transform: world_to_eye,
        priority,
        depth: 0,
        id: 0,
    });
    while let Some(node) = pending.pop() {
        let available = limit - (pending.len() + done.len());
        // At capacity a split is still possible when enough children get
        // clipped. Try this for large nodes covering the view at deep zoom,
        // but avoid walking the entire heap for small boundary fragments.
        let full = available < maps.len() && limit >= maps.len() && node.priority < 0.05 * pixels;
        if full || node.priority <= 16.0 || result.visited + maps.len() > max_visits {
            done.push(node);
            break;
        }
        if node.depth >= MAX_DEPTH {
            done.push(node);
            continue;
        }
        children.clear();
        for (map, seed) in maps.iter().zip(&seeds) {
            result.visited += 1;
            let transform = node.transform * map;
            if let Some(mut priority) = view.area(&bounds, transform) {
                // When many overlapping branches fill the viewport, their
                // areas tie and a breadth-first traversal stalls at low
                // depth. Prefer a known attractor point near the orbit target.
                // For child i, prefix(map_i(seed_i)) = prefix(seed_i).
                if priority > 0.5 * pixels {
                    let d2 = node
                        .transform
                        .transform_point3(*seed)
                        .distance_squared(DVec3::Z);
                    // Preserve sibling order for distant copies. Tiny score
                    // differences there can otherwise starve nearby branches.
                    if d2 < 32.0 * 32.0 {
                        priority *= 1.0 + 1.0 / (1.0 + d2);
                    }
                }
                children.push(Branch {
                    transform,
                    priority,
                    depth: node.depth + 1,
                    id: result.visited,
                });
                if children.len() > available {
                    break;
                }
            }
        }
        if children.len() > available {
            done.push(node);
        } else {
            pending.extend(children.drain(..));
        }
    }
    done.extend(pending);
    result.depth = done.iter().map(|n| n.depth).max().unwrap_or(0);
    result.leaves = allocate(&view, maps, seeds[0], &done);
    result
}

/// Estimate density and visibility in small screen tiles. Pilot misses only
/// change the allocation. A uniform floor protects rare deep addresses. A
/// second floor retains the natural distribution of the chaos game.
fn allocate(view: &View, maps: &[DAffine3], seed: DVec3, nodes: &[Branch]) -> Vec<Leaf> {
    if nodes.len() < 2 {
        return nodes
            .iter()
            .map(|n| Leaf {
                transform: n.transform,
                weight: 1.0,
            })
            .collect();
    }
    const PROBES: usize = 32;
    let points: Vec<_> = pilot(maps, seed).take(1024).collect();
    let scale = (6.0 * nodes.len() as f64 / (view.width * view.height))
        .sqrt()
        .min(0.125);
    let nx = (view.width * scale).ceil().clamp(1.0, 192.0) as usize;
    let ny = (view.height * scale).ceil().clamp(1.0, 192.0) as usize;
    #[derive(Clone, Copy)]
    struct Tile {
        nearest: f32,
        density: f32,
    }
    let mut tiles = vec![
        Tile {
            nearest: f32::INFINITY,
            density: 0.0
        };
        nx * ny
    ];
    let tx = 0.5 * nx as f64 / view.half_x;
    let ty = 0.5 * ny as f64 / view.half_y;
    let mut hits = Vec::with_capacity(nodes.len() * PROBES);
    let mut spans = Vec::with_capacity(nodes.len());
    let mut total_mass = 0.0;
    let mut leaves = Vec::with_capacity(nodes.len());
    let min_depth = nodes.iter().map(|n| n.depth).min().unwrap();
    for (i, n) in nodes.iter().enumerate() {
        // The geometric mean balances projected area with the natural mass
        // of an address. Cap the mass ratio used for the pilot so deep
        // copies remain competitive even alongside very shallow copies.
        let mass = (maps.len() as f64).powi(min_depth as i32 - n.depth as i32);
        let prior = (mass.max(1e-3) * n.priority).sqrt() as f32;
        total_mass += mass;
        leaves.push(Leaf {
            transform: n.transform,
            weight: mass,
        });
        let start = hits.len();
        for j in 0..PROBES {
            let p = n
                .transform
                .transform_point3(points[(i * 37 + j * 17) % points.len()]);
            if p.z < NEAR {
                continue;
            }
            let k = if view.perspective { p.z.recip() } else { 1.0 };
            let x = 0.5 * nx as f64 + tx * p.x * k;
            let y = 0.5 * ny as f64 - ty * p.y * k;
            if (0.0..nx as f64).contains(&x) && (0.0..ny as f64).contains(&y) {
                let t = y as usize * nx + x as usize;
                let tile = &mut tiles[t];
                // Only a relative depth estimate is needed after projection.
                let depth = (p.z as f32).min(f32::MAX);
                tile.nearest = tile.nearest.min(depth);
                tile.density += prior;
                hits.push((t as u32, depth));
            }
        }
        spans.push((start..hits.len(), prior));
    }

    for tile in &mut tiles {
        if tile.density > 0.0 {
            tile.density = tile.density.sqrt().recip();
        }
    }
    let mut total_score = 0.0;
    let mut scores = Vec::with_capacity(nodes.len());
    for (span, prior) in spans {
        let mut score = 0.0;
        for &(t, depth) in &hits[span] {
            let tile = tiles[t as usize];
            let behind = (depth - tile.nearest) / (0.025 * tile.nearest);
            let visibility = 0.12 + 0.88 / (1.0 + behind);
            score += visibility * tile.density;
        }
        let score = (score * prior) as f64;
        scores.push(score);
        total_score += score;
    }
    let uniform = 1.0 / nodes.len() as f64;
    for (leaf, score) in leaves.iter_mut().zip(scores) {
        let natural = leaf.weight / total_mass;
        let guided = if total_score > 0.0 {
            score / total_score
        } else {
            natural
        };
        leaf.weight = 0.05 * uniform + 0.10 * natural + 0.85 * guided;
    }
    leaves
}
