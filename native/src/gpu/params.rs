use crate::{focus, settings::*};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::DAffine3;

type Row = [f32; 4];
type Affine = [Row; 3];

fn affine(m: DAffine3) -> Affine {
    let a = m.matrix3.transpose();
    [
        a.x_axis.extend(m.translation.x),
        a.y_axis.extend(m.translation.y),
        a.z_axis.extend(m.translation.z),
    ]
    .map(|r| r.as_vec4().to_array())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Params {
    pub width: u32,
    pub height: u32,
    pub start: u32,
    pub rows: u32,
    pub chains: u32,
    pub count: u32,
    pub groups_x: u32,
    pub hops: u32,
    pub batch_lo: u32,
    pub batch_hi: u32,
    pub advance: u32,
    pub leaves: u32,
    pub grid: u32,
    pub write_grid: u32,
    pub adapt: u32,
    pub perspective: u32,
    pub light_index: u32,
    pub rays: u32,
    kuwahara: u32,
    pub filmic: u32,
    focal: f32,
    cell_scale: f32,
    exposure: f32,
    bloom: f32,
    ambient: f32,
    falloff: f32,
    detail: f32,
    key: f32,
    bounce: f32,
    light_x: f32,
    light_y: f32,
    light_z: f32,
    background: Row,
    volumes: Row,
    stops: [Row; 6],
    seeds: [Row; 32],
    maps: [Affine; 32],
    children: [Affine; 32],
}

impl Params {
    pub fn new(job: &Job, size: [u32; 2], maps: &[DAffine3], plan: &focus::Plan) -> Self {
        let sampling = &job.sampling;
        let grid = sampling.grid;
        let [width, height] = size;
        // Anchor the volume at the current orbit target. As the camera
        // moves in, its world-space voxel size shrinks with the view.
        let extent = if job.camera.lens.is_some() {
            2.4
        } else {
            (3.2 / job.camera.distance()).min(2.6)
        };
        // At high zoom the local volume only covers a small slice of
        // the shape. A larger, lower resolution cascade shades distant
        // surfaces instead of treating every out-of-bounds point as sky.
        let broad = if job.camera.lens.is_some() {
            extent
        } else {
            ((3.2 + 2. * job.camera.target.length()) / job.camera.distance()).max(extent)
        };
        // When one 128^3 grid already covers the whole scene, avoid
        // constructing and sampling an almost identical second grid.
        let (extent, wide) = if grid == 128 && broad <= 2.6 {
            (broad, 0.)
        } else {
            (extent, 128. / broad)
        };
        let mut p = Self {
            volumes: [wide as f32, 0., 0., 0.],
            width,
            height,
            chains: sampling.chains,
            count: maps.len() as u32,
            groups_x: sampling.groups().min(32768),
            leaves: plan.leaves.len() as u32,
            grid,
            perspective: job.camera.perspective as u32,
            focal: height as f32 / (2. * TAN as f32),
            cell_scale: grid as f32 / extent as f32,
            ..Self::zeroed()
        };
        for (i, (m, point)) in maps.iter().zip(focus::fixed_points(maps)).enumerate() {
            p.maps[i] = affine(*m);
            p.seeds[i] = point.extend(1.).as_vec4().to_array();
            if plan.leaves.len() == 1 {
                p.children[i] = affine(plan.leaves[0].transform * *m);
            }
        }
        p.style(&job.style);
        p
    }

    pub fn style(&mut self, s: &Style) {
        self.kuwahara = if s.kuwahara { s.brush } else { 0 };
        self.filmic = s.filmic as u32;
        self.exposure = s.exposure;
        self.bloom = s.bloom;
        self.ambient = s.ambient;
        self.falloff = s.falloff;
        self.detail = s.detail;
        self.key = s.key;
        self.bounce = s.bounce;
        let (y, x) = s.azimuth.to_radians().sin_cos();
        self.light_x = x * 0.8;
        self.light_y = y * 0.8;
        self.light_z = -0.6;
        let rgb = |[r, g, b]: [u8; 3], w| [r as f32 / 255., g as f32 / 255., b as f32 / 255., w];
        self.background = rgb(s.palette.background, 1.);
        self.volumes[1] = s.sharpness;
        self.stops = std::array::from_fn(|i| rgb(s.palette.colors[i], s.palette.stops[i]));
    }
}

/// A compact table per 32-chain run, not a draw call per prefix. Cumulative
/// rounding reserves at least one group for every surviving branch.
pub(super) fn pack(plan: &focus::Plan, groups: u32) -> Result<(Vec<Affine>, Vec<u32>)> {
    let count = plan.leaves.len() as u32;
    ensure!(
        count <= groups && count <= MAX_LEAVES as u32,
        "Too many branches for the work budget"
    );
    // A single branch is already folded into the uniform child transforms.
    // Skip the CPU schedule and its upload (up to 1 MiB per camera change).
    if count <= 1 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut frames = Vec::with_capacity(count as usize);
    let mut schedule = Vec::with_capacity(groups as usize);
    let mut sum = 0.;
    for (id, l) in plan.leaves.iter().enumerate() {
        let transform = affine(l.transform);
        ensure!(
            transform.iter().flatten().all(|x| x.is_finite()),
            "Branch outside local coordinate range"
        );
        frames.push(transform);
        sum += l.weight;
        let end = if id + 1 == plan.leaves.len() {
            groups
        } else {
            id as u32 + 1 + ((groups - count) as f64 * sum.clamp(0., 1.)).floor() as u32
        };
        schedule.resize(end as usize, id as u32);
    }
    Ok((frames, schedule))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allocation_has_exact_size_and_covers_even_tiny_leaves() {
        let p = focus::Plan {
            leaves: [1e-25, 0.72, 0.28]
                .map(|weight| focus::Leaf {
                    transform: DAffine3::IDENTITY,
                    weight,
                })
                .to_vec(),
            visited: 4,
            depth: 1,
            certified: true,
        };
        for g in [3, 4, 100, 65536] {
            let (_, ids) = pack(&p, g).unwrap();
            assert_eq!(ids.len(), g as usize);
            assert!((0..3).all(|i| ids.contains(&i)));
        }
    }
    #[test]
    fn one_grid_and_no_schedule_for_full_scene() {
        let mut job = crate::benchmark::reference(4.5, MAX_CHAINS);
        let maps = job.scene.maps();
        let size = [1920, 1080];
        let plan = job.camera.build_plan(&maps, size, 128, false).unwrap();
        let (frames, schedule) = pack(&plan, MAX_CHAINS / RUN).unwrap();
        assert!(frames.is_empty() && schedule.is_empty());
        assert_eq!(Params::new(&job, size, &maps, &plan).volumes[0], 0.);
        job.camera.zoom = 16.;
        let near = job.camera.build_plan(&maps, size, 128, false).unwrap();
        assert!(Params::new(&job, size, &maps, &near).volumes[0] > 0.);
    }

    #[test]
    fn gpu_layout() {
        assert_eq!(size_of::<Params>(), 16 * (10 + 6 + 32 + 32 * 6));
    }
}
