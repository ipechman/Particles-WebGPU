//! Opt-in, headless end-to-end checks. Compare geometric masks instead of
//! exact RGB goldens across vendors. Run with `cargo test --release -- --ignored`.
//! Set PARTICLES_TEST_BACKEND to vulkan or dx12 to force a particular driver.
use super::{Backend, Band, Gpu, Session, Size};
use crate::{
    scene::{Preset, Scene},
    settings::{Job, Lens, MAX_ADDRESS},
};
use anyhow::Result;
use glam::{DVec2, DVec3};
use std::sync::OnceLock;

// Exercise a partially occupied final workgroup, 8x8 lighting tile, and
// a readback row whose useful bytes are not divisible by 256.
const W: u32 = 211;
const H: u32 = 149;
type Pixel = [f32; 4];

fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let backend = match std::env::var("PARTICLES_TEST_BACKEND").as_deref() {
            Ok("dx12") => Backend::Dx12,
            Ok("vulkan") => Backend::Vulkan,
            Ok("auto") | Err(_) => Backend::Auto,
            Ok(other) => panic!("Unsupported test backend {other}"),
        };
        let g = Gpu::headless(backend).expect("GPU test requires an adapter");
        eprintln!("Testing {}", g.name);
        g
    })
}

fn job(preset: Preset) -> Job {
    let mut j = Job::new(preset, 3, 31047);
    j.sampling.chains = 32_789;
    j.style.bloom = 0.0;
    j.style.kuwahara = false;
    j.style.palette.background = [0; 3];
    j
}

fn session(j: &Job, rows: u32) -> Result<Session> {
    let mut s = Session::new(gpu(), Size::export([W, H], rows, &j.sampling))?;
    s.configure(j)?;
    Ok(s)
}

fn occupied(p: &Pixel) -> bool {
    p[..3].iter().any(|&c| c > 0.0)
}

// With black background, no post filters and a nonblack shadow color,
// every hit and only a hit must result in a lit pixel.
fn image(s: &Session) -> Result<Vec<Pixel>> {
    let pixels = s.pixels(0, H)?;
    assert_eq!(pixels.len(), (W * H) as usize);
    assert!(
        pixels
            .iter()
            .all(|p| p[3] == 1.0 && p.iter().all(|c| c.is_finite() && *c >= 0.0))
    );
    assert_eq!(
        pixels.iter().filter(|p| occupied(p)).count() as u64,
        s.coverage()?
    );
    Ok(pixels)
}

fn same_mask(a: &[Pixel], b: &[Pixel]) -> bool {
    a.iter().map(occupied).eq(b.iter().map(occupied))
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn presets_keep_hits_and_nearest_depth_during_refinement() -> Result<()> {
    for preset in Preset::ALL {
        let mut s = session(&job(preset), H)?;
        let shade = Some(Band::preview(H, 1));
        s.run(true, shade)?;
        let first = image(&s)?;
        let hits = s.coverage()?;
        assert!(
            (500..u64::from(W * H)).contains(&hits),
            "{preset:?}: {hits}"
        );
        let middle = first
            .iter()
            .enumerate()
            .filter(|(_, p)| occupied(p))
            .nth(hits as usize / 2)
            .unwrap()
            .0 as u32;
        let (x, y) = (middle % W, middle / W);
        let (px, py, z) = s.pick(x, y)?.unwrap();
        assert_eq!((x, y), (px, py));
        assert!(z.is_finite() && z >= 0.004);
        s.run(true, None)?;
        s.run(true, shade)?;
        let last = image(&s)?;
        assert!(
            first
                .iter()
                .zip(&last)
                .all(|(a, b)| !occupied(a) || occupied(b)),
            "{preset:?} lost a hit"
        );
        let (px, py, refined) = s.pick(x, y)?.unwrap();
        assert_eq!((x, y), (px, py));
        assert!(refined > 0.0 && refined <= z);
        s.restart();
        s.run(true, shade)?;
        assert!(same_mask(&first, &image(&s)?), "restart changed {preset:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn relighting_preserves_geometry_and_moving_offscreen_clears_it() -> Result<()> {
    let mut j = job(Preset::Triangle2d);
    let mut s = session(&j, H)?;
    let shade = Some(Band::preview(H, 2));
    s.run(true, shade)?;
    let initial = image(&s)?;
    assert!(!s.configure(&j)?);
    assert_eq!((s.batches, s.light_samples), (1, 2));
    j.style.exposure *= 0.25;
    assert!(s.configure(&j)?);
    assert_eq!(s.batches, 1);
    s.run(false, shade)?;
    let relit = image(&s)?;
    assert!(same_mask(&initial, &relit));
    assert!(initial.iter().zip(&relit).any(|(a, b)| a[0] > b[0]));
    let home = j.camera.clone();
    j.camera.target.x += 30.0;
    s.configure(&j)?;
    assert_eq!((s.batches, s.light_samples), (0, 0));
    assert!(s.plan.certified && s.plan.leaves.is_empty());
    s.run(true, shade)?;
    assert!(image(&s)?.iter().all(|p| !occupied(p)));
    assert!(s.pick(0, 0)?.is_none());
    j.camera = home;
    s.configure(&j)?;
    s.run(true, shade)?;
    assert!(same_mask(&initial, &image(&s)?));
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn sparse_and_dense_lighting_resolve_the_same_geometry() -> Result<()> {
    let mut j = job(Preset::Procedural);
    let mut reference = None;
    for grid in [128, 256, 512, 1024] {
        j.sampling.grid = grid;
        let mut s = session(&j, H)?;
        s.run(true, None)?;
        s.run(true, Some(Band::preview(H, 2)))?;
        let (bricks, capacity) = s.bricks()?;
        if grid > 256 {
            assert!(bricks > 0 && bricks < capacity);
        } else {
            assert_eq!((bricks, capacity), (0, 0));
        }
        let current = image(&s)?;
        let first = reference.get_or_insert_with(|| current.clone());
        assert!(
            same_mask(first, &current),
            "geometry changed at grid {grid}"
        );
        if grid > 128 {
            assert!(
                first
                    .iter()
                    .zip(current)
                    .any(|(a, b)| (a[0] - b[0]).abs() > 0.01)
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn extreme_zoom_keeps_visible_branches_and_resolves_repeatable_detail() -> Result<()> {
    let mut triangle = job(Preset::Triangle2d);
    triangle.camera.zoom = 1e10;
    triangle.camera.target = DVec3::new(-1., -0.86, 0.);
    let mut s = session(&triangle, H)?;
    s.run(true, Some(Band::preview(H, 0)))?;
    assert!(s.plan.certified && s.plan.depth > 30);
    assert!(s.coverage()? > 200);
    triangle.sampling.focus = false;
    s.configure(&triangle)?;
    s.run(true, None)?;
    assert!(
        s.coverage()? < 10,
        "global scatter cannot resolve this corner"
    );

    // The selected copy and its nearby siblings must be identical even
    // after the address scale underflows double precision altogether.
    let mut carpet = job(Preset::Carpet2d);
    let mut shallow = None;
    for depth in [8, MAX_ADDRESS] {
        carpet.camera.lens = Some(Lens {
            address: vec![0; depth],
            offset: DVec2::ZERO,
        });
        let mut s = session(&carpet, H)?;
        assert!(s.plan.certified && s.plan.depth >= depth);
        s.run(true, Some(Band::preview(H, 0)))?;
        let pixels = image(&s)?;
        assert!(s.coverage()? > 5000);
        assert!(
            s.pick(W / 2, H / 2)?.is_none(),
            "central carpet hole filled"
        );
        assert!(same_mask(
            shallow.get_or_insert_with(|| pixels.clone()),
            &pixels
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn uncertified_bounds_fall_back_to_the_full_cloud() -> Result<()> {
    let mut j = job(Preset::Procedural);
    // Both maps decay under repetition. The shear has operator norm > 1,
    // so a global fallback is required instead of uncertain clipping.
    j.scene = Scene::from_web(
        r#"[
        {"scale":[0.65,0.65,0.65],"translate":[-0.55,-0.2,0.1],"shearX":[0,1.4,0]},
        {"scale":[0.65,0.65,0.65],"translate":[0.4,0.4,-0.3]}
    ]"#,
    )?;
    let mut s = session(&j, H)?;
    assert!(!s.plan.certified && s.plan.leaves.len() == 1);
    let shade = Some(Band::preview(H, 0));
    s.run(true, shade)?;
    let fallback = image(&s)?;
    assert!(s.coverage()? > 100);
    j.sampling.focus = false;
    let mut global = session(&j, H)?;
    global.run(true, shade)?;
    assert!(same_mask(&fallback, &image(&global)?));
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn overlapping_hdr_strips_match_a_single_frame() -> Result<()> {
    let mut j = job(Preset::Procedural);
    j.style.bloom = 0.7;
    j.style.kuwahara = true;
    j.style.brush = 28;
    j.style.exposure = 5.0;
    let render = |stride: u32| -> Result<Vec<Pixel>> {
        let halo = crate::export::HALO;
        let mut s = session(&j, (stride + 2 * halo).min(H))?;
        s.run(true, None)?;
        let mut pixels = vec![];
        for y in (0..H).step_by(stride as usize) {
            let start = y.saturating_sub(halo);
            let end = (y + stride + halo).min(H);
            for rays in [2, 1] {
                s.run(
                    false,
                    Some(Band {
                        start,
                        rows: end - start,
                        rays,
                        hdr: true,
                    }),
                )?;
            }
            pixels.extend(s.pixels(y - start, stride.min(H - y))?);
        }
        Ok(pixels)
    };
    let full = render(H)?;
    let strips = render(43)?;
    assert_eq!(strips.len(), full.len());
    assert!(full.iter().any(|p| p[0] > 1.0), "HDR values were clamped");
    for (i, (a, b)) in full.iter().zip(strips).enumerate() {
        assert_eq!(
            *a,
            b,
            "strip mismatch at ({},{})",
            i % W as usize,
            i / W as usize
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn independent_and_continued_chains_share_only_the_initial_batch() -> Result<()> {
    let render = |reuse| -> Result<_> {
        let mut j = job(Preset::Procedural);
        j.sampling.chains = 2_049;
        j.sampling.reuse = reuse;
        let mut s = session(&j, H)?;
        let shade = Some(Band::preview(H, 0));
        s.run(true, shade)?;
        let first = image(&s)?;
        let hits = s.coverage()?;
        s.run(true, shade)?;
        assert!(
            s.coverage()? > hits + 100,
            "no useful refinement, reuse={reuse}"
        );
        Ok((first, image(&s)?))
    };
    let (a, b) = render(true)?;
    let (c, d) = render(false)?;
    assert!(same_mask(&a, &c));
    assert!(!same_mask(&b, &d));
    Ok(())
}

/// Keep the sample budget and camera identical within each pair. Thin
/// separated copies, an overlapping attractor, and deep views exercise
/// different failure modes of screen-space allocation.
#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn focus_coverage_across_views() -> Result<()> {
    let mut cases = vec![("web_close", crate::benchmark::reference(0.39, 1 << 20))];
    for (label, count, seed, zoom) in [
        ("overlap", 3, 31047, 5.),
        ("near", 3, 31047, 2.),
        ("filaments", 2, 6, 1.5),
        ("eight", 8, 89213, 5.),
        ("curl", 2, 2, 2.8),
        ("dense", 5, 4, 3.),
    ] {
        let mut job = Job::new(Preset::Procedural, count, seed);
        job.camera.target = DVec3::ZERO;
        job.camera.zoom = zoom;
        cases.push((label, job));
    }
    let mut sum = [[0u64; 2]; 3];
    for (name, mut j) in cases {
        let mut results = [[0u64; 2]; 3];
        for mode in 0..3 {
            j.sampling.focus = mode > 0;
            j.sampling.adaptive = mode == 2;
            let mut s = Session::new(gpu(), Size::export([1920, 1080], 1, &j.sampling))?;
            s.configure(&j)?;
            assert!(!s.plan.leaves.is_empty());
            s.run(true, None)?;
            results[mode][0] = s.coverage()?;
            for _ in 1..8 {
                s.run(true, None)?;
            }
            results[mode][1] = s.coverage()?;
            for n in 0..2 {
                sum[mode][n] += results[mode][n];
            }
        }
        eprintln!(
            "{name:12} global {:?} focus {:?} feedback {:?}",
            results[0], results[1], results[2]
        );
        assert_eq!(results[1][0], results[2][0]);
        if name == "web_close" {
            assert!(results[2][0] > results[0][0]);
            assert!(results[2][1] > results[0][1]);
        }
    }
    eprintln!("total {sum:?}");
    assert!(sum[2][0] > sum[0][0]);
    assert!(sum[2][1] > sum[1][1]);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn cancelled_export_leaves_no_partial_files() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let j = job(Preset::Procedural);
    for (ext, stage) in [
        ("png", "Projecting"),
        ("exr", "Lighting"),
        ("png", "Finishing"),
    ] {
        let path = dir.path().join(format!("cancel.{ext}"));
        let render = crate::export::Export {
            size: [211, 113],
            passes: 4,
            rays: 10,
            supersample: true,
        };
        let result = render.run(gpu(), &j, &path, |p, label| {
            anyhow::ensure!(label != stage || p < 0.1, "cancel requested");
            Ok(())
        });
        assert_eq!(result.err().unwrap().to_string(), "cancel requested");
        assert_eq!(std::fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn zooming_to_a_picked_surface_keeps_resolving_3d_structure() -> Result<()> {
    // Reproduce the 3D sample from a pixel in the fitted preview. The
    // nearest hit can differ by a few ulps across graphics backends.
    let mut j = Job::new(Preset::Procedural, 2, 2);
    let mut s = Session::new(gpu(), Size::export([1152, 648], 1, &j.sampling))?;
    s.configure(&j)?;
    for _ in 0..16 {
        s.run(true, None)?;
    }
    let (ix, iy, z) = s.pick(500, 168)?.expect("visible surface");
    let cursor = DVec2::new(ix as f64 + 0.5 - 576., 324. - iy as f64 - 0.5) / 648.;
    let maps = j.scene.maps();
    let eye = j.camera.transform(&maps);
    let raw = eye
        .inverse()
        .transform_point3((cursor * (2. * crate::settings::TAN * z)).extend(z));
    j.camera.pick(cursor, z);
    j.camera.zoom = 38.;
    assert!(
        j.camera
            .transform(&maps)
            .transform_point3(raw)
            .distance(DVec3::Z)
            < 1e-10
    );
    let mut counts = [0; 2];
    for (i, focus) in [false, true].into_iter().enumerate() {
        j.sampling.focus = focus;
        s.configure(&j)?;
        s.restart();
        for _ in 0..8 {
            s.run(true, None)?;
        }
        counts[i] = s.coverage()?;
        if focus {
            assert!(s.plan.certified && s.plan.depth > 12);
        }
    }
    eprintln!("3D after picking at 38x, global and focused {counts:?}");
    assert!(counts[1] > counts[0]);
    Ok(())
}

/// A flat depth field and constant occupancy have no preferred horizontal
/// direction. Moving the 27-tap stencil must not make light or dark tiles.
#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn uniform_occupancy_has_no_grid_pattern() -> Result<()> {
    let mut j = job(Preset::Triangle2d);
    j.sampling.grid = 128;
    j.style.ambient = 0.;
    j.style.detail = 0.;
    j.style.bounce = 0.;
    j.style.azimuth = 0.;
    let mut s = session(&j, H)?;
    s.run(true, None)?;
    let depth = vec![!1.0f32.to_bits(); (W * H) as usize];
    let occupied = vec![u32::MAX; (s.buf.bits.size() / 4) as usize];
    gpu()
        .queue
        .write_buffer(&s.buf.depth, 0, bytemuck::cast_slice(&depth));
    gpu()
        .queue
        .write_buffer(&s.buf.bits, 0, bytemuck::cast_slice(&occupied));
    s.run(false, Some(Band::preview(H, 0)))?;
    let pixels = s.pixels(0, H)?;
    let center = pixels[((H / 2) * W + W / 2) as usize][0];
    assert!(center > 0.05);
    for y in H / 2 - 32..H / 2 + 32 {
        for x in W / 2 - 32..W / 2 + 32 {
            let value = pixels[(y * W + x) as usize][0];
            assert!(
                (value - center).abs() < 0.002,
                "({x},{y}) {value} vs {center}"
            );
        }
    }
    Ok(())
}

/// Zooming into this procedural shape places a coarse voxel boundary
/// directly between the two halves of the image. Compare adjacent columns
/// across it with ray lighting and screen-space detail disabled.
#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn closeup_occlusion_is_continuous_across_the_view_center() -> Result<()> {
    const WIDTH: u32 = 256;
    const HEIGHT: u32 = 224;
    let mut j = Job::new(Preset::Procedural, 8, 89213);
    j.camera.target = DVec3::ZERO;
    j.camera.zoom = 12.;
    j.sampling.grid = 128;
    j.style.palette = crate::settings::PALETTES[4].1;
    j.style.key = 0.;
    j.style.bounce = 0.;
    j.style.bloom = 0.;
    j.style.detail = 0.;
    let mut s = Session::new(gpu(), Size::export([WIDTH, HEIGHT], HEIGHT, &j.sampling))?;
    s.configure(&j)?;
    s.run(true, None)?;
    s.run(true, Some(Band::preview(HEIGHT, 0)))?;
    assert!(s.coverage()? > u64::from(WIDTH * HEIGHT / 2));
    let image = s.pixels(0, HEIGHT)?;
    let mean = |x| {
        (0..HEIGHT)
            .map(|y| image[(y * WIDTH + x) as usize][0])
            .sum::<f32>()
            / HEIGHT as f32
    };
    let (a, b) = (mean(WIDTH / 2 - 1), mean(WIDTH / 2));
    eprintln!("Center columns in close-up {a:.6} and {b:.6}");
    assert!((a - b).abs() < 0.008, "Coarse grid seam {a:.5} vs {b:.5}");
    Ok(())
}

/// Match the dark, high-zoom render with both cascades and soft shadows.
/// A coherent step across a whole row or column survives averaging, while
/// stochastic noise mostly cancels. Measure the line means in linear RGB.
#[test]
#[ignore = "requires a Vulkan or DirectX 12 adapter"]
fn closeup_shadow_rays_do_not_reintroduce_center_seams() -> Result<()> {
    const WIDTH: u32 = 1000;
    const HEIGHT: u32 = 866;
    let mut j = Job::new(Preset::Procedural, 8, 89213);
    j.camera.target = DVec3::ZERO;
    j.camera.zoom = 20.;
    j.style.palette = crate::settings::PALETTES[4].1;
    let mut s = Session::new(gpu(), Size::export([WIDTH, HEIGHT], HEIGHT, &j.sampling))?;
    s.configure(&j)?;
    for _ in 0..48 {
        s.run(true, None)?;
    }
    s.run(false, Some(Band::preview(HEIGHT, 8)))?;
    let image = s.pixels(0, HEIGHT)?;
    let rgb = |x: u32, y: u32| glam::Vec3::from_slice(&image[(y * WIDTH + x) as usize]);
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    let dx = (0..HEIGHT)
        .map(|y| rgb(cx, y) - rgb(cx - 1, y))
        .sum::<glam::Vec3>()
        / HEIGHT as f32;
    let dy = (0..WIDTH)
        .map(|x| rgb(x, cy) - rgb(x, cy - 1))
        .sum::<glam::Vec3>()
        / WIDTH as f32;
    eprintln!(
        "Center line differences {:.6}, {:.6}",
        dx.length(),
        dy.length()
    );
    assert!(dx.length() < 0.008 && dy.length() < 0.008);
    assert!(image.iter().any(|p| p[0] > 0.2), "No lit surfaces");
    Ok(())
}
