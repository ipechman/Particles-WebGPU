# Particles for Windows

A standalone Windows x64 version of [Point Cloud Fractals](../README.md). The desktop app, scene math, sampling planner and exporters use Rust. The GPU kernels use WGSL embedded in the executable. The renderer uses wgpu over DirectX 12 or Vulkan and runs offline.

## Run from a checkout

With the [Windows build tools](#build-and-verify) installed, run these commands from the repository root.

```powershell
Set-Location native
cargo build --release --locked
.\target\release\particles-studio.exe
```

The [sample scenes](Samples/) contain the camera, geometry, lighting and export settings. Drag a JSON file into the studio or pass it with `--scene`. [Global](Samples/Global.json) and [Focus](Samples/Focus.json) use the same 38× close-up to compare sampling. [Amber](Samples/Amber-4K.json) renders that surface at 4K with supersampling. [Neon](Samples/Neon-4K.json) shows shadows across a dense 20× close-up at 4K. [Spiral](Samples/Spiral.json) renders the full shape at 16K, and [Microscope](Samples/Microscope.json) opens a carpet at level 1,024.

## Start exploring

If you have the local package, open **Particles.exe**. The studio starts with a static procedural scene, two transforms, seed 6, the Gilded Lagoon palette and 32 progressive batches. The status bar shows the active GPU, render size and progress. Hover over GPU time for the pass breakdown.

1. Double-click a bright point to center it. Scroll over the area you want to explore. Use **R** to return to the fitted view.
2. Let the camera settle. **Scene → Sampling → Focus** concentrates points on visible branches. Change to **Global** to see the entire shape sampled uniformly by the chaos game.
3. Choose **Continuous** under Refinement to keep filling gaps. Use **P** to hold the result. Increase Chains for faster coverage per batch, at the cost of more work and memory per frame.
4. Select **Export image** to preview the framing. Choose a resolution, lighting budget and format. Click **Render to file…** and choose a new filename. Rendering uses a snapshot, so you can continue exploring while it runs.

| Mode | Behavior |
| --- | --- |
| Interactive | One direct-light batch, at most 1,048,576 chains and a 256³ grid. The chain count also scales down for shapes with many transforms. |
| Progressive | Refines the current view until the selected batch target or until paused. Motion reduces planning and lighting work. |
| Cinematic | Previews the export aspect ratio and geometry batch target in the viewport. The file render uses the requested output resolution, supersampling and full light budget. |

The preview and the final file can differ. The preview accumulates light as the points arrive. Offline rendering finishes geometry first and shades the completed surface.

### Controls

For procedural shapes, the **Transforms** slider snaps to **2**, **3** or **4**. To use more, click the number to the right, type up to **32** and press **Enter** or click away. Opening a saved scene preserves its count.

Click **Randomize** or press **F** to morph once from the visible shape to a new procedural seed. The transition takes about 1.2 seconds at the default speed. It follows the chosen motion curve, then stops and lets the image refine. Click again mid-transition to head toward a different shape from the current pose. Orbit, pan or zoom to take over the camera during a morph. Use **Play morph** for continuous changes.

| Input | Action |
| --- | --- |
| Left drag | Orbit, or pan in the microscope |
| Right drag, middle drag or Shift + drag | Pan |
| Wheel or pinch | Zoom about the pointer on the focus plane |
| Double-click | Pick the nearest visible particle around the pointer, center it and zoom in |
| F | Morph once to a new procedural shape |
| Space | Start continuous morphing or pause the current motion |
| P / R | Hold or resume refinement / reset the camera and exit the microscope |
| H / Esc | Hide or show panels / restore panels and dismiss help |
| F1 / F11 | Controls / fullscreen |
| Ctrl + O / Ctrl + S / Ctrl + E | Open a scene / save a scene / render to a file |

Drag a JSON file onto the open window to load it. Native scenes preserve the transform tracks, camera, sampling, style and offline render settings. The format is chosen when exporting. A web transform array, an object with a `transforms` array, or a one-shape collection imports the geometry with a fresh camera and default rendering settings. **Save web transforms** writes the visible shape only. Files are written to new names, so an existing file stays intact.

### Find more detail

- **Gaps in the surface** can improve with Focus, more batches or more chains. Under Advanced sampling, **Prioritize visible gaps** uses the preceding depth image to direct the next batch. **Reuse particle chains** advances saved points by four iterations. Turn it off to generate independent batches from the fixed points.
- **Faint relief** responds to Fine detail, Occlusion and lighting direction. A 512³ or 1024³ grid can resolve smaller shadow features. Grid resolution changes lighting, while the number of projected points controls surface coverage.
- **Grid lines in close-ups** are reduced automatically in the preview and exports. Lighting now varies smoothly across voxel boundaries, and shadow rays sample different positions within each voxel. The point positions and depth buffer stay sharp. Re-render saved scenes to apply the change to an existing export.
- **Noisy shadows** improve with more light samples. Try 16–32 for stills. Zero uses direct shading. Secondary lighting approximates a local diffuse bounce and soft directional shadows with short voxel rays.
- **Jagged edges** improve with 2× supersampling per axis. This renders four times the pixel count, so increase batches to maintain density. For a sharp geometric reference, keep the optional Kuwahara filter off.
- **Very deep zoom** works best on separated shapes. Select a 2D Sierpinski triangle, Vicsek or carpet, enable **Deep zoom microscope**, and scroll or use **Jump 100 levels**. A branch address has one zero-based map index per level. Parent moves up one level. The microscope tracks up to 1,024 digits and keeps nearby copies visible across address boundaries.

Ordinary 3D views use double-precision camera and branch math, up to 128 subdivision levels and at most 8,192 active branches. The available chain budget can lower that cap. Overlapping branches, finite precision and the near plane limit usable magnification. If the planner cannot bound a shape conservatively, it falls back to Global. A larger zoom number alone cannot guarantee additional structure.

## Command line

In the local package, run PowerShell from the folder containing `particles-cli.exe`. A source build calls this binary `particles.exe`. Both binaries can launch the studio. The console build also prints progress and benchmark data.

```powershell
.\particles-cli.exe --help
.\particles-cli.exe --backend vulkan
.\particles-cli.exe --seed 6 --count 2 --size 3840x2160 --passes 128 --rays 16 --grid 512 --output ocean.png
.\particles-cli.exe --preset carpet2d --address 0123456701234567 --theme "Amber Fern" --output carpet.png
.\particles-cli.exe --seed 2 --count 2 --size 3840x2160 --supersample --passes 256 --save-scene detail.json
.\particles-cli.exe --scene detail.json --output detail.exr
.\particles-cli.exe --scene detail.json --size 1280x720 --passes 8 --no-supersample --output proof.png
.\particles-cli.exe --benchmark --backend dx12 --cycles 40
```

The automatic backend prefers a discrete GPU and uses DirectX 12 to break ties. Try `--backend vulkan` or `--backend dx12` if a driver has problems. No browser, Node, Rust toolchain or separate shader directory is needed to run the built app.

### Limits and output

| Control | Range or effect |
| --- | --- |
| Transforms | 2–32 procedural maps. Each chain projects one point per map per batch. |
| Chains | 128–8,388,608 per batch. The maximum persistent point buffer uses 96 MiB. |
| Still render | 1–1,000,000 batches, 0–4,096 light samples per pixel. The budget counts projection attempts, including overlaps and offscreen points. |
| Image | Up to 16,384 per axis, or 8,192 with supersampling, subject to GPU buffer and texture limits. The supplied 16K example is 15,360 × 8,640. |
| PNG | 8-bit sRGB with the display curve and effects. |
| OpenEXR | Linear half-float RGBA with exposure and effects, before display roll-off. Disable bloom and Kuwahara for a cleaner grading source. |

Exports hold a full-resolution depth buffer and use bounded, overlapping bands for lighting, post-processing and transfer. The depth buffer alone uses about 506 MiB at 16K UHD. The 512³ and 1024³ grids allocate 8³ bricks on demand. A full pool falls back to coarse occupancy for excess bricks and reports a warning. Use a smaller viewport or export size if the adapter reports a storage limit.

## Build and verify

Use Rust 1.94 or newer with the Windows MSVC toolchain, Visual Studio C++ build tools and a Windows SDK. Run these commands from this directory. Only the initial dependency fetch needs network access.

```powershell
cargo build --release --locked
.\target\release\particles-studio.exe
cargo fmt --check
cargo clippy --release --locked --all-features --all-targets -- -D warnings
cargo test --release --locked
$env:PARTICLES_TEST_BACKEND = "dx12"
cargo test --release --locked --lib -- --include-ignored
$env:PARTICLES_TEST_BACKEND = "vulkan"
cargo test --release --locked --lib -- --include-ignored
```

The opt-in GPU tests require the selected adapter. For a self-closing desktop test, set `PARTICLES_SMOKE_DIR` to a new empty directory and run `cargo run --release --locked --features ui-smoke --bin particles -- --backend dx12`. The instrumented build captures eight views from its own window and checks that Randomize and F each settle on one new seed and resume refinement. Normal builds omit this feature.

- [Benchmark results and reproduction steps](BENCHMARKS.md)
- [Scene and camera settings](src/settings.rs), [view-dependent planner](src/focus.rs) and [planar microscope](src/microscope.rs)
- [GPU submission and caching](src/gpu/session.rs), [projection](shaders/points.wgsl), [lighting](shaders/light.wgsl) and [post-processing](shaders/post.wgsl)
- [Banded export](src/export.rs), [streaming encoders](src/writer.rs) and [GPU tests](src/gpu/tests.rs)
