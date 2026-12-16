# Windows rendering measurements

Measured on an NVIDIA GeForce RTX 4070 Ti SUPER with 16 GB VRAM and driver 621.40. Native builds used Rust 1.94.1, release mode and wgpu 29. Chrome 159.0.8154.60 reported a hardware NVIDIA Lovelace adapter. The browser reference is the unmodified web renderer from revision `9b9529f`. See [measurement summaries](benchmark-results.json) for median, p90, camera and per-pass data.

The performance tables below describe [the original native build](https://github.com/ipechman/Particles-WebGPU/commit/d89f7f8a06cedd342adc6515eaaa7083a23c5ccb). The [lighting comparison](#high-resolution-lighting) measures the effect of the updated shader.

## 1080p throughput

At the same projection budget the first batch took **1.79 ms on DirectX 12 and 7.41 ms in Chrome**. The ratio of browser to native GPU time was 4.14× for one batch and 4.13× for eight. The renderer combines particle generation and projection, reuses persistent buffers, resolves depth with an atomic operation and shades visible pixels. These measurements reflect the complete implementation. They cannot isolate a language change or predict displayed FPS.

| Timings in ms, median unless marked | Chrome WebGPU | DirectX 12 | Vulkan |
| --- | ---: | ---: | ---: |
| First batch, GPU | 7.41 | 1.79 | 2.15 |
| Eight batches, GPU | 38.96 | 9.44 | 10.67 |
| Orbit redraw, GPU | 4.85 | 1.76 | 1.96 |
| First batch, serial wall | 10.25 | 2.26 | 2.36 |
| Eight batches, serial wall | 58.85 | 12.13 | 12.08 |
| First batch, GPU p90 | 8.45 | 2.28 | 2.89 |
| Eight batches, GPU p90 | 42.66 | 9.97 | 11.30 |

Each column uses two warm-up cycles and 40 measured cycles. A cycle starts from the same three-map procedural shape, seed 31047, with 8,388,608 chains, **25,165,824 attempted projections per batch**, Global sampling, a 128³ grid and a 1920 × 1080 viewport. The first batch uses 23 iterations, then the chains advance four steps per batch. The camera uses a 60° vertical field of view, yaw 0.6, pitch 0.45 and web camera distance 4.5. The native reference fixture incorporates the browser's measured camera fit for this chain count.

The eight-batch interval includes visible composites on batches 1, 4 and 8. A separate redraw rotates by 0.01 radians. GPU sums cover the timed passes and omit uninstrumented copies, clears, gaps and display scheduling. Serial wall time includes planning, API work and a queue wait for each submission. The benchmark excludes startup, shader compilation, file output and the studio UI. Timestamp availability and granularity vary by adapter. Clock speeds and concurrent work can change these results.

The native benchmark disables stochastic light samples. The two implementations use different occupancy filters, lighting and compositing. WebGPU includes the app's canvas pass, while native writes a texture. The occupied pixel counts were **78,385 versus 78,377** on the first batch and **81,274 versus 81,271** after eight for Chrome and DirectX 12. Similar coverage checks framing and sample density. It does not establish identical colors, depths or pixel positions.

## How much extra detail is visible?

### Comparing both Focus implementations

The same seed at web distance 0.39 uses 1,048,576 chains, 3,145,728 attempted projections per batch, 21 initial iterations and a 128³ grid. Both samplers use the same frozen shape, camera and batch indices 0 through 7. The browser harness waits until Focus finishes planning. It verifies the full vertex budget and counts pre-bloom foreground pixels. Native counts pixels with a recorded depth.

| Sampler | After one batch | After eight |
| --- | ---: | ---: |
| Chrome Global | 806,797 | 1,777,228 |
| DirectX 12 Global | 806,837 | 1,777,223 |
| Chrome Focus, 1,024 branches | 1,090,711 | 1,899,919 |
| DirectX 12 Focus, 1,024 branches | 1,231,690 | 1,970,958 |
| DirectX 12 Focus, default 2,048 branches | 1,203,326 | 1,945,822 |
| DirectX 12 Focus, 2,048 branches without GPU feedback | 1,203,326 | 1,840,920 |

At the matched 1,024-branch cap, native Focus filled **12.9% more pixels in the first batch and 3.7% more after eight** than browser Focus. The native default gained 10.3% and 2.4% respectively. Larger branch budgets can dilute the work spent on each branch. The 2,048 default gave slightly better aggregate coverage across seven native test views, even though 1,024 worked better here.

### Comparing the two native samplers at 38× zoom

The local package includes a draggable comparison and both source scenes. A point was picked at pixel (500, 168) in a fitted 1152 × 648 preview of procedural seed 2, then the camera zoom was set to 38. Each 1920 × 1080 render uses two transforms, a 256³ grid, 1,048,576 chains and eight batches. This projects 16,777,216 points in either mode.

| DirectX 12 sampler | After one batch | After eight | Screen covered | Eight-batch GPU | Serial wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 240,031 | 980,328 | 47.3% | 1.13 ms | 2.40 ms |
| Focus | 1,106,930 | 1,926,588 | 92.9% | 2.08 ms | 5.13 ms |

This comparison isolates sampling in the native renderer. Focus spent more planning and GPU time and recovered more of the surface with the same number of attempts. The timings are 12-cycle benchmark medians with direct lighting. The comparison PNGs use four light samples per pixel after projection. The geometry is independent of those light samples. Coverage measures holes in the projection, and still depends on the scene, magnification and amount of genuine empty space.

## Offline and precision checks

| Scene | Output and settings | Attempted projections | Export time |
| --- | --- | ---: | ---: |
| Spiral | 15,360 × 8,640 PNG, 640 batches, 1024³, 16 light samples | 10,737,418,240 | 7.708 s |
| Amber detail | 3840 × 2160 PNG, 2× per axis, 512 batches, 1024³, 32 light samples | 8,589,934,592 | 4.480 s |
| Carpet at address length 1,024 | 1920 × 1080 PNG, 16 batches, 512³, 8 light samples | 134,217,728 | 0.137 s |

Single DirectX 12 exports include planning, rendering, readback, encoding and file completion, after GPU initialization. The Spiral render allocated 101,523 fine bricks. The Amber render allocated 393,690. Neither exhausted the pool. A supersampled linear half-float OpenEXR was also exported on Vulkan and decoded independently.

The hardware tests cover picking, increasing density, retaining nearer surfaces, fallback when bounds cannot be proved, sparse occupancy, cancellation and equality between banded and full-frame HDR output. They also check a 10-billion× corner of a triangle with ordinary Focus and compare an isolated copy of the carpet at address lengths 8 and 1,024. The microscope uses arbitrary-precision integers for the three planar preset families. This result does not extend to arbitrary procedural 3D transforms.

## Reproduce on Windows

From the repository root with Node 22.7 or newer, Chrome, Rust and the Windows build tools installed, run each measurement separately. Use a hardware adapter with timestamp queries for the timing comparison. The browser script serves local files through Playwright request handling.

```powershell
npm.cmd ci
npm.cmd test
node tests/benchmark-web.mjs 8388608 40
node tests/benchmark-web.mjs --coverage
Set-Location native
cargo build --release --locked
$p = ".\target\release\particles.exe"
& $p --benchmark --backend dx12 --cycles 40
& $p --benchmark --backend vulkan --cycles 40
$close = @("--benchmark", "--backend", "dx12", "--web-distance", "0.39", "--chains", "1048576", "--cycles", "12")
& $p @close
& $p @close --focus --leaves 1024
& $p @close --focus
& $p @close --focus --no-feedback
$env:PARTICLES_TEST_BACKEND = "dx12"
cargo test --release --locked --lib focus_coverage_across_views -- --ignored --nocapture
```

From the same `native` directory, use the [saved scenes](Samples/) to compare the two samplers at the exact same 38× surface target. Choose a new name for each export. In the local package, set `$p = ".\particles-cli.exe"` instead.

```powershell
& $p --scene .\Samples\Global.json --benchmark --backend dx12 --cycles 12
& $p --scene .\Samples\Focus.json --benchmark --backend dx12 --cycles 12
& $p --scene .\Samples\Spiral.json --output spiral-copy.png
& $p --scene .\Samples\Amber-4K.json --output detail-copy.png
```

The [browser harness](../tests/benchmark-web.mjs), [native harness](src/benchmark.rs) and [GPU regression tests](src/gpu/tests.rs) contain the exact fixtures.

## High-resolution lighting

The earlier lighting could jump when a sample crossed a voxel face, even with the whole image rendered in one band. The updated filter weights fall smoothly to zero at their support boundary. The lighting pass estimates directions relative to the continuous sample position and spreads shadow-ray origins across the voxel. These changes leave geometry sampling, depth and the export resolution alone.

The following DirectX 12 comparisons hold the scene, camera, sampling budget and export settings fixed between revision `d89f7f8` and the updated renderer. For each 3840 × 2160 PNG, take the mean 8-bit RGB vector of each column and row. The vertical seam score is the Euclidean distance between the means of columns 1919 and 1920, counting from zero. The horizontal score uses rows 1079 and 1080. A smaller step means less contrast across that particular line. Real scene edges also influence the measurement.

| Scene | Center seam | Before | Updated | Reduction |
| --- | --- | ---: | ---: | ---: |
| [Neon](Samples/Neon-4K.json), 20×, 256³ grid | Vertical | 6.763 | 0.331 | 95.1% |
| Neon | Horizontal | 6.827 | 0.356 | 94.8% |
| [Amber](Samples/Amber-4K.json), 38×, 1024³ grid | Vertical | 4.988 | 0.369 | 92.6% |
| Amber | Horizontal | 14.649 | 0.287 | 98.0% |

Run the two builds against the same JSON files from this checkout. Change the output filenames for each run.

```powershell
& $p --backend dx12 --scene .\Samples\Neon-4K.json --output neon-updated.png
& $p --backend dx12 --scene .\Samples\Amber-4K.json --output amber-updated.png
```

The GPU tests check a flat field, an occlusion-only close-up and a shadowed close-up in linear color before display conversion. They also compare full-frame and banded lighting to catch seams at export boundaries.
