// npm ci, then node tests/benchmark-web.mjs [particles] [cycles] [eight-pass.png]
// Uses installed Chrome by default. Set BENCH_CHANNEL=chromium to use Playwright's Chromium.
// Set BENCH_DISTANCE for close-ups. Default 4.5 matches the website's initial camera.
// Each cycle replays exactly the same shape, runs 8 batches, then orbits the frozen cloud.
// node tests/benchmark-web.mjs --coverage [particles] [png-prefix] compares Global and
// Focus at matching batch seeds, defaulting to 1,048,576 chains and distance 0.39.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright";
import { qualityFixtures } from "./helpers/sampling.mjs";

const compare = process.argv[2] === "--coverage";
const particles = compare ? Number(process.argv[3] ?? 1048576) : Number(process.argv[2] ?? 8388608);
const cycles = compare ? 1 : Number(process.argv[3] ?? 12);
const distance = Number(process.env.BENCH_DISTANCE ?? (compare ? 0.39 : 4.5));
assert.ok(Number.isInteger(particles) && particles >= 64 && particles <= 100000000);
assert.ok(Number.isInteger(cycles) && cycles > 0 && cycles <= 1000);
assert.ok(distance >= 0.00001 && distance <= 60);
const fixture = qualityFixtures.find(f => f.name === "procedural-3");
const viewport = { width: 1920, height: 1080 };
const channel = process.env.BENCH_CHANNEL || "chrome";
const browser = await chromium.launch({ channel, headless: true, args: ["--enable-gpu"] });

function stats(values) {
  assert.ok(values.length && values.every(v => Number.isFinite(v) && v >= 0));
  const a = values.toSorted((x, y) => x - y);
  const mid = Math.floor(a.length / 2);
  return {
    median: (a[mid] + a[Math.floor((a.length - 1) / 2)]) / 2,
    p90: a[Math.ceil(a.length * 0.9) - 1],
  };
}

try {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  // Serve only the engine and shaders, without starting the website's animation loop.
  await page.route("**/*", async route => {
    const { pathname } = new URL(route.request().url());
    if (pathname === "/") return route.fulfill({ contentType: "text/html",
      body: '<!doctype html><style>body{margin:0}canvas{display:block;width:100vw;height:100vh}</style><canvas></canvas>' });
    if (!/^\/(js|shaders)\/[\w-]+\.(js|wgsl)$/.test(pathname)) return route.fulfill({ status: 204 });
    const body = await readFile(new URL(`../web${pathname}`, import.meta.url));
    return route.fulfill({ body, contentType: pathname.endsWith(".js") ? "text/javascript" : "text/plain" });
  });
  await page.goto("http://127.0.0.1/");
  const run = sampler => page.evaluate(async ({ instructions, particles, cycles, distance, sampler }) => {
    const { Engine } = await import("/js/engine.js");
    const { Blender } = await import("/js/blender.js");
    const { OrbitCamera } = await import("/js/camera.js");
    const canvas = document.querySelector("canvas");
    const engine = new Engine(canvas);
    engine.profilingEnabled = !sampler;
    engine.particlesPerBatch = particles;
    // During Focus preparation hold at one pass. Otherwise the fallback Global
    // frames could advance the chains while waiting for readback and planning.
    engine.refinementPasses = sampler ? 1 : 8;
    if (sampler) engine.samplingMode = sampler;
    await engine.init();
    const { device, profiler } = engine;
    device.addEventListener("uncapturederror", event => console.error(event.error.message));
    const { vendor, architecture, device: id, description, isFallbackAdapter } = device.adapterInfo;
    const adapter = { vendor, architecture, id, description, isFallbackAdapter };
    if (isFallbackAdapter || (!sampler && !profiler.enabled) || engine.particlesPerBatch !== particles) {
      throw new Error(`Required hardware, timestamps or storage unavailable: ${JSON.stringify(adapter)}`);
    }
    profiler.sampleEvery = 1;
    const blender = new Blender();
    blender.loadShape(instructions);
    const camera = new OrbitCamera(canvas);
    camera.distance = distance;
    const yaw = camera.yaw, redrawYaw = yaw + 0.01;
    const frames = [];
    async function step(expected, cycle) {
      const last = profiler.latest;
      const started = performance.now();
      if (!engine.frame(blender, camera) || engine.frameMode !== expected) {
        throw new Error(`Expected ${expected}, got ${engine.frameMode}`);
      }
      await device.queue.onSubmittedWorkDone();
      if (sampler) return;
      const wallMs = performance.now() - started;
      while (profiler.latest === last && performance.now() - started < 10000) {
        await new Promise(resolve => setTimeout(resolve, 1));
      }
      if (profiler.latest === last || profiler.latest.droppedPasses || !("particles" in profiler.latest.passes)) {
        throw new Error("Missing or invalid GPU timestamps");
      }
      const mode = expected !== "accumulate" ? expected :
        ("present" in profiler.latest.passes ? "refineVisible" : "refineHidden");
      if (cycle >= 0) frames.push({ cycle, mode, batch: engine._accumCount, wallMs, ...profiler.latest });
    }
    for (let cycle = -2; !sampler && cycle < cycles; cycle++) {
      camera.yaw = yaw;
      // Exercise the same full rebuild as morphing without changing the shape across samples.
      engine._computeDirty = true;
      await step("compute", cycle);
      for (let pass = 1; pass < 8; pass++) await step("accumulate", cycle);
      camera.yaw = redrawYaw;
      await step("redraw", cycle);
    }
    // Measure occupancy outside the timing loop. Every Ivory particle has positive
    // red, and the untouched background is black. Count pre-bloom HDR pixels.
    async function coverage() {
      const { width, height } = canvas;
      const bytesPerRow = Math.ceil(width * 8 / 256) * 256;
      const pixels = device.createBuffer({ size: bytesPerRow * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer({ texture: engine.sceneTexs[engine._front] },
        { buffer: pixels, bytesPerRow }, [width, height]);
      device.queue.submit([encoder.finish()]);
      await pixels.mapAsync(GPUMapMode.READ);
      const half = new Uint16Array(pixels.getMappedRange());
      let count = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const red = half[y * bytesPerRow / 2 + x * 4];
        if (red >= 0x7c00) throw new Error("Nonfinite or negative color");
        if (red > 0) count++;
      }
      pixels.destroy();
      return count;
    }
    camera.yaw = yaw;
    if (!sampler) engine._computeDirty = true;
    await step("compute", -1);
    if (sampler === "view") {
      const started = performance.now();
      do {
        await new Promise(requestAnimationFrame);
        engine.frame(blender, camera);
        if (engine._fitReadbackFailed || performance.now() - started > 10000) {
          throw new Error(`Focus failed to settle: ${JSON.stringify(engine.viewStats)}`);
        }
      } while (!engine._fitCPU || engine._fitPending || engine._viewPending || !engine._viewKey);
      if (!engine._viewActive || !engine.viewStats.active ||
          engine.viewStats.vertices !== instructions.length * particles) {
        throw new Error(`Focus did not preserve the budget: ${JSON.stringify(engine.viewStats)}`);
      }
    }
    const oneBatch = await coverage();
    const seeds = [engine._batchSeed];
    if (sampler) {
      // This changes the public pass budget only. The redraw must preserve the
      // exact base cloud, camera, and any Focus allocation just measured.
      engine.refinementPasses = 8;
      await step("redraw", -1);
      if (engine._batchSeed !== seeds[0] || engine._accumCount !== 1 || await coverage() !== oneBatch) {
        throw new Error("Changing the batch target changed the base image");
      }
    }
    for (let pass = 1; pass < 8; pass++) {
      await step("accumulate", -1);
      seeds.push(engine._batchSeed);
    }
    const eightBatches = await coverage();
    const buffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(engine.finalTransformBuf, 0, buffer, 0, 64);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const fit = Array.from(new Float32Array(buffer.getMappedRange()));
    buffer.destroy();
    const common = { adapter, size: [canvas.width, canvas.height], fit,
      foregroundPixels: { oneBatch, eightBatches },
      grid: engine.voxelGridDim, initialHops: engine._schedule(instructions.length).iters,
      refinementHops: engine.accumulationHops };
    const view = { yaw, pitch: camera.pitch, distance: camera.distance, fov: camera.fov };
    if (sampler) return { ...common, camera: { ...view, target: camera.target }, seeds,
      sampling: engine.viewStats, batches: engine._accumCount, method: engine.accumulationMode };
    return { ...common, frames, camera: { ...view, redrawYaw } };
  }, { instructions: fixture.instructions, particles, cycles, distance, sampler });
  async function checked(sampler, path) {
    const result = await run(sampler);
    assert.deepEqual(errors, []);
    assert.deepEqual(result.size, [viewport.width, viewport.height]);
    assert.ok(result.foregroundPixels.oneBatch > 0 && result.foregroundPixels.eightBatches >= result.foregroundPixels.oneBatch);
    if (path) await page.screenshot({ path });
    return result;
  }
  const metadata = { channel, browser: browser.version(), fixture: fixture.name, seed: 31047, particles,
    projectedPointsPerBatch: fixture.instructions.length * particles };
  if (compare) {
    const prefix = process.argv[4];
    const global = await checked("global", prefix && `${prefix}-global.png`);
    await page.reload(); // Start Focus from the same unadvanced particle chains.
    const focus = await checked("view", prefix && `${prefix}-focus.png`);
    for (const key of ["adapter", "fit", "camera", "seeds", "grid", "method", "batches"]) {
      assert.deepEqual(global[key], focus[key], key);
    }
    assert.deepEqual(global.seeds, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert.equal(global.batches, 8);
    assert.equal(global.sampling.active, false);
    assert.equal(focus.sampling.active, true);
    console.log(JSON.stringify({ ...metadata, global, focus }, null, 2));
  } else {
    reportTiming(metadata, await checked(null, process.argv[4]));
  }
} finally {
  await browser.close();
}

function reportTiming(metadata, result) {
  const modes = {};
  for (const [mode, frames] of Object.entries(Object.groupBy(result.frames, f => f.mode))) {
    const passes = Object.keys(frames[0].passes);
    modes[mode] = {
      count: frames.length,
      gpuMs: stats(frames.map(f => f.totalMs)),
      wallMs: stats(frames.map(f => f.wallMs)),
      gpuPassMs: Object.fromEntries(passes.map(k => [k, stats(frames.map(f => f.passes[k]))])),
    };
  }
  const cycles8 = Object.values(Object.groupBy(result.frames.filter(f => f.mode !== "redraw"), f => f.cycle));
  const eightBatchesGpuMs = stats(cycles8.map(batch => batch.reduce((sum, f) => sum + f.totalMs, 0)));
  const eightBatchesWallMs = stats(cycles8.map(batch => batch.reduce((sum, f) => sum + f.wallMs, 0)));
  console.log(JSON.stringify({
    ...metadata, cycles,
    note: "GPU times sum instrumented passes, excluding copies and gaps. Serialized wall times include queue waits, not display refresh.",
    modes, eightBatchesGpuMs, eightBatchesWallMs, ...result,
  }, null, 2));
}
