// engine.js
// WebGPU engine: owns the device, buffers and pipelines, and runs the per-frame
// pipeline that mirrors IteratedFunctionSystem.Update:
//   predict final (auto-fit) transform -> iterate attractor -> voxelize +
//   ambient occlusion -> render instanced points.

import { mat4 } from "./math.js";
import { MAX_TRANSFORMS } from "./blender.js";
import { MAX_PALETTE_STOPS } from "./themes.js";
import { PARTICLE_STRIDE, dispatchShape, lightingSchedule } from "./performance.js";
import { GPUProfiler } from "./gpu-profiler.js";
import { attractorBounds, buildViewPlan, multiply64, viewWeights, packViewDraws,
  MAX_VIEW_LEAVES, VIEW_LEAF_BYTES } from "./view-sampling.js";

const WG = 64;                 // generic workgroup size
const REDUCE_PARTIALS = 1024;  // stage-1 workgroups of the bounds reduction
const SCENE_FORMAT = "rgba16float"; // HDR offscreen target for post-processing
const RENDER_UNIFORM_SIZE = 128 + MAX_PALETTE_STOPS * 16;

const SHADER_FILES = {
  iterate: "shaders/iterate.wgsl",
  detail: "shaders/detail.wgsl",
  reduce: "shaders/reduce.wgsl",
  fit: "shaders/fit.wgsl",
  combine: "shaders/combine.wgsl",
  voxelize: "shaders/voxelize.wgsl",
  render: "shaders/render.wgsl",
  post: "shaders/post.wgsl",
  present: "shaders/present.wgsl",
  kuwahara: "shaders/kuwahara.wgsl",
};

export class Engine {
  constructor(canvas) {
    this.canvas = canvas;

    // ---- tunable configuration (defaults mirror the original project) ----
    this.particlesPerBatch = 1 << 23;     // 8,388,608 (8.4M)
    this.voxelGridDim = 128;              // grid resolution
    this.voxelBounds = 3.0;               // world-space box size
    this.scalePadding = 0.5;              // flagship fit padding
    this.lightingParticleBudget = Infinity; // Full lighting is the fidelity reference.
    this.accumulationMode = "reuse";
    this.refinementPasses = "auto";
    this.accumulationHops = 4;
    this.profilingEnabled = false;
    this.sceneRevision = 0;
    this.postStats = { kuwahara: 0, bloom: 0 };
    this._nextBatchSeed = 1;
    // Startup morphing uses Global. Selecting Focus in the UI pauses the
    // current shape so the selected sampler can actually take effect.
    this.samplingMode = "global";
    this.displayMode = "detail";
    this.exposure = 1.0;
    this.detailStrength = 0.65;
    this._fitRevision = 0;
    this._viewActive = false;
    this.viewStats = { active: false, reason: "waiting for shape" };

    this.particleColor = [0.93, 0.94, 0.96]; // neutral near-white highlight
    this.occlusionColor = [0.103773594, 0.014195448, 0.014195448];
    this.occlusionMultiplier = 1.0;
    this.occlusionAttenuation = 1.0;
    this.backgroundColor = [0.0, 0.0, 0.0];
    this.paletteStops = []; // empty preserves the original two-color shading

    // ---- post-processing ----
    // Anisotropic Kuwahara filter (Acerola). Painterly, flow-aligned.
    this.kuwaharaEnabled = false;
    this.kuwaharaKernelSize = 4;    // window size; radius = kernelSize / 2
    this.kuwaharaSharpness = 5.0;   // _Q
    this.kuwaharaAlpha = 1.0;
    this.kuwaharaZeroCrossing = 0.58;
    this.kuwaharaBlurRadius = 2;
    // Retuned for the denser accumulated image: only genuinely bright areas
    // should glow, not the whole fractal. Note the prefilter's smoothstep
    // knee spans [threshold, threshold + 0.25] and lit pixels rarely exceed
    // ~0.8, so thresholds much above 0.4 kill the bloom entirely.
    this.bloomIntensity = 0.25;     // restrained glow preserves fine contrast
    this.bloomThreshold = 0.4;
    this.bloomSpread = 2.0;
    this.bloomIterations = 3;       // blur passes -> width/softness of the glow

    // sizes currently realized in GPU buffers (for change detection)
    this._sizes = { particles: -1, voxels: -1 };

    // Cache for skipping the attractor/voxel/occlusion recompute when the
    // transforms (and the params they depend on) haven't changed since the last
    // computed frame.
    // Progressive accumulation: while the shape, camera and render params are
    // all unchanged, additional chaos batches are baked into the hidden back
    // scene buffer (one per frame), multiplying effective detail. The batch
    // budget scales inversely with the particle count so the resting image
    // always converges toward ~accumTargetPoints effective points (lower
    // particle counts buffer longer: 8 batches at 8.4M, 256 at 262K). The
    // Fast refinement advances existing chains; Independent restarts each batch.
    // The front/back buffers swap at geometric checkpoints (4, 16, 64, 256
    // batches), each presenting a complete stable set. Once the budget is
    // reached the canvas keeps its last image until something changes.
    this.accumTargetPoints = 1 << 26; // ~67M effective points at rest
    this._accumCount = 0;      // batches baked into the current cycle
    this._accumCheckpoint = 4; // batch count at which front/back swap next
    this._backBatches = 0;     // batches in the back buffer (0 = needs seeding)
    this._batchSeed = 0;       // chaos batch the positions buffer holds
    this._cachedRenderU = null; // last drawn uRender bytes (camera, colors, ...)
    this._cachedBg = [NaN, NaN, NaN];
    this._cachedFbW = -1;
    this._cachedFbH = -1;

    this._cachedTransformData = null;
    this._cachedTransformCount = -1;
    this._cachedScalePadding = -1;
  }

  get voxelCount() {
    const d = this.voxelGridDim;
    return d * d * d;
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No suitable GPU adapter found.");

    // Request the largest storage-buffer / buffer sizes the adapter allows so
    // we can hold very large particle clouds (up to ~100M points) in one buffer.
    const lim = adapter.limits;
    this.device = await adapter.requestDevice({
      requiredFeatures: this.profilingEnabled && adapter.features.has("timestamp-query")
        ? ["timestamp-query"] : [],
      requiredLimits: {
        maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        maxBufferSize: lim.maxBufferSize,
      },
    });
    this.profiler = new GPUProfiler(this.device, { enabled: this.profilingEnabled });
    this.device.lost.then((info) => {
      this.profiler.dispose();
      if (info.reason !== "destroyed") console.error("WebGPU device lost:", info.message);
    });

    this.maxComputeDim = this.device.limits.maxComputeWorkgroupsPerDimension;
    // Packed f32 triplets retain precision while using 25% less storage.
    this.maxParticles = Math.floor(
      Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize) / PARTICLE_STRIDE
    );
    this.particlesPerBatch = Math.min(this.particlesPerBatch, this.maxParticles);

    this.ctx = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    await this._loadShaders();
    this._createLayouts();
    this._createPipelines();
    this._createStaticBuffers();
    this._rebuild();

    this.transformData = new Float32Array(MAX_TRANSFORMS * 16);
  }

  async _loadShaders() {
    const entries = await Promise.all(
      Object.entries(SHADER_FILES).map(async ([k, path]) => {
        const res = await fetch(path, { cache: "no-cache" });
        if (!res.ok) throw new Error(`Failed to load shader ${path}: ${res.status}`);
        return [k, await res.text()];
      })
    );
    this.modules = {};
    for (const [k, code] of entries) {
      this.modules[k] = this.device.createShaderModule({ code, label: k });
    }
  }

  // ---- bind group layouts -------------------------------------------------
  _createLayouts() {
    const d = this.device;
    const C = GPUShaderStage.COMPUTE;
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;

    const buf = (binding, vis, type, dyn = false) => ({
      binding, visibility: vis, buffer: { type, hasDynamicOffset: dyn },
    });

    this.bgl = {
      iter: d.createBindGroupLayout({
        entries: [
          buf(0, C, "storage"),
          buf(1, C, "read-only-storage"),
          buf(2, C, "uniform"),
        ],
      }),
      detail: d.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        buf(2, GPUShaderStage.FRAGMENT, "uniform"),
      ] }),
      reduce: d.createBindGroupLayout({
        entries: [
          buf(0, C, "read-only-storage"),
          buf(1, C, "storage"),
          buf(2, C, "uniform"),
          buf(3, C, "read-only-storage"),
        ],
      }),
      fit: d.createBindGroupLayout({
        entries: [buf(0, C, "read-only-storage"), buf(1, C, "storage"), buf(2, C, "uniform")],
      }),
      combine: d.createBindGroupLayout({
        entries: [
          buf(0, C, "read-only-storage"),
          buf(1, C, "read-only-storage"),
          buf(2, C, "storage"),
          buf(3, C, "uniform"),
        ],
      }),
      grid: d.createBindGroupLayout({
        entries: [
          buf(0, C, "read-only-storage"),
          buf(1, C, "read-only-storage"),
          buf(2, C, "read-only-storage"),
          buf(3, C, "storage"),
          { binding: 4, visibility: C, storageTexture: { access: "write-only", format: "rgba16float", viewDimension: "3d" } },
          buf(5, C, "uniform"),
        ],
      }),
      render: d.createBindGroupLayout({
        entries: [
          buf(0, VF, "read-only-storage"),
          buf(1, VF, "read-only-storage"),
          buf(2, VF, "read-only-storage"),
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "3d" } },
          buf(4, VF, "uniform"),
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          buf(6, GPUShaderStage.VERTEX, "read-only-storage"),
          buf(7, GPUShaderStage.VERTEX, "read-only-storage"),
        ],
      }),
      // Post passes: sampler + input texture + params.
      post: d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        ],
      }),
      // Present: sampler + scene texture + bloom texture + params.
      present: d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        ],
      }),
      // Anisotropic Kuwahara: two input textures (read via textureLoad) + params.
      kuw: d.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        ],
      }),
    };

    this.pl = {
      iter: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.iter] }),
      detail: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.detail] }),
      reduce: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.reduce] }),
      fit: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.fit] }),
      combine: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.combine] }),
      grid: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.grid] }),
      render: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.render] }),
      post: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.post] }),
      present: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.present] }),
      kuw: d.createPipelineLayout({ bindGroupLayouts: [this.bgl.kuw] }),
    };
  }

  _createPipelines() {
    const d = this.device;
    const comp = (mod, entry, layout) =>
      d.createComputePipeline({ label: entry, layout, compute: { module: this.modules[mod], entryPoint: entry } });

    this.pipe = {
      iterate: comp("iterate", "iterate", this.pl.iter),
      reducePoints: comp("reduce", "reducePoints", this.pl.reduce),
      reduceBounds: comp("reduce", "reduceBounds", this.pl.reduce),
      fit: comp("fit", "fit", this.pl.fit),
      combine: comp("combine", "combine", this.pl.combine),
      voxelize: comp("voxelize", "voxelize", this.pl.grid),
      occlusion: comp("voxelize", "occlusion", this.pl.grid),
    };

    this.pipe.render = d.createRenderPipeline({
      layout: this.pl.render,
      vertex: { module: this.modules.render, entryPoint: "vs" },
      fragment: {
        module: this.modules.render,
        entryPoint: "fs",
        targets: [{ format: SCENE_FORMAT }],
      },
      primitive: { topology: "point-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    this.pipe.detail = d.createRenderPipeline({
      layout: this.pl.detail,
      vertex: { module: this.modules.detail, entryPoint: "vsFull" },
      fragment: { module: this.modules.detail, entryPoint: "fsDetail", targets: [{ format: SCENE_FORMAT }] },
      primitive: { topology: "triangle-list" },
    });

    // Post-processing pipelines (full-screen triangle).
    const post = (entry, format) =>
      d.createRenderPipeline({
        layout: this.pl.post,
        vertex: { module: this.modules.post, entryPoint: "vsFull" },
        fragment: { module: this.modules.post, entryPoint: entry, targets: [{ format }] },
        primitive: { topology: "triangle-list" },
      });

    this.pipe.prefilter = post("fsPrefilter", SCENE_FORMAT);
    this.pipe.blur = post("fsBlur", SCENE_FORMAT);

    // Anisotropic Kuwahara passes (own module + layout).
    const kuw = (entry) =>
      d.createRenderPipeline({
        layout: this.pl.kuw,
        vertex: { module: this.modules.kuwahara, entryPoint: "vsFull" },
        fragment: { module: this.modules.kuwahara, entryPoint: entry, targets: [{ format: SCENE_FORMAT }] },
        primitive: { topology: "triangle-list" },
      });
    this.pipe.kuwStructure = kuw("fsStructureTensor");
    this.pipe.kuwBlurH = kuw("fsTensorBlurH");
    this.pipe.kuwAniso = kuw("fsAnisotropy");
    this.pipe.kuwFilter = kuw("fsKuwahara");

    this.pipe.present = d.createRenderPipeline({
      layout: this.pl.present,
      vertex: { module: this.modules.present, entryPoint: "vsFull" },
      fragment: { module: this.modules.present, entryPoint: "fsPresent", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });
  }

  // ---- buffers that never change size ------------------------------------
  _createStaticBuffers() {
    const d = this.device;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    this.transformsBuf = d.createBuffer({ size: MAX_TRANSFORMS * 64, usage: S, label: "transforms" });
    this.finalTransformBuf = d.createBuffer({ size: 64, usage: S | GPUBufferUsage.COPY_SRC, label: "finalTransform" });
    this.fitReadback = d.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: "fitReadback" });
    this.viewLeavesBuf = d.createBuffer({ size: (MAX_VIEW_LEAVES + MAX_TRANSFORMS) * VIEW_LEAF_BYTES, usage: S, label: "viewDraws" });
    this.reduceResultBuf = d.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE, label: "reduceResult" });
    // combined[i] = finalTransform * transforms[i], premultiplied on the GPU
    // after the fit pass (combine.wgsl) so render/voxelize apply one matrix.
    this.combinedBuf = d.createBuffer({ size: MAX_TRANSFORMS * 64, usage: GPUBufferUsage.STORAGE, label: "combined" });
    this.uCombine = d.createBuffer({ size: 16, usage: U, label: "uCombine" });

    // Chaos-game uniform: 32-byte header + per-transform fixed-point seeds.
    this.uChaos = d.createBuffer({ size: 32 + MAX_TRANSFORMS * 16, usage: U, label: "uChaos" });
    this.uChaosCPU = new ArrayBuffer(32 + MAX_TRANSFORMS * 16);

    // Two-stage bounds reduction over the real cloud: per-workgroup partials,
    // then a single-workgroup fold (see reduce.wgsl).
    this.partialsBuf = d.createBuffer({ size: REDUCE_PARTIALS * 48, usage: GPUBufferUsage.STORAGE, label: "reducePartials" });
    this.uReduce1 = d.createBuffer({ size: 16, usage: U, label: "uReduce1" });
    this.uReduce2 = d.createBuffer({ size: 16, usage: U, label: "uReduce2" });
    d.queue.writeBuffer(this.uReduce2, 0, new Uint32Array([REDUCE_PARTIALS, 0, 0, 0]));

    // Small single-use uniforms.
    this.uFit = d.createBuffer({ size: 16, usage: U, label: "uFit" });
    this.uGrid = d.createBuffer({ size: 32, usage: U, label: "uGrid" });
    this.uRender = d.createBuffer({ size: RENDER_UNIFORM_SIZE, usage: U, label: "uRender" });

    // Post-processing uniforms (PostParams / PresentParams are 32 bytes each).
    this.uKuw = d.createBuffer({ size: 32, usage: U, label: "uKuw" });
    this.uPre = d.createBuffer({ size: 32, usage: U, label: "uPre" });
    this.uBlurH = d.createBuffer({ size: 32, usage: U, label: "uBlurH" });
    this.uBlurV = d.createBuffer({ size: 32, usage: U, label: "uBlurV" });
    this.uPresent = d.createBuffer({ size: 32, usage: U, label: "uPresent" });
    this.uDetail = d.createBuffer({ size: 32, usage: U, label: "uDetail" });

    this.sampler = d.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    // Init final transform to identity (used before the first fit dispatch).
    d.queue.writeBuffer(this.finalTransformBuf, 0, mat4.identity());

    this.bgFit = d.createBindGroup({
      layout: this.bgl.fit,
      entries: [
        { binding: 0, resource: { buffer: this.reduceResultBuf } },
        { binding: 1, resource: { buffer: this.finalTransformBuf } },
        { binding: 2, resource: { buffer: this.uFit } },
      ],
    });

    this.bgCombine = d.createBindGroup({
      layout: this.bgl.combine,
      entries: [
        { binding: 0, resource: { buffer: this.transformsBuf } },
        { binding: 1, resource: { buffer: this.finalTransformBuf } },
        { binding: 2, resource: { buffer: this.combinedBuf } },
        { binding: 3, resource: { buffer: this.uCombine } },
      ],
    });

    // Stage 2 of the bounds reduction: partials -> result[0]. (Binding 0 is
    // unused by the reduceBounds entry; the partials buffer stands in.)
    this.bgReduce2 = d.createBindGroup({
      layout: this.bgl.reduce,
      entries: [
        { binding: 0, resource: { buffer: this.partialsBuf } },
        { binding: 1, resource: { buffer: this.reduceResultBuf } },
        { binding: 2, resource: { buffer: this.uReduce2 } },
        { binding: 3, resource: { buffer: this.partialsBuf } },
      ],
    });
  }

  // ---- (re)create sized buffers + dependent bind groups ------------------
  _rebuild() {
    const d = this.device;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    // New (empty) position/voxel buffers -> force a recompute next frame.
    this._computeDirty = true;

    // Positions buffer.
    this.positionsBuf?.destroy();
    this.positionsBuf = d.createBuffer({ size: this.particlesPerBatch * PARTICLE_STRIDE,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "positions" });

    // Stage 1 of the bounds reduction reads the whole positions buffer.
    d.queue.writeBuffer(this.uReduce1, 0, new Uint32Array([this.particlesPerBatch, 0, 0, 0]));

    // Voxel occupancy buffer + ambient-occlusion 3D texture. AO lives in a
    // real texture so the render pass gets hardware trilinear filtering.
    this.voxelGrid?.destroy();
    this.occlusionTex?.destroy();
    const vc = this.voxelCount;
    const dim = this.voxelGridDim;
    this.voxelGrid = d.createBuffer({ size: vc * 4, usage: S, label: "voxelGrid" });
    this.occlusionTex = d.createTexture({
      size: [dim, dim, dim],
      dimension: "3d",
      format: "rgba16float",
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
      label: "occlusionTex",
    });
    this.occlusionView = this.occlusionTex.createView();

    // Bind groups.
    this.bgIter = d.createBindGroup({
      layout: this.bgl.iter,
      entries: [
        { binding: 0, resource: { buffer: this.positionsBuf } },
        { binding: 1, resource: { buffer: this.transformsBuf } },
        { binding: 2, resource: { buffer: this.uChaos } },
      ],
    });

    // Stage 1 of the bounds reduction: positions -> per-workgroup partials.
    // Binding 3 is unused by the reducePoints entry, but it must not alias
    // the writable partials buffer (usage-conflict validation), so the
    // result buffer stands in.
    this.bgReduce1 = d.createBindGroup({
      layout: this.bgl.reduce,
      entries: [
        { binding: 0, resource: { buffer: this.positionsBuf } },
        { binding: 1, resource: { buffer: this.partialsBuf } },
        { binding: 2, resource: { buffer: this.uReduce1 } },
        { binding: 3, resource: { buffer: this.reduceResultBuf } },
      ],
    });

    this.bgGrid = d.createBindGroup({
      layout: this.bgl.grid,
      entries: [
        { binding: 0, resource: { buffer: this.positionsBuf } },
        { binding: 1, resource: { buffer: this.combinedBuf } },
        { binding: 2, resource: { buffer: this.finalTransformBuf } },
        { binding: 3, resource: { buffer: this.voxelGrid } },
        { binding: 4, resource: this.occlusionView },
        { binding: 5, resource: { buffer: this.uGrid } },
      ],
    });

    this.bgRender = d.createBindGroup({
      layout: this.bgl.render,
      entries: [
        { binding: 0, resource: { buffer: this.positionsBuf } },
        { binding: 1, resource: { buffer: this.combinedBuf } },
        { binding: 2, resource: { buffer: this.finalTransformBuf } },
        { binding: 3, resource: this.occlusionView },
        { binding: 4, resource: { buffer: this.uRender } },
        { binding: 5, resource: this.sampler },
        { binding: 6, resource: { buffer: this.viewLeavesBuf } },
        { binding: 7, resource: { buffer: this.transformsBuf } },
      ],
    });

    this._sizes = { particles: this.particlesPerBatch, voxels: vc };
  }

  // Recreate buffers if a structural size changed.
  _ensureSizes() {
    // Never exceed what a single buffer/binding can hold on this device.
    this.particlesPerBatch = Math.min(this.particlesPerBatch, this.maxParticles);
    if (
      this._sizes.particles !== this.particlesPerBatch ||
      this._sizes.voxels !== this.voxelCount
    ) {
      this._rebuild();
    }
  }

  // Compute the chaos-game schedule for the current transform count.
  _schedule(transformCount) {
    const count = Math.max(transformCount, 1);

    // Chaos-game hops per particle. The seeds already lie exactly on the
    // attractor, so hops control sampling granularity, not convergence: pick
    // enough that distinct hop sequences comfortably outnumber the particles
    // (count^iters >= particleCount * count^8).
    const iters = count >= 2
      ? Math.min(40, Math.max(12, Math.ceil(Math.log(this.particlesPerBatch) / Math.log(count)) + 8))
      : 4;

    return { count, iters };
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (this._fbW === w && this._fbH === h) return;
    this._fbW = w;
    this._fbH = h;

    const d = this.device;
    const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    // Scene + depth are double-buffered: accumulation bakes extra batches into
    // the hidden back pair while the front pair keeps being presented, then
    // the roles swap. Both need copy usage to seed the back from the front.
    const CP = GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    const hw = Math.max(1, w >> 1);
    const hh = Math.max(1, h >> 1);

    for (const t of this.depthTexs ?? []) t?.destroy();
    for (const t of this.sceneTexs ?? []) t?.destroy();
    for (const t of [this.bloomA, this.bloomB, this.detailTex]) t?.destroy();
    this._releaseKuwahara();

    this.depthTexs = [0, 1].map((i) =>
      d.createTexture({ size: [w, h], format: "depth24plus", usage: RT | CP, label: `depth${i}` }));
    this.sceneTexs = [0, 1].map((i) =>
      d.createTexture({ size: [w, h], format: SCENE_FORMAT, usage: RT | CP, label: `sceneTex${i}` }));
    this.depthViews = this.depthTexs.map((t) => t.createView());
    this.sceneViews = this.sceneTexs.map((t) => t.createView());
    this._front = 0;

    this.detailTex = d.createTexture({ size: [w, h], format: SCENE_FORMAT, usage: RT, label: "detailTex" });
    this.detailView = this.detailTex.createView();
    this.bloomA = d.createTexture({ size: [hw, hh], format: SCENE_FORMAT, usage: RT, label: "bloomA" });
    this.bloomB = d.createTexture({ size: [hw, hh], format: SCENE_FORMAT, usage: RT, label: "bloomB" });
    this.bloomAView = this.bloomA.createView();
    this.bloomBView = this.bloomB.createView();

    // Post always reads the front scene buffer. Bloom ping-pongs between
    // the two half-resolution targets.
    this.bgPreFromScene = this.sceneViews.map((v) => this._postBG(v, this.uPre));
    this.bgPreFromDetail = this._postBG(this.detailView, this.uPre);
    this.bgBlurH = this._postBG(this.bloomAView, this.uBlurH);
    this.bgBlurV = this._postBG(this.bloomBView, this.uBlurV);
    this.bgPresentScene = this.sceneViews.map((v) => this._presentBG(v));
    this.bgPresentDetail = this._presentBG(this.detailView);
    this.bgDetail = this.sceneViews.map((scene, i) => d.createBindGroup({ layout: this.bgl.detail, entries: [
      { binding: 0, resource: scene }, { binding: 1, resource: this.depthViews[i] },
      { binding: 2, resource: { buffer: this.uDetail } },
    ] }));
  }

  _postBG(tex, ubo) {
    return this.device.createBindGroup({
      layout: this.bgl.post,
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: tex },
        { binding: 2, resource: { buffer: ubo } },
      ],
    });
  }

  _presentBG(sceneView) {
    return this.device.createBindGroup({
      layout: this.bgl.present,
      entries: [
        { binding: 0, resource: this.sampler },
        { binding: 1, resource: sceneView },
        { binding: 2, resource: this.bloomAView },
        { binding: 3, resource: { buffer: this.uPresent } },
      ],
    });
  }

  _releaseKuwahara() {
    if (!this._kuw) return;
    this._kuw.tensor.destroy();
    this._kuw.output.destroy();
    this._kuw = null;
    this._cachedKuwKey = null;
  }

  _createKuwahara() {
    // The four passes alternate targets: structure -> blur -> flow -> color.
    // Once flow is ready, the blur target can hold the final filtered image.
    const texture = (label) => this.device.createTexture({
      size: [this._fbW, this._fbH], format: SCENE_FORMAT, label,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const tensor = texture("kuwaharaTensor"), output = texture("kuwaharaOutput");
    const tensorView = tensor.createView(), outputView = output.createView();
    const group = (a, b = a) => this.device.createBindGroup({
      layout: this.bgl.kuw,
      entries: [
        { binding: 0, resource: a },
        { binding: 1, resource: b },
        { binding: 2, resource: { buffer: this.uKuw } },
      ],
    });
    const source = (view) => ({ structure: group(view), filter: group(view, tensorView) });
    return {
      tensor, output, tensorView, outputView,
      scene: this.sceneViews.map(source), detail: source(this.detailView),
      blur: group(tensorView), flow: group(outputView),
      prefilter: this._postBG(outputView, this.uPre), present: this._presentBG(outputView),
    };
  }

  // ---- the per-frame pipeline --------------------------------------------
  frame(blender, camera) {
    this._ensureSizes();
    this.resize();

    const transformCount = blender.getTransformCount();
    if (transformCount < 1) return false;

    // Pack the blended affine matrices and decide whether the attractor / voxel
    // / occlusion / fit results would actually differ from last frame.
    blender.packMatrices(this.transformData);
    const recompute = this._computeStale(transformCount) ||
      this._nextBatchSeed >= Math.floor(0x100000000 / this.particlesPerBatch);
    if (recompute) {
      this._fitRevision++;
      this._fitCPU = null;
      this._viewBounds = undefined;
      this._viewKey = null;
      this._viewActive = false;
      this._viewPlan = null;
      this.viewStats = { active: false, reason: "waiting for shape" };
    }

    const s = this._schedule(transformCount);

    // Classify the frame. The render-state check must run every frame so its
    // cache tracks what is actually on screen.
    const rb = this._buildRenderUniform(s, camera);
    const viewChanged = this._updateViewPlan(rb, s.count);
    new Uint32Array(rb, 120, 1)[0] = Number(this._viewActive);
    const renderStale = this._renderStale(rb);
    const accumTarget = this._accumBatchTarget();
    const targetChanged = accumTarget !== this._cachedAccumTarget;
    this._cachedAccumTarget = accumTarget;
    let mode;
    if (recompute) {
      mode = "compute"; // rebuild attractor + grids, draw the front from scratch
      this._batchSeed = 0;
      this._nextBatchSeed = 1;
      this._accumCount = 1;
      this._backBatches = 0;
      this._accumCheckpoint = Math.min(4, accumTarget);
    } else if (viewChanged || renderStale || targetChanged) {
      mode = "redraw";
      this._accumCount = 1;
      this._backBatches = 0;
      this._accumCheckpoint = Math.min(4, accumTarget);
    } else if (this._accumCount < accumTarget) {
      mode = "accumulate"; // bake one more batch into the hidden back buffer
      this._batchSeed = this._nextBatchSeed++;
    } else {
      mode = "idle"; // The front is complete. Effects and Focus can still change.
    }

    this.frameMode = mode;
    // An untouched WebGPU canvas retains its last presentation. Keep checking
    // the CPU state above so camera input and asynchronous Focus still wake it.
    const idleKeys = mode === "idle" ? this._postKeys() : null;
    if (idleKeys && idleKeys.present === this._cachedPresentKey && !this._needsFitReadback()) return false;

    this._writeUniforms(s, rb, mode);

    const enc = this.device.createCommandEncoder();
    this.profiler.beginFrame();
    const front = this._front;
    const back = 1 - front;
    if (mode === "compute") {
      // The attractor, voxel grid, occlusion and fit transform all depend only
      // on the transforms + scale, so they're rebuilt only when those change.
      // Otherwise the existing buffer contents are reused unchanged.
      this.device.queue.writeBuffer(this.transformsBuf, 0, this.transformData);
      this._encodeIterate(enc);
      this._encodeFit(enc);
      // Fold the freshly fitted final transform into each top-level transform.
      this._dispatch(enc, this.pipe.combine, this.bgCombine, 1);
      this._encodeVoxelize(enc);
      this._encodeRender(enc, transformCount, true, front);
      this.sceneRevision++;
    } else if (mode === "redraw") {
      // Keep the monotonically increasing sample counter when only the view
      // changes, so independent refinement never replays the retained batch.
      this._encodeRender(enc, transformCount, true, front);
      this.sceneRevision++;
    } else if (mode === "accumulate") {
      // Accumulation happens off-screen: the front image stays on display
      // untouched while batches bake into the back buffer, and the buffers
      // swap only at checkpoints, each presenting a complete stable set.
      // The user never sees a partially accumulated in-between state.
      if (this._backBatches === 0) {
        // Seed a fresh back segment with everything the front already shows.
        const size = [this._fbW, this._fbH, 1];
        enc.copyTextureToTexture({ texture: this.sceneTexs[front] }, { texture: this.sceneTexs[back] }, size);
        enc.copyTextureToTexture({ texture: this.depthTexs[front] }, { texture: this.depthTexs[back] }, size);
        this._backBatches = this._accumCount;
      }
      this._encodeIterate(enc);
      this._encodeRender(enc, transformCount, false, back);
      this._accumCount++;
      this._backBatches++;
      if (this._accumCount >= this._accumCheckpoint || this._accumCount >= accumTarget) {
        this._front = back; // checkpoint reached: present the denser image
        this.sceneRevision++;
        this._backBatches = 0;
        this._accumCheckpoint = Math.min(this._accumCheckpoint * 4, accumTarget);
      }
    }
    // Hidden batches may have left the front unchanged.
    this._encodePost(enc, idleKeys ?? this._postKeys());
    // A moving shape would invalidate this readback on the next frame.
    const fitRevision = recompute && blender.animate ? null : this._encodeFitReadback(enc);
    this.profiler.finishFrame(enc);
    this.device.queue.submit([enc.finish()]);
    this.profiler.afterSubmit();
    if (fitRevision !== null) this._readFit(fitRevision);
    return true;
  }

  _updateViewPlan(rb, count) {
    const previous = this._viewActive;
    if (this.samplingMode !== "view" || !this._fitCPU) {
      this._viewActive = false;
      this._viewPending = false;
      this._viewRequestedKey = null;
      if (this.samplingMode !== "view") {
        this._viewKey = null;
        this.viewStats = { active: false, reason: "global" };
      }
      return previous;
    }
    const vp = new Float32Array(rb, 0, 16);
    const key = `${this._fitRevision}:${this.particlesPerBatch}:${this._fbW}:${this._fbH}:${Array.from(vp)}`;
    if (key === this._viewKey) { this._viewPending = false; this._viewRequestedKey = key; return false; }
    if (key !== this._viewRequestedKey) {
      this._viewRequestedKey = key;
      this._viewChangedAt = performance.now();
    }
    // Reallocate the drawing budget after the view has been still briefly.
    // Both samplers retain the same base cloud, fit, and lighting.
    this._viewPending = performance.now() - this._viewChangedAt < 80;
    if (this._viewPending) {
      // A previous camera may have culled branches now in view, or even
      // the entire shape. Draw Global until the new allocation is ready.
      this._viewKey = null;
      this._viewActive = false;
      this.viewStats = { active: false, reason: "camera moving" };
      return previous;
    }
    this._viewKey = key;
    const start = performance.now();
    const matrices = Array.from({ length: count }, (_, i) => this.transformData.slice(i * 16, i * 16 + 16));
    const packedSeeds = this._fixedPoints(count);
    const seeds = matrices.map((_, i) => packedSeeds.slice(i * 4, i * 4 + 3));
    if (this._viewBounds === undefined) this._viewBounds = attractorBounds(matrices, seeds);
    const viewFit = multiply64(vp, this._fitCPU);
    const plan = buildViewPlan({ matrices, bounds: this._viewBounds,
      viewFit, width: this._fbW, height: this._fbH,
      particles: this.particlesPerBatch * count });
    this._viewPlan = plan;
    this._viewActive = plan.active;
    if (plan.active) {
      const weights = viewWeights(plan.leaves, { matrices, seeds, viewFit, width: this._fbW, height: this._fbH });
      const packed = packViewDraws(plan.leaves, this.particlesPerBatch, count, this._fitCPU, weights);
      this._viewDraws = packed.draws;
      this.device.queue.writeBuffer(this.viewLeavesBuf, 0, packed.bytes);
    }
    this.viewStats = { active: plan.active, reason: plan.reason, leaves: plan.leaves.length,
      vertices: plan.active ? this._viewDraws.reduce((sum, draw) => sum + draw.count, 0) : this.particlesPerBatch * count,
      visibleMass: plan.visibleMass, visited: plan.visited, planningMs: performance.now() - start };
    return previous || plan.active;
  }

  _needsFitReadback() {
    return this.samplingMode === "view" && !this._fitCPU && !this._fitPending && this.fitReadback && !this._fitReadbackFailed;
  }

  _encodeFitReadback(enc) {
    if (!this._needsFitReadback()) return null;
    this._fitPending = true;
    enc.copyBufferToBuffer(this.finalTransformBuf, 0, this.fitReadback, 0, 64);
    return this._fitRevision;
  }

  _readFit(revision) {
    // One 64-byte asynchronous readback per stable geometry. Stale morph
    // results are discarded; no map/readback occurs for camera movement.
    this.fitReadback.mapAsync(GPUMapMode.READ).then(() => {
      const fit = new Float32Array(this.fitReadback.getMappedRange()).slice();
      this.fitReadback.unmap();
      if (revision === this._fitRevision && fit.every(Number.isFinite)) this._fitCPU = fit;
    }).catch(() => {
      this._fitReadbackFailed = true; // Retain the global renderer on failure.
    }).finally(() => { this._fitPending = false; });
  }

  // Accumulation batch budget for the current particle count: enough batches
  // that the resting image converges toward ~accumTargetPoints effective
  // points (lower particle counts buffer longer), capped at 256.
  _accumBatchTarget() {
    // Explicit passes also work above the automatic ~67M sample budget.
    // They reuse the same particle buffer; only work and sample count grow.
    if (Number.isSafeInteger(this.refinementPasses) && this.refinementPasses >= 1) {
      return Math.min(256, this.refinementPasses);
    }
    return Math.max(1, Math.min(256, Math.round(this.accumTargetPoints / this.particlesPerBatch)));
  }

  // True when the compute results would differ from the last computed frame.
  // Records the new state when stale so subsequent identical frames are skipped.
  _computeStale(transformCount) {
    const len = transformCount * 16;
    let stale =
      this._computeDirty ||
      !this._cachedTransformData ||
      transformCount !== this._cachedTransformCount ||
      this.scalePadding !== this._cachedScalePadding ||
      this.voxelBounds !== this._cachedVoxelBounds ||
      this.lightingParticleBudget !== this._cachedLightingBudget ||
      this.accumulationMode !== this._cachedAccumulationMode ||
      this.accumulationHops !== this._cachedAccumulationHops;

    if (!stale) {
      const a = this.transformData;
      const b = this._cachedTransformData;
      for (let i = 0; i < len; i++) {
        if (a[i] !== b[i]) { stale = true; break; }
      }
    }

    if (stale) {
      if (!this._cachedTransformData) this._cachedTransformData = new Float32Array(this.transformData.length);
      this._cachedTransformData.set(this.transformData);
      this._cachedTransformCount = transformCount;
      this._cachedScalePadding = this.scalePadding;
      this._cachedVoxelBounds = this.voxelBounds;
      this._cachedLightingBudget = this.lightingParticleBudget;
      this._cachedAccumulationMode = this.accumulationMode;
      this._cachedAccumulationHops = this.accumulationHops;
      this._computeDirty = false;
    }
    return stale;
  }

  // Build the uRender CPU bytes (viewProj, colors, grid/AO params) for this
  // frame. Kept separate from the upload so frame() can byte-compare it
  // against what is currently drawn into the scene texture.
  _buildRenderUniform(s, camera) {
    const dim = this.voxelGridDim;
    const gridBounds = 2 * this.voxelBounds * this.scalePadding;
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const vp = camera.viewProj(aspect);
    const { near, far } = camera.clipPlanes();
    this._detailCamera = [near, far, 2 * Math.tan(camera.fov / 2) / this.canvas.height];
    const rb = new ArrayBuffer(RENDER_UNIFORM_SIZE);
    new Float32Array(rb, 0, 16).set(vp);
    new Float32Array(rb, 64, 4).set([...this.particleColor, 1]);
    new Float32Array(rb, 80, 4).set([...this.occlusionColor, 1]);
    new Uint32Array(rb, 96, 2).set([dim, s.count]);
    new Float32Array(rb, 104, 3).set([gridBounds, this.occlusionMultiplier, this.occlusionAttenuation]);
    const stops = this.paletteStops;
    const count = Math.min(stops.length, MAX_PALETTE_STOPS);
    new Uint32Array(rb, 116, 1)[0] = count;
    for (let i = 0; i < count; i++) {
      // The existing Color / Shadow controls remain the ramp's endpoints.
      const color = i === 0 ? this.occlusionColor
        : i === count - 1 ? this.particleColor : stops[i].color;
      new Float32Array(rb, 128 + i * 16, 4).set([...color, stops[i].position]);
    }
    return rb;
  }

  // True when the visible render state (uRender bytes, background color or
  // framebuffer size) differs from what the scene texture currently shows.
  // Records the new state so accumulation can resume next frame.
  _renderStale(rb) {
    const a = new Uint32Array(rb);
    const b = this._cachedRenderU;
    const bg = this.backgroundColor;
    let stale =
      !b ||
      this._cachedFbW !== this._fbW ||
      this._cachedFbH !== this._fbH ||
      this._cachedBg[0] !== bg[0] ||
      this._cachedBg[1] !== bg[1] ||
      this._cachedBg[2] !== bg[2];
    if (!stale) {
      for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) { stale = true; break; }
      }
    }
    if (stale) {
      if (!this._cachedRenderU) this._cachedRenderU = new Uint32Array(a.length);
      this._cachedRenderU.set(a);
      this._cachedBg = [bg[0], bg[1], bg[2]];
      this._cachedFbW = this._fbW;
      this._cachedFbH = this._fbH;
    }
    return stale;
  }

  _writeUniforms(s, rb, mode) {
    const q = this.device.queue;
    const dim = this.voxelGridDim;
    if (mode === "idle") return;
    if (mode === "redraw") {
      q.writeBuffer(this.uRender, 0, rb);
      return;
    }

    // uChaos: header + per-transform fixed-point seeds (exact attractor points).
    const advance = mode === "accumulate" && this.accumulationMode === "reuse";
    new Uint32Array(this.uChaosCPU, 0, 8).set([
      s.count, this.particlesPerBatch, this._dims(this.particlesPerBatch).width,
      advance ? this.accumulationHops : s.iters, this._batchSeed, Number(advance),
      0, 0,
    ]);
    if (mode === "compute") {
      new Float32Array(this.uChaosCPU, 32).set(this._fixedPoints(s.count));
    }
    q.writeBuffer(this.uChaos, 0, this.uChaosCPU);
    if (mode === "accumulate") return;

    // uCombine: transformCount
    q.writeBuffer(this.uCombine, 0, new Uint32Array([s.count, 0, 0, 0]));

    // uFit: targetBounds, scalePadding, particleCount. The fit scales the
    // fractal to radius = voxelBounds * scalePadding. The bounds now come
    // from the exact rendered cloud, so the only slack needed is a small
    // safety margin for float rounding at the clip boundary.
    q.writeBuffer(this.uFit, 0, new Float32Array([this.voxelBounds * 0.995, this.scalePadding, this.particlesPerBatch, 0]));

    // The voxel grid box tracks the fractal size (= its diameter) so the fixed
    // gridSize always spans the fractal: lighting resolution stays constant as
    // the Scale slider changes, and the fractal never clips against the box.
    const gridBounds = 2 * this.voxelBounds * this.scalePadding;

    // uGrid: gridSize, transformCount, particleCount, voxelCount, gridBounds, voxWidth
    const gridU = new ArrayBuffer(32);
    new Uint32Array(gridU, 0, 4).set([dim, s.count, this.particlesPerBatch, this.voxelCount]);
    new Float32Array(gridU, 16, 1).set([gridBounds]);
    const lighting = lightingSchedule(this.particlesPerBatch, this.lightingParticleBudget);
    new Uint32Array(gridU, 20, 3).set([
      this._dims(lighting.count).width, lighting.count, lighting.stride,
    ]);
    q.writeBuffer(this.uGrid, 0, gridU);

    // uRender (bytes prebuilt by _buildRenderUniform)
    q.writeBuffer(this.uRender, 0, rb);
  }

  // Run a single dispatch in its own compute pass. Each dependent step gets a
  // dedicated pass so WebGPU's automatic inter-pass barriers guarantee that
  // reads observe the previous step's writes (read-after-write hazards).
  _dispatch(enc, pipeline, bindGroup, groups, dynamicOffsets) {
    // `groups` is a count or [gx, gy, gz]; particle passes flatten 2D, AO uses 3D.
    const gx = Array.isArray(groups) ? groups[0] : groups;
    const gy = Array.isArray(groups) ? groups[1] : 1;
    const gz = Array.isArray(groups) ? (groups[2] ?? 1) : 1;
    if (gx <= 0 || gy <= 0) return;
    const p = enc.beginComputePass({ timestampWrites: this.profiler?.stamp(pipeline.label || "compute") });
    p.setPipeline(pipeline);
    if (dynamicOffsets) p.setBindGroup(0, bindGroup, dynamicOffsets);
    else p.setBindGroup(0, bindGroup);
    p.dispatchWorkgroups(gx, gy, gz);
    p.end();
  }

  // Split a thread count into a 2D workgroup dispatch that respects the
  // per-dimension workgroup limit. `width` is the number of threads the x
  // dimension spans, used by shaders to flatten (gid.y * width + gid.x).
  _dims(threadCount) {
    return dispatchShape(threadCount, WG, this.maxComputeDim);
  }

  // Measure the freshly iterated cloud (min/max/sum in two reduction stages)
  // and build the auto-fit transform from it. Because the bounds come from
  // the exact points that will be rendered, the fractal cannot outgrow the
  // fitted box and clip.
  _encodeFit(enc) {
    this._dispatch(enc, this.pipe.reducePoints, this.bgReduce1, REDUCE_PARTIALS);
    this._dispatch(enc, this.pipe.reduceBounds, this.bgReduce2, 1);
    this._dispatch(enc, this.pipe.fit, this.bgFit, 1);
  }

  // Per-transform fixed points: solve (I - A) x = t for each affine map. The
  // fixed point of a contractive map lies exactly on the attractor, which
  // makes it an ideal chaos-game seed (no warm-up convergence needed). Falls
  // back to the origin when I - A is near-singular (non-contractive map).
  _fixedPoints(count) {
    const out = new Float32Array(MAX_TRANSFORMS * 4);
    const td = this.transformData;
    const det3 = (a, b, c, d, e, f, g, h, i) =>
      a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    for (let i = 0; i < count; i++) {
      const o = i * 16; // column-major mat4
      const m00 = 1 - td[o + 0], m01 = -td[o + 4], m02 = -td[o + 8];
      const m10 = -td[o + 1], m11 = 1 - td[o + 5], m12 = -td[o + 9];
      const m20 = -td[o + 2], m21 = -td[o + 6], m22 = 1 - td[o + 10];
      const tx = td[o + 12], ty = td[o + 13], tz = td[o + 14];
      const det = det3(m00, m01, m02, m10, m11, m12, m20, m21, m22);
      if (Math.abs(det) > 1e-6) {
        out[i * 4 + 0] = det3(tx, m01, m02, ty, m11, m12, tz, m21, m22) / det;
        out[i * 4 + 1] = det3(m00, tx, m02, m10, ty, m12, m20, tz, m22) / det;
        out[i * 4 + 2] = det3(m00, m01, tx, m10, m11, ty, m20, m21, tz) / det;
      }
    }
    return out;
  }

  _encodeIterate(enc) {
    const d = this._dims(this.particlesPerBatch);
    this._dispatch(enc, this.pipe.iterate, this.bgIter, [d.x, d.y]);
  }

  _encodeVoxelize(enc) {
    const vd = this._dims(lightingSchedule(this.particlesPerBatch, this.lightingParticleBudget).count);
    // Reset occupancy before any particles mark it. AO overwrites every texel.
    enc.clearBuffer(this.voxelGrid);
    this._dispatch(enc, this.pipe.voxelize, this.bgGrid, [vd.x, vd.y]);
    const dim = this.voxelGridDim;
    this._dispatch(enc, this.pipe.occlusion, this.bgGrid,
      [Math.ceil(dim / 8), Math.ceil(dim / 8), Math.ceil(dim / 4)]);
  }

  // Draw the point cloud into scene buffer `target`. With clear=false the
  // pass loads the existing color + depth instead, so a fresh chaos batch
  // adds to what previous batches already drew (progressive accumulation).
  _encodeRender(enc, transformCount, clear, target) {
    const bg = this.backgroundColor;
    const p = enc.beginRenderPass({
      timestampWrites: this.profiler?.stamp("particles"),
      colorAttachments: [{
        view: this.sceneViews[target],
        clearValue: { r: bg[0], g: bg[1], b: bg[2], a: 1 },
        loadOp: clear ? "clear" : "load",
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthViews[target],
        depthClearValue: 1.0,
        depthLoadOp: clear ? "clear" : "load",
        depthStoreOp: "store",
      },
    });
    p.setPipeline(this.pipe.render);
    p.setBindGroup(0, this.bgRender);
    // vertexCount = particlesPerBatch, instanceCount = transformCount
    if (this._viewActive) {
      for (let i = 0; i < this._viewDraws.length; i++) {
        const draw = this._viewDraws[i];
        p.draw(draw.count, 1, draw.first, i);
      }
    } else {
      p.draw(this.particlesPerBatch, transformCount);
    }
    p.end();
  }

  // Run one full-screen post pass into the given target view.
  _fullscreen(enc, pipeline, bindGroup, targetView, label = "post") {
    const p = enc.beginRenderPass({
      timestampWrites: this.profiler?.stamp(label),
      colorAttachments: [{ view: targetView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    p.setPipeline(pipeline);
    p.setBindGroup(0, bindGroup);
    p.draw(3);
    p.end();
  }

  // Each key includes its active inputs. Exposure and bloom intensity only
  // affect presentation, so editing them can reuse all intermediate images.
  _postKeys() {
    const scene = `${this.sceneRevision}:${this._fbW}:${this._fbH}`;
    const detail = this.displayMode === "detail" ? `${scene}:detail:${this.detailStrength}` : null;
    const kuw = this.kuwaharaEnabled ? [
      detail ?? scene, "kuw", this.kuwaharaKernelSize, this.kuwaharaSharpness,
      this.kuwaharaAlpha, this.kuwaharaZeroCrossing, this.kuwaharaBlurRadius,
    ].join(":") : null;
    const source = kuw ?? detail ?? scene;
    const bloom = this.bloomIntensity > 0 ? [
      source, "bloom", this.bloomThreshold, this.bloomSpread, this.bloomIterations,
    ].join(":") : null;
    const present = `${bloom ?? source}:present:${this.bloomIntensity}:${detail ? this.exposure : 1}`;
    return { detail, kuw, bloom, present };
  }

  _writeBloomUniforms() {
    const q = this.device.queue;
    const tx = 1 / this._fbW;
    const ty = 1 / this._fbH;
    const htx = 1 / Math.max(1, this._fbW >> 1);
    const hty = 1 / Math.max(1, this._fbH >> 1);
    q.writeBuffer(this.uPre, 0, new Float32Array([tx, ty, this.bloomThreshold, 0, 0, 0, 0, 0]));
    q.writeBuffer(this.uBlurH, 0, new Float32Array([htx, hty, 0, 0, 1, 0, this.bloomSpread, 0]));
    q.writeBuffer(this.uBlurV, 0, new Float32Array([htx, hty, 0, 0, 0, 1, this.bloomSpread, 0]));
  }

  _encodePost(enc, keys = this._postKeys()) {
    if (keys.present === this._cachedPresentKey) return;
    const f = this._front;
    const q = this.device.queue;
    if (keys.detail && this._cachedDetailKey !== keys.detail) {
      q.writeBuffer(this.uDetail, 0, new Float32Array([...this._detailCamera, this.detailStrength, 0, 0, 0, 0]));
      this._fullscreen(enc, this.pipe.detail, this.bgDetail[f], this.detailView, "detail");
      this._cachedDetailKey = keys.detail;
      this.postStats.detail = (this.postStats.detail ?? 0) + 1;
    }

    let prefilter = keys.detail ? this.bgPreFromDetail : this.bgPreFromScene[f];
    let present = keys.detail ? this.bgPresentDetail : this.bgPresentScene[f];
    if (keys.kuw) {
      const k = this._kuw ??= this._createKuwahara();
      if (this._cachedKuwKey !== keys.kuw) {
        q.writeBuffer(this.uKuw, 0, new Float32Array([
          this.kuwaharaKernelSize, this.kuwaharaSharpness, this.kuwaharaAlpha,
          this.kuwaharaZeroCrossing, this.kuwaharaBlurRadius, 0, 0, 0,
        ]));
        const source = keys.detail ? k.detail : k.scene[f];
        this._fullscreen(enc, this.pipe.kuwStructure, source.structure, k.tensorView);
        this._fullscreen(enc, this.pipe.kuwBlurH, k.blur, k.outputView);
        this._fullscreen(enc, this.pipe.kuwAniso, k.flow, k.tensorView);
        this._fullscreen(enc, this.pipe.kuwFilter, source.filter, k.outputView);
        this._cachedKuwKey = keys.kuw;
        this.postStats.kuwahara++;
      }
      prefilter = k.prefilter;
      present = k.present;
    } else {
      this._releaseKuwahara();
    }

    if (keys.bloom && this._cachedBloomKey !== keys.bloom) {
      this._writeBloomUniforms();
      this._fullscreen(enc, this.pipe.prefilter, prefilter, this.bloomAView);
      for (let i = 0; i < this.bloomIterations; i++) {
        this._fullscreen(enc, this.pipe.blur, this.bgBlurH, this.bloomBView);
        this._fullscreen(enc, this.pipe.blur, this.bgBlurV, this.bloomAView);
      }
      this._cachedBloomKey = keys.bloom;
      this.postStats.bloom++;
    }

    q.writeBuffer(this.uPresent, 0, new Float32Array([
      this.bloomIntensity, Number(this.displayMode === "detail"), this.exposure, 0, 0, 0, 0, 0,
    ]));
    const out = this.ctx.getCurrentTexture().createView();
    this._fullscreen(enc, this.pipe.present, present, out, "present");
    this._cachedPresentKey = keys.present;
  }
}
