// AsyGL -- WebGPU engine: device, surface, and Renderer lifecycle (phase 1)
//
// Phase 1 of the WebGPU port: the engine owns a real `GPUDevice`,
// configures the canvas surface, clears to `W.background`, and presents.
// No geometry is drawn yet -- phase 2 adds the WGSL programs, phase 3 the
// per-batch upload and draw.
//
// The hard part is that device acquisition is two promises while
// `Renderer.init()` is synchronous: `webGLStart()` calls `init()` inline and
// starts the frame loop in the same tick, so `init()` cannot await anything
// (decision D0). The resolution is a *delegating* engine:
//
//   init(canvas, alpha)
//     requestAdapter() -> requestDevice()
//       success: configure the surface, `ready = true`
//       failure: build a `WebGLEngine` and hand it `init(canvas, alpha)`
//
// Every `Renderer` method then does one of three things:
//
//   - a delegate exists  -> forward the call verbatim;
//   - not ready yet      -> no-op. Those frames are simply lost, and a static
//                           scene draws exactly one frame before stopping its
//                           requestAnimationFrame loop -- which is why
//                           `onReady` exists: the orchestrator redraws once
//                           acquisition settles instead of leaving that blank;
//   - the device exists  -> the WebGPU implementation.
//
// `ready` and `delegate` are mutually exclusive (a delegate is only built
// when acquisition failed, and acquisition never sets `ready`), so testing
// for the delegate alone is enough to route a call.

import type { mat3, mat4 } from "gl-matrix";
import type {
  Renderer,
  EngineCapabilities,
  BatchData,
  DrawKind,
  DrawMode,
  LightData,
  MaterialData,
  TexData,
} from "../renderer";
import { W } from "../../core/types";
import { WebGLEngine } from "../webgl/webgl";
import {
  MATERIAL_STRIDE_BYTES,
  LIGHT_STRIDE_BYTES,
  MAX_LIGHTS,
  CAMERA_BUFFER_SIZE,
  CAMERA_VIEWPORT_OFFSET,
  CAMERA_VIEWPORT_SIZE,
  CAMERA_FLAGS_OFFSET,
  CAMERA_FLAGS_SIZE,
  createShaders,
  packCamera,
} from "./shaders";
import { texDataToRGBA16F, mipSize, RGBA16F_BYTES_PER_TEXEL } from "./ibl";
import type { WebGPUPipelines } from "./shaders";
import { drawBatch as drawBatchInto, releaseBatchBuffers } from "./draw";
import type { BatchBufferMap } from "./draw";

// The material stride is defined next to the WGSL structs it mirrors; it is
// re-exported here because phase 1's tests (and `materialsFromLimits` below)
// have always read it from this module.
export { MATERIAL_STRIDE_BYTES };

// ---------------------------------------------------------------------------
// Material budget (decision D2)
// ---------------------------------------------------------------------------

/** Floor for the material cap. Core flushes a batch that overflows
 *  `capabilities.maxMaterials`, so an honest *smaller* cap is always safe --
 *  it costs draw calls, never correctness. 8 keeps the common one- and
 *  two-material scenes from flushing at all while still being representable
 *  on a device whose storage-buffer limit is only 512 B (8 x 64 B). */
export const MIN_MATERIALS = 8;

/** Ceiling for the material cap, independent of how much storage the device
 *  reports.
 *
 *  The hardware limit answers "how much *could* we hold", not "how much should
 *  we allocate". Every batch owns a scene buffer sized
 *  `sceneBufferSize(nmaterials, MAX_LIGHTS)`, so budgeting the whole limit
 *  would allocate 128 MiB *per batch* on a typical Chrome device for a scene
 *  that has one or two materials -- and would bake
 *  `NMATERIALS = 2097152` into the WGSL as a `const`.
 *
 *  1024 materials is 64 KiB, far above any real Asymptote scene (the WebGL
 *  engine's uniform-derived cap lands near 252 on typical hardware), and core
 *  flushes on overflow, so nothing is lost by being conservative here. */
export const MAX_MATERIALS = 1024;

/** The slice of `GPULimits` the material cap depends on. A real
 *  `GPUDevice.limits` satisfies it structurally; a unit test can build one
 *  without faking every member `GPULimits` requires. */
export interface MaterialLimits {
  maxStorageBufferBindingSize?: number;
  maxBufferSize?: number;
}

/**
 * Derive the per-batch material cap from the hardware limits (D2).
 *
 * The material payload shares one storage buffer with the light array, so the
 * limits bound `nmaterials * stride + lights`, not materials alone.
 * `reservedBytes` is that light payload; it is subtracted before the stride
 * division. Budgeting the whole limit for materials instead is what produced a
 * scene buffer 2048 B past Chrome's 128 MiB storage-binding limit -- which
 * makes `createBindGroup()` return an invalid object without throwing, so the
 * engine reaches `ready` and then every draw fails silently.
 *
 * The result is clamped to `[MIN_MATERIALS, MAX_MATERIALS]`. Pure and GPU-free
 * so it can be unit-tested without a device.
 */
export function materialsFromLimits(
  limits: MaterialLimits | null | undefined,
  stride: number = MATERIAL_STRIDE_BYTES,
  reservedBytes: number = MAX_LIGHTS * LIGHT_STRIDE_BYTES
): number {
  if (!limits || !(stride > 0)) return MIN_MATERIALS;
  const bounds = [limits.maxStorageBufferBindingSize, limits.maxBufferSize].filter(
    (n): n is number => typeof n === "number" && n > 0
  );
  if (bounds.length === 0) return MIN_MATERIALS;
  // Leave room for the lights first; a limit too small to even hold them leaves
  // nothing to divide, and the floor applies.
  const budget = Math.min(...bounds) - Math.max(0, Math.floor(reservedBytes));
  return Math.min(MAX_MATERIALS, Math.max(MIN_MATERIALS, Math.floor(budget / stride)));
}

// ---------------------------------------------------------------------------
// Surface configuration
// ---------------------------------------------------------------------------

/**
 * Fallback surface format, used only when the platform does not expose
 * `navigator.gpu.getPreferredCanvasFormat()`.
 *
 * It must NOT be a `-srgb` variant: Chromium/Dawn rejects `bgra8unorm-srgb`
 * and `rgba8unorm-srgb` as a *canvas context* format ("Unsupported canvas
 * context format"), which fails `GPUCanvasContext.configure()` outright.
 *
 * The plain (non-sRGB) format is also the one that matches the WebGL engine.
 * Neither fragment shader applies a transfer function, and WebGL's default
 * framebuffer performs no sRGB encode, so an `-srgb` surface would encode the
 * shader output a second time and shift the tone. The previous hardcoded value
 * was wrong on both counts: it did not configure, and it would have mismatched.
 */
const FALLBACK_SURFACE_FORMAT: GPUTextureFormat = "bgra8unorm";
const DEPTH_FORMAT: GPUTextureFormat = "depth24plus";
const DEPTH_CLEAR = 1.0;

/** Format for the IBL placeholder maps. `rgba16float` is filterable without
 *  any device feature, which is what the sampling path needs. */
const IBL_FORMAT: GPUTextureFormat = "rgba16float";

/** The `writeTexture` layout for a tightly packed `rgba16float` image.
 *
 *  `bytesPerRow` is *required* whenever the copy covers more than one row of
 *  texel blocks, and passing `undefined` makes Dawn warn --
 *  "HeightInBlocks (N) is > 1, but bytesPerRow is not specified" -- while it
 *  guesses at the stride. The guess happens to be the packed one, so the pixels
 *  were right, but a warning on every upload is noise that buries the warnings
 *  that matter, and relying on an implementation's default is not the same as
 *  stating the layout. The value is the natural stride: 8 bytes per texel, no
 *  padding. */
function rgba16FLayout(width: number): GPUTexelCopyBufferLayout {
  return { offset: 0, bytesPerRow: width * RGBA16F_BYTES_PER_TEXEL };
}


/** The IBL samplers and textures the bind group references.
 *
 *  The three *views* are the ones that change: `setIBLMaps` replaces the 1x1
 *  placeholders with real textures and rebuilds the bind group around the new
 *  views, which is why the textures are held separately from the views rather
 *  than collapsed into one field. The samplers never change -- they are
 *  filterable-linear in both cases, and the roughness selection happens in the
 *  shader through the LOD argument, not through sampler state. */
interface IBLResources {
  reflBRDFSampler: GPUSampler;
  diffuseSampler: GPUSampler;
  reflImgSampler: GPUSampler;
  reflImg: GPUTexture;
  reflImgView: GPUTextureView;
  diffuseMap: GPUTexture;
  diffuseView: GPUTextureView;
  brdfMap: GPUTexture;
  brdfView: GPUTextureView;
}

/** The decoded maps handed to `setIBLMaps` before the device existed. */
interface PendingIBL {
  refl: TexData[];
  diffuse: TexData;
  brdf: TexData;
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
export class WebGPUEngine implements Renderer {
  readonly capabilities: EngineCapabilities = {
    // WebGPU has no point sprites; phase 3 rasterizes points as quads.
    supportsPointSprites: false,
    // IBL is served (phase 6). `setIBLMaps` converts the decoded EXR pixels to
    // `rgba16float` and uploads them -- the reflection environment as a
    // `texture_2d` mip chain, one level per roughness step -- and the maps may
    // arrive before the device does, in which case they are queued and uploaded
    // when acquisition settles.
    supportsIBL: true,
    // Provisional until the device resolves, then replaced by the
    // hardware-derived cap. Both values are safe: core flushes on overflow,
    // so an underestimate costs draw calls, not correctness.
    maxMaterials: MIN_MATERIALS,
    // WebGPU index buffers are uint32.
    indexType: "uint32",
  };

  /** The surface we render to; assigned by `init()`. */
  canvas: HTMLCanvasElement;

  private alpha = false;
  /** True once a device is owned and the surface is configured. */
  private ready = false;
  /** Set when acquisition failed; every call is forwarded here instead. */
  private delegate: WebGLEngine | null = null;
  /** `onReady()` registrations, drained once by `notifyReady()`. */
  private readyCallbacks: (() => void)[] = [];
  /** True once `readyCallbacks` has been drained, so a late registration can
   *  fire immediately instead of waiting for a terminal state that already
   *  happened. */
  private readyNotified = false;

  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  /**
   * The canvas context format, resolved from the platform at acquisition time
   * rather than hardcoded -- see `FALLBACK_SURFACE_FORMAT` for why the value
   * matters and `resolveSurfaceFormat()` for how it is picked. Assigned before
   * `initializeShaders()`, which bakes it into the pipeline descriptors, and
   * read again by `configureSurface()`.
   */
  private surfaceFormat: GPUTextureFormat = FALLBACK_SURFACE_FORMAT;
  /** True once `getContext("webgpu")` has claimed the canvas. A canvas keeps
   *  exactly one context for its whole lifetime, so this is the point of no
   *  return for the D0 WebGL fallback: after it, `getContext("webgl")` returns
   *  `null` and the delegate could never draw. */
  private canvasClaimed = false;
  private depthTexture: GPUTexture | null = null;
  private depthView: GPUTextureView | null = null;
  /** Centered sub-rectangle for this frame (see `setViewport`). */
  private viewportRect = { x: 0, y: 0, width: 1, height: 1 };

  private encoder: GPUCommandEncoder | null = null;
  private pass: GPURenderPassEncoder | null = null;

  // --- phase 2: programs, buffers, bind group -----------------------------
  /** The two shader modules, the shared bind group layout and the four
   *  render pipelines. Created once the device resolves. */
  private pipelines: WebGPUPipelines | null = null;
  /** Camera/frame data: the three matrices plus the runtime scene flags. */
  private cameraBuffer: GPUBuffer | null = null;
  /**
   * Bind groups for the per-batch scene buffers, keyed by that buffer.
   *
   * A bind group binds a specific buffer object, so each batch's scene buffer
   * needs its own. They are cached because the buffers are reused across frames
   * (see `BatchBuffers.scene`); an entry is dropped whenever the IBL maps are
   * replaced, since those are part of every group.
   */
  private sceneBindGroups: Map<GPUBuffer, GPUBindGroup> = new Map();
  /** The scene lights from the last `setScene`, packed into every batch's
   *  scene buffer. Materials are per-batch; lights are not. */
  private sceneLights: LightData[] = [];
  private iblResources: IBLResources | null = null;
  /** Maps that arrived from the IBL bootstrap before the device existed.
   *
   *  This is the phase-6 timing fix. `Renderer.init()` is synchronous but
   *  device acquisition is two promises (D0), and the orchestrator evaluates
   *  its `W.ibl && capabilities.supportsIBL` gate immediately after `init()` --
   *  so with `supportsIBL` now `true` the EXR fetch starts on a tick that does
   *  not wait for the adapter, and `setIBLMaps` will very often land on an
   *  engine with no device. Dropping the maps would leave the scene lit from
   *  1x1 placeholders, *intermittently*, depending on which of the two races
   *  wins. Stashing them and flushing from the ready path makes the order
   *  irrelevant. */
  private pendingIBL: PendingIBL | null = null;

  /** Phase 3: per-batch GPU buffers, keyed by the core batch object. Mirrors
   *  the WebGL engine's `buffers` map so the two engines are auditable against
   *  each other; released by `dispose()`. */
  private batchBuffers: BatchBufferMap = new Map();

  /** Phase 3: the `beginTransparentSort()` flag. WebGPU has no `depthMask`, so
   *  rather than toggling global state this selects the depth-write-off
   *  transparent pipelines. */
  private transparentSort = false;

  // Scene flags kept on the engine so `setCamera` can pack them: the
  // orchestrator calls `setCamera` before `setScene` each frame.
  private sceneNlights = 0;
  private sceneIbl = false;
  private sceneOrthographic = false;

  // -------------------------------------------------------------------
  // Renderer lifecycle
  // -------------------------------------------------------------------
  init(canvas: HTMLCanvasElement, alpha: boolean): void {
    this.canvas = canvas;
    this.alpha = alpha;
    // Fire and forget: see D0 above. The trailing catch is the last line of
    // defense -- `acquireDevice` routes every failure it can identify to the
    // delegate, but a throw from the delegate's own init (or from anywhere
    // else in the chain) must not surface as an unhandled rejection while a
    // frame loop is already running.
    this.acquireDevice().catch(() => {
      /* the canvas is simply left undrawn */
    });
  }

  /** See the `Renderer.onReady` contract. */
  onReady(callback: () => void): void {
    if (this.readyNotified) {
      // Already terminal: fire now rather than queueing behind a state that
      // will never come again.
      callback();
      return;
    }
    this.readyCallbacks.push(callback);
  }

  /** Drain the `onReady` registrations.
   *
   *  Called from both *recoverable* terminal states of `acquireDevice()`: a
   *  successful init, and the D0 fallback (where the delegate is ready to draw
   *  the moment `fallbackToWebGL` returns). The unrecoverable configure
   *  failure deliberately does not call it -- there is no engine that can draw
   *  at that point, so a redraw would only reproduce the blank frame. */
  private notifyReady(): void {
    if (this.readyNotified) return;
    this.readyNotified = true;
    const callbacks = this.readyCallbacks;
    // Drain before invoking: a callback that registers another `onReady` must
    // not extend the list being iterated.
    this.readyCallbacks = [];
    for (const callback of callbacks) callback();
  }

  resize(width: number, height: number): void {
    if (this.delegate) {
      this.delegate.resize(width, height);
      return;
    }
    if (!this.ready) return;
    this.canvas.width = width;
    this.canvas.height = height;
    // The canvas context picks up the new size on its own, but the
    // depth-stencil attachment is ours: it has to be rebuilt to match.
    this.createDepthView();
  }

  setViewport(): void {
    if (this.delegate) {
      this.delegate.setViewport();
      return;
    }
    if (!this.ready || !this.device || !this.cameraBuffer) return;
    // Mirror the WebGL engine's centered sub-rectangle: the backing store is
    // DPR-scaled while the logical size is clamped to the window, so the
    // drawn region stays centered instead of stretching over the canvas.
    // Per the D3 correction this is driven by W.canvasWidth/Height -- NOT by
    // W.viewportMargin, which only scales ArcballFactor (dom/canvas.ts).
    const width = Math.max(1, Math.round(W.canvasWidth));
    const height = Math.max(1, Math.round(W.canvasHeight));
    this.viewportRect = {
      x: Math.round(0.5 * (this.canvas.width - width)),
      y: Math.round(0.5 * (this.canvas.height - height)),
      width,
      height,
    };

    // Phase 3: `vertex_points` rasterizes points as camera-facing quads, and a
    // point's `width` carries gl_PointSize semantics -- framebuffer pixels --
    // so the vertex stage needs the viewport size to turn pixels into an NDC
    // extent. WGSL has no viewport builtin, so the pair rides in the camera
    // uniform buffer at CAMERA_VIEWPORT_OFFSET.
    //
    // This is the *drawn* rectangle, not the backing store: NDC spans exactly
    // `rect.width` x `rect.height` pixels after the pass viewport is applied,
    // which is what makes a point of `width` pixels land `width` pixels wide.
    //
    // The orchestrator calls setViewport() before beginFrame() every frame
    // (index.ts), so the pair is never a frame stale.
    const viewport = new Float32Array(2);
    viewport[0] = width;
    viewport[1] = height;
    this.device.queue.writeBuffer(
      this.cameraBuffer,
      CAMERA_VIEWPORT_OFFSET,
      viewport.buffer,
      0,
      CAMERA_VIEWPORT_SIZE
    );
  }

  beginFrame(): void {
    if (this.delegate) {
      this.delegate.beginFrame();
      return;
    }
    if (!this.ready) return;
    const background = W.background;
    const rect = this.viewportRect;
    this.encoder = this.device.createCommandEncoder();
    this.pass = this.encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          // W.background is a plain number[] and may still be short before
          // the emitter has run; the fallbacks keep the clear value finite
          // instead of handing the validator `undefined`.
          clearValue: {
            r: background[0] ?? 0,
            g: background[1] ?? 0,
            b: background[2] ?? 0,
            a: background[3] ?? 1,
          },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: DEPTH_CLEAR,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    // Viewport and scissor are dynamic state on the pass, not descriptor
    // fields: a fresh pass defaults both to the whole render area, so the
    // centered sub-rectangle has to be applied explicitly (same split the
    // WebGL engine makes between gl.viewport and a full-canvas gl.scissor).
    this.pass.setViewport(rect.x, rect.y, rect.width, rect.height, 0, 1);
    this.pass.setScissorRect(0, 0, this.canvas.width, this.canvas.height);
  }

  setCamera(projView: mat4, view: mat4, norm: mat3): void {
    if (this.delegate) {
      this.delegate.setCamera(projView, view, norm);
      return;
    }
    if (!this.ready || !this.device || !this.cameraBuffer) return;
    // The scene flags ride in this same buffer. `setScene` runs after this
    // every frame and rewrites them, so they are never a frame stale.
    this.device.queue.writeBuffer(
      this.cameraBuffer,
      0,
      packCamera(
        projView,
        view,
        norm,
        this.sceneNlights,
        this.sceneIbl,
        this.sceneOrthographic
      )
    );
  }

  setScene(
    lights: LightData[],
    materials: MaterialData[],
    nlightsActive: number,
    ibl: boolean,
    orthographic: boolean
  ): void {
    if (this.delegate) {
      this.delegate.setScene(lights, materials, nlightsActive, ibl, orthographic);
      return;
    }
    if (!this.ready || !this.device || !this.cameraBuffer) return;

    // Keep the engine's copy current so the next `setCamera` pack is right.
    this.sceneIbl = ibl;
    this.sceneOrthographic = orthographic;
    this.sceneNlights = Math.max(0, Math.floor(nlightsActive));
    // `materials` is deliberately unused: core renumbers material indices per
    // *batch*, so the global list cannot be packed here. `drawBatch` packs each
    // batch's own materials into that batch's own scene buffer.
    this.sceneLights = lights;

    // The orchestrator calls `setCamera` *before* `setScene` (index.ts), so
    // the flags `setCamera` packed were the previous frame's. Rewriting just
    // these 12 bytes keeps an orthographic or IBL toggle from being a frame
    // stale.
    //
    // NOTE FOR PHASE 3: the WebGL layer also forces `nlights = 0` per batch in
    // wireframe mode (`draw.ts`: `mode == "wireframe" ? 0 : scene.nlights`),
    // which is how outline mode renders unlit. That is a per-*batch* override
    // and cannot live here; phase 3's `drawBatch` has to write these bytes
    // itself when the mode is wireframe.
    const flags = new Uint32Array(CAMERA_FLAGS_SIZE / 4);
    flags[0] = this.sceneNlights >>> 0;
    flags[1] = ibl ? 1 : 0;
    flags[2] = orthographic ? 1 : 0;
    this.device.queue.writeBuffer(
      this.cameraBuffer,
      CAMERA_FLAGS_OFFSET,
      flags.buffer,
      0,
      CAMERA_FLAGS_SIZE
    );
  }

  /**
   * Upload the IBL maps.
   *
   * Safe at any point in the lifecycle, which is the point: the orchestrator's
   * gate is evaluated synchronously right after `init()`, so with
   * `supportsIBL` now true the fetch and the device acquisition race each
   * other. Three cases:
   *
   *  - a D0 delegate exists -> forward verbatim. A WebGL2 delegate builds its
   *    own textures from the same `TexData`; it is ready the moment it is
   *    built, so there is nothing to queue.
   *  - no device yet -> queue, and `acquireDevice` flushes before it signals
   *    ready, so the first IBL frame is already lit.
   *  - otherwise -> convert and upload now, then rebuild the bind group.
   */
  setIBLMaps(refl: TexData[], diffuse: TexData, brdf: TexData): void {
    if (this.delegate) {
      this.delegate.setIBLMaps(refl, diffuse, brdf);
      return;
    }
    if (!this.ready || !this.device || !this.iblResources) {
      this.pendingIBL = { refl, diffuse, brdf };
      return;
    }
    this.uploadIBLMaps(refl, diffuse, brdf);
  }

  /**
   * Convert the decoded maps to `rgba16float` and write them in, replacing the
   * textures the bind group currently points at.
   *
   * The reflection environment becomes one `texture_2d` with a **mip level per
   * roughness step**, not a 2D array. The nine `refl*.exr` images are a real
   * size pyramid -- level `j` is `1024/2^j x 512/2^j`, measured against the
   * assets -- so they are valid mip levels of a single texture, and sampling one
   * at an explicit LOD is exactly what the GL path does with `textureLod`. An
   * array would have forced every layer up to 1024x512 (~36 MiB where the chain
   * needs 5.3) and thrown away the inter-level blending that keeps roughness
   * transitions smooth. See fragment.wgsl's header.
   *
   * The old textures are destroyed here rather than left for the collector,
   * mirroring `WebGLEngine.setIBLMaps` deleting its previous three: a scene that
   * swaps environments would otherwise accumulate a full 5.3 MiB chain each
   * time, and `GPUTexture.destroy()` is the only way to reclaim it eagerly.
   */
  private uploadIBLMaps(refl: TexData[], diffuse: TexData, brdf: TexData): void {
    const device = this.device;
    const old = this.iblResources;
    if (!device) return;

    // The samplers carry no per-texture state, so they are carried over rather
    // than recreated: only the three views change.
    const samplers = old
      ? {
          reflBRDFSampler: old.reflBRDFSampler,
          diffuseSampler: old.diffuseSampler,
          reflImgSampler: old.reflImgSampler,
        }
      : this.createIBLSamplers(device);

    const reflImg = this.createReflTexture(device, refl);
    const diffuseMap = device.createTexture({
      label: "asygl-ibl-diffuse",
      size: [diffuse.width, diffuse.height],
      format: IBL_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const brdfMap = device.createTexture({
      label: "asygl-ibl-brdf",
      size: [brdf.width, brdf.height],
      format: IBL_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    device.queue.writeTexture(
      { texture: diffuseMap, origin: [0, 0, 0] },
      texDataToRGBA16F(diffuse),
      rgba16FLayout(diffuse.width),
      [diffuse.width, diffuse.height, 1]
    );
    device.queue.writeTexture(
      { texture: brdfMap, origin: [0, 0, 0] },
      texDataToRGBA16F(brdf),
      rgba16FLayout(brdf.width),
      [brdf.width, brdf.height, 1]
    );

    this.iblResources = {
      ...samplers,
      reflImg,
      reflImgView: reflImg.createView(),
      diffuseMap,
      diffuseView: diffuseMap.createView(),
      brdfMap,
      brdfView: brdfMap.createView(),
    };

    // The per-batch bind groups freeze the *views*, so the cached ones have to go;
    // `drawBatch` rebuilds them around the new maps on the next draw. The
    // layout and the uniform/storage bindings are unchanged.
    this.invalidateSceneBindGroups();

    if (old) {
      old.reflImg.destroy();
      old.diffuseMap.destroy();
      old.brdfMap.destroy();
    }
  }

  /** Build the `texture_2d` that holds the reflection mip chain, and fill it.
   *
   *  The base size comes from level 0, and every level is checked against the
   *  chain WebGPU would derive from that size (`mipSize`). A mismatch means the
   *  decoded image is not the size its level is -- which a `writeTexture` would
   *  reject -- so that level is skipped and reported rather than taking the
   *  whole upload down. Skipping leaves the level zero-filled, i.e. that one
   *  roughness samples black; the alternative is a thrown error out of a
   *  fire-and-forget bootstrap promise, which is worse to debug.
   */
  private createReflTexture(device: GPUDevice, refl: TexData[]): GPUTexture {
    const [w0, h0] = [refl[0].width, refl[0].height];
    // WebGPU derives the chain by halving until a dimension reaches 1, so a
    // base of 1024x512 has 11 levels; asking for more is a creation error.
    const natural = Math.floor(Math.log2(Math.max(w0, h0))) + 1;
    const mipLevelCount = Math.min(refl.length, natural);
    if (refl.length > natural) {
      console.warn(
        `AsyGL: IBL reflection chain has ${refl.length} levels but a ` +
          `${w0}x${h0} base supports ${natural}; the extra levels are dropped.`
      );
    }

    const reflImg = device.createTexture({
      label: "asygl-ibl-refl",
      size: [w0, h0],
      mipLevelCount,
      format: IBL_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    for (let level = 0; level < mipLevelCount; ++level) {
      const tex = refl[level];
      const [w, h] = mipSize(w0, h0, level);
      if (tex.width !== w || tex.height !== h) {
        console.warn(
          `AsyGL: IBL reflection level ${level} is ${tex.width}x${tex.height}, ` +
            `expected ${w}x${h} for a ${w0}x${h0} base; level left unfilled.`
        );
        continue;
      }
      device.queue.writeTexture(
        { texture: reflImg, mipLevel: level, origin: [0, 0, 0] },
        texDataToRGBA16F(tex),
        rgba16FLayout(w),
        [w, h, 1]
      );
    }
    return reflImg;
  }

  /**
   * Enter the transparency pass.
   *
   * The z-sort itself stays in core/batch.ts; all this does is flag the engine
   * so `drawBatch` picks the depth-write-off transparent pipelines. WebGPU has
   * no `depthMask`, and the WebGL equivalent (`gl.depthMask(false)`) is global
   * state that only core's transparent batch ever observes anyway.
   */
  beginTransparentSort(): void {
    if (this.delegate) {
      this.delegate.beginTransparentSort();
      return;
    }
    this.transparentSort = true;
  }

  endTransparentSort(): void {
    if (this.delegate) {
      this.delegate.endTransparentSort();
      return;
    }
    this.transparentSort = false;
  }

  /**
   * Draw one core batch: upload whatever is dirty, then issue the draw.
   *
   * The buffer bookkeeping, the dirty flags and the program selection all live
   * in engine/webgpu/draw.ts, which mirrors engine/webgl/draw.ts step for
   * step. This method only assembles the `DrawTarget` it draws into.
   */
  drawBatch(batch: BatchData, kind: DrawKind, mode: DrawMode): void {
    if (this.delegate) {
      this.delegate.drawBatch(batch, kind, mode);
      return;
    }
    // `pass` is non-null only between beginFrame() and present().
    if (!this.ready || !this.device || !this.pass) return;
    // `iblResources` stands in for "the engine is fully stood up": every bind
    // group needs its views, and `drawBatch` cannot draw without one.
    if (!this.pipelines || !this.iblResources || !this.cameraBuffer) return;

    drawBatchInto(
      {
        device: this.device,
        pass: this.pass,
        pipelines: this.pipelines,
        makeSceneBindGroup: (scene) => this.makeSceneBindGroup(scene),
        cameraBuffer: this.cameraBuffer,
        lights: this.sceneLights,
        maxMaterials: this.capabilities.maxMaterials,
        buffers: this.batchBuffers,
        transparentSort: this.transparentSort,
        scene: {
          nlights: this.sceneNlights,
          ibl: this.sceneIbl,
          orthographic: this.sceneOrthographic,
        },
      },
      batch,
      kind,
      mode
    );
  }

  present(): void {
    if (this.delegate) {
      this.delegate.present();
      return;
    }
    if (!this.ready || !this.encoder) return;
    this.pass?.end();
    this.pass = null;
    const encoder = this.encoder;
    this.encoder = null;
    this.device.queue.submit([encoder.finish()]);
  }

  dispose(): void {
    // A disposed engine must not trigger a redraw later, even if acquisition
    // is still in flight.
    this.readyCallbacks = [];
    // Nor upload maps that were queued for it: the device they would be written
    // into is about to be destroyed.
    this.pendingIBL = null;
    if (this.delegate) {
      this.delegate.dispose();
      return;
    }
    if (!this.device) return;
    this.pass?.end();
    this.pass = null;
    this.encoder = null;
    this.depthTexture?.destroy();
    this.depthTexture = null;
    this.depthView = null;
    this.releaseGpuResources();
    this.context?.unconfigure();
    this.context = null;
    this.ready = false;
    this.device.destroy();
    this.device = null;
  }

  // -------------------------------------------------------------------
  // Device acquisition (D0)
  // -------------------------------------------------------------------
  private async acquireDevice(): Promise<void> {
    let device: GPUDevice;
    const gpu = typeof navigator !== "undefined" ? navigator.gpu : undefined;
    try {
      if (!gpu) throw new Error("navigator.gpu is unavailable");
      const adapter = await gpu.requestAdapter();
      if (!adapter) throw new Error("no WebGPU adapter");
      device = await adapter.requestDevice();
    } catch (error) {
      this.fallbackToWebGL(error);
      return;
    }
    // Assign before configuring: `createDepthView` reads `this.device`, and
    // a configure failure still has to release the device we now hold.
    this.device = device;
    // Resolve the surface format before anything that bakes it into a
    // descriptor. Queried from the platform, never hardcoded (see
    // FALLBACK_SURFACE_FORMAT).
    this.surfaceFormat = this.resolveSurfaceFormat(gpu);
    try {
      // D2: an honest, hardware-derived cap. Reporting less than the hardware
      // could hold is safe (core flushes); reporting more would not be.
      // This has to precede program creation: the WGSL bakes the cap in as
      // NMATERIALS, so it must be final before the modules are compiled.
      this.capabilities.maxMaterials = materialsFromLimits(device.limits);
      // Everything below this point that can fail runs BEFORE the canvas is
      // touched, so the D0 fallback below is still available to it.
      this.initializeShaders(device);
    } catch (error) {
      // The programs are unusable, so the device is too: release what we hold
      // before handing the canvas to WebGL rather than leaking it. The canvas
      // has NOT been claimed yet, so `getContext("webgl")` still works and the
      // delegate can really draw.
      this.releaseGpuResources();
      device.destroy();
      this.device = null;
      this.fallbackToWebGL(error);
      return;
    }
    // Point of no return. `getContext("webgpu")` gives the canvas exactly one
    // context for life, so once this runs a WebGL delegate could never draw on
    // it -- which is why this is the *last* step and not the first.
    try {
      this.configureSurface(device);
    } catch (error) {
      // Unrecoverable: the canvas is claimed but unusable, and the D0 fallback
      // cannot rescue it. Say so loudly rather than rendering a blank frame
      // behind a warning that promises a fallback which never happened.
      this.releaseGpuResources();
      device.destroy();
      this.device = null;
      console.error(
        `AsyGL: WebGPU surface configuration failed and cannot fall back to ` +
          `"webgl" (the canvas already has a WebGPU context): ${
            error instanceof Error ? error.message : String(error)
          }`
      );
      return;
    }
    this.ready = true;
    // Upload any maps the bootstrap handed us while acquisition was in flight,
    // and do it *before* signalling ready: `notifyReady` is what makes the
    // orchestrator redraw, so flushing afterwards would paint one frame lit from
    // the 1x1 placeholders and then repaint.
    this.flushPendingIBL();
    this.notifyReady();
  }

  /** Upload the maps queued by a `setIBLMaps` that landed before the device.
   *
   *  Called only from the ready path, so `device` and `iblResources` are
   *  Called from two places, and the destination depends on how acquisition
   *  ended: on success, from `acquireDevice` just before `notifyReady` (so the
   *  first redraw is already lit), and on failure, from `fallbackToWebGL`
   *  (where the delegate is the only engine that can still use them).
   *
   *  A failure is reported and dropped rather than thrown, in both cases. The
   *  scene then renders unlit, which is the degradation a failed fetch produces
   *  anyway; throwing instead would escape `fallbackToWebGL`, skip its
   *  `notifyReady()`, and leave the canvas blank for a reason nobody logged.
   */
  private flushPendingIBL(): void {
    const pending = this.pendingIBL;
    if (!pending) return;
    this.pendingIBL = null;
    try {
      if (this.delegate) {
        // Acquisition failed: hand the maps to the delegate rather than
        // dropping them. This case is not hypothetical -- the bootstrap
        // resolves entirely on microtasks during webGLStart(), while an
        // adapter rejection is a later task, so the maps are almost always
        // queued before anyone knows whether WebGPU will work. Dropping them
        // would leave an IBL scene unlit on exactly the machines with no
        // adapter, which are the ones most likely to hit it.
        this.delegate.setIBLMaps(pending.refl, pending.diffuse, pending.brdf);
        return;
      }
      this.uploadIBLMaps(pending.refl, pending.diffuse, pending.brdf);
    } catch (error) {
      console.warn(
        `AsyGL: could not upload the queued IBL maps ` +
          `(${error instanceof Error ? error.message : String(error)}); ` +
          `rendering without image-based lighting.`
      );
    }
  }

  /**
   * Pick the canvas context format.
   *
   * `getPreferredCanvasFormat()` returns a format the platform guarantees its
   * canvas context accepts, which is exactly the guarantee we need: a format
   * that is valid as a texture but not as a *presentation* format fails
   * `GPUCanvasContext.configure()`. Hardcoding one is what broke this on
   * Chromium/Dawn, where the `-srgb` variants are rejected outright.
   */
  private resolveSurfaceFormat(gpu: GPU | undefined): GPUTextureFormat {
    if (gpu && typeof gpu.getPreferredCanvasFormat === "function") {
      try {
        return gpu.getPreferredCanvasFormat();
      } catch {
        /* fall through to the default */
      }
    }
    return FALLBACK_SURFACE_FORMAT;
  }

  /**
   * Compile the WGSL and stand up the camera buffer and the IBL placeholders.
   *
   * The per-batch scene buffers and their bind groups are created lazily by
   * `drawBatch`, since only a draw knows which batches it has. Everything
   * `setCamera`/`setScene`/`setViewport` write into exists by the time `ready`
   * is set.
   */
  private initializeShaders(device: GPUDevice): void {
    const nmaterials = this.capabilities.maxMaterials;

    this.pipelines = createShaders(device, {
      nmaterials,
      nlights: MAX_LIGHTS,
      surfaceFormat: this.surfaceFormat,
      depthFormat: DEPTH_FORMAT,
    });

    // COPY_DST on both: `setCamera`/`setScene`/`setViewport` run once per frame
    // and rewrite them through `GPUQueue.writeBuffer`, which is synchronous --
    // unlike a mapped buffer, which would need `mapAsync` and so could not
    // serve a `Renderer` method that must stay sync (D0).
    this.cameraBuffer = device.createBuffer({
      label: "asygl-camera",
      // CAMERA_BUFFER_SIZE, not CAMERA_UNIFORM_SIZE: `packCamera` fills only
      // the 192-byte matrix+flags prefix, but phase 3 appended a
      // `viewport: vec2<f32>` to the WGSL `Camera` struct, so `setViewport`
      // writes 8 more bytes at offset 192 and the struct pads out to 208.
      size: CAMERA_BUFFER_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // No engine-level scene buffer: materials are per-batch, so each batch owns
    // its own (see `BatchBuffers.scene`). Bind groups are built per batch on
    // first use and cached in `sceneBindGroups`.
    this.iblResources = this.createIBLPlaceholders(device);
  }

  /**
   * Bind the uniform, storage and IBL resources into one group.
   *
   * Factored out because it runs twice: once at init around the 1x1 IBL
   * placeholders, and again from `uploadIBLMaps`, which replaces those
   * placeholders with real textures. A `GPUBindGroup` freezes the texture
   * *views* it was given, so rebuilding it is how the new maps become visible
   * without touching the pipelines or the layout.
   */
  private buildBindGroup(scene: GPUBuffer): GPUBindGroup {
    const ibl = this.iblResources;
    if (!this.pipelines || !this.cameraBuffer || !ibl || !this.device) {
      throw new Error("buildBindGroup called before the engine resources exist");
    }
    return this.device.createBindGroup({
      label: "asygl-bind-group",
      layout: this.pipelines.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: { buffer: scene } },
        { binding: 2, resource: ibl.reflBRDFSampler },
        { binding: 3, resource: ibl.diffuseSampler },
        { binding: 4, resource: ibl.reflImgSampler },
        { binding: 5, resource: ibl.reflImgView },
        { binding: 6, resource: ibl.diffuseView },
        { binding: 7, resource: ibl.brdfView },
      ],
    });
  }

  /**
   * The bind group for one batch's scene buffer, cached per buffer.
   *
   * Each batch draws against its own scene buffer (see `BatchBuffers.scene`),
   * and a bind group binds a specific buffer object -- so the cache is what
   * keeps this from allocating a group on every draw.
   */
  private makeSceneBindGroup(scene: GPUBuffer): GPUBindGroup {
    let group = this.sceneBindGroups.get(scene);
    if (!group) {
      group = this.buildBindGroup(scene);
      this.sceneBindGroups.set(scene, group);
    }
    return group;
  }

  /** Drop every cached per-batch bind group.
   *
   *  Required when the IBL maps are replaced: the maps are part of every group,
   *  so the old ones would keep pointing at destroyed texture views. */
  private invalidateSceneBindGroups(): void {
    this.sceneBindGroups.clear();
  }

  /**
   * 1x1 placeholder maps, so the bind group is valid from the first frame.
   *
   * `setIBLMaps` replaces all three with real textures and rebuilds the bind
   * group; until then the shader never reads them, because the IBL path is gated
   * on the runtime `ibl` uniform. They exist so a scene with `ibl` on but no
   * maps yet (a fetch still in flight) still binds -- and so a page that turns
   * `ibl` on without the EXR loader present does not draw against null views.
   *
   * All three are plain `2d`, matching the bind group layout: the reflection map
   * is a mip chain sampled at an explicit LOD, not a 2D array (see
   * `uploadIBLMaps`). The 1x1 base has a natural mip count of 1, which is why
   * these are created without a `mipLevelCount`.
   */
  private createIBLPlaceholders(device: GPUDevice): IBLResources {
    const flat = (label: string): GPUTexture =>
      device.createTexture({
        label,
        size: [1, 1],
        format: IBL_FORMAT,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });

    const reflImg = flat("asygl-ibl-refl");
    const diffuseMap = flat("asygl-ibl-diffuse");
    const brdfMap = flat("asygl-ibl-brdf");

    return {
      ...this.createIBLSamplers(device),
      reflImg,
      reflImgView: reflImg.createView(),
      diffuseMap,
      diffuseView: diffuseMap.createView(),
      brdfMap,
      brdfView: brdfMap.createView(),
    };
  }

  /**
   * The three IBL samplers, shared by the placeholders and by every real upload.
   *
   * Filtered-linear in both directions with repeating U/V: the reflection and
   * irradiance maps are equirectangular and wrap around the horizon, and the
   * roughness selection is the shader's business (an explicit LOD), not the
   * sampler's -- so nothing here needs mip-specific filtering.
   */
  private createIBLSamplers(device: GPUDevice): Pick<
    IBLResources,
    "reflBRDFSampler" | "diffuseSampler" | "reflImgSampler"
  > {
    const sampler = (label: string): GPUSampler =>
      device.createSampler({
        label,
        magFilter: "linear",
        minFilter: "linear",
        addressModeU: "repeat",
        addressModeV: "repeat",
      });
    return {
      reflBRDFSampler: sampler("asygl-ibl-brdf-sampler"),
      diffuseSampler: sampler("asygl-ibl-diffuse-sampler"),
      reflImgSampler: sampler("asygl-ibl-refl-sampler"),
    };
  }

  /** Destroy the GPU objects that own memory. Shader modules, pipelines,
   *  layouts and bind groups have no `destroy()`; the collector reclaims them.
   *
   *  The per-batch buffers *do* own memory, and they outlive a frame by design
   *  -- that is what makes the dirty flag meaningful -- so nothing else
   *  releases them and `dispose()` has to come through here. */
  private releaseGpuResources(): void {
    releaseBatchBuffers(this.batchBuffers);
    this.transparentSort = false;
    this.cameraBuffer = null;
    this.sceneBindGroups.clear();
    this.sceneLights = [];
    this.pipelines = null;
    if (this.iblResources) {
      this.iblResources.reflImg.destroy();
      this.iblResources.diffuseMap.destroy();
      this.iblResources.brdfMap.destroy();
      this.iblResources = null;
    }
  }

  private configureSurface(device: GPUDevice): void {
    // Claims the canvas for life: mark it before the call, because even a
    // failure here (or inside configure) leaves the canvas unusable for the
    // WebGL delegate. See `canvasClaimed`.
    this.canvasClaimed = true;
    const context = this.canvas.getContext("webgpu");
    if (!context) throw new Error("canvas has no WebGPU context");
    context.configure({
      device,
      format: this.surfaceFormat,
      alphaMode: this.alpha ? "premultiplied" : "opaque",
    });
    this.context = context;
    this.createDepthView();
  }

  /** (Re)create the depth-stencil attachment at the canvas's current size. */
  private createDepthView(): void {
    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      size: [width, height],
      format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();
  }

  /** Build the WebGL fallback and hand it the same surface (D0). */
  private fallbackToWebGL(reason: unknown): void {
    if (this.delegate) return; // already fell back: warn exactly once
    const detail = reason instanceof Error ? reason.message : String(reason);
    console.warn(`AsyGL: WebGPU unavailable (${detail}); falling back to 'webgl'.`);
    const delegate = new WebGLEngine();
    delegate.init(this.canvas, this.alpha);
    this.delegate = delegate;
    // IBL maps that were queued while acquisition was in flight belong to the
    // delegate now. Flushed before notifyReady for the same reason as on the
    // success path: the redraw it triggers should be the lit one.
    this.flushPendingIBL();
    // The delegate is ready to draw now, so this is a terminal state too: the
    // orchestrator's pending redraw has somewhere to go.
    this.notifyReady();
  }

  /** True once the D0 fallback has taken over the canvas. Exposed for tests
   *  that must tell a real WebGPU render apart from a silent delegation. */
  get isDelegated(): boolean {
    return this.delegate !== null;
  }
}
