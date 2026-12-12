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
  ROUGHNESS_LEVELS,
  createShaders,
  packCamera,
  packScene,
  sceneBufferSize,
} from "./shaders";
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
 *  we allocate". `initializeShaders()` creates the scene buffer eagerly at
 *  init at exactly `sceneBufferSize(nmaterials, MAX_LIGHTS)` bytes, so
 *  budgeting the whole limit would allocate 128 MiB of GPU memory on a typical
 *  Chrome device for a scene that has one or two materials -- and would bake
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

/** The IBL samplers and textures the bind group references.
 *
 *  `capabilities.supportsIBL` is still `false`, so nothing uploads real pixels
 *  here yet -- `setIBLMaps` and the capability flip are phase 4 (see
 *  fragment.wgsl's header for why the reflection map is a 2D *array* texture
 *  rather than a mipmapped one). These 1x1 placeholders exist so the bind
 *  group is valid from the first frame; the shader gates the IBL path on the
 *  runtime `ibl` uniform, which the orchestrator only sets when the
 *  capability is on. */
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

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
export class WebGPUEngine implements Renderer {
  readonly capabilities: EngineCapabilities = {
    // WebGPU has no point sprites; phase 3 rasterizes points as quads.
    supportsPointSprites: false,
    // IBL is ported and bound (fragment.wgsl carries the array-texture path),
    // but inert: `setIBLMaps` still does nothing and the orchestrator's
    // `W.ibl && supportsIBL` gate never reaches it. Building the real textures
    // from `TexData` and flipping this to `true` is phase 4.
    supportsIBL: false,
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
  /** Materials then lights, packed by `packScene`. */
  private sceneBuffer: GPUBuffer | null = null;
  private bindGroup: GPUBindGroup | null = null;
  private iblResources: IBLResources | null = null;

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
    if (!this.ready || !this.device || !this.sceneBuffer || !this.cameraBuffer) return;

    // Keep the engine's copy current so the next `setCamera` pack is right.
    this.sceneIbl = ibl;
    this.sceneOrthographic = orthographic;
    this.sceneNlights = Math.max(0, Math.floor(nlightsActive));

    this.device.queue.writeBuffer(
      this.sceneBuffer,
      0,
      packScene(materials, lights, this.capabilities.maxMaterials, MAX_LIGHTS)
    );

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

  setIBLMaps(refl: TexData[], diffuse: TexData, brdf: TexData): void {
    // `capabilities.supportsIBL` is false, so the orchestrator's
    // `W.ibl && supportsIBL` gate never reaches this on the WebGPU track.
    if (this.delegate) this.delegate.setIBLMaps(refl, diffuse, brdf);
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
    if (!this.pipelines || !this.bindGroup || !this.cameraBuffer) return;

    drawBatchInto(
      {
        device: this.device,
        pass: this.pass,
        pipelines: this.pipelines,
        bindGroup: this.bindGroup,
        cameraBuffer: this.cameraBuffer,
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
    this.notifyReady();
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
   * Compile the WGSL and stand up the uniform/storage buffers and bind group.
   *
   * Phase 3 binds `bindGroup` into the render pass from `drawBatch`, once per
   * batch. Everything `setCamera`/`setScene`/`setViewport` write into exists by
   * the time `ready` is set.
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

    this.sceneBuffer = device.createBuffer({
      label: "asygl-scene",
      size: sceneBufferSize(nmaterials, MAX_LIGHTS),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.iblResources = this.createIBLPlaceholders(device);

    this.bindGroup = device.createBindGroup({
      label: "asygl-bind-group",
      layout: this.pipelines.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: { buffer: this.sceneBuffer } },
        { binding: 2, resource: this.iblResources.reflBRDFSampler },
        { binding: 3, resource: this.iblResources.diffuseSampler },
        { binding: 4, resource: this.iblResources.reflImgSampler },
        { binding: 5, resource: this.iblResources.reflImgView },
        { binding: 6, resource: this.iblResources.diffuseView },
        { binding: 7, resource: this.iblResources.brdfView },
      ],
    });
  }

  /**
   * 1x1 placeholder maps so the bind group is valid before phase 4.
   *
   * The reflection map is a 2D **array** with one layer per roughness level,
   * not a mipmapped texture: WebGL's nine `refl*.exr` images are not a mipmap
   * chain, and WebGPU requires mip levels to be derived from one image. A
   * texture created `dimension: "2d"` with more than one layer gets a
   * `"2d-array"` view by default, which is what the shader's
   * `texture_2d_array<f32>` binding wants.
   */
  private createIBLPlaceholders(device: GPUDevice): IBLResources {
    const sampler = (label: string): GPUSampler =>
      device.createSampler({
        label,
        magFilter: "linear",
        minFilter: "linear",
        addressModeU: "repeat",
        addressModeV: "repeat",
      });

    const flat = (label: string): GPUTexture =>
      device.createTexture({
        label,
        size: [1, 1],
        format: IBL_FORMAT,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });

    const reflImg = device.createTexture({
      label: "asygl-ibl-refl",
      size: [1, 1, ROUGHNESS_LEVELS],
      dimension: "2d",
      format: IBL_FORMAT,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    const diffuseMap = flat("asygl-ibl-diffuse");
    const brdfMap = flat("asygl-ibl-brdf");

    return {
      reflBRDFSampler: sampler("asygl-ibl-brdf-sampler"),
      diffuseSampler: sampler("asygl-ibl-diffuse-sampler"),
      reflImgSampler: sampler("asygl-ibl-refl-sampler"),
      reflImg,
      reflImgView: reflImg.createView(),
      diffuseMap,
      diffuseView: diffuseMap.createView(),
      brdfMap,
      brdfView: brdfMap.createView(),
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
    this.sceneBuffer = null;
    this.bindGroup = null;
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
