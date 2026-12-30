// AsyGL -- WebGPU engine: device, surface, and Renderer lifecycle
//
// Owns a real `GPUDevice`, configures the canvas surface, drives the frame and
// presents it. The programs are shaders.ts's business and the per-batch upload
// is draw.ts's; this file is the lifecycle around them.
//
// The hard part is that device acquisition is two promises while
// `Renderer.init()` is synchronous: `webGLStart()` calls `init()` inline and
// starts the frame loop in the same tick, so `init()` cannot await anything.
// The resolution is a *delegating* engine:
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
  VERTEX_COLOR_BUFFERS,
  DEPTH_FORMAT,
  OIT_PASS_TARGET_FORMAT,
  createShaders,
  createOITShaders,
  createOITStore,
  createOITBlend,
  packCamera,
} from "./shaders";
import type { WebGPUOITPipelines, WebGPUOITStore, WebGPUOITBlend } from "./shaders";
import { texDataToRGBA16F, mipSize, RGBA16F_BYTES_PER_TEXEL } from "./ibl";
import { CAPTURE_FORMAT, describeCaptureProbe, probeCaptureFormat } from "./capture";
import type { CaptureProbe } from "./capture";
import type { WebGPUPipelines } from "./shaders";
import {
  DEFAULT_MAX_BUFFER_SIZE,
  DEFAULT_STORAGE_BUFFER_BINDING_SIZE,
  OITBuffers,
  resolveWorkgroupSizes,
  switchBlendPipeline,
} from "./oit";
import type { OITFeedback } from "./oit";
import { replayDraw, releaseBatchBuffers, uploadBatch } from "./draw";
import type { BatchBufferMap, DrawTarget, ExtraBindGroup, RecordedDraw } from "./draw";

// The material stride is defined next to the WGSL structs it mirrors; it is
// re-exported here because the tests (and `materialsFromLimits` below)
// have always read it from this module.
export { MATERIAL_STRIDE_BYTES };

// ---------------------------------------------------------------------------
// Material budget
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
 * Derive the per-batch material cap from the hardware limits.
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

/**
 * Ask the adapter for the storage limits it supports, falling back to whatever the
 * platform grants when it will not.
 *
 * The one that matters is `maxStorageBufferBindingSize`: it bounds how large a
 * transparent scene's fragment lists can be, because a buffer above it cannot be
 * bound as storage at all -- and that failure is silent, an invalid bind group with
 * no exception, rather than something to catch. Chrome grants 128 MiB by default,
 * which is 8.4 M fragments, and heavily transparent scenes reach it; the hardware
 * behind the adapter usually allows far more.
   *
   * Raising a limit commits no memory: buffers are allocated when a scene asks for
   * them. Only values above what the platform would grant anyway are asked for, so
   * an adapter reporting less cannot take capacity away, and a refusal falls back to
   * a plain request rather than to the WebGL delegate -- losing WebGPU over a scene
   * that does not fit would be a far worse trade than reporting the number where it
   * happens.
 */
export async function requestDevice(adapter: GPUAdapter): Promise<GPUDevice> {
  const limits = adapter.limits;
  const required: Record<string, number> = {};
  if (limits) {
    if (limits.maxStorageBufferBindingSize > DEFAULT_STORAGE_BUFFER_BINDING_SIZE) {
      required.maxStorageBufferBindingSize = limits.maxStorageBufferBindingSize;
    }
    if (limits.maxBufferSize > DEFAULT_MAX_BUFFER_SIZE) {
      required.maxBufferSize = limits.maxBufferSize;
    }
  }
  if (Object.keys(required).length === 0) return adapter.requestDevice();
  try {
    return await adapter.requestDevice({ requiredLimits: required });
  } catch {
    return adapter.requestDevice();
  }
}

/** The document a page shares state through, or `null` when this frame cannot see one:
 *  a cross-origin embedder throws on `window.top.document`, and node has no window at
 *  all. Nothing can then be shared, and a frame keeps a device of its own -- which is
 *  what every page did before there was one to share. */
function pageScope(): Record<string, unknown> | null {
  try {
    return typeof window !== "undefined" && window.top
      ? (window.top.document as unknown as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

/** Ask the platform for a device, with no page to share one through. */
async function platformDevice(gpu: GPU): Promise<GPUDevice> {
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  return requestDevice(adapter);
}

/** Where a page keeps the device its frames share, on that page's own document -- beside
 *  the `asygl` and `offscreen` slots `WebGLEngine.initGL()` caches its context in. */
export const PAGE_DEVICE = "asyglDevice";

/** Where a page keeps the device it already has, once acquisition has settled.
 *
 *  A frame that finds one here takes the object rather than awaiting the promise beside
 *  it: a promise made by a frame whose document has since been discarded never resumes
 *  for the frame awaiting it -- measured in Chrome, where the await simply does not
 *  return and the frame draws nothing, reports nothing. Handing over the device itself
 *  is what the WebGL half of this engine has always done with its shared context. */
export const PAGE_DEVICE_READY = "asyglDeviceReady";

/** Where a page keeps the capture verdict of the device it shares, beside the device
 *  that verdict was measured on.
 *
 *  A probe is a property of a device, not of a frame, and running one again in a later
 *  frame means awaiting `popErrorScope()` on a device another frame's document opened --
 *  an await measured not to return in Chrome, leaving that frame configured and silent.
 *  Reading the page's verdict instead costs nothing and skips the await entirely; the
 *  device it belongs to travels with it, so a device the page no longer has is probed
 *  again rather than answered for. */
const PAGE_CAPTURE = "asyglCapture";

/** The verdict a page holds for this device, or `undefined` when it holds none -- or one
 *  about another device, which is not an answer about this one. */
function readPageCapture(
  scope: Record<string, unknown> | null,
  device: GPUDevice
): CaptureProbe | undefined {
  try {
    const entry = scope ? (scope[PAGE_CAPTURE] as { device: GPUDevice; probe: CaptureProbe }) : undefined;
    if (entry && entry.device === device) return entry.probe;
  } catch {
    /* a document that will not be read has nothing to share */
  }
  return undefined;
}

/** Record what this frame measured about `device`, for the frames that follow. */
function writePageCapture(
  scope: Record<string, unknown> | null,
  device: GPUDevice,
  probe: CaptureProbe
): void {
  try {
    if (scope) scope[PAGE_CAPTURE] = { device, probe };
  } catch {
    /* a document that will not take a write shares nothing */
  }
}



/** Where a page keeps the fallbacks its frames have already been told about. */
const PAGE_WARNINGS = "asyglReported";

/** Where a page keeps the reason its device acquisition was refused.
 *
 *  A refusal cached as a promise only works while the frame that made it lives: awaited
 *  after that document is gone it never settles at all, which is how a gallery's second
 *  image came to hang here without a device, a fallback or an error. The reason travels
 *  as text instead, so a frame arriving later can refuse for itself rather than wait on
 *  a promise nothing will ever settle. */
const PAGE_REFUSAL = "asyglRefusal";

/** Record on the page why none of its frames can have a device, once and in words.
 *
 *  Called for every page-wide failure, whether or not an acquisition promise was ever
 *  made: a browser with no `navigator.gpu` fails before there is one to cache. */
function rememberPageRefusal(scope: Record<string, unknown> | null, reason: unknown): void {
  if (!scope) return;
  try {
    if (typeof scope[PAGE_REFUSAL] !== "string") scope[PAGE_REFUSAL] = reasonText(reason);
  } catch {
    /* a document that will not take a write shares nothing */
  }
}



/** How many distinct reasons a page remembers: past that it reports again rather than
 *  keep a list for the life of the document. */
const MAX_REPORTED_REASONS = 8;

/** A reason's own words, whichever realm it was born in.
 *
 *  `instanceof Error` is a statement about realms rather than about errors. A gallery gives
 *  every image a frame of its own and they share one device promise through the page's
 *  document, so the error thrown by the frame that asked reaches the others as an object
 *  their own `Error` does not recognise -- and stringifying that prefixes the message, so
 *  one refusal is spelled "Error: no WebGPU adapter" here and "no WebGPU adapter" there.
 *  The page remembers reasons by what they say, and would remember this one twice. */
function reasonText(reason: unknown): string {
  const message = (reason as { message?: unknown } | null | undefined)?.message;
  return typeof message === "string" ? message : String(reason);
}

/** Has this page already been told about this reason?
 *
 *  A gallery gives every image a frame and they fall back together, so one line per image
 *  says the same thing N times and buries what is worth reading. Reasons are kept apart
 *  rather than collapsed into a single notice, so a page whose frames fail differently
 *  still reports each way it failed; a frame that cannot see a document reports for
 *  itself. */
function reportedOnPage(detail: string): boolean {
  const scope = pageScope();
  if (!scope) return false;
  try {
    const seen = (scope[PAGE_WARNINGS] as string[] | undefined) ?? [];
    if (seen.includes(detail)) return true;
    if (seen.length < MAX_REPORTED_REASONS) scope[PAGE_WARNINGS] = [...seen, detail];
    return false;
  } catch {
    /* a document that will not take a write gets no quiet */
  }
  return false;
}

/** Take one of a page's device slots off it, but only while it still holds this one: by
 *  now another frame may have replaced it. A document that refuses writes is a no-op
 *  throughout. */
function dropPageSlot(
  scope: Record<string, unknown>,
  key: string,
  value: unknown
): void {
  try {
    if (scope[key] === value) delete scope[key];
  } catch {
    /* nothing to take back from a document that will not take a write */
  }
}

/** Forget a device the platform later loses, so a frame arriving after that may ask
 *  afresh. Memory pressure brings losses to a page of images, and a device handed on
 *  would be one no frame can draw with.
 *
 *  A refusal is deliberately left in place -- see `acquireSharedDevice()`. It is handled
 *  here only so that nothing is left unhandled on the success chain, where a rejection
 *  would surface as one of its own; a `lost` that fails to report is forgotten like any
 *  other loss, since a device the platform will not describe is no better than one it has
 *  dropped. */
function keepPageCacheHonest(scope: Record<string, unknown>, pending: Promise<GPUDevice>): void {
  const forget = (device?: GPUDevice) => {
    dropPageSlot(scope, PAGE_DEVICE, pending);
    if (device) dropPageSlot(scope, PAGE_DEVICE_READY, device);
  };
  pending.then(
    // Published the moment it resolves, so that a frame arriving later takes the device
    // itself rather than awaiting a promise this frame's document made.
    (device) => {
      try {
        scope[PAGE_DEVICE_READY] = device;
      } catch {
        /* a document that will not take a write shares nothing */
      }
      device.lost?.then(() => forget(device), () => forget(device));
    },
    (error) => {
      // The refusal stands as the page's answer, and is kept as text rather than only as
      // this promise: once this document is gone no frame can await it, so a later one
      // reads the reason instead of waiting for a settlement that will never come.
      rememberPageRefusal(scope, error);
    }
  );
}


/** The canvas would not hand out a WebGPU context -- as opposed to handing one out
 *  and then refusing to be configured with it.
 *
 *  Worth distinguishing, because the two are opposite in every way that matters:
 *  nothing has been taken from the canvas in the first case, so another engine can
 *  still have it, while the second leaves it committed to WebGPU for life. */
class NoSurfaceContext extends Error {
  constructor() {
    super("this canvas will not give a WebGPU context");
  }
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
const DEPTH_CLEAR = 1.0;

/** `W.background` as four finite components.
 *
 *  `W.background` is a plain `number[]` and may still be short before the emitter
 *  has run, so every component falls back rather than handing a validator
 *  `undefined`. Shared by the two places that need it -- the opaque pass's clear
 *  value and the blend pass's background uniform -- because a pixel with no list
 *  composites onto the same colour the frame was cleared to, and two spellings of
 *  that would show up as a halo around every transparent patch. */
function backgroundRGBA(): [number, number, number, number] {
  const background = W.background;
  return [background[0] ?? 0, background[1] ?? 0, background[2] ?? 0, background[3] ?? 1];
}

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
    // WebGPU has no point sprites; draw.ts rasterizes points as quads.
    supportsPointSprites: false,
    // IBL is served. `setIBLMaps` converts the decoded EXR pixels to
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
    // The one capability here that is not a property of the engine: it is
    // rewritten whenever the PSI list bind groups are decided -- see
    // `updateExactTransparency`. False until a frame can really composite.
    exactTransparency: false,
  };

  /** The element this engine was handed -- its surface, and the one whose size
   *  every attachment is built from. What an embedding page should composite is not
   *  always this: see {@link WebGPUEngine.canvas}. */
  private surface: HTMLCanvasElement;

  private alpha = false;
  /** True once a device is owned and the surface is configured. */
  private ready = false;
  /** The canvas size `rebuildCanvasAttachments()` built for, so `beginFrame()` can tell
   *  whether the canvas changed without telling us. Zero until something has been built. */
  private attachmentWidth = 0;
  private attachmentHeight = 0;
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
  /** The opaque-capture attachment: the second colour attachment of the opaque
   *  pass. rgb is the opaque fragment's linear colour and alpha its window depth,
   *  which is what lets the composite cull against opaque geometry without a depth
   *  attachment of its own. Allocated at canvas size and rebuilt wherever depth is,
   *  because both are addressed in framebuffer pixels by the same passes. */
  private captureTexture: GPUTexture | null = null;
  private captureView: GPUTextureView | null = null;
  /** The surface view the frame's image is drawn into.
   *
   *  Acquired by `encodeOpaqueBase`, in whichever task draws the image -- for a
   *  transparent frame that is the one after its count resolves, and the texture
   *  from before that is not this frame's to render into. */
  private surfaceView: GPUTextureView | null = null;

  /** What the device said about the opaque-capture format, or `null` before
   *  acquisition resolves. This field only records the answer: a negative one is
   *  enforced by `createCaptureView`, where the attachment is built. Exposed as a
   *  getter so tests and diagnostics can read it without reaching into engine
   *  internals. */
  private captureProbeResult: CaptureProbe | null = null;
  /** Centered sub-rectangle for this frame (see `setViewport`). */
  private viewportRect = { x: 0, y: 0, width: 1, height: 1 };

  /** The pass currently open, or `null` between passes and outside a frame.
   *
   *  A transparent frame sequences several -- opaque, count, compute, store, blend
   *  -- so each pass opener here applies the frame's dynamic state and closes what
   *  it opened. */
  private pass: GPURenderPassEncoder | null = null;

  // --- programs, buffers, bind group -------------------------------------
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
   *  This is a timing fix. `Renderer.init()` is synchronous but
   *  device acquisition is two promises, and the orchestrator evaluates
   *  its `W.ibl && capabilities.supportsIBL` gate immediately after `init()` --
   *  so with `supportsIBL` now `true` the EXR fetch starts on a tick that does
   *  not wait for the adapter, and `setIBLMaps` will very often land on an
   *  engine with no device. Dropping the maps would leave the scene lit from
   *  1x1 placeholders, *intermittently*, depending on which of the two races
   *  wins. Stashing them and flushing from the ready path makes the order
   *  irrelevant. */
  private pendingIBL: PendingIBL | null = null;

  /** Per-batch GPU buffers, keyed by the core batch object. Mirrors
   *  the WebGL engine's `buffers` map so the two engines are auditable against
   *  each other; released by `dispose()`. */
  private batchBuffers: BatchBufferMap = new Map();

  /** Marks the transparency window: draws issued while it is open are recorded for
   *  the count and store passes instead of the surface. Named for what it does here
   *  rather than for the `beginTransparentSort()` call that opens it, because
   *  nothing is sorted -- the whole point of the lists is that order is recovered
   *  per pixel, not imposed on the draws. */
  private inTransparencyWindow = false;

  // --- order-independent transparency: count and reduce ----------------------
  //
  // Stood up lazily on the first frame that reaches `beginTransparentSort()`, so
  // an opaque-only scene compiles none of this and allocates none of it. That is
  // the point of building it here rather than with the rest of `initializeShaders`:
  // every pass below is one only an already transparent frame will ever open.

  /** The PSI buffer set: counters, prefix sums, feedback, params. */
  private oit: OITBuffers | null = null;
  /** The count pipeline and the three reduction pipelines, with their layouts. */
  private oitPipelines: WebGPUOITPipelines | null = null;
  /** The store pipeline: shading plus offset decrement plus list store. Built with
   *  the rest of the OIT set, and drawn into a pass that writes no pixel. */
  private oitStore: WebGPUOITStore | null = null;
  /** The two composite pipelines (`ARRAYSIZE` small and big) with their layout:
   *  they sample the captured base and the lists, sort, and write the surface. */
  private oitBlend: WebGPUOITBlend | null = null;
  /** Bind groups for those layouts. All freeze OIT buffers, so all are rebuilt
   *  whenever a resize recreates them or a growth reallocates the fragment arrays.
   *
   *  The store and blend groups are `null` until the PSI buffers exist, which is
   *  not until a transparent frame's count has come back. */
  private oitCountBindGroup: GPUBindGroup | null = null;
  private oitComputeBindGroup: GPUBindGroup | null = null;
  private oitStoreBindGroup: GPUBindGroup | null = null;
  private oitBlendBindGroup: GPUBindGroup | null = null;
  /** The blend pass's background colour: `W.background`, as the composite's base
   *  for a pixel with no opaque geometry. Written only when it changes -- see
   *  {@link WebGPUEngine.writeBlendBackground}. */
  private blendBackgroundBuffer: GPUBuffer | null = null;
  /** Last background value written into that buffer, or `null` if none yet. */
  private blendBackgroundWritten: number[] | null = null;
  /** The count/store passes' attachment: canvas-sized, cleared, discarded, and masked
   *  off on both sides so no pixel is ever written through it. A pass with no
   *  attachment at all is invalid -- see `OIT_PASS_TARGET_FORMAT`. */
  private oitPassTarget: GPUTexture | null = null;
  /** Its view, cached because both passes take it every transparent frame. */
  private oitPassTargetView: GPUTextureView | null = null;
  /** The command buffer a transparent frame's counts are encoded into.
   *
   *  Separate from the image's, and submitted before it: nothing in it touches an
   *  attachment the canvas owns, so it can go out while the frame waits for its
   *  total. See {@link WebGPUEngine.runOITCountPass}. */
  private oitEncoder: GPUCommandEncoder | null = null;
  /** Which composite pipeline a transparent frame draws with. Switched from the
   *  frame's own feedback with hysteresis -- see `switchBlendPipeline`. */
  private blendBig = false;
  /** Draws recorded this frame outside the transparency window: the opaque base. */
  private frameDraws: RecordedDraw[] = [];
  /** Draws issued inside this frame's transparency window, replayed by the count
   *  pass here and by the store pass once this frame's total has arrived. Held as
   *  GPU handles rather than core batches because both replays run after core has
   *  cleared `transparentData` -- see `RecordedDraw`. Core draws exactly one batch
   *  in the window, but the window is a contract about a *phase* of the frame, so
   *  this is a list. */
  private oitDraws: RecordedDraw[] = [];
  /** True when this frame drew transparency: `present()` submits its counts and
   *  draws it in a second task rather than in one submission. */
  private frameDeferred = false;
  /** True when this frame's transparency could not be composited, so nothing of it
   *  reaches the canvas: see {@link WebGPUEngine.declineFrame}. */
  private frameDeclined = false;
  /** Causes already reported by {@link WebGPUEngine.declineFrame}, so a scene that
   *  cannot be composited says so once rather than once per frame. */
  private declineReported = new Set<string>();

  // Scene flags kept on the engine so `setCamera` can pack them: the
  // orchestrator calls `setCamera` before `setScene` each frame.
  private sceneNlights = 0;
  private sceneIbl = false;
  private sceneOrthographic = false;

  // -------------------------------------------------------------------
  // Renderer lifecycle
  // -------------------------------------------------------------------
  /** The canvas holding this frame's picture -- the surface, unless acquisition
   *  failed and a WebGL delegate took over.
   *
   *  The delegate renders into an offscreen canvas of its own, shared across the
   *  frames of an embedded page, because a WebGL context is a scarce resource worth
   *  sharing. An embedding page composites `canvas` onto its visible element, so it
   *  has to be told about that switch: reporting the surface instead would copy an
   *  element nothing ever drew on, and the picture would never appear. */
  get canvas(): HTMLCanvasElement {
    return this.delegate ? this.delegate.canvas : this.surface;
  }

  init(canvas: HTMLCanvasElement, alpha: boolean): void {
    this.surface = canvas;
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

  /** Has the backing store moved since the attachments were built for it? Core sizes
   *  the canvas element itself -- on a window resize, and from `setCanvas()` on an
   *  embedded page -- and tells no engine about it, so this is checked at the head of
   *  every frame rather than assumed. */
  private canvasResized(): boolean {
    return (
      this.surface.width !== this.attachmentWidth ||
      this.surface.height !== this.attachmentHeight
    );
  }

  /** Recreate every attachment whose size comes from the canvas.
   *
   *  The canvas context picks up a new size on its own, so these are the only things
   *  that can go stale -- and going stale is not merely a validation error here: blend
   *  samples the capture at integer screen coordinates, and an out-of-range
   *  `textureLoad` reads as zero alpha, which is this engine's "nothing opaque under
   *  this pixel" sentinel. Transparency would then composite with no depth test at all
   *  across that region of the screen.
   *
   *  Called from `beginFrame()` when the canvas changed underneath us -- which is how
   *  a window resize reaches an engine at all, since core sizes the element itself and
   *  reports nothing. */
  private rebuildCanvasAttachments(): void {
    if (!this.ready || !this.device) return;
    this.attachmentWidth = Math.max(1, this.surface.width);
    this.attachmentHeight = Math.max(1, this.surface.height);
    this.createDepthView();
    this.createCaptureView();
    // The OIT buffers are sized from the canvas too, and rebuilding them means
    // their bind groups name destroyed buffers -- so both happen together here.
    if (this.oit) {
      this.oit.resize(this.attachmentWidth, this.attachmentHeight);
      this.buildOITBindGroups();
      // Canvas-sized like the two attachments above it, and for the same reason: a
      // stale one would make the render area disagree with the scissor.
      this.createOITPassTarget();
    }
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
    // Driven by W.canvasWidth/Height, not by W.viewportMargin, which only scales
    // ArcballFactor (dom/canvas.ts).
    const width = Math.max(1, Math.round(W.canvasWidth));
    const height = Math.max(1, Math.round(W.canvasHeight));
    this.viewportRect = {
      x: Math.round(0.5 * (this.surface.width - width)),
      y: Math.round(0.5 * (this.surface.height - height)),
      width,
      height,
    };

    // `vertex_points` rasterizes points as camera-facing quads, and a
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

  /**
   * Open a frame: reset what the frame records, and rebuild any attachment the
   * canvas has outgrown. Nothing is encoded here -- see below for why.
   */
  beginFrame(): void {
    if (this.delegate) {
      this.delegate.beginFrame();
      return;
    }
    if (!this.ready || !this.device || !this.context) return;
    // Checked rather than trusted: see `canvasResized()`.
    if (this.canvasResized()) this.rebuildCanvasAttachments();
    // Nothing is encoded here. Core's draws are recorded as they are issued and
    // encoded at `present()`, because which submission a frame belongs to is not
    // known until its transparency window has been seen -- and a transparent frame
    // counts in one submission and draws in another, where only the second may
    // acquire the surface texture (`getCurrentTexture()` has to be called in the
    // task that renders to it).
    this.surfaceView = null;
    this.frameDraws = [];
    this.oitDraws = [];
    this.frameDeferred = false;
    this.frameDeclined = false;
  }

  /**
   * Clear the canvas to `W.background`, drawing nothing.
   *
   * The surface texture is acquired here, in whichever task shows this frame's
   * answer, for the same reason `encodeOpaqueBase` acquires it there.
   */
  private presentBlank(): void {
    const device = this.device;
    if (!device || !this.context) return;
    const [r, g, b, a] = backgroundRGBA();
    const encoder = device.createCommandEncoder({ label: "asygl-blank" });
    encoder
      .beginRenderPass({
        label: "asygl-blank",
        colorAttachments: [
          {
            view: this.context.getCurrentTexture().createView(),
            clearValue: { r, g, b, a },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      })
      .end();
    device.queue.submit([encoder.finish()]);
  }

  /**
   * Report that this frame has no correct picture, and do not draw it.
   *
   * Neither half of such a frame is it: the opaque geometry alone would hide every
   * transparent surface, and drawing them unsorted would composite them in
   * submission order -- which is what the lists exist to avoid. An incorrect image is
   * never the answer, however partial.
   *
   * What replaces it depends on whether the next frame will be any better. A decline
   * that will heal -- the canvas changed size under this frame -- submits nothing at
   * all, so the correct next frame is what the user sees instead of a flash. One that
   * will not clears the surface: leaving the previous frame up would be showing an
   * image this scene never produced, and only a canvas says that as clearly as a
   * console line does not.
   *
   * `cause` is reported once per episode -- what causes it, a scene too large for
   * this device's fragment storage say, persists across frames, and a line per frame
   * would bury everything else in the log. A frame that draws ends the episode, so a
   * problem that comes and goes is reported each time it starts. `detail` carries
   * what varies between frames of one cause and is printed with that first report.
   */
  private declineFrame(
    cause: string,
    options: { heals?: boolean; fatal?: boolean; detail?: string } = {}
  ): void {
    this.frameDeclined = true;
    if (!this.declineReported.has(cause)) {
      this.declineReported.add(cause);
      const suffix = options.detail ? ` (${options.detail})` : "";
      const line =
        `AsyGL: ${cause}${suffix}; ` +
        (options.heals
          ? "this frame is not drawn -- the canvas keeps the last one."
          : "this frame is cleared to the background.");
      if (options.fatal) console.error(line);
      else console.warn(line);
    }
    if (!options.heals) this.presentBlank();
  }

  /** A frame reached the canvas, so whatever was declined before it is over: the
   *  next decline of the same cause is a new episode and gets reported again. */
  private frameDrew(): void {
    this.declineReported.clear();
  }

  /**
   * Encode the opaque pass into `encoder` and draw the frame's opaque geometry
   * into it.
   *
   * Two colour attachments, and see `captureTarget` in shaders.ts for what each
   * pipeline has to declare to match:
   *
   *  0. the surface, cleared to `W.background` and stored;
   *  1. the opaque capture, cleared to `alpha = 0`, the "nothing opaque here"
   *     sentinel the composite tests -- stored because a later pass reads it.
   *
   * Depth is cleared here and only here; later passes load it, which is why the
   * clear value lives with this pass rather than being a property of the view.
   *
   * The surface texture is acquired *here*, in whichever task encodes the frame's
   * image. For a transparent frame that is the task after its count resolves, and
   * a view taken before would not be this frame's texture any more.
   */
  private encodeOpaqueBase(encoder: GPUCommandEncoder, draws: RecordedDraw[]): void {
    const context = this.context;
    if (!context) return;
    this.surfaceView = context.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass(this.surfacePassDescriptor());
    this.pass = pass;
    this.applyPassState();
    for (const draw of draws) {
      replayDraw(pass, draw, draw.pipeline, this.makeSceneBindGroup(draw.scene));
    }
    this.endPass();
  }

  /** The opaque pass's attachments: the surface, the opaque capture, and depth. */
  private surfacePassDescriptor(): GPURenderPassDescriptor {
    const [r, g, b, a] = backgroundRGBA();
    const colorAttachments: GPURenderPassColorAttachment[] = [
      {
        view: this.surfaceView,
        clearValue: { r, g, b, a },
        loadOp: "clear",
        storeOp: "store",
      },
    ];
    // Only a frame that will be composited carries the opaque base, and the pipelines
    // were built to match -- see `needsCapture`.
    if (this.needsCapture) {
      colorAttachments.push({
        view: this.captureView,
        // Zero alpha is the sentinel, not an arbitrary clear colour.
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: "clear",
        storeOp: "store",
      });
    }
    return {
      label: "asygl-opaque",
      colorAttachments,
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: DEPTH_CLEAR,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    };
  }

  /** Apply the dynamic state every pass of the frame needs.
   *
   * Viewport and scissor are dynamic state on the pass, not descriptor fields:
   * a fresh pass defaults both to the whole render area, so the centered
   * sub-rectangle has to be applied explicitly (same split the WebGL engine
   * makes between gl.viewport and a full-canvas gl.scissor).
   *
   * It is a method rather than two lines at the end of each pass opener because
   * it is per-*pass*, not per-frame: every pass starts with the default state, so
   * each one has to re-apply this. Getting that wrong for the blend pass would
   * composite into the top-left corner of the canvas. */
  private applyPassState(): void {
    const rect = this.viewportRect;
    this.pass.setViewport(rect.x, rect.y, rect.width, rect.height, 0, 1);
    this.pass.setScissorRect(0, 0, this.surface.width, this.surface.height);
  }

  /** Close the pass that is open, if any.
   *
   * Idempotent by construction: `pass` is nulled here, so calling it twice --
   * from `present()` and from `dispose()`, or from a `present()` that follows an
   * abandoned frame -- cannot end a pass that is not open. */
  private endPass(): void {
    this.pass?.end();
    this.pass = null;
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
    // and cannot live here; draw.ts's per-batch path has to write these bytes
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
   *  - a delegate exists -> forward verbatim. A WebGL2 delegate builds its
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
   * Enter the transparency window.
   *
   * The z-sort stays in core/batch.ts, which skips it when
   * `capabilities.exactTransparency` says this engine recovers order per pixel
   * itself; what the window changes here is only which pass a batch belongs to.
   */
  beginTransparentSort(): void {
    if (this.delegate) {
      this.delegate.beginTransparentSort();
      return;
    }
    this.inTransparencyWindow = true;
  }

  /**
   * Leave the transparency window, and count this frame's transparent fragments.
   *
   * This is the first half of a transparent frame, and counting is all that
   * happens here. The fragment lists have to be at least as large as the total
   * this count produces -- writing past the end of them is silently truncated
   * rather than reported -- and a total can only be read back after the submission
   * carrying it. So `present()` submits this half alone, nothing that touches the
   * surface goes with it, and the second half draws the frame once the number has
   * arrived: see {@link WebGPUEngine.compositeDeferred}.
   */
  endTransparentSort(): void {
    if (this.delegate) {
      this.delegate.endTransparentSort();
      return;
    }
    const draws = this.oitDraws;
    // Closed before the count pass runs, so a frame that cannot be counted leaves
    // no window open for the next one to inherit.
    this.inTransparencyWindow = false;
    if (!this.ready || !this.device || draws.length === 0) return;
    if (this.runOITCountPass(draws)) this.frameDeferred = true;
  }

  /**
   * Open the count pass, replay the transparent batches into it, and dispatch the
   * three reductions. Returns whether the counts are encoded: `false` means the
   * frame was declined, and nothing of it has been submitted.
   *
   * The order is forced: `resetForFrame` clears counters that the count pass
   * accumulates *into*, so it comes first; sum1 reads what sum3's input the count
   * pass wrote, and sum3 reads sum2's output, so the dispatches follow in order.
   * Pass boundaries inside one command buffer are implicit barriers, which is
   * why there is no explicit barrier anywhere here.
   */
  private runOITCountPass(draws: RecordedDraw[]): boolean {
    const device = this.device;
    if (!device) return false;

    // Triangle-list only: the count pipeline rasterizes triangles, and a batch of
    // any other topology would be counted as a different fragment set than the
    // store pass places -- wrong pixels, reported by nothing. Core does not open the
    // window in wireframe mode, so this cannot happen today; if it ever does, the
    // frame is declined rather than drawn from two disagreeing fragment sets.
    for (const draw of draws) {
      if (draw.key !== "transparent-fill") {
        this.declineFrame(
          `the transparency window produced '${draw.key}', which cannot be counted`,
        );
        return false;
      }
    }

    this.ensureOIT();
    const oit = this.oit;
    const pipelines = this.oitPipelines;
    const countBindGroup = this.oitCountBindGroup;
    const computeBindGroup = this.oitComputeBindGroup;
    const colorAttachments = this.oitPassColorAttachment();
    if (
      !oit ||
      !pipelines ||
      !countBindGroup ||
      !computeBindGroup ||
      !colorAttachments
    ) {
      this.declineFrame("the transparency passes could not be stood up");
      return false;
    }

    // Its own command buffer, and the only thing `present()` submits for a
    // transparent frame's first half.
    const encoder = device.createCommandEncoder({ label: "asygl-oit" });
    this.oitEncoder = encoder;

    oit.resetForFrame(encoder);

    // The attachment is written by nobody, and there is no depth attachment: every
    // fragment the rasterizer produces is counted, which is what makes this pass see
    // exactly the fragment set the store pass will place instead of depending on two
    // sets of depth state agreeing. See OIT_PASS_TARGET_FORMAT for why a pass has to
    // carry an attachment at all.
    const countPass = encoder.beginRenderPass({
      label: "asygl-oit-count",
      colorAttachments,
    });
    this.pass = countPass;
    this.applyPassState();
    // Replayed rather than re-derived from the core batch: this frame's draw
    // already put the geometry on the GPU, and the count pipeline binds one group
    // of its own instead of the batch's scene.
    for (const draw of draws) {
      replayDraw(countPass, draw, pipelines.count, countBindGroup);
    }
    this.endPass();

    // Three compute passes rather than one pass with three dispatches, so that
    // each kernel's output is visible to the next for the same reason the
    // count-to-fragment boundary needs no barrier: a pass boundary is an implicit
    // barrier. Vulkan spells the same three barriers out explicitly
    // (vkrender.cc:4440-4470); here the encoder does it.
    //
    // sum1 and sum3 each cover one workgroup per GROUP_SIZE span of count[];
    // sum2 is a single workgroup that scans all of them, which is why its
    // `blockSize` rides in the params uniform rather than the dispatch.
    const dispatch = (
      pipeline: GPUComputePipeline,
      workgroups: number,
      entry: "sum1" | "sum2" | "sum3"
    ): void => {
      const pass = encoder.beginComputePass({ label: `asygl-oit-${entry}` });
      pass.setPipeline(pipeline);
      // Group 0 is the whole reduction's business -- counters, the workgroup sums, the
      // offsets, `maxDepth`, the feedback and the params uniform. A compute pass with
      // no bind group at the index its shader declares is a validation error, so this
      // line is what makes the dispatch legal rather than an invalid buffer.
      pass.setBindGroup(0, computeBindGroup);
      pass.dispatchWorkgroups(workgroups, 1, 1);
      pass.end();
    };
    dispatch(pipelines.sum1, oit.layout.workgroups, "sum1");
    dispatch(pipelines.sum2, 1, "sum2");
    dispatch(pipelines.sum3, oit.layout.workgroups, "sum3");

    // The copy that makes the feedback readable, ordered after sum3 by being in the
    // same command buffer. Reading it is `present()`'s job: that is when the work it
    // waits for has actually been submitted.
    oit.encodeFeedbackCopy(encoder);
    return true;
  }

  /**
   * Submit a frame that has nothing to count: the opaque base, on its own. This is
   * the whole of an opaque frame -- one submission, no read-back.
   */
  private presentOpaqueBase(draws: RecordedDraw[]): void {
    const device = this.device;
    if (!device) return;
    const encoder = device.createCommandEncoder({ label: "asygl-frame" });
    this.encodeOpaqueBase(encoder, draws);
    device.queue.submit([encoder.finish()]);
    this.frameDrew();
  }

  /**
   * The second half of a transparent frame: size the fragment lists from *this*
   * frame's count, then draw it.
   *
   * The two halves are one image, not two frames -- nothing about the scene moves
   * between them, which is what makes the first half's total a valid bound for the
   * second half's fragments. Sizing from it here rather than at the head of the
   * next frame is the difference: capacity that trails the frame behind is a store
   * pass that writes past the end of `fragment[]`, which Dawn does not report and
   * which shows up as part of the image missing.
   *
   * The surface texture is acquired by `encodeOpaqueBase`, in this task, because
   * this is the task that renders to it.
   */
  private async compositeDeferred(
    opaque: RecordedDraw[],
    lists: RecordedDraw[]
  ): Promise<void> {
    const device = this.device;
    const oit = this.oit;
    if (!device || !oit) return;

    let feedback: OITFeedback;
    try {
      feedback = await oit.readFeedback();
    } catch (error) {
      // Without a total the lists can never be sized, so nothing about this frame can
      // be drawn.
      if (this.oit === oit) {
        // Not `fatal`: a mapping that failed may well succeed next frame, unlike a
        // scene this device cannot hold.
        this.declineFrame("the fragment count could not be read back", {
          detail: error instanceof Error ? error.message : String(error),
        });
      }
      return;
    }
    // Disposed while the count was in flight: there is no engine left to draw into.
    if (!this.ready || this.oit !== oit) return;
    // The counts, the offsets and the attachments all belong to one canvas size. A
    // resize during the read-back invalidates them -- `rebuildCanvasAttachments()`
    // runs inside the frame loop, so it cannot have picked the new size up yet -- and
    // compositing across two sizes would write into lists indexed by the wrong stride.
    if (this.canvasResized()) {
      // The next frame is counted at the new size, so this one is simply not drawn:
      // clearing would replace a good image with a blank one for no reason.
      this.declineFrame("the canvas changed size while the counts were in flight", {
        heals: true,
      });
      return;
    }

    // Which sort stack the composite uses, from the largest per-pixel count this
    // frame reported: same hysteresis as the reference, but this frame's own number
    // rather than the previous frame's.
    this.blendBig = switchBlendPipeline(this.blendBig, feedback.size);

    const encoder = device.createCommandEncoder({ label: "asygl-frame" });
    if (feedback.fragments === 0) {
      // Nothing transparent rasterized, so there are no lists and nothing to
      // composite: the opaque base is already the whole image.
      this.encodeOpaqueBase(encoder, opaque);
      device.queue.submit([encoder.finish()]);
      this.frameDrew();
      return;
    }

    try {
      if (oit.grow(feedback.fragments)) this.buildOITListBindGroups();
    } catch (error) {
      if (this.oit === oit) {
        this.declineFrame("the transparent scene does not fit this device's fragment storage", {
          fatal: true,
          detail: error instanceof Error ? error.message : String(error),
        });
      }
      return;
    }

    const store = this.oitStore;
    const storeBindGroup = this.oitStoreBindGroup;
    const blend = this.oitBlend;
    const blendBindGroup = this.oitBlendBindGroup;
    const colorAttachments = this.oitPassColorAttachment();
    if (
      !store ||
      !storeBindGroup ||
      !blend ||
      !blendBindGroup ||
      !colorAttachments
    ) {
      if (this.oit === oit) {
        this.declineFrame("the transparency passes were released before the frame was drawn");
      }
      return;
    }

    // 1. The opaque base: the surface, the capture the composite culls against, and
    // depth. 2. The store pass, which shades the transparent geometry a second time
    // into each pixel's list -- a second pass over the same geometry rather than a
    // branch in the first, because counting has to finish before the offsets exist.
    // 3. The composite, which sorts each pixel's list by descending depth and blends
    // it back to front: the only pass whose result depends on order being *recovered*
    // rather than assumed.
    this.encodeOpaqueBase(encoder, opaque);

    const storePass = encoder.beginRenderPass({
      label: "asygl-oit-store",
      colorAttachments,
    });
    this.pass = storePass;
    this.applyPassState();
    // Group 0 is the batch's own scene bind group, exactly what its surface draw
    // used; only group 1 is new. Hoisted because every replayed draw binds it.
    const groups: readonly ExtraBindGroup[] = [{ group: 1, bindGroup: storeBindGroup }];
    for (const draw of lists) {
      replayDraw(storePass, draw, store.pipeline, this.makeSceneBindGroup(draw.scene), groups);
    }
    this.endPass();

    // Per frame, and a no-op unless `W.background` moved since the last composite.
    this.writeBlendBackground();
    // One colour attachment -- the surface, loaded -- and no depth: `cap.a` carries
    // the opaque depth, so there is nothing for a depth attachment to add. Loading
    // rather than clearing is what lets a pixel with no list keep the opaque pass's
    // work; the shader discards those.
    const blendPass = encoder.beginRenderPass({
      label: "asygl-oit-blend",
      colorAttachments: [{ view: this.surfaceView as GPUTextureView, loadOp: "load", storeOp: "store" }],
    });
    this.pass = blendPass;
    this.applyPassState();
    // Both variants exist; the choice came from this frame's feedback above.
    blendPass.setPipeline(this.blendBig ? blend.big : blend.small);
    blendPass.setBindGroup(0, blendBindGroup);
    // The fullscreen triangle: three vertices, no index buffer, no vertex inputs.
    blendPass.draw(3);
    this.endPass();

    device.queue.submit([encoder.finish()]);
    this.frameDrew();
  }

  /**
   * Stand up the OIT buffers and pipelines on first use.
   *
   * Lazy rather than built with the rest of `initializeShaders`: an opaque-only
   * scene should pay nothing for a feature it never enters, which is the same
   * reasoning that keeps `fragmentBuffer`/`depthBuffer` unallocated until a scene
   * asks for one.
   *
   * Standing up happens once. What follows the guards recreates a canvas-sized texture
   * and the bind groups around it, and this is called on every frame that enters the
   * window; once the set exists, `rebuildCanvasAttachments()` is what keeps it in step
   * with the canvas instead. */
  private ensureOIT(): void {
    const device = this.device;
    if (!device || !this.cameraBuffer) return;
    // The pass target is created last below, so its presence says the buffers, the
    // pipelines and the bind groups came with it.
    if (this.oit && this.oitPassTarget && !this.canvasResized()) return;
    if (!this.oitPipelines) {
      // One geometry, derived from the device, baked into both modules and used
      // for every dispatch -- see createOITShaders.
      this.oitPipelines = createOITShaders(device, resolveWorkgroupSizes(device.limits));
    }
    if (!this.oit) {
      this.oit = new OITBuffers(
        device,
        Math.max(1, this.surface.width),
        Math.max(1, this.surface.height)
      );
    }
    // The store pipeline needs the frame's own vertex module and scene layout: it
    // replays a transparency-window batch, so its vertex state and group 0 are the
    // surface draw's, not new ones.
    if (!this.oitStore && this.pipelines) {
      this.oitStore = createOITStore(device, {
        nmaterials: this.capabilities.maxMaterials,
        nlights: MAX_LIGHTS,
        vertexModule: this.pipelines.vertexModule,
        vertexBuffers: VERTEX_COLOR_BUFFERS,
        sceneBindGroupLayout: this.pipelines.bindGroupLayout,
      });
    }
    // Both ARRAYSIZE variants at once: the choice between them is a runtime one from
    // the previous frame's feedback, so compiling lazily would mean a frame that
    // crossed the threshold skipped compositing instead.
    if (!this.oitBlend) {
      this.oitBlend = createOITBlend(device, { surfaceFormat: this.surfaceFormat });
    }
    if (!this.blendBackgroundBuffer) {
      this.blendBackgroundBuffer = device.createBuffer({
        label: "asygl-oit-blend-background",
        size: 16, // one vec4<f32>, the blend module's `background`
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.blendBackgroundWritten = null;
    }
    this.createOITPassTarget();
    this.buildOITBindGroups();
  }

  /** (Re)create the count/store passes' attachment, at canvas size.
   *
   *  A render pass has to carry at least one attachment, and these two must write no
   *  pixel -- see `OIT_PASS_TARGET_FORMAT`. Canvas-sized because the render area is
   *  taken from the attachment, so a resize has to rebuild it exactly as it does the
   *  depth view and the capture. Called from `ensureOIT`, from `resize` while the OIT
   *  set exists, and nowhere else: an opaque-only scene never allocates it. */
  private createOITPassTarget(): void {
    const device = this.device;
    if (!device) return;
    this.oitPassTarget?.destroy();
    this.oitPassTarget = device.createTexture({
      label: "asygl-oit-pass-target",
      size: [Math.max(1, this.surface.width), Math.max(1, this.surface.height)],
      format: OIT_PASS_TARGET_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.oitPassTargetView = this.oitPassTarget.createView();
  }

  /** The colour attachment for a pass that rasterizes without writing anything:
   *  this target, cleared and then thrown away. Both the count and the store pass
   *  use it, and their pipelines mask it off to match -- `shaders.ts` owns that pair
   *  so the two cannot disagree about the format.
   *
   *  Null when the target does not exist. That is not a pass with no attachments --
   *  which Dawn rejects and invalidates the command buffer around it, the exact
   *  failure this attachment exists to avoid -- so every caller treats it as a frame
   *  it cannot draw. */
  private oitPassColorAttachment(): GPURenderPassColorAttachment[] | null {
    const view = this.oitPassTargetView;
    return view ? [{ view, loadOp: "clear", storeOp: "discard" }] : null;
  }

  /**
   * Build the count pass's and the reductions' bind groups.
   *
   * Both freeze specific OIT buffers, so both have to be rebuilt after a resize
   * recreates `countBuffer`/`globalSumBuffer`/`offsetBuffer` -- the same reason
   * `invalidateSceneBindGroups` exists when the IBL maps change.
   */
  private buildOITBindGroups(): void {
    const oit = this.oit;
    const pipelines = this.oitPipelines;
    if (!oit || !pipelines || !this.device || !this.cameraBuffer) return;
    this.oitCountBindGroup = this.device.createBindGroup({
      label: "asygl-oit-count-bind-group",
      layout: pipelines.countBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: { buffer: oit.countBuffer } },
        { binding: 2, resource: { buffer: oit.reduceParamsBuffer } },
      ],
    });
    this.oitComputeBindGroup = this.device.createBindGroup({
      label: "asygl-oit-compute-bind-group",
      layout: pipelines.computeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: oit.countBuffer } },
        { binding: 1, resource: { buffer: oit.globalSumBuffer } },
        { binding: 2, resource: { buffer: oit.offsetBuffer } },
        { binding: 3, resource: { buffer: oit.maxDepthBuffer } },
        { binding: 4, resource: { buffer: oit.feedbackBuffer } },
        { binding: 5, resource: { buffer: oit.reduceParamsBuffer } },
      ],
    });
    this.buildOITListBindGroups();
  }

  /** Build the two groups that freeze the PSI fragment arrays: the store pass's
   *  group 1 and the composite's whole group. Or drop both when the arrays do not
   *  exist yet.
   *
   *  `fragmentBuffer`/`depthBuffer` start null and are allocated from a frame's
   *  feedback, so "not yet" is a normal state rather than an error: those two
   *  passes are simply skipped, and the surface keeps what the transparency window
   *  drew into it -- which is today's image, not an empty one. It is also why this
   *  is separate from {@link WebGPUEngine.buildOITBindGroups}: the other two groups
   *  name buffers that always exist. */
  private buildOITListBindGroups(): void {
    const oit = this.oit;
    const store = this.oitStore;
    const blend = this.oitBlend;
    const fragmentBuffer = oit?.fragmentBuffer;
    const depthBuffer = oit?.depthBuffer;
    if (
      !this.device ||
      !store ||
      !blend ||
      !fragmentBuffer ||
      !depthBuffer ||
      !this.captureView ||
      !this.blendBackgroundBuffer
    ) {
      this.oitStoreBindGroup = null;
      this.oitBlendBindGroup = null;
      this.updateExactTransparency();
      return;
    }
    this.oitStoreBindGroup = this.device.createBindGroup({
      label: "asygl-oit-store-bind-group",
      layout: store.storeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: oit.offsetBuffer } },
        { binding: 1, resource: { buffer: fragmentBuffer } },
        { binding: 2, resource: { buffer: depthBuffer } },
        { binding: 3, resource: { buffer: oit.reduceParamsBuffer } },
      ],
    });
    this.oitBlendBindGroup = this.device.createBindGroup({
      label: "asygl-oit-blend-bind-group",
      layout: blend.bindGroupLayout,
      entries: [
        // The captured opaque base -- 3's whole point about GL being the closer
        // model: a real texture the composite samples, in place of Vulkan's subpass
        // input attachment.
        { binding: 0, resource: this.captureView },
        { binding: 1, resource: { buffer: oit.offsetBuffer } },
        { binding: 2, resource: { buffer: fragmentBuffer } },
        { binding: 3, resource: { buffer: depthBuffer } },
        // The same params uniform the count and store passes read `stride` from.
        { binding: 4, resource: { buffer: oit.reduceParamsBuffer } },
        { binding: 5, resource: { buffer: this.blendBackgroundBuffer } },
      ],
    });
    this.updateExactTransparency();
  }

  /** Recompute `capabilities.exactTransparency`.
   *
   *  Core skips its centroid sort when that capability is set. It is true from the
   *  moment this engine has an OIT program set at all, because nothing it draws
   *  depends on submission order after that: the count decides where each fragment
   *  goes, and the composite sorts what it finds there. A frame whose lists cannot
   *  be built is declined rather than drawn in order.
   *
   *  A delegated engine reports false from the other side: the WebGL delegate has
   *  no lists either. */
  private updateExactTransparency(): void {
    this.capabilities.exactTransparency = !this.delegate && this.oitPipelines !== null;
  }

  /** Keep the composite's background uniform equal to `W.background`.
   *
   *  Written only when the value changed, which is what makes it correct as well as
   *  cheap: a bind group does not carry the buffer's *contents*, so a scene that
   *  changes its background mid-session would otherwise keep compositing onto the
   *  colour from whenever the PSI arrays last grew.
   *
   *  It is also free of the race a per-frame unconditional rewrite would have:
   *  `queue.writeBuffer` lands at submit time, so only a real change writes, and that
   *  frame's opaque pass clears to the same value -- both through
   *  {@link backgroundRGBA}. */
  private writeBlendBackground(): void {
    const buffer = this.blendBackgroundBuffer;
    if (!buffer || !this.device) return;
    const color = backgroundRGBA();
    if (this.blendBackgroundWritten?.every((v, i) => v === color[i])) return;
    this.device.queue.writeBuffer(buffer, 0, new Float32Array(color));
    this.blendBackgroundWritten = color;
  }

  /** Release everything order-independent transparency owns. Safe to call when
   *  none of it exists. */
  private releaseOIT(): void {
    this.oit?.destroy();
    this.oit = null;
    this.oitPipelines = null;
    this.oitStore = null;
    this.oitBlend = null;
    this.oitCountBindGroup = null;
    this.oitComputeBindGroup = null;
    this.oitStoreBindGroup = null;
    this.oitBlendBindGroup = null;
    this.updateExactTransparency();
    // The two passes that rasterize without writing, and the attachment they carry
    // to be legal while doing it.
    this.oitPassTarget?.destroy();
    this.oitPassTarget = null;
    this.oitPassTargetView = null;
    this.blendBackgroundBuffer?.destroy();
    this.blendBackgroundBuffer = null;
    this.blendBackgroundWritten = null;
    this.blendBig = false;
    this.oitDraws = [];
    this.frameDraws = [];
    this.oitEncoder = null;
    this.frameDeferred = false;
    this.frameDeclined = false;
  }

  /**
   * Draw one core batch: upload whatever is dirty and record the draw.
   *
   * The buffer bookkeeping, the dirty flags and the program selection all live in
   * engine/webgpu/draw.ts, which mirrors engine/webgl/draw.ts step for step. What
   * is recorded here is issued by `present()`, or by the second half of a
   * transparent frame -- core empties each batch as soon as this returns, so
   * nothing may hold on to its CPU arrays.
   */
  drawBatch(batch: BatchData, kind: DrawKind, mode: DrawMode): void {
    if (this.delegate) {
      this.delegate.drawBatch(batch, kind, mode);
      return;
    }
    const target = this.drawTarget();
    if (!target) return;
    const draw = uploadBatch(target, batch, kind, mode);
    if (!draw) return;
    // Which half of the frame this geometry belongs to. An empty transparent batch
    // records nothing, so no count pass opens for it.
    if (this.inTransparencyWindow) this.oitDraws.push(draw);
    else this.frameDraws.push(draw);
  }

  /**
   * Assemble the upload target for this frame's batches, or `null` when the engine
   * is not in a state to draw them.
   */
  private drawTarget(): DrawTarget | null {
    if (!this.ready || !this.device) return null;
    // `iblResources` stands in for "the engine is fully stood up": every bind group
    // needs its views, and no draw can be issued without one.
    if (!this.pipelines || !this.iblResources || !this.cameraBuffer) return null;
    return {
      device: this.device,
      pipelines: this.pipelines,
      cameraBuffer: this.cameraBuffer,
      lights: this.sceneLights,
      maxMaterials: this.capabilities.maxMaterials,
      buffers: this.batchBuffers,
      scene: {
        nlights: this.sceneNlights,
        ibl: this.sceneIbl,
        orthographic: this.sceneOrthographic,
      },
    };
  }

  /**
   * Submit the frame.
   *
   * An opaque frame is one submission, and returns. A transparent frame submits its
   * counts alone -- nothing in them touches an attachment the canvas owns, so
   * nothing is presented -- and returns a promise for the second half, which draws
   * the image once that count has been read back. The orchestrator awaits it before
   * compositing the canvas, and draws no other frame while it is pending: the two
   * halves are one image, and nothing in the scene may move between them.
   */
  present(): void | Promise<void> {
    if (this.delegate) {
      this.delegate.present();
      return;
    }
    if (!this.ready || !this.device) return;
    const opaque = this.frameDraws;
    const lists = this.oitDraws;
    this.frameDraws = [];
    this.oitDraws = [];
    // A declined frame was cleared when it was declined: submitting its geometry now
    // would draw the very image that was refused.
    if (this.frameDeclined) return;
    if (!this.frameDeferred) {
      this.presentOpaqueBase(opaque);
      return;
    }
    this.frameDeferred = false;
    const counts = this.oitEncoder;
    this.oitEncoder = null;
    // `endTransparentSort()` only defers a frame whose counts were encoded, so a
    // missing encoder here means one was discarded mid-frame. Nothing was submitted
    // for it, and the scene is not drawn either.
    if (!counts) {
      this.declineFrame("the transparency counts were discarded before the frame was drawn");
      return;
    }
    this.device.queue.submit([counts.finish()]);
    return this.compositeDeferred(opaque, lists);
  }

  /** Release what this frame allocated and keep what the page shares.
   *
   *  With no delegate that is simply {@link dispose}: `releaseDevice()` already refuses
   *  to destroy a device the page shares, so tearing this engine down releases only its
   *  own attachments, programs and buffers. A fell-back engine is the exception -- its
   *  buffers live in the WebGL delegate, whose programs belong to the page, and
   *  disposing that would delete them out from under every other frame on it. */
  releaseFrameResources(): void {
    // Whatever the delegate does, this frame's place on the page ends here, and a promise
    // it cached is one no later frame can await once this document is gone.
    this.forgetPageDevice();
    if (this.delegate) {
      this.delegate.releaseFrameResources();
      return;
    }
    this.dispose();
  }

  /** Take this frame's device off the page, so that a frame arriving after it asks for one
   *  of its own rather than reuse a device whose creating document is gone. Measured in
   *  Chrome: such a frame configures its surface, becomes ready and then never draws -- its
   *  first `drawScene()` does not complete, and every request behind it queues forever.
   *
   *  Only the frame that cached the promise does this. One that merely reused it leaves the
   *  page alone: its creator may still be live, and sharing with a live creator is what has
   *  always worked. */
  private forgetPageDevice(): void {
    if (!this.ownsPageDevice) return;
    const scope = pageScope();
    if (!scope) return;
    dropPageSlot(scope, PAGE_DEVICE, this.pagePending);
    const device = this.device;
    if (!device) return;
    dropPageSlot(scope, PAGE_DEVICE_READY, device);
    const entry = scope[PAGE_CAPTURE] as { device: GPUDevice } | undefined;
    if (entry && entry.device === device) dropPageSlot(scope, PAGE_CAPTURE, entry);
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
    this.endPass();
    this.surfaceView = null;
    this.depthTexture?.destroy();
    this.depthTexture = null;
    this.depthView = null;
    this.captureTexture?.destroy();
    this.captureTexture = null;
    this.captureView = null;
    this.releaseGpuResources();
    this.context?.unconfigure();
    this.context = null;
    this.ready = false;
    this.releaseDevice(this.device);
    this.device = null;
  }

  // -------------------------------------------------------------------
  // Device acquisition
  // -------------------------------------------------------------------

  /** Is this engine's device one the page shares with its other frames? Such a device
   *  outlives this engine, so nothing here destroys it. */
  private deviceIsShared = false;

  /** The promise this frame asked the page for, kept when this is the frame that cached it
   *  -- so that departure can take it back off the page by identity rather than by guess. */
  private pagePending: Promise<GPUDevice> | null = null;
  /** True when this frame put the page's device there, and so owns taking it back. */
  private ownsPageDevice = false;

  /** Give up a device. One the page shares outlives this engine: destroying it would
   *  take every image on the page down with the frame that failed or went away, so only
   *  a device held outright is destroyed. What this engine allocated from it -- its own
   *  attachments, programs and buffers -- is always released. */
  private releaseDevice(device: GPUDevice | null): void {
    if (device && !this.deviceIsShared) device.destroy();
  }

  /** This frame's device: the page's where there is a page to share one through, its own
   *  otherwise.
   *
   *  A gallery page gives each image an iframe and same-origin iframes share a renderer
   *  process, so one device per frame is N devices on a single GPU client -- which is
   *  where creating them starts being refused, and takes the browser's GPU process with
   *  it. One per page is what the WebGL half of this engine already does for its context;
   *  see `WebGLEngine.initGL()`, which caches on the same document.
   *
   *  The page's device is the one its first frame asked for, so the adapter behind it and
   *  the limits raised from it (`requestDevice`) belong to that frame. Frames of a page
   *  share a GPU process, and so an adapter; a frame that cannot see a document to share
   *  through asks for a device of its own rather than take one sized elsewhere.
   *
   *  A refusal is the page's answer too, not just that frame's. Frames do not all
   *  initialise in the same tick, so forgetting one would let every frame that arrived
   *  after it ask again -- a gallery of dozens of embedded pages asking one after another
   *  for a device the platform has already refused is the pressure this sharing exists to
   *  remove. What the page cannot be told is a device it was given and then lost, which
   *  is why `keepPageCacheHonest()` forgets that one and only that one. */
  private async acquireSharedDevice(gpu: GPU): Promise<GPUDevice> {
    const scope = pageScope();
    if (!scope) return platformDevice(gpu);
    // A refusal the page has already been given is thrown here rather than awaited: the
    // promise it came from belongs to a frame that may be gone, and awaiting that never
    // settles. Thrown before any await, so this frame's own promise carries it.
    const refused = scope[PAGE_REFUSAL];
    if (typeof refused === "string") throw new Error(refused);
    // A device the page already has is handed over as the object itself. Awaiting the
    // promise beside it would hang whenever the frame that made it has been discarded --
    // and a frame stuck there draws nothing and says nothing, which is how this was found.
    const ready = scope[PAGE_DEVICE_READY] as GPUDevice | undefined;
    if (ready) {
      this.deviceIsShared = true;
      return ready;
    }
    let pending = scope[PAGE_DEVICE] as Promise<GPUDevice> | undefined;
    if (!pending) {
      // The promise is what gets cached, not the device: frames that start together
      // would otherwise each ask, and acquisition is asynchronous.
      pending = platformDevice(gpu);
      keepPageCacheHonest(scope, pending);
      try {
        scope[PAGE_DEVICE] = pending;
        // This frame put it there, so it is this frame that takes it back off the page
        // when its document goes: see `forgetPageDevice()`.
        this.pagePending = pending;
        this.ownsPageDevice = true;
      } catch {
        // A document that will not take the write cannot share one through: this frame
        // keeps a device of its own rather than lose WebGPU over a failed cache. Being
        // uncached and unreachable by another frame, it is one to destroy.
        return pending;
      }
    }
    this.deviceIsShared = true;
    return pending;
  }

  private async acquireDevice(): Promise<void> {
    let device: GPUDevice;
    const gpu = typeof navigator !== "undefined" ? navigator.gpu : undefined;
    try {
      if (!gpu) throw new Error("navigator.gpu is unavailable");
      device = await this.acquireSharedDevice(gpu);
    } catch (error) {
      // No gpu, no adapter, or a device refused: the same answer for every image on the
      // page, so it is said once -- and recorded on the page, since a browser with no
      // `navigator.gpu` at all never reaches the acquisition that would otherwise record
      // it. An embedder deciding whether to keep its frames alive asks for this.
      rememberPageRefusal(pageScope(), error);
      this.fallbackToWebGL(error, true);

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
      // The programs are unusable: release what we hold before handing the canvas
      // to WebGL rather than leaking it. The canvas has NOT been claimed yet, so
      // `getContext("webgl")` still works and the delegate can really draw.
      this.releaseGpuResources();
      this.releaseDevice(device);
      this.device = null;
      // The modules are compiled from the device's own limits, so a failure here is a
      // fact about the platform rather than about this scene.
      this.fallbackToWebGL(error, true);
      return;
    }
    // Point of no return. `getContext("webgpu")` gives the canvas exactly one
    // context for life, so once this runs a WebGL delegate could never draw on
    // it -- which is why this is the *last* step and not the first.
    try {
      this.configureSurface(device);
    } catch (error) {
      if (error instanceof NoSurfaceContext) {
        // Nothing was claimed, so this is the recoverable kind of failure after
        // all: release what we hold and let WebGL have the canvas. A page that
        // cannot get WebGPU should still draw.
        //
        // Not a page-wide fact: which element already carries another kind of context
        // is a property of this canvas alone, so on a page where one image's element is
        // taken and the rest are free, only this one has to say so.
        this.releaseGpuResources();
        this.releaseDevice(device);
        this.device = null;
        this.fallbackToWebGL(error, false);
        return;
      }
      // Unrecoverable: the canvas is claimed but unusable, and the D0 fallback
      // cannot rescue it. Say so loudly rather than rendering a blank frame
      // behind a warning that promises a fallback which never happened.
      this.releaseGpuResources();
      this.releaseDevice(device);
      this.device = null;
      console.error(
        `AsyGL: WebGPU surface configuration failed and cannot fall back to ` +
          `"webgl" (the canvas already has a WebGPU context): ${
            error instanceof Error ? error.message : String(error)
          }`
      );
      return;
    }
    // Awaited before `ready`, because the probe holds a validation error scope
    // open across its own awaits and Dawn hands *any* error pushed while one is
    // open to it -- not only the one it is asking about. A frame drawing inside
    // that window would have its errors reported as a verdict about the capture
    // format. A negative answer is not fatal here: `createCaptureView()` enforces
    // it, where the attachment is actually built.
    //
    // Not asked at all of a scene that will build no attachment: the verdict is read
    // by `createCaptureView()` alone, so asking one would cost a 1x1 pass, an error
    // scope pair and the await above -- for an answer nothing here reads.
    if (this.needsCapture) {
      // The page's own answer about this device, where it has one: measuring again would
      // await an error scope another frame opened, and that await does not return.
      const known = readPageCapture(pageScope(), device);
      if (known) {
        this.captureProbeResult = known;
      } else {
        try {
          await this.probeCaptureAttachment(device);
        } catch (error) {
          // `probeCaptureAttachment` handles its own failures and is documented not
          // to throw; this is here because the cost of being wrong is a canvas that
          // never becomes ready, which no probe result is worth.
          console.warn(
            `AsyGL: the capture-format probe did not complete ` +
              `(${error instanceof Error ? error.message : String(error)}); ` +
              `assuming support per the spec.`
          );
        }
      }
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

  /** Does this frame need the opaque base -- the second colour attachment the
   *  composite samples to know what is behind each transparent fragment?
   *
   *  Asymptote answers for the scene: `document.asy.opaque` says nothing in it has to
   *  be composited per pixel, and its rule is the wider of the two -- any alpha below
   *  1 anywhere in a patch's corner colours, a triangle mesh's vertex colours or a
   *  primitive's material -- so a scene it calls opaque cannot produce a transparent
   *  batch on the page's own reckoning either. A page written before the flag existed
   *  leaves it false and keeps the attachment, which is what it has always had.
   *
   *  What the attachment costs is why it is worth asking: `rgba32float` at canvas size,
   *  held for the life of the frame, by a scene that would never read it. A frame that
   *  turned out to need compositing after all is declined by the OIT path rather than
   *  drawn wrong -- see {@link WebGPUEngine.buildOITListBindGroups}, which cannot build
   *  its list groups without a capture view. */
  private get needsCapture(): boolean {
    return W.opaque !== true;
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
      capture: this.needsCapture,
    });

    // COPY_DST on both: `setCamera`/`setScene`/`setViewport` run once per frame
    // and rewrite them through `GPUQueue.writeBuffer`, which is synchronous --
    // unlike a mapped buffer, which would need `mapAsync` and so could not
    // serve a `Renderer` method that must stay sync.
    this.cameraBuffer = device.createBuffer({
      label: "asygl-camera",
      // CAMERA_BUFFER_SIZE, not CAMERA_UNIFORM_SIZE: `packCamera` fills only
      // the 192-byte matrix+flags prefix, but a `viewport: vec2<f32>` was appended later;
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
    this.releaseOIT();
    this.inTransparencyWindow = false;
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
    // Ask first, claim second. A canvas that hands back no context was never taken
    // from anyone -- the commonest reason is a page reusing one element across
    // engines, so it already carries the *other* kind -- and the delegate can then
    // still draw on it, which is exactly what it should do. Only once a context
    // exists is the claim real: after that, `configure()` failing still leaves this
    // canvas committed to WebGPU for life.
    const context = this.surface.getContext("webgpu");
    if (!context) throw new NoSurfaceContext();
    this.canvasClaimed = true;
    context.configure({
      device,
      format: this.surfaceFormat,
      alphaMode: this.alpha ? "premultiplied" : "opaque",
    });
    this.context = context;
    // Record the size these were built for: `ready` is not set yet, so
    // `rebuildCanvasAttachments()` cannot be called here, and without this the first
    // frame would see a size it does not recognise and rebuild what acquisition just
    // built.
    this.attachmentWidth = Math.max(1, this.surface.width);
    this.attachmentHeight = Math.max(1, this.surface.height);
    this.createDepthView();
    this.createCaptureView();
  }

  /** (Re)create the depth-stencil attachment at the canvas's current size. */
  private createDepthView(): void {
    const width = Math.max(1, this.surface.width);
    const height = Math.max(1, this.surface.height);
    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      size: [width, height],
      format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();
  }

  /** (Re)create the opaque-capture attachment at the canvas's current size.
   *
   *  Same rebuild points as depth, because both are addressed in framebuffer
   *  pixels by the same passes and two attachments of one pass at different sizes
   *  are a validation error rather than a wrong pixel. `RENDER_ATTACHMENT |
   *  TEXTURE_BINDING`: the opaque pass writes it, the composite samples it, and a
   *  texture cannot be bound where its descriptor did not ask for it.
   *
   *  The format is {@link CAPTURE_FORMAT} because alpha carries the depth sentinel
   *  at full precision -- there is no cheaper format to fall back to -- so a device
   *  that rejects it cannot render exact transparency at all, and the probe's
   *  verdict is enforced here rather than quantised around. */
  private createCaptureView(): void {
    // Nothing to composite into, so nothing to capture: this is also what lets a
    // device that rejected the format still draw a scene that never reads it.
    if (!this.needsCapture) return;
    // A verdict the device actually returned; an *unverified* probe is not a
    // rejection, and allocates as usual.
    const probe = this.captureProbeResult;
    if (probe && !probe.supported) {
      throw new Error(
        `AsyGL: this device rejected ${CAPTURE_FORMAT} as a color attachment` +
          `${probe.reason ? ` (${probe.reason})` : ""}, so the opaque-capture ` +
          `attachment cannot be created; exact transparency needs it at full ` +
          `precision and there is no cheaper format to fall back to.`
      );
    }
    const width = Math.max(1, this.surface.width);
    const height = Math.max(1, this.surface.height);
    this.captureTexture?.destroy();
    this.captureTexture = this.device.createTexture({
      label: "asygl-opaque-capture",
      size: [width, height],
      format: CAPTURE_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.captureView = this.captureTexture.createView();
  }

  /** Build the WebGL fallback and hand it the same surface.
   *
   *  `pageWide` says whether the reason is a fact about the platform or about this
   *  image. A page of images falls back together when there is no adapter to be had, and
   *  saying so once per image buries what is worth reading; but a canvas that will not
   *  give a WebGPU context belongs to one element, and only that image has to explain
   *  itself. So the caller states which it is rather than the message being guessed at
   *  -- two images failing for different reasons must both be heard. */
  private fallbackToWebGL(reason: unknown, pageWide: boolean): void {
    if (this.delegate) return; // already fell back: this frame says nothing more
    const detail = reasonText(reason);
    if (!pageWide || !reportedOnPage(detail)) {
      console.warn(`AsyGL: WebGPU unavailable (${detail}); falling back to 'webgl'.`);
    }
    const delegate = new WebGLEngine();
    try {
      delegate.init(this.surface, this.alpha);
    } catch (error) {
      // Neither engine can have the canvas, which means it already belongs to
      // something else -- a 2D context, most likely. Nothing can draw on it, and
      // the throw would otherwise vanish into the caller's empty catch, so say
      // what happened instead of leaving a blank page and no explanation.
      console.error(
        `AsyGL: this canvas will not give either a WebGPU or a WebGL context, so ` +
          `nothing can draw on it; it already has one of another kind ` +
          `(${error instanceof Error ? error.message : String(error)}).`
      );
      return;
    }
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

  /** Probe the opaque-capture format and report it.
   *
   *  Runs the 1x1 render pass in `capture.ts` and reports the outcome the way the
   *  GL backend reports the attachment format and driver it chose
   *  (`glrender.cc:395-400`): an unexplained capability difference is otherwise
   *  impossible to diagnose from a user's log, and software rasterisers are
   *  exactly the case worth seeing.
   *
   *  The result is stored for `createCaptureView()` to enforce, and gates nothing
   *  here: see the call site in `acquireDevice()`. */
  private async probeCaptureAttachment(device: GPUDevice): Promise<void> {
    let probe: CaptureProbe;
    try {
      probe = await probeCaptureFormat(device);
    } catch (error) {
      // `probeCaptureFormat` is documented never to throw, so reaching here means
      // the device is unusable in some other way. Say so and move on: rendering
      // does not depend on the answer yet.
      console.warn(
        `AsyGL: could not probe the opaque capture format ` +
          `(${error instanceof Error ? error.message : String(error)}).`
      );
      return;
    }
    // Disposed while the probe was in flight: `dispose()` nulls `this.device`, so
    // comparing identity detects it without new state. Nothing is stored or
    // reported for an engine that no longer exists. (The 1x1 pass has already run
    // by now; it is small, confined to a texture the probe destroys itself, and
    // cancelling mid-flight would buy nothing.)
    if (this.device !== device) return;
    this.captureProbeResult = probe;
    // For the frames that follow: a verdict belongs to this device, and measuring it
    // again in another frame would await an error scope this document opened.
    writePageCapture(pageScope(), device, probe);

    // Adapter info is best-effort: it exists to make the report diagnosable, and a
    // device that will not answer it should still get the report.
    let adapterInfo: string | undefined;
    try {
      const info = device.adapterInfo;
      if (info) {
        const joined = [info.vendor, info.architecture, info.description]
          .filter((part) => typeof part === "string" && part.length > 0)
          .join(" / ");
        if (joined.length > 0) adapterInfo = joined;
      }
    } catch {
      /* the report stands without it */
    }

    if (!probe.verified) {
      // Not a rejection: the probe could not run, and a warning would attribute an
      // operational problem to the format. Debug, never warn -- the structural gate
      // asserts no asygl/IBL warning on the IBL fixture, which is also where the
      // measured failure mode fires (`popErrorScope()` throwing "Instance dropped in
      // popErrorScope" during acquisition). A device exposing no scope methods has
      // no `reason` and stays silent: that is a hand-rolled test double, and
      // logging it would put a line in every unit-test run.
      if (probe.reason) console.debug(describeCaptureProbe(probe, adapterInfo));
      return;
    }

    const message = describeCaptureProbe(probe, adapterInfo);
    if (probe.supported) console.debug(message);
    else
      // An error, not a warning: the opaque pass writes into the capture, so a
      // device that rejects the format has fragments landing in an attachment the
      // composite is told to trust. Not fatal -- `createCaptureView()` enforces the
      // verdict -- but it has to be impossible to miss.
      console.error(message);
  }

  /** The capture-format probe result, or `null` until it is known. */
  get captureProbe(): CaptureProbe | null {
    return this.captureProbeResult;
  }
}
