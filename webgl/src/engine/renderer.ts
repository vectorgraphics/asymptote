
// AsyGL -- Renderer contract (Layer 3 abstraction)
//
// This is the seam between the engine-agnostic core (Layer 1) / DOM (Layer 2)
// and a concrete rendering backend. Core and DOM only ever talk to a
// `Renderer` instance; they never see `gl.*` calls, GLSL, or a WebGL context.
// A second engine (WebGPU) implements this same interface and is returned by
// the factory -- no changes to core/ or dom/ are required.

import type { mat3, mat4 } from "gl-matrix";
import { W } from "../core/types";
import { WebGLEngine } from "./webgl/webgl";
import { WebGPUEngine } from "./webgpu/webgpu";

// ---------------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------------
export interface EngineCapabilities {
  /** Can the engine rasterize `kind: 'points'` batches as native points?
   *  (WebGL: yes. WebGPU has no point sprites -> pixels become quads.) */
  supportsPointSprites: boolean;
  /** Does the engine support image-based lighting at all? (WebGL2: yes.) */
  supportsIBL: boolean;
  /** Per-batch material cap: the *compiled-in* maximum number of materials a
   *  single batch may carry (it gates `batch.materials.length`; a batch that
   *  overflows is flushed and re-drawn by core). Grows when the scene needs
   *  more and the engine recompiles -- core only ever sees the current cap. */
  maxMaterials: number;
  /** Index buffer element type (WebGL1 needs OES_element_index_uint for
   *  uint32; without it indices are uint16). */
  indexType: "uint16" | "uint32";
  /** Does the engine composite transparent fragments order-independently, so that
   *  core's centroid sort is redundant and can be skipped?
   *
   *  WebGL: never. Alpha blending is the only compositing there is, and its result
   *  depends on draw order.
   *
   *  WebGPU: yes from the first frame that stands up its per-pixel lists. Nothing it
   *  draws depends on submission order after that -- the count decides where each
   *  fragment goes and the composite sorts what it finds there -- and a frame whose
   *  lists cannot be built is not drawn at all rather than drawn in order.
   *
   *  Read it every frame rather than caching it: an engine's answer can change as its
   *  capabilities resolve. */
  exactTransparency: boolean;
}

// ---------------------------------------------------------------------------
// Shared data types (core produces them, engines consume them)
// ---------------------------------------------------------------------------
export type DrawKind = "points" | "lines" | "material" | "triangles" | "colored" | "transparent";
export type DrawMode = "fill" | "wireframe";

export interface MaterialData {
  diffuse: number[];
  emissive: number[];
  specular: number[];
  shininess: number;
  metallic: number;
  fresnel0: number;
  lightOn: boolean;
}

export interface LightData {
  direction: number[];
  color: number[];
}

/** IBL map, decoded to raw float pixels (RGBA -> RGB, 3 floats per pixel).
 *  The engine builds the GPU texture from this. */
export interface TexData {
  width: number;
  height: number;
  data: Float32Array;
}

/** A CPU-side batch of geometry produced by core (the shape the
 *  `vertexBuffer` in core/geometry.ts carries).
 *
 *  - `vertices` interleaves position+normal (6 floats/vertex, stride 24) for
 *    normal-based kinds, or position+width (4 floats/vertex, stride 16) for
 *    points.
 *  - `materialIndices` is one int16 per vertex.
 *  - `colors` is 4 floats per vertex (used by colored/transparent batches).
 *  - `type` tags the GL primitive the batch draws in fill mode (no GL
 *    constants leak into core).
 *  - `rendered`/`partial` are the dirty flags: the engine re-uploads a batch
 *    when `partial` is set or `rendered` is false. Core clears `rendered`
 *    whenever the CPU data may have changed (remesh, new patches, ...).
 */
export interface BatchData {
  vertices: number[];
  materialIndices: number[];
  colors: number[];
  indices: number[];
  nvertices: number;
  materials: MaterialData[];
  type: "points" | "lines" | "triangles";
  rendered: boolean;
  partial: boolean;
}

// ---------------------------------------------------------------------------
// Renderer interface
// ---------------------------------------------------------------------------
export interface Renderer {
  readonly capabilities: EngineCapabilities;
  /** The canvas surface the engine renders to (in embedded mode this is the
   *  engine-owned offscreen canvas; dom/canvas.ts composites it with 2D
   *  drawImage). */
  readonly canvas: HTMLCanvasElement;

  /** Create/locate the engine context for `canvas` (embedded mode uses an
   *  engine-owned offscreen surface), compile the engine programs, and set
   *  the fixed GL state. After init, `capabilities` is final. */
  init(canvas: HTMLCanvasElement, alpha: boolean): void;

  /** Register a callback for the moment the engine can first draw.
   *
   *  Optional, and absent on synchronous engines: a WebGL engine is ready the
   *  instant `init()` returns and never calls it. An *asynchronous* engine
   *  (WebGPU, where device acquisition is a promise) calls it once its device
   *  resolves, or once the WebGL delegate has taken over -- whichever comes first.
   *  Registering after that point fires the callback immediately.
   *
   *  The orchestrator needs this because a static scene draws exactly one frame
   *  and then stops its requestAnimationFrame loop. Without a notification, the
   *  frames that land before an async engine is ready are no-ops and nothing
   *  ever replaces them, so the canvas is never painted at all. */
  onReady?(callback: () => void): void;

  /** Position the viewport/scissor (engine-internal; called at the same
   *  points the legacy code set the viewport). */
  setViewport(): void;
  /** Clear the engine surface with the configured background color. */
  beginFrame(): void;

  setCamera(projView: mat4, view: mat4, norm: mat3): void;
  setScene(
    lights: LightData[],
    materials: MaterialData[],
    nlightsActive: number,
    ibl: boolean,
    orthographic: boolean
  ): void;

  /** Upload IBL maps (refl is the mipmap chain, levels 0..N). The engine
   *  builds its GPU textures; until then IBL sampling is skipped. */
  setIBLMaps(refl: TexData[], diffuse: TexData, brdf: TexData): void;

  /** Transparency pass bookkeeping (engine state only; the z-sort itself
   *  happens in core). */
  beginTransparentSort(): void;
  endTransparentSort(): void;

  /** Draw one core batch with the engine's program for `kind`. */
  drawBatch(batch: BatchData, kind: DrawKind, mode: DrawMode): void;

  /** End the frame and submit it.
   *
   *  Returns a promise when the frame cannot be drawn in one submission: an engine
   *  with order-independent transparency counts first, and a count only comes back
   *  after the submission carrying it, so the image is drawn in a later task. Until
   *  that resolves nothing has reached the canvas, so the orchestrator must neither
   *  composite nor start another frame -- the two halves are one image, and nothing
   *  in the scene may move between them. Synchronous engines return nothing. */
  present(): void | Promise<void>;

  /** Release engine resources (programs, buffers, textures). */
  dispose(): void;

  /** Release what this frame allocated from the page -- its buffers and textures --
   *  and keep what the page shares: the context and the programs parked on it for
   *  every frame to reuse. `dispose()` takes an engine apart outright and so deletes
   *  those shared programs; this is for a frame that is going away while its page,
   *  and the frames on it, carry on. */
  releaseFrameResources(): void;
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------
/** The renderer choice the page may opt into via `document.asy.engine`
 *  (alias `document.asy.renderer`). Absent/unknown values resolve to `auto`,
 *  which prefers WebGPU and falls back to WebGL2 then WebGL. */
export type EngineChoice = "webgl" | "webgpu" | "auto";

/** Read the engine choice. `document.asy` is the C++/JS config object; the
 *  field is additive, and a page that never sets it gets `'auto'` -- the best
 *  engine available, which is WebGPU where one exists and WebGL otherwise. */
/** Does this page carry Asymptote's own verdict that nothing needs compositing?
 *
 *  `W` is the page's `document.asy`, so a page written by an older Asymptote -- which
 *  never emits the flag -- leaves it false and keeps today's behaviour. */
function isOpaqueEmbeddedScene(): boolean {
  return W.embedded && W.opaque === true;
}

function readEngineChoice(): EngineChoice {
  const asy = typeof document !== "undefined" ? (document as any).asy : null;
  if (asy) {
    const v = asy.engine ?? asy.renderer;
    if (v === "webgl" || v === "webgpu" || v === "auto") return v;
  }
  return "auto";
}

/**
 * Pick the concrete engine for the current page.
 *
 * - `'auto'` (the default when `document.asy.engine` is absent/unknown):
 *   prefer WebGPU, falling back to WebGL2 then WebGL.
 * - `'webgl'`: the WebGL engine.
 * - `'webgpu'`: the WebGPU engine.
 *
 * Both WebGPU cases hand back a `WebGPUEngine` unconditionally. It acquires
 * its device in `init()` and, if no adapter/device is available, delegates
 * every call to an internally-built `WebGLEngine`. That is why
 * `'auto'` need not *probe* for WebGPU here: `requestAdapter()` is async and
 * this function is sync, so the fallback necessarily happens at `init()` time
 * rather than at construction time.
 *
 * IBL needs no special-casing either: `WebGPUEngine` has a real `setIBLMaps`
 * (the decoded EXR pixels converted to `rgba16float` and uploaded as a
 * `texture_2d` mip chain) and reports `supportsIBL`, so an `ibl` scene is served
 * by whichever engine the choice resolves to. If WebGPU cannot acquire a device
 * its delegate takes over and serves IBL through WebGL2, and if WebGL2 is
 * unavailable as well the orchestrator's gate simply leaves `ibl` off rather than
 * crashing.
 *
 * This makes WebGPU the shipped default: a page that never sets `engine` now
 * gets the best engine available, not necessarily the one it got before. The
 * `window.*` and `document.asy.*` surface is unchanged.
 *
 * This file is allowed to know the concrete engines; `core/` and `dom/` are
 * not -- see tests/arch/boundary.test.ts.
 */
export function createRenderer(): Renderer {
  const choice = readEngineChoice();
  // An embedded picture that needs no per-pixel compositing gets WebGL outright: a page
  // of them would otherwise ask for one device each, and exact transparency is worth
  // nothing to a scene that has none. IBL is no exception -- it arrives here too, and the
  // engine asks for WebGL2 there, because its maps are textures WebGL1 cannot sample. A
  // page that asks for `webgpu` by name still gets it: this changes a default, not an
  // answer.
  if (choice === "auto" && isOpaqueEmbeddedScene()) return new WebGLEngine();
  switch (choice) {
    case "webgl":
      return new WebGLEngine();
    case "webgpu":
    case "auto":
    default:
      // Unconditional: WebGPUEngine.init() self-delegates to WebGL when it
      // cannot acquire a device, so 'auto' needs no adapter probe here.
      return new WebGPUEngine();
  }
}
