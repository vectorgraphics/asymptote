
// AsyGL -- Renderer contract (Layer 3 abstraction)
//
// This is the seam between the engine-agnostic core (Layer 1) / DOM (Layer 2)
// and a concrete rendering backend. Core and DOM only ever talk to a
// `Renderer` instance; they never see `gl.*` calls, GLSL, or a WebGL context.
// A second engine (WebGPU) implements this same interface and is returned by
// the factory -- no changes to core/ or dom/ are required.

import type { mat3, mat4 } from "gl-matrix";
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

  resize(width: number, height: number): void;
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

  /** End the frame (no-op for WebGL; engines with explicit submission call
   *  their submission here). */
  present(): void;

  /** Release engine resources (programs, buffers, textures). */
  dispose(): void;
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------
/** The renderer choice the page may opt into via `document.asy.engine`
 *  (alias `document.asy.renderer`). Absent/unknown values resolve to `auto`,
 *  which today is WebGL -- so existing HTML is unaffected (Invariant 1). */
export type EngineChoice = "webgl" | "webgpu" | "auto";

/** Read the opt-in engine choice. `document.asy` is the C++/JS config object;
 *  the field is additive (a page that never sets it gets the WebGL default). */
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
 *   prefer WebGPU *only* if a real WebGPU engine exists. It does not yet, so
 *   this resolves to the WebGL engine -- the shipped default is unchanged.
 * - `'webgl'`: the WebGL engine.
 * - `'webgpu'`: the WebGPU engine. This is an *explicit* opt-in, so it hands
 *   back a `WebGPUEngine` unconditionally -- which acquires its device in
 *   `init()` and, if no adapter/device is available, delegates every call to an
 *   internally-built `WebGLEngine` (decision D0). The factory cannot probe for
 *   an adapter here, because `requestAdapter()` is async and this function is
 *   sync, so the fallback necessarily happens at `init()` time.
 *
 * `'auto'` is deliberately *not* wired to WebGPU yet: that is the shipped
 * default, and changing it is the whole of phase 5 (decision D1, behind its own
 * gate). Until then a page that never sets `engine` keeps getting WebGL, so
 * Invariant 1 and the WebGL goldens are unaffected by the `'webgpu'` branch.
 *
 * This file is allowed to know the concrete engines; `core/` and `dom/` are
 * not (Invariant 4).
 */
export function createRenderer(): Renderer {
  switch (readEngineChoice()) {
    case "webgl":
      return new WebGLEngine();
    case "webgpu":
      return new WebGPUEngine();
    case "auto":
    default:
      // 'auto' still resolves to the WebGL engine: the default flip is phase 5.
      return new WebGLEngine();
  }
}
