

// AsyGL -- MockRenderer: a record-only Renderer for headless (Node) tests
//
// A legitimate test double for the `Renderer` contract: it implements every
// method (even the no-ops) so it can stand in for a real engine, but it never
// touches a GPU/GL/DOM. Instead it records every call -- especially each
// `drawBatch` (kind, mode, the geometry/material/index counts and the
// per-batch `materials` subset) -- into an inspectable `log`.
//
// The `tests/pipeline/pipeline.test.ts` suite builds real scenes through the
// public core API and drives `render()` + `drawBuffers()` against a
// MockRenderer, asserting batch shape/order/overflow/transparent-sort purely
// from this log. That is the permanent, fast, GPU-free proof that core is
// decoupled from any specific engine and correct on its own.

import type {
  Renderer,
  EngineCapabilities,
  BatchData,
  DrawKind,
  DrawMode,
  LightData,
  MaterialData,
  TexData,
} from "./renderer";

// A recorded drawBatch. `indices`/`materials` are snapshotted (copied) because
// core clears/mutates the batch right after calling drawBatch, so the recorded
// view must survive.
export interface DrawBatchRecord {
  op: "drawBatch";
  kind: DrawKind;
  mode: DrawMode;
  type: BatchData["type"];
  nvertices: number;
  nVertices: number; // vertices.length (floats)
  nNormals: number; // (nVertices - width) / 24 -- informational
  nMaterialIndices: number;
  nColors: number;
  nIndices: number;
  nMaterials: number;
  materials: MaterialData[]; // the batch's material subset
  partial: boolean;
  rendered: boolean;
  indices: number[]; // snapshot of batch.indices at draw time
}

export interface LogEntry {
  op:
    | "init"
    | "setViewport"
    | "beginFrame"
    | "setCamera"
    | "setScene"
    | "setIBLMaps"
    | "beginTransparentSort"
    | "endTransparentSort"
    | "present"
    | "releaseFrameResources"
    | "dispose";
  [key: string]: unknown;
}

/** Options for the MockRenderer's fixed capabilities (all overridable). */
export interface MockCapabilities {
  supportsPointSprites?: boolean;
  supportsIBL?: boolean;
  maxMaterials?: number;
  indexType?: "uint16" | "uint32";
  exactTransparency?: boolean;
}

export class MockRenderer implements Renderer {
  readonly capabilities: EngineCapabilities;
  /** A stub surface. The Mock never renders; core/dom only read
   *  `renderer.canvas` for embed compositing, which the pipeline test skips. */
  readonly canvas: HTMLCanvasElement = {} as HTMLCanvasElement;

  /** Every recorded call, in order. */
  log: Array<LogEntry | DrawBatchRecord> = [];

  constructor(caps: MockCapabilities = {}) {
    this.capabilities = {
      supportsPointSprites: caps.supportsPointSprites ?? true,
      supportsIBL: caps.supportsIBL ?? false,
      maxMaterials: caps.maxMaterials ?? 2,
      indexType: caps.indexType ?? "uint32",
      // Defaults to the conservative answer: core sorts, as it always has.
      exactTransparency: caps.exactTransparency ?? false,
    };
  }

  // -- convenience queries over the log ------------------------------------
  drawBatches(): DrawBatchRecord[] {
    return this.log.filter(
      (e): e is DrawBatchRecord => (e as DrawBatchRecord).op === "drawBatch"
    );
  }
  /** Non-empty drawBatches (the ones that actually drew geometry). */
  nonEmptyBatches(): DrawBatchRecord[] {
    return this.drawBatches().filter((e) => e.nIndices > 0);
  }
  batchesOfKind(kind: DrawKind): DrawBatchRecord[] {
    return this.drawBatches().filter((e) => e.kind === kind);
  }
  /** The kinds, in draw order, of the non-empty batches. */
  nonEmptyKinds(): DrawKind[] {
    return this.nonEmptyBatches().map((e) => e.kind);
  }

  // -- Renderer ------------------------------------------------------------
  init(_canvas: HTMLCanvasElement, _alpha: boolean): void {
    this.log.push({ op: "init" });
  }

  setViewport(): void {
    this.log.push({ op: "setViewport" });
  }

  beginFrame(): void {
    this.log.push({ op: "beginFrame" });
  }

  setCamera(projView: unknown, view: unknown, norm: unknown): void {
    this.log.push({ op: "setCamera", projView, view, norm });
  }

  setScene(
    lights: LightData[],
    materials: MaterialData[],
    nlightsActive: number,
    ibl: boolean,
    orthographic: boolean
  ): void {
    this.log.push({
      op: "setScene",
      nlights: lights.length,
      nmaterials: materials.length,
      nlightsActive,
      ibl,
      orthographic,
    });
  }

  setIBLMaps(_refl: TexData[], _diffuse: TexData, _brdf: TexData): void {
    this.log.push({ op: "setIBLMaps" });
  }

  beginTransparentSort(): void {
    this.log.push({ op: "beginTransparentSort" });
  }

  endTransparentSort(): void {
    this.log.push({ op: "endTransparentSort" });
  }

  drawBatch(batch: BatchData, kind: DrawKind, mode: DrawMode): void {
    const stride = kind === "points" ? 4 : 6; // floats per vertex (w vs normal)
    this.log.push({
      op: "drawBatch",
      kind,
      mode,
      type: batch.type,
      nvertices: batch.nvertices,
      nVertices: batch.vertices.length,
      nNormals: (batch.vertices.length / stride) | 0,
      nMaterialIndices: batch.materialIndices.length,
      nColors: batch.colors.length,
      nIndices: batch.indices.length,
      nMaterials: batch.materials.length,
      materials: batch.materials.slice(),
      partial: batch.partial,
      rendered: batch.rendered,
      indices: batch.indices.slice(),
    });
  }

  present(): void {
    this.log.push({ op: "present" });
  }

  releaseFrameResources(): void {
    this.log.push({ op: "releaseFrameResources" });
  }

  dispose(): void {
    this.log.push({ op: "dispose" });
  }
}

