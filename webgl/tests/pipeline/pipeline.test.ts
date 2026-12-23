
// AsyGL -- end-to-end core->renderer pipeline test (Node, no DOM/GPU)
//
// This is the permanent, fast, GPU-free proof that the engine-agnostic core
// (Layer 1) is fully decoupled from any concrete engine and is correct on its
// own. We build real scenes through the *public* core API (patch/curve/pixel/
// triangles/sphere/disk/cylinder/tube), drive `render()` + `drawBuffers()`
// against a MockRenderer (which only records calls), and assert the recorded
// batches: counts of each DrawKind, index/vertex totals, draw order, material
// subsets, the overflow/partial-flush coupling, and transparent depth-sorting.
//
// Nothing here imports a WebGL context, a GLSL shader, or a DOM node.

import { describe, it, expect, beforeAll } from "vitest";
import { mat4, mat3 } from "gl-matrix";

import { W } from "../../src/core/types";
import {
  P,
  Lights,
  Materials,
  Positions,
  Normals,
  Colors,
  Indices,
  light,
  material,
  patch,
  curve,
  pixel,
  triangles,
  sphere,
  disk,
  cylinder,
  tube,
} from "../../src/core/scene";
import {
  material0Data,
  material1Data,
  materialData,
  colorData,
  transparentData,
  triangleData,
} from "../../src/core/geometry";
import { setRenderer, drawBuffers } from "../../src/core/batch";
import {
  setRemesh,
  setWireframe,
  projViewMat,
  viewMat,
  normMat,
  viewParam,
  setSize2,
} from "../../src/core/camera";
import { setNow } from "../../src/core/animate";
import { MockRenderer } from "../../src/engine/mock";

// ---------------------------------------------------------------------------
// Global / module fixtures (Node has no window; core/scene.ts reads it for
// the indexed-triangle buffers, and batch/animate call requestAnimationFrame)
// ---------------------------------------------------------------------------
beforeAll(() => {
  const w: any = (globalThis as any).window ?? {};
  // The indexed-triangle buffers are read from `window` by Triangles.
  w.Positions = Positions;
  w.Normals = Normals;
  w.Colors = Colors;
  w.Indices = Indices;
  // camera.ts reaches window.top/parent for the (optional) web app hook.
  w.top = w;
  w.parent = w;
  (globalThis as any).window = w;

  // The pipeline loops (drawBuffers/animate) schedule a next frame; in the
  // headless test we only ever render one frame, so a no-op suffices.
  (globalThis as any).requestAnimationFrame = () => 0;

  // Fixed document.asy config (a deterministic scene/camera).
  W.canvasWidth = 400;
  W.canvasHeight = 400;
  W.canvasWidth0 = 400;
  W.canvasHeight0 = 400;
  // The scene sits in front of the camera (z < 0). maxBound[2] is the near
  // (less negative) z and minBound[2] the far (more negative) z, so the
  // perspective depth factor `s = Min[2]/maxBound[2]` is a positive scale for
  // every batch (it is 0 on the z=0 camera plane, which must be avoided).
  W.minBound = [-1, -1, -1.5];
  W.maxBound = [1, 1, -0.5];
  W.orthographic = false;
  W.angleOfView = Math.PI / 4;
  W.initialZoom = 1;
  W.zoom0 = 1;
  W.viewportShift = [0, 0];
  W.viewportMargin = [0, 0];
  W.background = [0.8, 0.8, 0.8, 1];
  W.ibl = false;
  W.embedded = false;
  W.webgl2 = false;
  W.autoplay = true;
  W.Transform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  W.Centers = [];

  // Identity camera matrices: with projViewMat = identity, a point (x, y, z)
  // projects to (x, y), so any geometry within [-1, 1] is on-screen, and the
  // view-matrix z row (viewMat[2],[6],[10]) is the identity z row, so view
  // depth == world z (exactly what sortTransparentIndices sorts by).
  mat4.identity(projViewMat);
  mat4.identity(viewMat);
  mat3.identity(normMat);
  viewParam.xmin = -1;
  viewParam.xmax = 1;
  viewParam.ymin = -1;
  viewParam.ymax = 1;
  viewParam.zmin = -1;
  viewParam.zmax = 1;
  // A deliberately coarse view (small size2 -> large res2 -> shallow Bezier
  // tessellation). The pipeline test only needs deterministic, non-empty
  // batches; a coarser res keeps subdivided shapes (sphere/tube) small and the
  // whole suite fast.
  setSize2(60);
});

// Reset the shared core singletons between tests (module state is not reset by
// vitest within a file).
function resetScene() {
  P.length = 0;
  Lights.length = 0;
  Materials.length = 0;
  Positions.length = 0;
  Normals.length = 0;
  Colors.length = 0;
  Indices.length = 0;
  material0Data.clear();
  material1Data.clear();
  materialData.clear();
  colorData.clear();
  transparentData.clear();
  triangleData.clear();
  W.ibl = false;
  setRemesh(true);
  setWireframe(0);
}

// Render exactly one frame against `r`, mirroring the orchestrator's
// drawScene (minus the engine/DOM-only steps), and return the recorded log.
function renderFrame(r: MockRenderer) {
  setRenderer(r);
  r.setViewport();
  r.beginFrame();
  setRemesh(true);
  r.setCamera(projViewMat, viewMat, normMat);
  r.setScene(Lights, Materials, Lights.length, W.ibl, W.orthographic);
  setNow(0);
  for (const p of P) p.render();
  drawBuffers();
  r.present();
  return r.log;
}

// A flat unit quad (4 control points) at height z.
function quad(z: number): number[][] {
  return [
    [0, 0, z],
    [0.5, 0, z],
    [0.5, 0.5, z],
    [0, 0.5, z],
  ];
}

// ---------------------------------------------------------------------------
// 1. Full-pipeline batch shape + draw order
// ---------------------------------------------------------------------------
describe("pipeline: batch shape and draw order", () => {
  it("pixel/curve/patch/colored/triangles produce the expected DrawKinds in order", () => {
    resetScene();

    // material 0: opaque (diffuse alpha 1)
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);

    pixel([0, 0, -0.7], 1, 0); // -> points (material0Data)
    curve([[0, 0, -0.7], [0.3, 0, -0.7], [0.3, 0, -0.4], [0, 0, -0.4]], 0, 0); // -> lines
    patch(quad(-0.6), 0, 0); // -> material (materialData)

    // colored quad: per-vertex colors, all opaque (alpha 1) -> colored
    const color = [
      [1, 0, 0, 1],
      [0, 1, 0, 1],
      [0, 0, 1, 1],
      [1, 1, 1, 1],
    ];
    patch(quad(-0.7), 0, 0, color); // -> colored (colorData)

    // indexed opaque triangles -> triangles (triangleData). The C++/JS contract
    // fills the window buffers FIRST, then triangles() captures + clears them.
    Positions.push([0, 0, -0.7], [0.2, 0, -0.7], [0, 0.2, -0.7]);
    Normals.push([0, 0, 1], [0, 0, 1], [0, 0, 1]);
    Indices.push([[0, 1, 2], [0, 1, 2]]);
    triangles(0, 0);

    const r = new MockRenderer();
    renderFrame(r);

    const kinds = r.nonEmptyKinds();
    // The canonical draw order (drawBuffers): points -> lines -> material ->
    // colored -> triangles -> transparent. Non-empty batches must appear in
    // that relative order.
    expect(kinds).toContain("points");
    expect(kinds).toContain("lines");
    expect(kinds).toContain("material");
    expect(kinds).toContain("colored");
    expect(kinds).toContain("triangles");

    const order = ["points", "lines", "material", "colored", "triangles", "transparent"];
    const rank = (k: string) => order.indexOf(k);
    for (let i = 1; i < kinds.length; ++i) {
      expect(rank(kinds[i]), `draw order at ${i} (${kinds[i]})`).toBeGreaterThanOrEqual(rank(kinds[i - 1]));
    }

    // No transparent geometry in this scene -> no transparent batch recorded.
    expect(r.batchesOfKind("transparent").length).toBe(0);

    // Lifecycle was recorded.
    const ops = r.log.map((e) => e.op);
    expect(ops).toContain("beginFrame");
    expect(ops).toContain("setCamera");
    expect(ops).toContain("setScene");
    expect(ops).toContain("present");
  });

  it("a pixel() scene produces a points batch with one vertex and one index", () => {
    resetScene();
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    pixel([0, 0, -0.7], 1, 0);

    const r = new MockRenderer();
    renderFrame(r);

    const points = r.nonEmptyBatches().filter((b) => b.kind === "points");
    expect(points.length).toBe(1);
    const p = points[0];
    // vertex0 emits position+width = 4 floats for one point; one index.
    expect(p.nvertices).toBe(1);
    expect(p.nVertices).toBe(4);
    expect(p.nIndices).toBe(1);
    expect(p.type).toBe("points");
    expect(p.mode).toBe("fill");
    expect(p.nMaterials).toBe(1);
  });
});

// ---------------------------------------------------------------------------
// 2. Material overflow / partial-flush (core splits an overflowing batch)
// ---------------------------------------------------------------------------
describe("pipeline: material overflow / partial flush", () => {
  it("more materials than maxMaterials split into partial drawBatch calls", () => {
    resetScene();

    // 3 distinct opaque materials, one quad patch each.
    for (let i = 0; i < 3; ++i)
      material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    patch(quad(-0.6), 0, 0); // material 0
    patch(quad(-0.7), 0, 1); // material 1
    patch(quad(-0.8), 0, 2); // material 2 -> overflows maxMaterials=2

    // A small cap forces the overflow.
    const r = new MockRenderer({ maxMaterials: 2 });
    renderFrame(r);

    const matBatches = r.nonEmptyBatches().filter((b) => b.kind === "material");
    // Batch #1 carries materials 0..1 (2, == cap), then a partial flush fires
    // when material 2 arrives; batch #2 carries material 2 (1).
    expect(matBatches.length).toBe(2);
    expect(matBatches[0].nMaterials).toBe(2);
    expect(matBatches[1].nMaterials).toBe(1);

    // No single batch ever exceeds the capability cap.
    for (const b of matBatches) expect(b.nMaterials).toBeLessThanOrEqual(2);
  });

  it("fits within maxMaterials produce a single material batch", () => {
    resetScene();
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    material([0, 1, 0, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    patch(quad(-0.6), 0, 0);
    patch(quad(-0.7), 0, 1);

    const r = new MockRenderer({ maxMaterials: 2 });
    renderFrame(r);

    const matBatches = r.nonEmptyBatches().filter((b) => b.kind === "material");
    expect(matBatches.length).toBe(1);
    expect(matBatches[0].nMaterials).toBe(2);
  });
});

// ---------------------------------------------------------------------------
// 3. Transparency: ordering after opaque + depth-sorted indices
// ---------------------------------------------------------------------------

/** One opaque patch, then two transparent triangles at different depths --
 *  tri0 near (z=-0.1) pushed first, tri1 far (z=-0.6) second. Submission order
 *  and depth order therefore disagree, which is what makes the sort visible. */
function transparentSceneAtTwoDepths() {
  // One opaque material (0) and one transparent material (1, alpha 0.5).
  material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05); // 0 opaque
  material([1, 1, 1, 0.5], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05); // 1 transparent

  // An opaque patch (material kind) that must be drawn BEFORE the
  // transparent pass.
  patch(quad(-0.5), 0, 0);

  // Two transparent triangles at different z: tri0 (near, z=-0.1),
  // tri1 (far, z=-0.6). Buffers are filled before triangles() captures them.
  Positions.push([0, 0, -0.1], [0.2, 0, -0.1], [0, 0.2, -0.1]); // tri0 near
  Positions.push([0, 0, -0.6], [0.2, 0, -0.6], [0, 0.2, -0.6]); // tri1 far
  Normals.push([0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1]);
  Indices.push([[0, 1, 2], [0, 1, 2]], [[3, 4, 5], [3, 4, 5]]);
  triangles(0, 1);
}

describe("pipeline: transparency", () => {
  it("transparent batches are emitted after opaque ones and depth-sorted", () => {
    resetScene();

    transparentSceneAtTwoDepths();

    const r = new MockRenderer();
    renderFrame(r);

    const transparent = r.nonEmptyBatches().filter((b) => b.kind === "transparent");
    const opaque = r.nonEmptyBatches().find((b) => b.kind === "material");
    expect(opaque, "an opaque material batch should exist").toBeTruthy();
    expect(transparent.length).toBe(1);

    // Positions of key entries in the recorded log.
    const pos = (pred: (e: { op: string; kind?: string }) => boolean) =>
      r.log.findIndex((e) => pred(e as any));

    const matPos = pos((e) => e.op === "drawBatch" && e.kind === "material");
    const trPos = pos((e) => e.op === "drawBatch" && e.kind === "transparent");
    const beginPos = pos((e) => e.op === "beginTransparentSort");
    const endPos = pos((e) => e.op === "endTransparentSort");

    // Transparent is emitted after the opaque batch (draw-order), and the
    // begin/endTransparentSort toggles bracket the transparent draw.
    expect(trPos).toBeGreaterThan(matPos);
    expect(beginPos).toBeLessThan(trPos);
    expect(endPos).toBeGreaterThan(trPos);

    // The transparent indices are depth-sorted by ascending view depth
    // (viewMat is identity, so view depth == world z). tri1 (z=-0.6,
    // sum=-1.8) comes before tri0 (z=-0.1, sum=-0.3).
    const t = transparent[0];
    expect(t.nIndices).toBe(6);
    expect(t.indices).toEqual([3, 4, 5, 0, 1, 2]);
  });

  it("skips the sort only for an engine that composites transparency itself", () => {
    // The same scene through a renderer whose per-pixel lists make draw order
    // irrelevant: the projection and reorder are pure cost there. Everything
    // else about the window -- the batch, its contents, the bracketing toggles
    // -- has to be identical, or the two engines would draw different geometry.
    resetScene();

    transparentSceneAtTwoDepths();

    const sorted = new MockRenderer();
    renderFrame(sorted);
    resetScene();

    transparentSceneAtTwoDepths();

    const exact = new MockRenderer({ exactTransparency: true });
    renderFrame(exact);

    const a = sorted.nonEmptyBatches().find((b) => b.kind === "transparent")!;
    const b = exact.nonEmptyBatches().find((b2) => b2.kind === "transparent")!;

    // Submission order, not z order: the near triangle stays where it was pushed.
    expect(b.indices).toEqual([0, 1, 2, 3, 4, 5]);
    expect(a.indices).toEqual([3, 4, 5, 0, 1, 2]);

    // Same batch, same contents, same window.
    expect(b.nIndices).toBe(a.nIndices);
    expect(b.kind).toBe(a.kind);
    expect(b.mode).toBe(a.mode);
    for (const log of [sorted.log, exact.log]) {
      const ops = log.map((e) => e.op);
      expect(ops.indexOf("beginTransparentSort")).toBeLessThan(
        ops.indexOf("endTransparentSort")
      );
      expect(ops).toContain("endTransparentSort");
    }
  });
});

// ---------------------------------------------------------------------------
// 4. The full set of public constructors all run and produce a material batch
// ---------------------------------------------------------------------------
describe("pipeline: constructors", () => {
  it("sphere/disk/cylinder/tube all render into material batches", () => {
    resetScene();
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);

    // disk/cylinder require an orientation `dir` (the Align billboard frame);
    // a missing dir leaves its trig factors undefined -> NaN (degenerate) control
    // points. Pass a valid [theta, phi] (here [0,0], facing +z).
    sphere([0, 0, -0.7], 0.4, 0, 0);
    disk([0.1, 0.1, -0.7], 0.3, 0, 0, [0, 0]);
    cylinder([0.2, 0.2, -0.5], 0.2, 0.4, 0, 0, [0, 0], false);
    tube([[0, 0, -0.7], [0, 0.2, -0.7], [0, 0.2, -0.4], [0, 0, -0.4]], 0.1, 0, 0, false);

    const r = new MockRenderer({ maxMaterials: 8 });
    renderFrame(r);

    const mat = r.nonEmptyBatches().filter((b) => b.kind === "material");
    expect(mat.length).toBeGreaterThanOrEqual(1);
    const totalIndices = mat.reduce((s, b) => s + b.nIndices, 0);
    expect(totalIndices).toBeGreaterThan(0);

    // Every batch stays within the cap.
    for (const b of r.nonEmptyBatches()) expect(b.nMaterials).toBeLessThanOrEqual(8);
  });
});

// ---------------------------------------------------------------------------
// 5. Capability gating (Task 4)
// ---------------------------------------------------------------------------
describe("capability gating", () => {
  it("points batch is emitted even when supportsPointSprites is false", () => {
    // The *engine* (not core) decides how to rasterize a points batch (WebGL:
    // gl_PointSize; WebGPU must translate points -> camera-facing quads). Core
    // must still emit a `points` DrawKind regardless of the capability.
    resetScene();
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    pixel([0, 0, -0.7], 1, 0);
    pixel([0.2, 0, -0.7], 1, 0);

    const r = new MockRenderer({ supportsPointSprites: false });
    renderFrame(r);

    const points = r.nonEmptyBatches().filter((b) => b.kind === "points");
    expect(points.length).toBe(1);
    expect(points[0].nvertices).toBe(2);
    expect(points[0].nIndices).toBe(2);
  });

  it("the IBL path is never entered when supportsIBL is false", () => {
    // Core's render path never calls setIBLMaps; the orchestrator only does
    // so behind `W.ibl && capabilities.supportsIBL`. With supportsIBL false,
    // the recorded log must contain no setIBLMaps call even if the scene
    // requests IBL.
    resetScene();
    W.ibl = true;
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    patch(quad(-0.6), 0, 0);

    const r = new MockRenderer({ supportsIBL: false });
    renderFrame(r);

    const iblCalls = r.log.filter((e) => e.op === "setIBLMaps");
    expect(iblCalls.length).toBe(0);
  });

  it("core never calls setIBLMaps at all, capable or not", () => {
    // The counterpart to the test above, and the reason that test must not be
    // read as "core gates IBL on the capability". Phase 6 made *both* engines
    // IBL-capable, so the capability is no longer what excludes WebGPU -- and
    // the exclusion this suite actually pins is a boundary one: the EXR
    // bootstrap lives in the orchestrator (index.ts), never in core. So the
    // log is empty here for the same reason it is empty there.
    resetScene();
    W.ibl = true;
    material([1, 1, 1, 1], [0, 0, 0, 1], [0.2, 0.2, 0.2, 1], 0.5, 0, 0.05);
    patch(quad(-0.6), 0, 0);

    const r = new MockRenderer({ supportsIBL: true });
    renderFrame(r);

    expect(r.log.filter((e) => e.op === "setIBLMaps").length).toBe(0);
    // Sanity: the frame really did draw, so the empty IBL log is not just an
    // aborted pipeline.
    expect(r.nonEmptyKinds().length).toBeGreaterThan(0);
  });
});

