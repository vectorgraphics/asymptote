
// AsyGL -- draw-order orchestration + CPU-side transparency prep
//
// Core only decides *what* to draw in what order; the engine (via the
// injected Renderer) decides *how*. `drawBuffers()` is the ordered sequence
// of renderer.drawBatch(...) calls, and the flush callbacks handed to
// geometry (drawMaterial0/1/Material/Color/Triangle/Transparent) do one
// drawBatch + clear each.

import { wireframe, remesh, viewMat } from "./camera";
import {
  material0Data,
  material1Data,
  materialData,
  colorData,
  transparentData,
  triangleData,
} from "./geometry";
import type { Renderer, DrawMode } from "../engine/renderer";

// The engine instance (supplied by the orchestrator).
let renderer: Renderer;
export function setRenderer(r: Renderer) {
  renderer = r;
}

// The compiled-in per-batch material cap, as exposed by the renderer
// (was the module `Nmaterials` read in core/geometry.ts).
export function maxMaterials() {
  return renderer.capabilities.maxMaterials;
}

export let zbuffer: number[] = [];

// CPU z-buffer fill: project vertices into view-space z for transparency sorting
export function transformVertices(vertices) {
  let Tz0 = viewMat[2];
  let Tz1 = viewMat[6];
  let Tz2 = viewMat[10];
  zbuffer.length = vertices.length;
  for (let i = 0; i < vertices.length; ++i) {
    let i6 = 6 * i;
    zbuffer[i] = Tz0 * vertices[i6] + Tz1 * vertices[i6 + 1] + Tz2 * vertices[i6 + 2];
  }
}

// Sort transparency indices by average view-space depth (back-to-front).
// Returns a new reordered indices array.
export function sortTransparentIndices(indices) {
  const n = indices.length / 3;
  const triangles = [...Array(n).keys()];

  triangles.sort(function (a, b) {
    let a3 = 3 * a;
    const Ia = indices[a3];
    const Ib = indices[a3 + 1];
    const Ic = indices[a3 + 2];

    let b3 = 3 * b;
    const IA = indices[b3];
    const IB = indices[b3 + 1];
    const IC = indices[b3 + 2];

    return zbuffer[Ia] + zbuffer[Ib] + zbuffer[Ic] < zbuffer[IA] + zbuffer[IB] + zbuffer[IC] ? -1 : 1;
  });

  const Indices = Array(indices.length);

  for (let i = 0; i < n; ++i) {
    const i3 = 3 * i;
    const t = 3 * triangles[i];
    Indices[3 * i] = indices[t];
    Indices[3 * i + 1] = indices[t + 1];
    Indices[3 * i + 2] = indices[t + 2];
  }

  return Indices;
}

function mode(): DrawMode {
  return wireframe == 0 ? "fill" : "wireframe";
}

// ---------------------------------------------------------------------------
// Individual draw calls (one renderer.drawBatch + clear; these are also the
// flush callbacks geometry uses when a batch overflows maxMaterials)
// ---------------------------------------------------------------------------
export function drawMaterial0() {
  renderer.drawBatch(material0Data, "points", mode());
  material0Data.clear();
}

export function drawMaterial1() {
  renderer.drawBatch(material1Data, "lines", mode());
  material1Data.clear();
}

export function drawMaterial() {
  renderer.drawBatch(materialData, "material", mode());
  materialData.clear();
}

export function drawColor() {
  renderer.drawBatch(colorData, "colored", mode());
  colorData.clear();
}

export function drawTriangle() {
  renderer.drawBatch(triangleData, "triangles", mode());
  triangleData.rendered = false;
  triangleData.clear();
}

// Transparency: the z-sort + index reorder stays in core; the engine only
// gets the pre-sorted batch plus the depthMask toggle.
export function drawTransparent() {
  let indices = transparentData.indices;
  if (wireframe > 0) {
    renderer.drawBatch(transparentData, "transparent", "wireframe");
    transparentData.clear();
    return;
  }
  if (indices.length > 0) {
    renderer.beginTransparentSort();
    // The sort exists because hardware alpha blending is order-dependent. An
    // engine that composites per-pixel lists is order-independent by
    // construction, so the projection and reorder are pure cost there -- but
    // only on a frame where it actually composites them, which is why this is
    // read per frame rather than once.
    if (!renderer.capabilities.exactTransparency) {
      transformVertices(transparentData.vertices);
      transparentData.indices = sortTransparentIndices(indices);
    }
    renderer.drawBatch(transparentData, "transparent", "fill");
    transparentData.rendered = false;
    renderer.endTransparentSort();
    transparentData.clear();
  } else {
    transparentData.clear();
  }
}

// ---------------------------------------------------------------------------
// Draw-order orchestration (was the legacy drawBuffers in the entry file)
// ---------------------------------------------------------------------------
export function drawBuffers() {
  // Fold the legacy `copy = remesh || data.partial || !data.rendered` upload
  // decision into the dirty flags before any batch is drawn (including the
  // mid-geometry flushes, which read the same flags): a remesh means the CPU
  // data was fully reprocessed, so every batch must be re-uploaded.
  if (remesh) {
    material0Data.rendered = false;
    material1Data.rendered = false;
    materialData.rendered = false;
    colorData.rendered = false;
    transparentData.rendered = false;
    triangleData.rendered = false;
  }

  drawMaterial0();
  drawMaterial1();
  drawMaterial();
  drawColor();
  drawTriangle();
  drawTransparent();
}
