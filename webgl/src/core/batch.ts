
// AsyGL -- draw-order orchestration + CPU-side transparency prep

import { viewMat } from "./camera";
import {
  material0Data,
  material1Data,
  materialData,
  colorData,
  transparentData,
  triangleData,
} from "./geometry";
import { drawBuffer, pixelShader, materialShader, colorShader, transparentShader } from "../gl";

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

// ---------------------------------------------------------------------------
// Individual draw calls (thin wrappers around drawBuffer + clear)
// ---------------------------------------------------------------------------
export function drawMaterial0() {
  drawBuffer(material0Data, pixelShader);
  material0Data.clear();
}

export function drawMaterial1() {
  drawBuffer(material1Data, materialShader);
  material1Data.clear();
}

export function drawMaterial() {
  drawBuffer(materialData, materialShader);
  materialData.clear();
}

export function drawColor() {
  drawBuffer(colorData, colorShader);
  colorData.clear();
}

export function drawTriangle() {
  drawBuffer(triangleData, transparentShader);
  triangleData.rendered = false;
  triangleData.clear();
}

// gl.ts has a wrapper for drawTransparent that adds gl.depthMask calls.
// This is the core logic; the wrapper in gl.ts handles the GL state.
export function drawTransparentCore() {
  const indices = transparentData.indices;
  if (indices.length > 0) {
    transformVertices(transparentData.vertices);
    const Indices = sortTransparentIndices(indices);
    drawBuffer(transparentData, transparentShader, Indices);
    transparentData.rendered = false;
  }
  transparentData.clear();
}

