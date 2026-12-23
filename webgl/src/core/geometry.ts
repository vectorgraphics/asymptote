
// AsyGL -- CPU-side data model and geometry classes

import type { ReadonlyVec3 } from "gl-matrix";
import {
  min,
  max,
  third,
  maxDepth,
  unit,
  abs2,
  dot,
  cross,
  bezier,
  bezierP,
  bezierPP,
  bezierPPP,
  bezierPh,
  bezierPPh,
  Straightness,
  Flatness,
  derivative,
  goodroot,
  sqrt1pxm1,
  quadraticroots,
  Split,
  Split3,
  Splittri,
  boundPoints,
  L2norm2,
  corners,
  pixelsPerBp,
} from "./math";
import { W } from "./types";
import {
  projViewMat,
  normMat,
  remesh,
  size2,
  viewParam,
  wireframe,
} from "./camera";
import { Materials } from "./scene";
import {
  maxMaterials,
  drawMaterial0,
  drawMaterial1,
  drawMaterial,
  drawColor,
  drawTriangle,
  drawTransparent,
} from "./batch";
import { animatedGeometry, animatedColor } from "./animate";
import type { MaterialData } from "../engine/renderer";

// ---------------------------------------------------------------------------
// Vertex buffer (CPU-side arrays only; the GPU-side buffer IDs live inside
// the engine, keyed by these batch objects)
// ---------------------------------------------------------------------------
export class vertexBuffer {
  /** Are all patches in this buffer fully rendered? (dirty flag for the
   *  engine's upload strategy) */
  rendered: boolean = false;

  /** Does buffer contain incomplete data? (dirty flag for the engine's
   *  upload strategy) */
  partial: boolean = false;

  public readonly vertices: any[] = [];
  public materialIndices: any[] = [];
  public colors: any[] = [];
  public indices: any[] = [];
  public materials: MaterialData[] = [];
  private materialTable: any[] = [];
  public nvertices: number = 0;

  /** The primitive this batch draws in fill mode (GL constants never leak
   *  into core; the engine maps this + DrawMode to a GL primitive). */
  constructor(public type: "points" | "lines" | "triangles" = "triangles") {
    this.clear();
  }

  clear() {
    this.vertices.length = 0;
    this.materialIndices = [];
    this.colors = [];
    this.indices = [];
    this.nvertices = 0;
    this.materials = [];
    this.materialTable = [];
  }

  // material vertex
  vertex(v, n) {
    this.vertices.push(v[0]);
    this.vertices.push(v[1]);
    this.vertices.push(v[2]);
    this.vertices.push(n[0]);
    this.vertices.push(n[1]);
    this.vertices.push(n[2]);
    this.materialIndices.push(materialIndex);
    return this.nvertices++;
  }

  // colored vertex
  Vertex(v, n, c = [0, 0, 0, 0]) {
    this.vertices.push(v[0]);
    this.vertices.push(v[1]);
    this.vertices.push(v[2]);
    this.vertices.push(n[0]);
    this.vertices.push(n[1]);
    this.vertices.push(n[2]);
    this.materialIndices.push(materialIndex);
    this.colors.push(c[0]);
    this.colors.push(c[1]);
    this.colors.push(c[2]);
    this.colors.push(c[3]);
    return this.nvertices++;
  }

  // material vertex with width and without normal
  vertex0(v, width) {
    this.vertices.push(v[0]);
    this.vertices.push(v[1]);
    this.vertices.push(v[2]);
    this.vertices.push(width);
    this.materialIndices.push(materialIndex);
    return this.nvertices++;
  }

  // indexed colored vertex
  iVertex(i, v, n, onscreen, c = [0, 0, 0, 0]) {
    let i6 = 6 * i;
    this.vertices[i6] = v[0];
    this.vertices[i6 + 1] = v[1];
    this.vertices[i6 + 2] = v[2];
    this.vertices[i6 + 3] = n[0];
    this.vertices[i6 + 4] = n[1];
    this.vertices[i6 + 5] = n[2];
    this.materialIndices[i] = materialIndex;
    let i4 = 4 * i;
    this.colors[i4] = c[0];
    this.colors[i4 + 1] = c[1];
    this.colors[i4 + 2] = c[2];
    this.colors[i4 + 3] = c[3];
    if (onscreen) this.indices.push(i);
  }

  append(data) {
    append(this.vertices, data.vertices);
    append(this.materialIndices, data.materialIndices);
    append(this.colors, data.colors);
    appendOffset(this.indices, data.indices, this.nvertices);
    this.nvertices += data.nvertices;
  }
}

// The six module-level batch instances (plain CPU data; the engine keeps
// the matching GPU buffer IDs in its own map, keyed by these objects)
export const material0Data = new vertexBuffer("points"); // pixels
export const material1Data = new vertexBuffer("lines"); // material Bezier curves
export const materialData = new vertexBuffer(); // material Bezier patches & triangles
export const colorData = new vertexBuffer(); // colored Bezier patches & triangles
export const transparentData = new vertexBuffer(); // transparent patches & triangles
export const triangleData = new vertexBuffer(); // opaque indexed triangles

export let materialIndex;

// efficiently append array b onto array a
export function append(a, b) {
  let n = a.length;
  let m = b.length;
  a.length += m;
  for (let i = 0; i < m; ++i) a[n + i] = b[i];
}

// efficiently append array b onto array a with offset
export function appendOffset(a, b, o) {
  let n = a.length;
  let m = b.length;
  a.length += b.length;
  for (let i = 0; i < m; ++i) a[n + i] = b[i] + o;
}

// ---------------------------------------------------------------------------
// Abstract geometry base class
// ---------------------------------------------------------------------------
const pixelResolution = 0.75;
const FillFactor = 0.1;

export abstract class Geometry {
  protected data: vertexBuffer = new vertexBuffer();
  Onscreen: boolean = false;
  m: any[] = [];
  x: number;
  y: number;
  X: number;
  Y: number;

  c: number[];

  protected constructor() {}

  // Is 2D bounding box formed by projecting 3d points in vector v offscreen?
  offscreen(v) {
    let m = projViewMat;
    let v0 = v[0];
    let x = v0[0],
      y = v0[1],
      z = v0[2];
    let f = 1 / (m[3] * x + m[7] * y + m[11] * z + m[15]);
    this.x = this.X = (m[0] * x + m[4] * y + m[8] * z + m[12]) * f;
    this.y = this.Y = (m[1] * x + m[5] * y + m[9] * z + m[13]) * f;
    for (let i = 1, n = v.length; i < n; ++i) {
      let vi = v[i];
      let x = vi[0],
        y = vi[1],
        z = vi[2];
      let f = 1 / (m[3] * x + m[7] * y + m[11] * z + m[15]);
      let X = (m[0] * x + m[4] * y + m[8] * z + m[12]) * f;
      let Y = (m[1] * x + m[5] * y + m[9] * z + m[13]) * f;
      if (X < this.x) this.x = X;
      else if (X > this.X) this.X = X;
      if (Y < this.y) this.y = Y;
      else if (Y > this.Y) this.Y = Y;
    }
    let eps = 1e-2;
    let min = -1 - eps;
    let max = 1 + eps;
    if (this.X < min || this.x > max || this.Y < min || this.y > max) {
      this.Onscreen = false;
      return true;
    }
    return false;
  }

  T(v) {
    let centerTrans = this.transform ? this.transform([this.c])[0] : this.c;

    let x = v[0] - this.c[0];
    let y = v[1] - this.c[1];
    let z = v[2] - this.c[2];

    return [
      x * normMat[0] + y * normMat[3] + z * normMat[6] + centerTrans[0],
      x * normMat[1] + y * normMat[4] + z * normMat[7] + centerTrans[1],
      x * normMat[2] + y * normMat[5] + z * normMat[8] + centerTrans[2],
    ];
  }

  Tcorners(m, M) {
    return [
      this.T(m),
      this.T([m[0], m[1], M[2]]),
      this.T([m[0], M[1], m[2]]),
      this.T([m[0], M[1], M[2]]),
      this.T([M[0], m[1], m[2]]),
      this.T([M[0], m[1], M[2]]),
      this.T([M[0], M[1], m[2]]),
      this.T(M),
    ];
  }

  abstract setMaterialIndex();
  abstract notRendered();
  abstract append();
  abstract process(P: any[]);
  abstract Bounds(p: any[], number);

  protected MaterialIndex: number;
  protected CenterIndex: number;
  protected Min: any[];
  protected Max: any[];
  protected epsilon: number;
  protected Epsilon: number;
  protected res2: number;
  protected controlpoints: any[];
  protected transform: Function;

  setMaterial(data, draw) {
    if (data.materialTable[this.MaterialIndex] == null) {
      // The compiled-in per-batch material cap comes from the renderer's
      // capabilities. The flush-on-overflow decision stays in core; the
      // `draw` callback (supplied through batch.ts) does the actual
      // renderer.drawBatch + clear, so core never issues engine calls
      // inline.
      if (data.materials.length >= maxMaterials()) {
        data.partial = true;
        draw();
      }
      data.materialTable[this.MaterialIndex] = data.materials.length;
      data.materials.push(Materials[this.MaterialIndex]);
    }
    materialIndex = data.materialTable[this.MaterialIndex];
  }

  render() {
    this.setMaterialIndex();

    let p;
    if (this.transform) {
      p = this.transform(this.controlpoints);
      let norm2 = L2norm2(p);
      this.epsilon = norm2 * Number.EPSILON;
      let fuzz = Math.sqrt(1000 * Number.EPSILON * norm2);
      [this.Min, this.Max] = this.Bounds(p, fuzz);
    } else p = this.controlpoints;

    // First check if re-rendering is required
    let v;
    if (this.CenterIndex == 0) v = corners(this.Min, this.Max);
    else {
      this.c = W.Centers[this.CenterIndex - 1];
      v = this.transform ? p : this.Tcorners(this.Min, this.Max);
    }

    if (this.offscreen(v)) {
      this.data.clear();
      this.notRendered();
      return;
    }

    let P;

    if (this.CenterIndex == 0) {
      if (!remesh && this.Onscreen) {
        this.append();
        return;
      }
      P = p;
    } else {
      let n = this.controlpoints.length;
      P = Array(n);
      for (let i = 0; i < n; ++i) P[i] = this.T(this.controlpoints[i]);
    }

    let s = W.orthographic ? 1 : this.Min[2] / W.maxBound[2];
    let res =
      pixelResolution *
      (Math.hypot(s * (viewParam.xmax - viewParam.xmin), s * (viewParam.ymax - viewParam.ymin)) / size2);
    this.res2 = res * res;
    this.Epsilon = FillFactor * res;

    this.data.clear();
    this.notRendered();
    this.Onscreen = true;
    this.process(P);
  }
}

// ---------------------------------------------------------------------------
// BezierPatch
// ---------------------------------------------------------------------------
export class BezierPatch extends Geometry {
  private readonly transparent: boolean;
  private readonly vertex: (v: any, n: any) => number;
  protected color: any[];

  constructor(
    protected controlpoints,
    protected CenterIndex,
    protected MaterialIndex,
    private Color = null,
    protected geometryTransform = animatedGeometry(),
    protected colorTransform = animatedColor()
  ) {
    super();
    const n = controlpoints.length;
    if (Color) {
      let sum = Color[0][3] + Color[1][3] + Color[2][3];
      this.transparent = n == 16 || n == 4 ? sum + Color[3][3] < 4 : sum < 3;
    } else this.transparent = Materials[MaterialIndex].diffuse[3] < 1;

    if (Color) this.color = [...Color];

    this.vertex = this.transparent ? this.data.Vertex.bind(this.data) : this.data.vertex.bind(this.data);

    this.transform = geometryTransform;
    if (geometryTransform == null) {
      let norm2 = L2norm2(controlpoints);
      let fuzz = Math.sqrt(1000 * Number.EPSILON * norm2);
      this.epsilon = norm2 * Number.EPSILON;
      [this.Min, this.Max] = this.Bounds(controlpoints, fuzz);
    }
  }

  setMaterialIndex() {
    if (this.transparent) this.setMaterial(transparentData, drawTransparent);
    else {
      if (this.color) this.setMaterial(colorData, drawColor);
      else this.setMaterial(materialData, drawMaterial);
    }
  }

  cornerbound(p, m) {
    let b = m(p[0], p[3]);
    b = m(b, p[12]);
    return m(b, p[15]);
  }

  controlbound(p, m) {
    let b = m(p[1], p[2]);
    b = m(b, p[4]);
    b = m(b, p[5]);
    b = m(b, p[6]);
    b = m(b, p[7]);
    b = m(b, p[8]);
    b = m(b, p[9]);
    b = m(b, p[10]);
    b = m(b, p[11]);
    b = m(b, p[13]);
    return m(b, p[14]);
  }

  bound(p, m, b, fuzz, depth) {
    b = m(b, this.cornerbound(p, m));
    if (m(-1.0, 1.0) * (b - this.controlbound(p, m)) >= -fuzz || depth == 0) return b;

    --depth;
    fuzz *= 2;

    const c0 = new Split(p[0], p[1], p[2], p[3]);
    const c1 = new Split(p[4], p[5], p[6], p[7]);
    const c2 = new Split(p[8], p[9], p[10], p[11]);
    const c3 = new Split(p[12], p[13], p[14], p[15]);

    const c4 = new Split(p[0], p[4], p[8], p[12]);
    const c5 = new Split(c0.m0, c1.m0, c2.m0, c3.m0);
    const c6 = new Split(c0.m3, c1.m3, c2.m3, c3.m3);
    const c7 = new Split(c0.m5, c1.m5, c2.m5, c3.m5);
    const c8 = new Split(c0.m4, c1.m4, c2.m4, c3.m4);
    const c9 = new Split(c0.m2, c1.m2, c2.m2, c3.m2);
    const c10 = new Split(p[3], p[7], p[11], p[15]);

    const s0 = [
      p[0], c0.m0, c0.m3, c0.m5, c4.m0, c5.m0, c6.m0, c7.m0,
      c4.m3, c5.m3, c6.m3, c7.m3, c4.m5, c5.m5, c6.m5, c7.m5,
    ];
    b = this.bound(s0, m, b, fuzz, depth);
    const s1 = [
      c4.m5, c5.m5, c6.m5, c7.m5, c4.m4, c5.m4, c6.m4, c7.m4,
      c4.m2, c5.m2, c6.m2, c7.m2, p[12], c3.m0, c3.m3, c3.m5,
    ];
    b = this.bound(s1, m, b, fuzz, depth);
    const s2 = [
      c7.m5, c8.m5, c9.m5, c10.m5, c7.m4, c8.m4, c9.m4, c10.m4,
      c7.m2, c8.m2, c9.m2, c10.m2, c3.m5, c3.m4, c3.m2, p[15],
    ];
    b = this.bound(s2, m, b, fuzz, depth);
    const s3 = [
      c0.m5, c0.m4, c0.m2, p[3], c7.m0, c8.m0, c9.m0, c10.m0,
      c7.m3, c8.m3, c9.m3, c10.m3, c7.m5, c8.m5, c9.m5, c10.m5,
    ];
    return this.bound(s3, m, b, fuzz, depth);
  }

  cornerboundtri(p, m) {
    let b = m(p[0], p[6]);
    return m(b, p[9]);
  }

  controlboundtri(p, m) {
    let b = m(p[1], p[2]);
    b = m(b, p[3]);
    b = m(b, p[4]);
    b = m(b, p[5]);
    b = m(b, p[7]);
    return m(b, p[8]);
  }

  boundtri(p, m, b, fuzz, depth) {
    b = m(b, this.cornerboundtri(p, m));
    if (m(-1.0, 1.0) * (b - this.controlboundtri(p, m)) >= -fuzz || depth == 0) return b;

    --depth;
    fuzz *= 2;

    let s = new Splittri(p);

    let l = [s.l003, s.l102, s.l012, s.l201, s.l111, s.l021, s.l300, s.l210, s.l120, s.l030];
    b = this.boundtri(l, m, b, fuzz, depth);

    let r = [s.l300, s.r102, s.r012, s.r201, s.r111, s.r021, s.r300, s.r210, s.r120, s.r030];
    b = this.boundtri(r, m, b, fuzz, depth);

    let u = [s.l030, s.u102, s.u012, s.u201, s.u111, s.u021, s.r030, s.u210, s.u120, s.u030];
    b = this.boundtri(u, m, b, fuzz, depth);

    let c = [s.r030, s.u201, s.r021, s.u102, s.c111, s.r012, s.l030, s.l120, s.l210, s.l300];
    return this.boundtri(c, m, b, fuzz, depth);
  }

  Bound(p, m, fuzz) {
    let b = Array(3);
    let n = p.length;
    let x = Array(n);
    for (let i = 0; i < 3; ++i) {
      for (let j = 0; j < n; ++j) x[j] = p[j][i];
      if (n == 16) b[i] = this.bound(x, m, x[0], fuzz, maxDepth);
      else if (n == 10) b[i] = this.boundtri(x, m, x[0], fuzz, maxDepth);
      else b[i] = boundPoints(x, m);
    }
    return [b[0], b[1], b[2]];
  }

  Bounds(p, fuzz) {
    return [this.Bound(p, min, fuzz), this.Bound(p, max, fuzz)];
  }

  processTriangle(p) {
    let p0 = p[0];
    let p1 = p[1];
    let p2 = p[2];
    let n = unit(cross([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]]));
    if (!this.offscreen([p0, p1, p2])) {
      let i0, i1, i2;
      if (this.color) {
        i0 = this.data.Vertex(p0, n, this.color[0]);
        i1 = this.data.Vertex(p1, n, this.color[1]);
        i2 = this.data.Vertex(p2, n, this.color[2]);
      } else {
        i0 = this.vertex(p0, n);
        i1 = this.vertex(p1, n);
        i2 = this.vertex(p2, n);
      }

      if (wireframe == 0) {
        this.data.indices.push(i0);
        this.data.indices.push(i1);
        this.data.indices.push(i2);
      } else {
        this.data.indices.push(i0);
        this.data.indices.push(i1);
        this.data.indices.push(i1);
        this.data.indices.push(i2);
        this.data.indices.push(i2);
        this.data.indices.push(i0);
      }

      this.append();
    }
  }

  processQuad(p) {
    let p0 = p[0];
    let p1 = p[1];
    let p2 = p[2];
    let p3 = p[3];
    let n1 = cross([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]]);
    let n2 = cross([p2[0] - p3[0], p2[1] - p3[1], p2[2] - p3[2]], [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]]);
    let n = unit([n1[0] + n2[0], n1[1] + n2[1], n1[2] + n2[2]]);
    if (!this.offscreen([p0, p1, p2, p3])) {
      let i0, i1, i2, i3;
      if (this.color) {
        i0 = this.data.Vertex(p0, n, this.color[0]);
        i1 = this.data.Vertex(p1, n, this.color[1]);
        i2 = this.data.Vertex(p2, n, this.color[2]);
        i3 = this.data.Vertex(p3, n, this.color[3]);
      } else {
        i0 = this.vertex(p0, n);
        i1 = this.vertex(p1, n);
        i2 = this.vertex(p2, n);
        i3 = this.vertex(p3, n);
      }

      if (wireframe == 0) {
        this.data.indices.push(i0);
        this.data.indices.push(i1);
        this.data.indices.push(i2);

        this.data.indices.push(i0);
        this.data.indices.push(i2);
        this.data.indices.push(i3);
      } else {
        this.data.indices.push(i0);
        this.data.indices.push(i1);
        this.data.indices.push(i1);
        this.data.indices.push(i2);
        this.data.indices.push(i2);
        this.data.indices.push(i3);
        this.data.indices.push(i3);
        this.data.indices.push(i0);
      }

      this.append();
    }
  }

  curve(p, a, b, c, d) {
    new BezierCurve([p[a], p[b], p[c], p[d]], 0, materialIndex, this.Min, this.Max).render();
  }

  process(p) {
    if (this.transparent && wireframe != 1)
      materialIndex = this.color ? -1 - materialIndex : 1 + materialIndex;

    if (p.length == 10) return this.process3(p);
    if (p.length == 3) return this.processTriangle(p);
    if (p.length == 4) return this.processQuad(p);

    if (this.color && this.colorTransform) this.color = this.colorTransform(this.Color, p);

    if (wireframe == 1) {
      this.curve(p, 0, 4, 8, 12);
      this.curve(p, 12, 13, 14, 15);
      this.curve(p, 15, 11, 7, 3);
      this.curve(p, 3, 2, 1, 0);
      return;
    }

    let p0 = p[0];
    let p3 = p[3];
    let p12 = p[12];
    let p15 = p[15];

    let n0 = this.normal(p3, p[2], p[1], p0, p[4], p[8], p12);
    if (abs2(n0) < this.epsilon) {
      n0 = this.normal(p3, p[2], p[1], p0, p[13], p[14], p15);
      if (abs2(n0) < this.epsilon) n0 = this.normal(p15, p[11], p[7], p3, p[4], p[8], p12);
    }

    let n1 = this.normal(p0, p[4], p[8], p12, p[13], p[14], p15);
    if (abs2(n1) < this.epsilon) {
      n1 = this.normal(p0, p[4], p[8], p12, p[11], p[7], p3);
      if (abs2(n1) < this.epsilon) n1 = this.normal(p3, p[2], p[1], p0, p[13], p[14], p15);
    }

    let n2 = this.normal(p12, p[13], p[14], p15, p[11], p[7], p3);
    if (abs2(n2) < this.epsilon) {
      n2 = this.normal(p12, p[13], p[14], p15, p[2], p[1], p0);
      if (abs2(n2) < this.epsilon) n2 = this.normal(p0, p[4], p[8], p12, p[11], p[7], p3);
    }

    let n3 = this.normal(p15, p[11], p[7], p3, p[2], p[1], p0);
    if (abs2(n3) < this.epsilon) {
      n3 = this.normal(p15, p[11], p[7], p3, p[4], p[8], p12);
      if (abs2(n3) < this.epsilon) n3 = this.normal(p12, p[13], p[14], p15, p[2], p[1], p0);
    }

    if (this.color) {
      let c0 = this.color[0];
      let c1 = this.color[1];
      let c2 = this.color[2];
      let c3 = this.color[3];

      let i0 = this.data.Vertex(p0, n0, c0);
      let i1 = this.data.Vertex(p12, n1, c1);
      let i2 = this.data.Vertex(p15, n2, c2);
      let i3 = this.data.Vertex(p3, n3, c3);

      this.Render(p, i0, i1, i2, i3, p0, p12, p15, p3, false, false, false, false, c0, c1, c2, c3);
    } else {
      let i0 = this.vertex(p0, n0);
      let i1 = this.vertex(p12, n1);
      let i2 = this.vertex(p15, n2);
      let i3 = this.vertex(p3, n3);

      this.Render(p, i0, i1, i2, i3, p0, p12, p15, p3, false, false, false, false);
    }
    if (this.data.indices.length > 0) this.append();
  }

  append() {
    if (this.transparent) transparentData.append(this.data);
    else if (this.color) colorData.append(this.data);
    else materialData.append(this.data);
  }

  notRendered() {
    if (this.transparent) transparentData.rendered = false;
    else if (this.color) colorData.rendered = false;
    else materialData.rendered = false;
  }

  Render(
    p, I0, I1, I2, I3,
    P0, P1, P2, P3,
    flat0, flat1, flat2, flat3,
    C0 = null, C1 = null, C2 = null, C3 = null
  ) {
    let d = this.Distance(p);
    if (d[0] < this.res2 && d[1] < this.res2) {
      if (!this.offscreen([P0, P1, P2])) {
        if (wireframe == 0) {
          this.data.indices.push(I0);
          this.data.indices.push(I1);
          this.data.indices.push(I2);
        } else {
          this.data.indices.push(I0);
          this.data.indices.push(I1);
          this.data.indices.push(I1);
          this.data.indices.push(I2);
        }
      }
      if (!this.offscreen([P0, P2, P3])) {
        if (wireframe == 0) {
          this.data.indices.push(I0);
          this.data.indices.push(I2);
          this.data.indices.push(I3);
        } else {
          this.data.indices.push(I2);
          this.data.indices.push(I3);
          this.data.indices.push(I3);
          this.data.indices.push(I0);
        }
      }
    } else {
      if (this.offscreen(p)) return;

      let p0 = p[0];
      let p3 = p[3];
      let p12 = p[12];
      let p15 = p[15];

      if (d[0] < this.res2) {
        let c0 = new Split3(p0, p[1], p[2], p3);
        let c1 = new Split3(p[4], p[5], p[6], p[7]);
        let c2 = new Split3(p[8], p[9], p[10], p[11]);
        let c3 = new Split3(p12, p[13], p[14], p15);

        let s0 = [p0, c0.m0, c0.m3, c0.m5, p[4], c1.m0, c1.m3, c1.m5, p[8], c2.m0, c2.m3, c2.m5, p12, c3.m0, c3.m3, c3.m5];
        let s1 = [c0.m5, c0.m4, c0.m2, p3, c1.m5, c1.m4, c1.m2, p[7], c2.m5, c2.m4, c2.m2, p[11], c3.m5, c3.m4, c3.m2, p15];

        let n0 = this.normal(s0[12], s0[13], s0[14], s0[15], s0[11], s0[7], s0[3]);
        if (abs2(n0) <= this.epsilon) {
          n0 = this.normal(s0[12], s0[13], s0[14], s0[15], s0[2], s0[1], s0[0]);
          if (abs2(n0) <= this.epsilon) n0 = this.normal(s0[0], s0[4], s0[8], s0[12], s0[11], s0[7], s0[3]);
        }

        let n1 = this.normal(s1[3], s1[2], s1[1], s1[0], s1[4], s1[8], s1[12]);
        if (abs2(n1) <= this.epsilon) {
          n1 = this.normal(s1[3], s1[2], s1[1], s1[0], s1[13], s1[14], s1[15]);
          if (abs2(n1) <= this.epsilon) n1 = this.normal(s1[15], s1[11], s1[7], s1[3], s1[4], s1[8], s1[12]);
        }

        let e = this.Epsilon;

        let m0 = [0.5 * (P1[0] + P2[0]), 0.5 * (P1[1] + P2[1]), 0.5 * (P1[2] + P2[2])];
        if (!flat1) {
          if ((flat1 = Straightness(p12, p[13], p[14], p15) < this.res2)) {
            let r = unit(this.differential(s1[12], s1[8], s1[4], s1[0]));
            m0 = [m0[0] - e * r[0], m0[1] - e * r[1], m0[2] - e * r[2]];
          } else m0 = s0[15];
        }

        let m1 = [0.5 * (P3[0] + P0[0]), 0.5 * (P3[1] + P0[1]), 0.5 * (P3[2] + P0[2])];
        if (!flat3) {
          if ((flat3 = Straightness(p0, p[1], p[2], p3) < this.res2)) {
            let r = unit(this.differential(s0[3], s0[7], s0[11], s0[15]));
            m1 = [m1[0] - e * r[0], m1[1] - e * r[1], m1[2] - e * r[2]];
          } else m1 = s1[0];
        }

        if (C0) {
          let c0 = Array(4);
          let c1 = Array(4);
          for (let i = 0; i < 4; ++i) {
            c0[i] = 0.5 * (C1[i] + C2[i]);
            c1[i] = 0.5 * (C3[i] + C0[i]);
          }

          let i0 = this.data.Vertex(m0, n0, c0);
          let i1 = this.data.Vertex(m1, n1, c1);

          this.Render(s0, I0, I1, i0, i1, P0, P1, m0, m1, flat0, flat1, false, flat3, C0, C1, c0, c1);
          this.Render(s1, i1, i0, I2, I3, m1, m0, P2, P3, false, flat1, flat2, flat3, c1, c0, C2, C3);
        } else {
          let i0 = this.vertex(m0, n0);
          let i1 = this.vertex(m1, n1);

          this.Render(s0, I0, I1, i0, i1, P0, P1, m0, m1, flat0, flat1, false, flat3);
          this.Render(s1, i1, i0, I2, I3, m1, m0, P2, P3, false, flat1, flat2, flat3);
        }
        return;
      }

      if (d[1] < this.res2) {
        let c0 = new Split3(p0, p[4], p[8], p12);
        let c1 = new Split3(p[1], p[5], p[9], p[13]);
        let c2 = new Split3(p[2], p[6], p[10], p[14]);
        let c3 = new Split3(p3, p[7], p[11], p15);

        let s0 = [p0, p[1], p[2], p3, c0.m0, c1.m0, c2.m0, c3.m0, c0.m3, c1.m3, c2.m3, c3.m3, c0.m5, c1.m5, c2.m5, c3.m5];
        let s1 = [c0.m5, c1.m5, c2.m5, c3.m5, c0.m4, c1.m4, c2.m4, c3.m4, c0.m2, c1.m2, c2.m2, c3.m2, p12, p[13], p[14], p15];

        let n0 = this.normal(s0[0], s0[4], s0[8], s0[12], s0[13], s0[14], s0[15]);
        if (abs2(n0) <= this.epsilon) {
          n0 = this.normal(s0[0], s0[4], s0[8], s0[12], s0[11], s0[7], s0[3]);
          if (abs2(n0) <= this.epsilon) n0 = this.normal(s0[3], s0[2], s0[1], s0[0], s0[13], s0[14], s0[15]);
        }

        let n1 = this.normal(s1[15], s1[11], s1[7], s1[3], s1[2], s1[1], s1[0]);
        if (abs2(n1) <= this.epsilon) {
          n1 = this.normal(s1[15], s1[11], s1[7], s1[3], s1[4], s1[8], s1[12]);
          if (abs2(n1) <= this.epsilon) n1 = this.normal(s1[12], s1[13], s1[14], s1[15], s1[2], s1[1], s1[0]);
        }

        let e = this.Epsilon;

        let m0 = [0.5 * (P0[0] + P1[0]), 0.5 * (P0[1] + P1[1]), 0.5 * (P0[2] + P1[2])];
        if (!flat0) {
          if ((flat0 = Straightness(p0, p[4], p[8], p12) < this.res2)) {
            let r = unit(this.differential(s1[0], s1[1], s1[2], s1[3]));
            m0 = [m0[0] - e * r[0], m0[1] - e * r[1], m0[2] - e * r[2]];
          } else m0 = s0[12];
        }

        let m1 = [0.5 * (P2[0] + P3[0]), 0.5 * (P2[1] + P3[1]), 0.5 * (P2[2] + P3[2])];
        if (!flat2) {
          if ((flat2 = Straightness(p15, p[11], p[7], p3) < this.res2)) {
            let r = unit(this.differential(s0[15], s0[14], s0[13], s0[12]));
            m1 = [m1[0] - e * r[0], m1[1] - e * r[1], m1[2] - e * r[2]];
          } else m1 = s1[3];
        }

        if (C0) {
          let c0 = Array(4);
          let c1 = Array(4);
          for (let i = 0; i < 4; ++i) {
            c0[i] = 0.5 * (C0[i] + C1[i]);
            c1[i] = 0.5 * (C2[i] + C3[i]);
          }

          let i0 = this.data.Vertex(m0, n0, c0);
          let i1 = this.data.Vertex(m1, n1, c1);

          this.Render(s0, I0, i0, i1, I3, P0, m0, m1, P3, flat0, false, flat2, flat3, C0, c0, c1, C3);
          this.Render(s1, i0, I1, I2, i1, m0, P1, P2, m1, flat0, flat1, flat2, false, c0, C1, C2, c1);
        } else {
          let i0 = this.vertex(m0, n0);
          let i1 = this.vertex(m1, n1);

          this.Render(s0, I0, i0, i1, I3, P0, m0, m1, P3, flat0, false, flat2, flat3);
          this.Render(s1, i0, I1, I2, i1, m0, P1, P2, m1, flat0, flat1, flat2, false);
        }
        return;
      }

      // Horizontal and vertical subdivision
      let c0 = new Split3(p0, p[1], p[2], p3);
      let c1 = new Split3(p[4], p[5], p[6], p[7]);
      let c2 = new Split3(p[8], p[9], p[10], p[11]);
      let c3 = new Split3(p12, p[13], p[14], p15);

      let c4 = new Split3(p0, p[4], p[8], p12);
      let c5 = new Split3(c0.m0, c1.m0, c2.m0, c3.m0);
      let c6 = new Split3(c0.m3, c1.m3, c2.m3, c3.m3);
      let c7 = new Split3(c0.m5, c1.m5, c2.m5, c3.m5);
      let c8 = new Split3(c0.m4, c1.m4, c2.m4, c3.m4);
      let c9 = new Split3(c0.m2, c1.m2, c2.m2, c3.m2);
      let c10 = new Split3(p3, p[7], p[11], p15);

      let s0 = [p0, c0.m0, c0.m3, c0.m5, c4.m0, c5.m0, c6.m0, c7.m0, c4.m3, c5.m3, c6.m3, c7.m3, c4.m5, c5.m5, c6.m5, c7.m5];
      let s1 = [c4.m5, c5.m5, c6.m5, c7.m5, c4.m4, c5.m4, c6.m4, c7.m4, c4.m2, c5.m2, c6.m2, c7.m2, p12, c3.m0, c3.m3, c3.m5];
      let s2 = [c7.m5, c8.m5, c9.m5, c10.m5, c7.m4, c8.m4, c9.m4, c10.m4, c7.m2, c8.m2, c9.m2, c10.m2, c3.m5, c3.m4, c3.m2, p15];
      let s3 = [c0.m5, c0.m4, c0.m2, p3, c7.m0, c8.m0, c9.m0, c10.m0, c7.m3, c8.m3, c9.m3, c10.m3, c7.m5, c8.m5, c9.m5, c10.m5];

      let m4 = s0[15];

      let n0 = this.normal(s0[0], s0[4], s0[8], s0[12], s0[13], s0[14], s0[15]);
      if (abs2(n0) < this.epsilon) {
        n0 = this.normal(s0[0], s0[4], s0[8], s0[12], s0[11], s0[7], s0[3]);
        if (abs2(n0) < this.epsilon) n0 = this.normal(s0[3], s0[2], s0[1], s0[0], s0[13], s0[14], s0[15]);
      }

      let n1 = this.normal(s1[12], s1[13], s1[14], s1[15], s1[11], s1[7], s1[3]);
      if (abs2(n1) < this.epsilon) {
        n1 = this.normal(s1[12], s1[13], s1[14], s1[15], s1[2], s1[1], s1[0]);
        if (abs2(n1) < this.epsilon) n1 = this.normal(s1[0], s1[4], s1[8], s1[12], s1[11], s1[7], s1[3]);
      }

      let n2 = this.normal(s2[15], s2[11], s2[7], s2[3], s2[2], s2[1], s2[0]);
      if (abs2(n2) < this.epsilon) {
        n2 = this.normal(s2[15], s2[11], s2[7], s2[3], s2[4], s2[8], s2[12]);
        if (abs2(n2) < this.epsilon) n2 = this.normal(s2[12], s2[13], s2[14], s2[15], s2[2], s2[1], s2[0]);
      }

      let n3 = this.normal(s3[3], s3[2], s3[1], s3[0], s3[4], s3[8], s3[12]);
      if (abs2(n3) < this.epsilon) {
        n3 = this.normal(s3[3], s3[2], s3[1], s3[0], s3[13], s3[14], s3[15]);
        if (abs2(n3) < this.epsilon) n3 = this.normal(s3[15], s3[11], s3[7], s3[3], s3[4], s3[8], s3[12]);
      }

      let n4 = this.normal(s2[3], s2[2], s2[1], m4, s2[4], s2[8], s2[12]);

      let e = this.Epsilon;

      let m0 = [0.5 * (P0[0] + P1[0]), 0.5 * (P0[1] + P1[1]), 0.5 * (P0[2] + P1[2])];
      if (!flat0) {
        if ((flat0 = Straightness(p0, p[4], p[8], p12) < this.res2)) {
          let r = unit(this.differential(s1[0], s1[1], s1[2], s1[3]));
          m0 = [m0[0] - e * r[0], m0[1] - e * r[1], m0[2] - e * r[2]];
        } else m0 = s0[12];
      }

      let m1 = [0.5 * (P1[0] + P2[0]), 0.5 * (P1[1] + P2[1]), 0.5 * (P1[2] + P2[2])];
      if (!flat1) {
        if ((flat1 = Straightness(p12, p[13], p[14], p15) < this.res2)) {
          let r = unit(this.differential(s2[12], s2[8], s2[4], s2[0]));
          m1 = [m1[0] - e * r[0], m1[1] - e * r[1], m1[2] - e * r[2]];
        } else m1 = s1[15];
      }

      let m2 = [0.5 * (P2[0] + P3[0]), 0.5 * (P2[1] + P3[1]), 0.5 * (P2[2] + P3[2])];
      if (!flat2) {
        if ((flat2 = Straightness(p15, p[11], p[7], p3) < this.res2)) {
          let r = unit(this.differential(s3[15], s3[14], s3[13], s3[12]));
          m2 = [m2[0] - e * r[0], m2[1] - e * r[1], m2[2] - e * r[2]];
        } else m2 = s2[3];
      }

      let m3 = [0.5 * (P3[0] + P0[0]), 0.5 * (P3[1] + P0[1]), 0.5 * (P3[2] + P0[2])];
      if (!flat3) {
        if ((flat3 = Straightness(p0, p[1], p[2], p3) < this.res2)) {
          let r = unit(this.differential(s0[3], s0[7], s0[11], s0[15]));
          m3 = [m3[0] - e * r[0], m3[1] - e * r[1], m3[2] - e * r[2]];
        } else m3 = s3[0];
      }

      if (C0) {
        let c0 = Array(4);
        let c1 = Array(4);
        let c2 = Array(4);
        let c3 = Array(4);
        let c4 = Array(4);
        for (let i = 0; i < 4; ++i) {
          c0[i] = 0.5 * (C0[i] + C1[i]);
          c1[i] = 0.5 * (C1[i] + C2[i]);
          c2[i] = 0.5 * (C2[i] + C3[i]);
          c3[i] = 0.5 * (C3[i] + C0[i]);
          c4[i] = 0.5 * (c0[i] + c2[i]);
        }

        let i0 = this.data.Vertex(m0, n0, c0);
        let i1 = this.data.Vertex(m1, n1, c1);
        let i2 = this.data.Vertex(m2, n2, c2);
        let i3 = this.data.Vertex(m3, n3, c3);
        let i4 = this.data.Vertex(m4, n4, c4);

        this.Render(s0, I0, i0, i4, i3, P0, m0, m4, m3, flat0, false, false, flat3, C0, c0, c4, c3);
        this.Render(s1, i0, I1, i1, i4, m0, P1, m1, m4, flat0, flat1, false, false, c0, C1, c1, c4);
        this.Render(s2, i4, i1, I2, i2, m4, m1, P2, m2, false, flat1, flat2, false, c4, c1, C2, c2);
        this.Render(s3, i3, i4, i2, I3, m3, m4, m2, P3, false, false, flat2, flat3, c3, c4, c2, C3);
      } else {
        let i0 = this.vertex(m0, n0);
        let i1 = this.vertex(m1, n1);
        let i2 = this.vertex(m2, n2);
        let i3 = this.vertex(m3, n3);
        let i4 = this.vertex(m4, n4);

        this.Render(s0, I0, i0, i4, i3, P0, m0, m4, m3, flat0, false, false, flat3);
        this.Render(s1, i0, I1, i1, i4, m0, P1, m1, m4, flat0, flat1, false, false);
        this.Render(s2, i4, i1, I2, i2, m4, m1, P2, m2, false, flat1, flat2, false);
        this.Render(s3, i3, i4, i2, I3, m3, m4, m2, P3, false, false, flat2, flat3);
      }
    }
  }

  process3(p) {
    if (wireframe == 1) {
      this.curve(p, 0, 1, 3, 6);
      this.curve(p, 6, 7, 8, 9);
      this.curve(p, 9, 5, 2, 0);
      return;
    }

    let p0 = p[0];
    let p6 = p[6];
    let p9 = p[9];

    let n0 = this.normal(p9, p[5], p[2], p0, p[1], p[3], p6);
    let n1 = this.normal(p0, p[1], p[3], p6, p[7], p[8], p9);
    let n2 = this.normal(p6, p[7], p[8], p9, p[5], p[2], p0);

    if (this.color) {
      let c0 = this.color[0];
      let c1 = this.color[1];
      let c2 = this.color[2];

      let i0 = this.data.Vertex(p0, n0, c0);
      let i1 = this.data.Vertex(p6, n1, c1);
      let i2 = this.data.Vertex(p9, n2, c2);

      this.Render3(p, i0, i1, i2, p0, p6, p9, false, false, false, c0, c1, c2);
    } else {
      let i0 = this.vertex(p0, n0);
      let i1 = this.vertex(p6, n1);
      let i2 = this.vertex(p9, n2);

      this.Render3(p, i0, i1, i2, p0, p6, p9, false, false, false);
    }
    if (this.data.indices.length > 0) this.append();
  }

  Render3(p, I0, I1, I2, P0, P1, P2, flat0, flat1, flat2, C0 = null, C1 = null, C2 = null) {
    if (this.Distance3(p) < this.res2) {
      if (!this.offscreen([P0, P1, P2])) {
        if (wireframe == 0) {
          this.data.indices.push(I0);
          this.data.indices.push(I1);
          this.data.indices.push(I2);
        } else {
          this.data.indices.push(I0);
          this.data.indices.push(I1);
          this.data.indices.push(I1);
          this.data.indices.push(I2);
          this.data.indices.push(I2);
          this.data.indices.push(I0);
        }
      }
    } else {
      if (this.offscreen(p)) return;

      // Subdivide triangle
      let l003 = p[0];
      let p102 = p[1];
      let p012 = p[2];
      let p201 = p[3];
      let p111 = p[4];
      let p021 = p[5];
      let r300 = p[6];
      let p210 = p[7];
      let p120 = p[8];
      let u030 = p[9];

      let u021 = [0.5 * (u030[0] + p021[0]), 0.5 * (u030[1] + p021[1]), 0.5 * (u030[2] + p021[2])];
      let u120 = [0.5 * (u030[0] + p120[0]), 0.5 * (u030[1] + p120[1]), 0.5 * (u030[2] + p120[2])];

      let p033 = [0.5 * (p021[0] + p012[0]), 0.5 * (p021[1] + p012[1]), 0.5 * (p021[2] + p012[2])];
      let p231 = [0.5 * (p120[0] + p111[0]), 0.5 * (p120[1] + p111[1]), 0.5 * (p120[2] + p111[2])];
      let p330 = [0.5 * (p120[0] + p210[0]), 0.5 * (p120[1] + p210[1]), 0.5 * (p120[2] + p210[2])];

      let p123 = [0.5 * (p012[0] + p111[0]), 0.5 * (p012[1] + p111[1]), 0.5 * (p012[2] + p111[2])];

      let l012 = [0.5 * (p012[0] + l003[0]), 0.5 * (p012[1] + l003[1]), 0.5 * (p012[2] + l003[2])];
      let p312 = [0.5 * (p111[0] + p201[0]), 0.5 * (p111[1] + p201[1]), 0.5 * (p111[2] + p201[2])];
      let r210 = [0.5 * (p210[0] + r300[0]), 0.5 * (p210[1] + r300[1]), 0.5 * (p210[2] + r300[2])];

      let l102 = [0.5 * (l003[0] + p102[0]), 0.5 * (l003[1] + p102[1]), 0.5 * (l003[2] + p102[2])];
      let p303 = [0.5 * (p102[0] + p201[0]), 0.5 * (p102[1] + p201[1]), 0.5 * (p102[2] + p201[2])];
      let r201 = [0.5 * (p201[0] + r300[0]), 0.5 * (p201[1] + r300[1]), 0.5 * (p201[2] + r300[2])];

      let u012 = [0.5 * (u021[0] + p033[0]), 0.5 * (u021[1] + p033[1]), 0.5 * (u021[2] + p033[2])];
      let u210 = [0.5 * (u120[0] + p330[0]), 0.5 * (u120[1] + p330[1]), 0.5 * (u120[2] + p330[2])];
      let l021 = [0.5 * (p033[0] + l012[0]), 0.5 * (p033[1] + l012[1]), 0.5 * (p033[2] + l012[2])];
      let p4xx = [0.5 * p231[0] + 0.25 * (p111[0] + p102[0]), 0.5 * p231[1] + 0.25 * (p111[1] + p102[1]), 0.5 * p231[2] + 0.25 * (p111[2] + p102[2])];
      let r120 = [0.5 * (p330[0] + r210[0]), 0.5 * (p330[1] + r210[1]), 0.5 * (p330[2] + r210[2])];
      let px4x = [0.5 * p123[0] + 0.25 * (p111[0] + p210[0]), 0.5 * p123[1] + 0.25 * (p111[1] + p210[1]), 0.5 * p123[2] + 0.25 * (p111[2] + p210[2])];
      let pxx4 = [0.25 * (p021[0] + p111[0]) + 0.5 * p312[0], 0.25 * (p021[1] + p111[1]) + 0.5 * p312[1], 0.25 * (p021[2] + p111[2]) + 0.5 * p312[2]];
      let l201 = [0.5 * (l102[0] + p303[0]), 0.5 * (l102[1] + p303[1]), 0.5 * (l102[2] + p303[2])];
      let r102 = [0.5 * (p303[0] + r201[0]), 0.5 * (p303[1] + r201[1]), 0.5 * (p303[2] + r201[2])];

      let l210 = [0.5 * (px4x[0] + l201[0]), 0.5 * (px4x[1] + l201[1]), 0.5 * (px4x[2] + l201[2])];
      let r012 = [0.5 * (px4x[0] + r102[0]), 0.5 * (px4x[1] + r102[1]), 0.5 * (px4x[2] + r102[2])];
      let l300 = [0.5 * (l201[0] + r102[0]), 0.5 * (l201[1] + r102[1]), 0.5 * (l201[2] + r102[2])];

      let r021 = [0.5 * (pxx4[0] + r120[0]), 0.5 * (pxx4[1] + r120[1]), 0.5 * (pxx4[2] + r120[2])];
      let u201 = [0.5 * (u210[0] + pxx4[0]), 0.5 * (u210[1] + pxx4[1]), 0.5 * (u210[2] + pxx4[2])];
      let r030 = [0.5 * (u210[0] + r120[0]), 0.5 * (u210[1] + r120[1]), 0.5 * (u210[2] + r120[2])];

      let u102 = [0.5 * (u012[0] + p4xx[0]), 0.5 * (u012[1] + p4xx[1]), 0.5 * (u012[2] + p4xx[2])];
      let l120 = [0.5 * (l021[0] + p4xx[0]), 0.5 * (l021[1] + p4xx[1]), 0.5 * (l021[2] + p4xx[2])];
      let l030 = [0.5 * (u012[0] + l021[0]), 0.5 * (u012[1] + l021[1]), 0.5 * (u012[2] + l021[2])];

      let l111 = [0.5 * (p123[0] + l102[0]), 0.5 * (p123[1] + l102[1]), 0.5 * (p123[2] + l102[2])];
      let r111 = [0.5 * (p312[0] + r210[0]), 0.5 * (p312[1] + r210[1]), 0.5 * (p312[2] + r210[2])];
      let u111 = [0.5 * (u021[0] + p231[0]), 0.5 * (u021[1] + p231[1]), 0.5 * (u021[2] + p231[2])];
      let c111 = [
        0.25 * (p033[0] + p330[0] + p303[0] + p111[0]),
        0.25 * (p033[1] + p330[1] + p303[1] + p111[1]),
        0.25 * (p033[2] + p330[2] + p303[2] + p111[2]),
      ];

      let l = [l003, l102, l012, l201, l111, l021, l300, l210, l120, l030];
      let r = [l300, r102, r012, r201, r111, r021, r300, r210, r120, r030];
      let u = [l030, u102, u012, u201, u111, u021, r030, u210, u120, u030];
      let c = [r030, u201, r021, u102, c111, r012, l030, l120, l210, l300];

      let n0 = this.normal(l300, r012, r021, r030, u201, u102, l030);
      let n1 = this.normal(r030, u201, u102, l030, l120, l210, l300);
      let n2 = this.normal(l030, l120, l210, l300, r012, r021, r030);

      let e = this.Epsilon;

      let m0 = [0.5 * (P1[0] + P2[0]), 0.5 * (P1[1] + P2[1]), 0.5 * (P1[2] + P2[2])];
      if (!flat0) {
        if ((flat0 = Straightness(r300, p210, p120, u030) < this.res2)) {
          let r = unit(this.sumdifferential(c[0], c[2], c[5], c[9], c[1], c[3], c[6]));
          m0 = [m0[0] - e * r[0], m0[1] - e * r[1], m0[2] - e * r[2]];
        } else m0 = r030;
      }

      let m1 = [0.5 * (P2[0] + P0[0]), 0.5 * (P2[1] + P0[1]), 0.5 * (P2[2] + P0[2])];
      if (!flat1) {
        if ((flat1 = Straightness(l003, p012, p021, u030) < this.res2)) {
          let r = unit(this.sumdifferential(c[6], c[3], c[1], c[0], c[7], c[8], c[9]));
          m1 = [m1[0] - e * r[0], m1[1] - e * r[1], m1[2] - e * r[2]];
        } else m1 = l030;
      }

      let m2 = [0.5 * (P0[0] + P1[0]), 0.5 * (P0[1] + P1[1]), 0.5 * (P0[2] + P1[2])];
      if (!flat2) {
        if ((flat2 = Straightness(l003, p102, p201, r300) < this.res2)) {
          let r = unit(this.sumdifferential(c[9], c[8], c[7], c[6], c[5], c[2], c[0]));
          m2 = [m2[0] - e * r[0], m2[1] - e * r[1], m2[2] - e * r[2]];
        } else m2 = l300;
      }

      if (C0) {
        let c0 = Array(4);
        let c1 = Array(4);
        let c2 = Array(4);
        for (let i = 0; i < 4; ++i) {
          c0[i] = 0.5 * (C1[i] + C2[i]);
          c1[i] = 0.5 * (C2[i] + C0[i]);
          c2[i] = 0.5 * (C0[i] + C1[i]);
        }

        let i0 = this.data.Vertex(m0, n0, c0);
        let i1 = this.data.Vertex(m1, n1, c1);
        let i2 = this.data.Vertex(m2, n2, c2);

        this.Render3(l, I0, i2, i1, P0, m2, m1, false, flat1, flat2, C0, c2, c1);
        this.Render3(r, i2, I1, i0, m2, P1, m0, flat0, false, flat2, c2, C1, c0);
        this.Render3(u, i1, i0, I2, m1, m0, P2, flat0, flat1, false, c1, c0, C2);
        this.Render3(c, i0, i1, i2, m0, m1, m2, false, false, false, c0, c1, c2);
      } else {
        let i0 = this.vertex(m0, n0);
        let i1 = this.vertex(m1, n1);
        let i2 = this.vertex(m2, n2);

        this.Render3(l, I0, i2, i1, P0, m2, m1, false, flat1, flat2);
        this.Render3(r, i2, I1, i0, m2, P1, m0, flat0, false, flat2);
        this.Render3(u, i1, i0, I2, m1, m0, P2, flat0, flat1, false);
        this.Render3(c, i0, i1, i2, m0, m1, m2, false, false, false);
      }
    }
  }

  Distance(p) {
    let p0 = p[0];
    let p3 = p[3];
    let p12 = p[12];
    let p15 = p[15];

    let h = Flatness(p0, p12, p3, p15);
    h = max(h, Straightness(p0, p[4], p[8], p12));
    h = max(h, Straightness(p[1], p[5], p[9], p[13]));
    h = max(h, Straightness(p3, p[7], p[11], p15));
    h = max(h, Straightness(p[2], p[6], p[10], p[14]));

    let v = Flatness(p0, p3, p12, p15);
    v = max(v, Straightness(p0, p[1], p[2], p3));
    v = max(v, Straightness(p[4], p[5], p[6], p[7]));
    v = max(v, Straightness(p[8], p[9], p[10], p[11]));
    v = max(v, Straightness(p12, p[13], p[14], p15));

    return [h, v];
  }

  Distance3(p) {
    let p0 = p[0];
    let p4 = p[4];
    let p6 = p[6];
    let p9 = p[9];

    let d = abs2([
      (p0[0] + p6[0] + p9[0]) * third - p4[0],
      (p0[1] + p6[1] + p9[1]) * third - p4[1],
      (p0[2] + p6[2] + p9[2]) * third - p4[2],
    ]);

    d = max(d, Straightness(p0, p[1], p[3], p6));
    d = max(d, Straightness(p0, p[2], p[5], p9));
    return max(d, Straightness(p6, p[7], p[8], p9));
  }

  differential(p0, p1, p2, p3) {
    let p: ReadonlyVec3 = [3 * (p1[0] - p0[0]), 3 * (p1[1] - p0[1]), 3 * (p1[2] - p0[2])];
    if (abs2(p) > this.epsilon) return p;

    p = bezierPP(p0, p1, p2);
    if (abs2(p) > this.epsilon) return p;

    return bezierPPP(p0, p1, p2, p3);
  }

  sumdifferential(p0, p1, p2, p3, p4, p5, p6): ReadonlyVec3 {
    let d0 = this.differential(p0, p1, p2, p3);
    let d1 = this.differential(p0, p4, p5, p6);
    return [d0[0] + d1[0], d0[1] + d1[1], d0[2] + d1[2]];
  }

  normal(left3, left2, left1, middle, right1, right2, right3) {
    let ux = 3 * (right1[0] - middle[0]);
    let uy = 3 * (right1[1] - middle[1]);
    let uz = 3 * (right1[2] - middle[2]);
    let vx = 3 * (left1[0] - middle[0]);
    let vy = 3 * (left1[1] - middle[1]);
    let vz = 3 * (left1[2] - middle[2]);

    let n: ReadonlyVec3 = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    if (abs2(n) > this.epsilon) return n;

    let lp: ReadonlyVec3 = [vx, vy, vz];
    let rp: ReadonlyVec3 = [ux, uy, uz];

    let lpp = bezierPP(middle, left1, left2);
    let rpp = bezierPP(middle, right1, right2);

    let a = cross(rpp, lp);
    let b = cross(rp, lpp);
    n = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    if (abs2(n) > this.epsilon) return n;

    let lppp = bezierPPP(middle, left1, left2, left3);
    let rppp = bezierPPP(middle, right1, right2, right3);

    a = cross(rp, lppp);
    b = cross(rppp, lp);
    let c = cross(rpp, lpp);

    n = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
    if (abs2(n) > this.epsilon) return n;

    a = cross(rppp, lpp);
    b = cross(rpp, lppp);

    n = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    if (abs2(n) > this.epsilon) return n;

    return cross(rppp, lppp);
  }
}

// ---------------------------------------------------------------------------
// BezierCurve
// ---------------------------------------------------------------------------
export class BezierCurve extends Geometry {
  constructor(controlpoints, CenterIndex, MaterialIndex, Min = null, Max = null, transform = animatedGeometry()) {
    super();
    this.controlpoints = controlpoints;
    this.CenterIndex = CenterIndex;
    this.MaterialIndex = MaterialIndex;

    this.transform = transform;
    if (transform == null) [this.Min, this.Max] = this.Bounds(controlpoints, 0);
  }

  Bounds(p, fuzz) {
    let b = Array(3);
    let B = Array(3);
    let n = p.length;
    let x = Array(n);
    for (let i = 0; i < 3; ++i) {
      for (let j = 0; j < n; ++j) x[j] = p[j][i];
      let m, M;
      m = M = x[0];
      if (n == 4) {
        m = min(m, x[3]);
        M = max(M, x[3]);
        let a = derivative(x[0], x[1], x[2], x[3]);
        let q = new quadraticroots(a[0], a[1], a[2]);
        if (q.roots != 0 && goodroot(q.t1)) {
          let v = bezier(x[0], x[1], x[2], x[3], q.t1);
          m = min(m, v);
          M = max(M, v);
        }
        if (q.roots == 2 && goodroot(q.t2)) {
          let v = bezier(x[0], x[1], x[2], x[3], q.t2);
          m = min(m, v);
          M = max(M, v);
        }
      } else {
        let v = x[1];
        m = min(m, v);
        M = max(M, v);
      }
      b[i] = m;
      B[i] = M;
    }
    return [[b[0], b[1], b[2]], [B[0], B[1], B[2]]];
  }

  setMaterialIndex() {
    this.setMaterial(material1Data, drawMaterial1);
  }

  processLine(p) {
    let p0 = p[0];
    let p1 = p[1];
    if (!this.offscreen([p0, p1])) {
      let n = [0, 0, 1];
      this.data.indices.push(this.data.vertex(p0, n));
      this.data.indices.push(this.data.vertex(p1, n));
      this.append();
    }
  }

  process(p) {
    if (p.length == 2) return this.processLine(p);

    let p0 = p[0];
    let p1 = p[1];
    let p2 = p[2];
    let p3 = p[3];

    let n0 = this.normal(bezierP(p0, p1), bezierPP(p0, p1, p2));
    let n1 = this.normal(bezierP(p2, p3), bezierPP(p3, p2, p1));

    let i0 = this.data.vertex(p0, n0);
    let i3 = this.data.vertex(p3, n1);

    this.Render(p, i0, i3);
    if (this.data.indices.length > 0) this.append();
  }

  append() {
    material1Data.append(this.data);
  }

  notRendered() {
    material1Data.rendered = false;
  }

  Render(p, I0, I1) {
    let p0 = p[0];
    let p1 = p[1];
    let p2 = p[2];
    let p3 = p[3];

    if (Straightness(p0, p1, p2, p3) < this.res2) {
      if (!this.offscreen([p0, p3])) {
        this.data.indices.push(I0);
        this.data.indices.push(I1);
      }
    } else {
      if (this.offscreen(p)) return;

      let m0 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])];
      let m1 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])];
      let m2 = [0.5 * (p2[0] + p3[0]), 0.5 * (p2[1] + p3[1]), 0.5 * (p2[2] + p3[2])];
      let m3 = [0.5 * (m0[0] + m1[0]), 0.5 * (m0[1] + m1[1]), 0.5 * (m0[2] + m1[2])];
      let m4 = [0.5 * (m1[0] + m2[0]), 0.5 * (m1[1] + m2[1]), 0.5 * (m1[2] + m2[2])];
      let m5 = [0.5 * (m3[0] + m4[0]), 0.5 * (m3[1] + m4[1]), 0.5 * (m3[2] + m4[2])];

      let s0 = [p0, m0, m3, m5];
      let s1 = [m5, m4, m2, p3];

      let n0 = this.normal(bezierPh(p0, p1, p2, p3), bezierPPh(p0, p1, p2, p3));
      let i0 = this.data.vertex(m5, n0);

      this.Render(s0, I0, i0);
      this.Render(s1, i0, I1);
    }
  }

  normal(bP, bPP) {
    let bPbP = dot(bP, bP);
    let bPbPP = dot(bP, bPP);
    return [
      bPbP * bPP[0] - bPbPP * bP[0],
      bPbP * bPP[1] - bPbPP * bP[1],
      bPbP * bPP[2] - bPbPP * bP[2],
    ];
  }
}

// ---------------------------------------------------------------------------
// Pixel
// ---------------------------------------------------------------------------
export class Pixel extends Geometry {
  constructor(private controlpoint, private width, protected MaterialIndex, transform = animatedGeometry()) {
    super();
    this.CenterIndex = 0;
    let h = 0.5 * width / pixelsPerBp();
    this.Min = [controlpoint[0] - h, controlpoint[1] - h, controlpoint[2] - h];
    this.Max = [controlpoint[0] + h, controlpoint[1] + h, controlpoint[2] + h];
    this.transform = transform;
    this.controlpoints = [controlpoint];
  }

  setMaterialIndex() {
    this.setMaterial(material0Data, drawMaterial0);
  }

  Bounds(p, fuzz) {
    let h = 0.5 * this.width / pixelsPerBp();
    let v = p[0];
    return [[v[0] - h, v[1] - h, v[2] - h], [v[0] + h, v[1] + h, v[2] + h]];
  }

  process(p) {
    this.data.indices.push(this.data.vertex0(p[0], this.width));
    this.append();
  }

  append() {
    material0Data.append(this.data);
  }

  notRendered() {
    material0Data.rendered = false;
  }
}

// ---------------------------------------------------------------------------
// Triangles
// ---------------------------------------------------------------------------
export class Triangles extends Geometry {
  private readonly Normals: any;
  private readonly Colors: any;
  private readonly Indices: any;
  private transparent: boolean = false;

  constructor(protected CenterIndex, protected MaterialIndex, transform = animatedGeometry()) {
    super();
    const wany = window as any;
    this.controlpoints = [...wany.Positions];
    this.Normals = [...wany.Normals];
    this.Colors = [...wany.Colors];
    this.Indices = [...wany.Indices];
    this.transparent = Materials[this.MaterialIndex].diffuse[3] < 1;

    this.transform = transform;
    if (transform == null) {
      let norm2 = L2norm2(this.controlpoints);
      this.epsilon = norm2 * Number.EPSILON;
      let fuzz = Math.sqrt(1000 * Number.EPSILON * norm2);
      [this.Min, this.Max] = this.Bounds(this.controlpoints, fuzz);
    }
  }

  Bound(p, m, fuzz) {
    let b = Array(3);
    let n = p.length;
    let x = Array(n);
    for (let i = 0; i < 3; ++i) {
      for (let j = 0; j < n; ++j) x[j] = p[j][i];
      b[i] = boundPoints(x, m);
    }
    return [b[0], b[1], b[2]];
  }

  Bounds(p, fuzz) {
    return [this.Bound(p, min, fuzz), this.Bound(p, max, fuzz)];
  }

  setMaterialIndex() {
    if (this.transparent) this.setMaterial(transparentData, drawTransparent);
    else this.setMaterial(triangleData, drawTriangle);
  }

  process(p) {
    this.data.vertices.length = 6 * p.length;
    materialIndex = this.Colors.length > 0 ? -1 - materialIndex : 1 + materialIndex;

    for (let i = 0, n = this.Indices.length; i < n; ++i) {
      let index = this.Indices[i];
      let PI = index[0];
      let P0 = p[PI[0]];
      let P1 = p[PI[1]];
      let P2 = p[PI[2]];
      let onscreen = !this.offscreen([P0, P1, P2]);
      let NI = index.length > 1 ? index[1] : PI;
      if (!NI || NI.length == 0) NI = PI;
      if (this.Colors.length > 0) {
        let CI = index.length > 2 ? index[2] : PI;
        if (!CI || CI.length == 0) CI = PI;
        let C0 = this.Colors[CI[0]];
        let C1 = this.Colors[CI[1]];
        let C2 = this.Colors[CI[2]];
        this.transparent = this.transparent || C0[3] + C1[3] + C2[3] < 3;
        if (wireframe == 0) {
          this.data.iVertex(PI[0], P0, this.Normals[NI[0]], onscreen, C0);
          this.data.iVertex(PI[1], P1, this.Normals[NI[1]], onscreen, C1);
          this.data.iVertex(PI[2], P2, this.Normals[NI[2]], onscreen, C2);
        } else {
          this.data.iVertex(PI[0], P0, this.Normals[NI[0]], onscreen, C0);
          this.data.iVertex(PI[1], P1, this.Normals[NI[1]], onscreen, C1);
          this.data.iVertex(PI[1], P1, this.Normals[NI[1]], onscreen, C1);
          this.data.iVertex(PI[2], P2, this.Normals[NI[2]], onscreen, C2);
          this.data.iVertex(PI[2], P2, this.Normals[NI[2]], onscreen, C2);
          this.data.iVertex(PI[0], P0, this.Normals[NI[0]], onscreen, C0);
        }
      } else {
        if (wireframe == 0) {
          this.data.iVertex(PI[0], P0, this.Normals[NI[0]], onscreen);
          this.data.iVertex(PI[1], P1, this.Normals[NI[1]], onscreen);
          this.data.iVertex(PI[2], P2, this.Normals[NI[2]], onscreen);
        } else {
          this.data.iVertex(PI[0], P0, this.Normals[NI[0]], onscreen);
          this.data.iVertex(PI[1], P1, this.Normals[NI[1]], onscreen);
          this.data.iVertex(PI[1], P1, this.Normals[NI[1]], onscreen);
          this.data.iVertex(PI[2], P2, this.Normals[NI[2]], onscreen);
          this.data.iVertex(PI[2], P2, this.Normals[NI[2]], onscreen);
          this.data.iVertex(PI[0], P0, this.Normals[NI[0]], onscreen);
        }
      }
    }
    this.data.nvertices = p.length;
    if (this.data.indices.length > 0) this.append();
  }

  append() {
    if (this.transparent) transparentData.append(this.data);
    else triangleData.append(this.data);
  }

  notRendered() {
    if (this.transparent) transparentData.rendered = false;
    else triangleData.rendered = false;
  }
}

