
// AsyGL -- camera state, view/projection math

import { mat3, mat4 } from "gl-matrix";
import type { ReadonlyVec3 } from "gl-matrix";
import { W } from "./types";
import { dot, unit, cross, pi, min, max, pixelsPerBp } from "./math";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
export const radians = pi / 180.0;

// Relative tolerance (working precision) for the pixel bounds fixed-point
// iteration: the result feeds comparisons of independently computed
// O(scene-size) quantities.
export const fitTolerance = Math.sqrt(Number.EPSILON);

// ---------------------------------------------------------------------------
// Camera state
// ---------------------------------------------------------------------------
export let Zoom;
export let lastZoom;
export let xshift;
export let yshift;

export let maxViewportWidth;
export let maxViewportHeight;

export let H; // maximum camera view half-height

export let rotMat = mat4.create();
export let projMat = mat4.create(); // projection matrix
export let viewMat = mat4.create(); // view matrix

export let projViewMat = mat4.create(); // projection view matrix
export let normMat = mat3.create();
export let viewMat3 = mat3.create(); // 3x3 view matrix
export let cjMatInv = mat4.create();
export let Temp = mat4.create();

export let center = { x: 0, y: 0, z: 0 };
export let size2;
export let ArcballFactor;
export let shift = {
  x: 0,
  y: 0,
};

export let viewParam = {
  xmin: 0,
  xmax: 0,
  ymin: 0,
  ymax: 0,
  zmin: 0,
  zmax: 0,
};

export let remesh = true;
export let wireframe = 0;

export let halfCanvasWidth;
export let halfCanvasHeight;

// Setters for cross-module state mutation (ES module imports are read-only)
export function setSize2(v: number) { size2 = v; }
export function setHalfCanvasWidth(v: number) { halfCanvasWidth = v; }
export function setHalfCanvasHeight(v: number) { halfCanvasHeight = v; }
export function setArcballFactor(v: number) { ArcballFactor = v; }
export function setZoomValue(v: number) { Zoom = v; }
export function setWireframe(v: number) { wireframe = v; }
export function setRemesh(v: boolean) { remesh = v; }

// ---------------------------------------------------------------------------
// Scene bounds state
// ---------------------------------------------------------------------------
export let pixelList: any[] = [];
export let inflatedMin = null,
  inflatedMax = null;
export let perspectiveR = 0;
export let fitWidth = 0,
  fitHeight = 0;

// ---------------------------------------------------------------------------
// DOM/window helpers for Asymptote interop
// ---------------------------------------------------------------------------
// The Asymptote web app hooks live on the top or parent window. Touching a
// property of a cross-origin frame throws, and these hooks are optional: an
// unreachable window just means there is no host page to talk to, which is
// also what an unhooked page looks like.

export function getAsyWebApplication(): any | null {
  try {
    return (window.top as any).asyWebApplication;
  } catch {
    return null;
  }
}

export function setAsyWebApplication(asyWebApp) {
  try {
    (window.top as any).asyWebApplication = asyWebApp;
  } catch {
    // Cross-origin: nowhere to publish.
  }
}

export function getAsyProjection(): boolean | null {
  try {
    return (window.parent as any).asyProjection;
  } catch {
    return null;
  }
}

export function setAsyProjection(value: boolean) {
  try {
    (window.parent as any).asyProjection = value;
  } catch {
    // Cross-origin: nowhere to record.
  }
}

// ---------------------------------------------------------------------------
// Camera / view math
// ---------------------------------------------------------------------------
export function COBTarget(out, mat) {
  mat4.fromTranslation(Temp, [center.x, center.y, center.z]);
  mat4.invert(cjMatInv, Temp);
  mat4.multiply(out, mat, cjMatInv);
  mat4.multiply(out, Temp, out);
}

export function normMouse(v): ReadonlyVec3 {
  let v0 = v[0];
  let v1 = v[1];
  let norm = Math.hypot(v0, v1);
  if (norm > 1) {
    const denom = 1 / norm;
    v0 *= denom;
    v1 *= denom;
  }
  return [v0, v1, Math.sqrt(max(1 - v1 * v1 - v0 * v0, 0))];
}

export interface arcballResult {
  angle: number;
  axis: ReadonlyVec3;
}

export function arcball(oldmouse, newmouse): arcballResult {
  const oldMouse = normMouse(oldmouse);
  const newMouse = normMouse(newmouse);
  const Dot = dot(oldMouse, newMouse);
  const angle = Dot > 1 ? 0 : Dot < -1 ? pi : Math.acos(Dot);
  return { angle: angle, axis: unit(cross(oldMouse, newMouse)) };
}

export function updateViewMatrix() {
  COBTarget(viewMat, rotMat);
  mat4.translate(viewMat, viewMat, [center.x, center.y, 0]);
  mat3.fromMat4(viewMat3, viewMat);
  mat3.invert(normMat, viewMat3);
  mat4.multiply(projViewMat, projMat, viewMat);
}

export function Camera() {
  let vCamera = Array(3);
  let vUp = Array(3);
  let vTarget = Array(3);

  let cx = center.x;
  let cy = center.y;
  let cz = 0.5 * (viewParam.zmin + viewParam.zmax);

  let shift = [0.0, 0.0, 0.0, 0.0];
  for (let i = 0; i < 3; ++i) {
    let sumCamera = 0.0,
      sumTarget = 0.0,
      sumUp = 0.0;
    let i4 = 4 * i;
    shift[3] = W.Transform[i4 + 2] * cz;
    for (let j = 0; j < 4; ++j) {
      let j4 = 4 * j;
      let R0 = rotMat[j4];
      let R1 = rotMat[j4 + 1];
      let R2 = rotMat[j4 + 2];
      let R3 = rotMat[j4 + 3];
      let T4ij = W.Transform[i4 + j] + shift[j];
      sumCamera += T4ij * (R3 - cx * R0 - cy * R1 - cz * R2);
      sumUp += T4ij * R1;
      sumTarget += T4ij * (R3 - cx * R0 - cy * R1);
    }
    vCamera[i] = sumCamera;
    vUp[i] = sumUp;
    vTarget[i] = sumTarget;
  }
  return [vCamera, vUp, vTarget];
}

export function projection() {
  let camera, up, target;
  [camera, up, target] = Camera();

  let projection = W.orthographic ? "  orthographic(" : "  perspective(";
  let indent = "".padStart(projection.length);

  let currentprojection =
    "currentprojection=" +
    "\n" +
    projection +
    "camera=(" +
    camera +
    "),\n" +
    indent +
    "up=(" +
    up +
    "),\n" +
    indent +
    "target=(" +
    target +
    "),\n" +
    indent +
    "zoom=" +
    (Zoom * W.initialZoom) / W.zoom0;

  if (!W.orthographic)
    currentprojection +=
      "," +
      "\n" +
      indent +
      "angle=" +
      ((2.0 * Math.atan(Math.tan(0.5 * W.angleOfView) / Zoom)) / radians);

  if (xshift != 0 || yshift != 0)
    currentprojection +=
      "," +
      "\n" +
      indent +
      "viewportshift=(" +
      xshift +
      "," +
      yshift +
      ")";

  if (!W.orthographic)
    currentprojection += "," + "\n" + indent + "autoadjust=false";

  currentprojection += ");" + "\n";

  setAsyProjection(true);
  return currentprojection;
}

// ---------------------------------------------------------------------------
// Viewport / projection setup
// ---------------------------------------------------------------------------
export function setDimensions(width, height, X, Y) {
  let Aspect = width / height;
  xshift = (X / width + W.viewportShift[0]) * Zoom;
  yshift = (Y / height + W.viewportShift[1]) * Zoom;
  let Zoominv = 1 / Zoom;
  if (fitWidth != width || fitHeight != height) {
    if (W.orthographic) {
      inflatedMin = [W.minBound[0], W.minBound[1]];
      inflatedMax = [W.maxBound[0], W.maxBound[1]];
      inflatePixelBounds(inflatedMin, inflatedMax, width, height);
      fitWidth = width;
      fitHeight = height;
    } else if (H != null) {
      let r = H;
      if (pixelList.length) {
        let near = -W.maxBound[2];
        let z0 = W.zoom0;
        for (const q of pixelList) {
          let d = -q.z;
          if (d > 0) {
            if (height - 2 * q.n > 0)
              r = Math.max(r, (z0 * Math.abs(q.y) * near * height) / (d * (height - 2 * q.n)));
            if (width - 2 * q.n > 0)
              r = Math.max(
                r,
                (z0 * Math.abs(q.x) * near * width) / (Aspect * d * (width - 2 * q.n))
              );
          }
        }
      }
      perspectiveR = r;
      fitWidth = width;
      fitHeight = height;
    }
  }
  if (W.orthographic) {
    let minB = inflatedMin,
      maxB = inflatedMax;
    let xsize = maxB[0] - minB[0];
    let ysize = maxB[1] - minB[1];
    if (xsize < ysize * Aspect) {
      let r = 0.5 * ysize * Aspect * Zoominv;
      let X0 = 2 * r * xshift;
      let Y0 = ysize * Zoominv * yshift;
      viewParam.xmin = -r - X0;
      viewParam.xmax = r - X0;
      viewParam.ymin = minB[1] * Zoominv - Y0;
      viewParam.ymax = maxB[1] * Zoominv - Y0;
    } else {
      let r = 0.5 * xsize * Zoominv / Aspect;
      let X0 = xsize * Zoominv * xshift;
      let Y0 = 2 * r * yshift;
      viewParam.xmin = minB[0] * Zoominv - X0;
      viewParam.xmax = maxB[0] * Zoominv - X0;
      viewParam.ymin = -r - Y0;
      viewParam.ymax = r - Y0;
    }
  } else {
    let r = perspectiveR * Zoominv;
    let rAspect = r * Aspect;
    let X0 = 2 * rAspect * xshift;
    let Y0 = 2 * r * yshift;
    viewParam.xmin = -rAspect - X0;
    viewParam.xmax = rAspect - X0;
    viewParam.ymin = -r - Y0;
    viewParam.ymax = r - Y0;
  }
}

export function setProjection() {
  setDimensions(W.canvasWidth, W.canvasHeight, shift.x, shift.y);
  let f = W.orthographic ? mat4.ortho : mat4.frustum;
  f(
    projMat,
    viewParam.xmin,
    viewParam.xmax,
    viewParam.ymin,
    viewParam.ymax,
    -viewParam.zmax,
    -viewParam.zmin
  );
  updateViewMatrix();

  getAsyWebApplication()?.setProjection(projection());
}

export function showCamera() {
  if (!getAsyWebApplication())
    prompt(
      "Ctrl+c Enter to copy currentprojection to clipboard; then append to asy file:",
      projection()
    );
}

// A zoom that is not positive and finite defaults to 1, mirroring the
// Zoom0 rule in AsyRender::copyRenderArgs (renderBase.cc), which
// additionally rejects subnormals via FP_NORMAL.
function saneZoom(z: number) {
  return Number.isFinite(z) && z > 0 ? z : 1;
}

export function initProjection() {
  H = -Math.tan(0.5 * W.angleOfView) * W.maxBound[2];

  center.x = center.y = 0;
  center.z = 0.5 * (W.minBound[2] + W.maxBound[2]);
  lastZoom = Zoom = saneZoom(W.zoom0);

  viewParam.zmin = W.minBound[2];
  viewParam.zmax = W.maxBound[2];

  shift.x = shift.y = 0;
}

export function setsize(w, h) {
  if (w > maxViewportWidth) w = maxViewportWidth;

  if (h > maxViewportHeight) h = maxViewportHeight;

  shift.x *= w / W.canvasWidth;
  shift.y *= h / W.canvasHeight;

  W.canvasWidth = w;
  W.canvasHeight = h;
  setCanvas();
  // The engine viewport is set by the orchestrator (renderer.setViewport())
  // at the top of every drawScene, which covers this point.

  setProjection();
  remesh = true;
}

export function resize() {
  W.zoom0 = W.initialZoom;

  if (getAsyWebApplication()?.getProjection() === "") {
    setAsyProjection(false);
  }

  // An embedded frame's viewport *is* the box it was handed, so the canvas has to
  // fill it exactly: any shortfall shows through to whatever lies beneath. A
  // standalone page gets an even white border instead, applied as a margin below,
  // which is why the inset is counted on both sides of each axis.
  const inset = W.absolute || W.embedded ? 0 : 5;

  if (W.absolute && !W.embedded) {
    W.canvasWidth = W.canvasWidth0 * window.devicePixelRatio;
    W.canvasHeight = W.canvasHeight0 * window.devicePixelRatio;
  } else {
    let Aspect = W.canvasWidth0 / W.canvasHeight0;
    W.canvasWidth = max(window.innerWidth - 2 * inset, 10);
    W.canvasHeight = max(window.innerHeight - 2 * inset, 10);

    if (!W.orthographic && !getAsyProjection() && W.canvasWidth < W.canvasHeight * Aspect)
      W.zoom0 *= W.canvasWidth / (W.canvasHeight * Aspect);
  }

  // Neither initialZoom nor the aspect adjustment above is guaranteed to leave a
  // usable zoom, and the reciprocal below turns a bad one into zero or NaN.
  W.zoom0 = saneZoom(W.zoom0);

  W.canvas.width = W.canvasWidth;
  W.canvas.height = W.canvasHeight;

  // A standalone page takes its white border from an even margin on a block
  // canvas, which also drops the line-box space an inline canvas leaves below
  // itself. Embedded frames are left alone: theirs has to reach every edge of
  // the box it was handed.
  if (inset) {
    W.canvas.style.display = "block";
    W.canvas.style.margin = `${inset}px`;
  }

  maxViewportWidth = window.innerWidth;
  maxViewportHeight = window.innerHeight;

  let Zoominv = 1 / W.zoom0;
  W.viewportShift[0] *= Zoominv;
  W.viewportShift[1] *= Zoominv;

  setsize(W.canvasWidth, W.canvasHeight);
  redrawScene();
}

export function expand() {
  Zoom *= W.zoomFactor;
  setZoom();
}

export function shrink() {
  Zoom /= W.zoomFactor;
  setZoom();
}

export function setZoom() {
  capzoom();
  setProjection();
  drawScene();
}

// Mirrors AsyRender::maxZoom() in renderBase.h.
export const MaxZoom = Math.sqrt(Number.MAX_VALUE);

export function capzoom() {
  let MinZoom = 1 / MaxZoom;
  if (Zoom <= MinZoom) Zoom = MinZoom;
  if (Zoom >= MaxZoom) Zoom = MaxZoom;

  if (1.5 * Zoom < lastZoom || Zoom > 1.5 * lastZoom) {
    remesh = true;
    lastZoom = Zoom;
  }
}

export function home() {
  mat4.identity(rotMat);
  redrawScene();

  getAsyWebApplication()?.setProjection("");
  setAsyProjection(false);
}

// ---------------------------------------------------------------------------
// Scene bounds
// ---------------------------------------------------------------------------
export function updateSceneBounds() {
  if (P.length == 0) return;
  let minb = [Infinity, Infinity];
  let maxb = [-Infinity, -Infinity];
  pixelList.length = 0;
  for (const p of P) {
    if (p.transform) return;
    for (let i = 0; i < 2; ++i) {
      minb[i] = Math.min(minb[i], p.Min[i]);
      maxb[i] = Math.max(maxb[i], p.Max[i]);
    }
    if (p instanceof Pixel) {
      let q = p as any;
      pixelList.push({
        x: 0.5 * (q.Min[0] + q.Max[0]),
        y: 0.5 * (q.Min[1] + q.Max[1]),
        z: 0.5 * (q.Min[2] + q.Max[2]),
        n: 0.5 * (q.Max[0] - q.Min[0]) * pixelsPerBp(),
      });
    }
  }
  W.minBound[0] = minb[0];
  W.minBound[1] = minb[1];
  W.maxBound[0] = maxb[0];
  W.maxBound[1] = maxb[1];
}

export function inflatePixelBounds(minB, maxB, width, height) {
  if (pixelList.length == 0) return;
  let Aspect = width / height;
  let mn = [0, 0],
    mx = [0, 0];
  function F(s) {
    let xsize = maxB[0] - minB[0];
    let ysize = maxB[1] - minB[1];
    if (xsize < ysize * Aspect) {
      let Mx = 0,
        mn1 = minB[1],
        mx1 = maxB[1];
      for (const q of pixelList) {
        Mx = Math.max(Mx, Math.abs(q.x) + q.n * s);
        mn1 = Math.min(mn1, q.y - q.n * s);
        mx1 = Math.max(mx1, q.y + q.n * s);
      }
      let d = (2 * Mx) / Aspect - (mx1 - mn1);
      if (d > 0) {
        mn1 -= 0.5 * d;
        mx1 += 0.5 * d;
      }
      mn[0] = minB[0];
      mx[0] = maxB[0];
      mn[1] = mn1;
      mx[1] = mx1;
      return (mx1 - mn1) / height;
    } else {
      let My = 0,
        mn0 = minB[0],
        mx0 = maxB[0];
      for (const q of pixelList) {
        My = Math.max(My, Math.abs(q.y) + q.n * s);
        mn0 = Math.min(mn0, q.x - q.n * s);
        mx0 = Math.max(mx0, q.x + q.n * s);
      }
      let d = 2 * Aspect * My - (mx0 - mn0);
      if (d > 0) {
        mn0 -= 0.5 * d;
        mx0 += 0.5 * d;
      }
      mn[0] = mn0;
      mx[0] = mx0;
      mn[1] = minB[1];
      mx[1] = maxB[1];
      return (mx0 - mn0) / width;
    }
  }
  let lo = 0,
    hi = F(0);
  for (let i = 0; i < 64 && F(hi) > hi; ++i) hi *= 2;
  if (F(hi) > hi) return;
  for (let i = 0; i < 64 && hi - lo > fitTolerance * hi; ++i) {
    let mid = 0.5 * (lo + hi);
    if (F(mid) > mid) lo = mid;
    else hi = mid;
  }
  F(hi);
  minB[0] = mn[0];
  minB[1] = mn[1];
  maxB[0] = mx[0];
  maxB[1] = mx[1];
}

// ---------------------------------------------------------------------------
// Cross-module imports (circular imports are safe: usage is at runtime only)
// ---------------------------------------------------------------------------
import { P } from "./scene";
import { Pixel } from "./geometry";
import { setCanvas } from "../dom/canvas";

// The orchestrator's drawScene (engine frame), injected to keep core
// engine-agnostic.
let drawScene: () => void;
export function setDrawScene(fn: () => void) {
  drawScene = fn;
}

export function redrawScene() {
  initProjection();
  setProjection();
  remesh = true; // local module, direct assignment OK
  drawScene();
}
