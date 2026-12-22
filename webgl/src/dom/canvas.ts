
// AsyGL -- canvas setup and offscreen/embed compositing
//
// Engine-agnostic: composites the engine's own canvas surface
// (`renderer.canvas`) with the visible canvas's 2D context. No GL access.

import { W } from "../core/types";
import {
  size2,
  setSize2,
  setHalfCanvasWidth,
  setHalfCanvasHeight,
  setArcballFactor,
} from "../core/camera";
import type { Renderer } from "../engine/renderer";

// The engine instance (supplied by the orchestrator); its `canvas` surface
// is what gets composited when embedded (was the module `offscreen`).
let renderer: Renderer;
export function setRenderer(r: Renderer) {
  renderer = r;
}

export function setCanvas() {
  if (W.embedded) {
    W.canvas.width = renderer.canvas.width = W.canvasWidth;
    W.canvas.height = renderer.canvas.height = W.canvasHeight;
  }
  setSize2(Math.hypot(W.canvasWidth, W.canvasHeight));
  setHalfCanvasWidth(0.5 * W.canvas.width);
  setHalfCanvasHeight(0.5 * W.canvas.height);
  setArcballFactor(1 + (8 * Math.hypot(W.viewportMargin[0], W.viewportMargin[1])) / size2);
}

// 2D context for copying the embedded engine surface (set by the
// orchestrator from W.canvas.getContext("2d"), as before).
let context: CanvasRenderingContext2D;
export function setContext(ctx: CanvasRenderingContext2D) {
  context = ctx;
}
export function getContext() {
  return context;
}

// Composite the engine's canvas surface onto the visible 2D canvas
export function compositeEmbedding() {
  if (W.embedded) {
    context.clearRect(0, 0, W.canvasWidth, W.canvasHeight);
    context.drawImage(renderer.canvas, 0, 0);
  }
}
