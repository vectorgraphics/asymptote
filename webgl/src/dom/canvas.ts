
// AsyGL -- canvas setup and offscreen/embed compositing

import { W } from "../core/types";
import {
  size2,
  setSize2,
  setHalfCanvasWidth,
  setHalfCanvasHeight,
  setArcballFactor,
} from "../core/camera";

// Offscreen canvas for embedded images (set in gl.ts initGL)
let offscreen: HTMLCanvasElement;
export function setOffscreen(canvas: HTMLCanvasElement) {
  offscreen = canvas;
}
export function getOffscreen() {
  return offscreen;
}

export function setCanvas() {
  if (W.embedded) {
    W.canvas.width = offscreen.width = W.canvasWidth;
    W.canvas.height = offscreen.height = W.canvasHeight;
  }
  setSize2(Math.hypot(W.canvasWidth, W.canvasHeight));
  setHalfCanvasWidth(0.5 * W.canvas.width);
  setHalfCanvasHeight(0.5 * W.canvas.height);
  setArcballFactor(1 + (8 * Math.hypot(W.viewportMargin[0], W.viewportMargin[1])) / size2);
}

// 2D context for copying embedded offscreen images
let context: CanvasRenderingContext2D;
export function setContext(ctx: CanvasRenderingContext2D) {
  context = ctx;
}
export function getContext() {
  return context;
}

// Composite the offscreen WebGL canvas onto the visible 2D canvas
export function compositeEmbedding() {
  if (W.embedded) {
    context.clearRect(0, 0, W.canvasWidth, W.canvasHeight);
    context.drawImage(offscreen, 0, 0);
  }
}

