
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

/** Size the engine's surface to this picture, at the head of an embedded frame.
 *
 *  An embedded picture is drawn into the engine's own surface and copied onto the visible
 *  canvas, and a WebGL engine shares that one surface with every other frame on the page
 *  -- a context can only draw to one canvas. It therefore arrives carrying whichever size
 *  its last user left it, and a picture drawn at another size is copied into this frame's
 *  canvas cropped or stretched. {@link setCanvas} cannot stand in for it: that runs on a
 *  window resize, which for an engine whose device arrives asynchronously happens before
 *  there is a surface to size. */
export function sizeSurface() {
  if (!W.embedded) return;
  const surface = renderer.canvas;
  if (surface.width !== W.canvasWidth || surface.height !== W.canvasHeight) {
    surface.width = W.canvasWidth;
    surface.height = W.canvasHeight;
  }
}

// True once the engine has said it can draw: before that a frame is a no-op and
// there is nothing to composite, which matters because asking the visible canvas
// for a 2D context too early would settle who owns it for good.
let engineReady = false;
export function setEngineReady() {
  engineReady = true;
}

/** The visible canvas's 2D context, taken the first time something needs to be
 *  drawn onto it -- or `null`, when the canvas belongs to an engine that presents to
 *  it directly. A canvas hands out exactly one context type for its whole life, so
 *  this is asked once and remembered either way. */
let context: CanvasRenderingContext2D | null = null;
let contextAsked = false;
export function getContext() {
  if (!contextAsked) {
    contextAsked = true;
    context = W.canvas.getContext("2d");
  }
  return context;
}

/** Copy the engine's surface onto the visible canvas.
 *
 *  Only an engine that draws offscreen needs this: the WebGL one shares a context
 *  across a page's frames and renders into a canvas of its own. An engine that
 *  presents to `W.canvas` has already put the picture there, and asking that element
 *  for a 2D context to copy onto would take it away -- which is why this looks the
 *  context up rather than being handed one. */
export function compositeEmbedding() {
  if (!W.embedded || !engineReady) return;
  const target = getContext();
  if (!target) return;
  target.clearRect(0, 0, W.canvasWidth, W.canvasHeight);
  target.drawImage(renderer.canvas, 0, 0);
}
