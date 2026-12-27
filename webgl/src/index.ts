
// AsyGL -- orchestrator + contract owner (entry point; replaces gl.ts)
//
// Owns the Renderer lifecycle: creates the engine via the factory
// (createRenderer), wires the input/slider/resize/IBL machinery from dom/*,
// drives the render loop (beginFrame -> core geometry render -> drawBuffers ->
// present -> composite), and exposes the frozen window.* contract, whose
// names must not change.

import { mat4 } from "gl-matrix";
import { createRenderer, Renderer } from "./engine/renderer";
import { initIBLOnceEXRLoaderReady, shouldBootstrapIBL } from "./engine/webgl/ibl";

// ---------------------------------------------------------------------------
// Core / DOM imports
// ---------------------------------------------------------------------------
import { W } from "./core/types";
import {
  setProjection,
  resize,
  initProjection,
  home,
  updateSceneBounds,
  rotMat,
  viewMat,
  normMat,
  projViewMat,
  wireframe,
  setRemesh,
  remesh,
  setDrawScene as setCameraDrawScene,
} from "./core/camera";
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
} from "./core/scene";
import {
  material0Data,
  material1Data,
  materialData,
  colorData,
  transparentData,
  triangleData,
} from "./core/geometry";
import {
  drawBuffers,
  setRenderer as setBatchRenderer,
} from "./core/batch";
import {
  animate,
  initTransform,
  beginTransform,
  endTransform,
  setNow,
  setDrawScene as setAnimateDrawScene,
} from "./core/animate";
import { interp } from "./core/math";
import {
  handleMouseDown,
  handleMouseMove,
  handleTouchStart,
  handleTouchMove,
  handleMouseUpOrTouchEnd,
  handleKey,
  enableZoom,
  stopAnimation,
  setDrawScene as setInputDrawScene,
} from "./dom/input";
import {
  setEngineReady,
  sizeSurface,
  compositeEmbedding,
  setRenderer as setCanvasRenderer,
} from "./dom/canvas";

// The webpack build bundled ./src/glmat.ts as a second entry; keep it in the
// esbuild bundle too (it defines the globalThis.glmat helper for page scripts).
// Last import on purpose: it was evaluated after the main entry.
import "./glmat";

declare var Module: any;

// ---------------------------------------------------------------------------
// Engine state
// ---------------------------------------------------------------------------
let renderer: Renderer;

// ---------------------------------------------------------------------------
// Draw orchestration
// ---------------------------------------------------------------------------
/** One image at a time: true while a frame is being drawn. */
let drawing = false;
/** Set when a frame was asked for while one was in flight. */
let redrawQueued = false;

/**
 * Draw the scene, at most once at a time.
 *
 * A frame an engine cannot finish in one submission -- order-independent
 * transparency counts first and draws once the count is back -- holds the canvas
 * until it does. Nothing in the scene may move between those two halves, so a frame
 * asked for in that window waits instead of interleaving; only the last request
 * waits, because the image after it is the one worth drawing.
 */
export async function drawScene() {
  if (drawing) {
    redrawQueued = true;
    return;
  }
  drawing = true;
  try {
    do {
      redrawQueued = false;
      await drawFrame();
    } while (redrawQueued);
  } finally {
    drawing = false;
  }
}

async function drawFrame() {
  // An embedded picture is drawn into a surface this frame shares with the page's other
  // frames, so it has to be this picture's size before anything is drawn into it.
  sizeSurface();
  renderer.setViewport();
  renderer.beginFrame();

  // The legacy per-buffer upload decision was `remesh || partial || !rendered`;
  // fold the remesh term into the dirty flags before any batch (including
  // mid-geometry flushes) is drawn.
  if (remesh) {
    material0Data.rendered = false;
    material1Data.rendered = false;
    materialData.rendered = false;
    colorData.rendered = false;
    transparentData.rendered = false;
    triangleData.rendered = false;
  }

  renderer.setCamera(projViewMat, viewMat, normMat);
  renderer.setScene(Lights, Materials, Lights.length, W.ibl, W.orthographic);

  setNow(performance.now());

  for (const p of P) p.render();

  drawBuffers();

  const presented = renderer.present();
  if (presented) {
    // An engine that draws in two submissions has no image until this resolves, and
    // compositing before it would copy the previous frame.
    await presented;
  }

  // Compositing follows the drawing without a gap where another frame can draw into a
  // surface this page shares: an embedded picture is copied out of that surface, so a
  // picture left there by another frame is the picture this frame would show. An engine
  // whose `present()` is synchronous has already put the whole image down.
  compositeEmbedding();

  if (wireframe == 0) setRemesh(false);
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
export function webGLStart() {
  W.canvas = document.getElementById("Asymptote") as HTMLCanvasElement;
  // Comparing the windows is enough to know whether this page is framed, and
  // unlike reading `.document` off `window.top` it cannot throw at a
  // cross-origin embedder -- which would otherwise abort startup before a
  // single frame is drawn.
  W.embedded = window.top !== window;

  const alpha = W.background[3] < 1;
  renderer = createRenderer();
  renderer.init(W.canvas, alpha);

  // An embedded page composites onto this canvas with 2D -- but only the WebGL
  // engine needs that, because it draws offscreen into a context shared across a
  // page's frames. WebGPU presents to the canvas it was given, and a canvas keeps
  // one context type for life, so claiming this element for 2D up front is what
  // leaves WebGPU with nothing: acquisition is asynchronous, 2D would win, and
  // `getContext("webgpu")` would return null forever after. dom/canvas.ts takes the
  // context lazily instead, once there is something to composite -- by which time a
  // canvas that belongs to WebGPU simply will not give one.

  // Inject the engine + this frame function into the core/dom layers.
  setBatchRenderer(renderer);
  setCanvasRenderer(renderer);
  setCameraDrawScene(drawScene);
  setAnimateDrawScene(drawScene);
  setInputDrawScene(drawScene);

  W.canvas.onmousedown = handleMouseDown;
  document.onmouseup = handleMouseUpOrTouchEnd;
  document.onmousemove = handleMouseMove;
  W.canvas.onkeydown = handleKey;

  if (!W.embedded) enableZoom();
  W.canvas.addEventListener("touchstart", handleTouchStart, false);
  W.canvas.addEventListener("touchend", handleMouseUpOrTouchEnd, false);
  W.canvas.addEventListener("touchcancel", handleMouseUpOrTouchEnd, false);
  W.canvas.addEventListener("touchleave", handleMouseUpOrTouchEnd, false);
  W.canvas.addEventListener("touchmove", handleTouchMove, false);
  document.addEventListener("keydown", handleKey, false);
  document.addEventListener("keyup", stopAnimation, false);

  // A frame discarded for good returns what it allocated from the page's shared context,
  // so an embedder that swaps images does not accumulate their buffers. `persisted` is
  // what tells that apart from a page entering the back/forward cache, which may come
  // back and must keep its resources.
  window.addEventListener("pagehide", (event) => {
    if (!event.persisted) renderer.releaseFrameResources();
  }, false);

  W.canvasWidth0 = W.canvasWidth;
  W.canvasHeight0 = W.canvasHeight;

  updateSceneBounds();

  mat4.identity(rotMat);

  if (window.innerWidth != 0 && window.innerHeight != 0) resize();

  window.addEventListener("resize", resize, false);

  // Both bootstrap paths are gated on the engine capability, not just `W.ibl`.
  // Both engines can serve the maps now, but a renderer
  // is not obliged to: WebGLEngine reports supportsIBL only once it knows it got
  // a WebGL2 context, and a WebGPUEngine that has not acquired a device yet is
  // handled by queueing -- see WebGPUEngine.setIBLMaps.
  const bootstrapIBL = shouldBootstrapIBL(W.ibl, renderer);
  if (bootstrapIBL)
    (Module as any).onRuntimeInitialized = async () => {
      await initIBLOnceEXRLoaderReady(renderer);
      redrawScene();
    };
  if (bootstrapIBL && (Module as any).EXRLoader) {
    initIBLOnceEXRLoaderReady(renderer).then(() => {
      redrawScene();
    });
  }

  // An async engine is not ready when init() returns. A static scene draws
  // exactly one frame and then stops its requestAnimationFrame loop, so the
  // frames that land before the device resolves are no-ops and nothing would
  // ever replace them -- the canvas would never be painted. Redraw when the
  // engine first becomes able to draw, whether that is the device resolving or
  // the WebGL delegate taking over. Registered last so that even a synchronous
  // fire lands after all of the setup above.
  const engineReady = () => {
    setEngineReady();
    redrawScene();
  };
  // An engine with nothing to wait for has no `onReady` to register with, and is ready
  // the moment `init()` returned -- which is not the same as never being ready. Treating
  // the absence as silence would leave an embedded picture never composited at all.
  if (renderer.onReady) renderer.onReady(engineReady);
  else engineReady();

  home();
  requestAnimationFrame(animate);
}

function redrawScene() {
  initProjection();
  setProjection();
  setRemesh(true);
  drawScene();
}

function updateScene() {
  setRemesh(true);
  drawScene();
}

// ---------------------------------------------------------------------------
// Window assignments (frozen contract; names unchanged)
// ---------------------------------------------------------------------------
if (typeof window !== "undefined") {
globalThis.window.webGLStart = webGLStart;
globalThis.window.light = light;
globalThis.window.material = material;
globalThis.window.patch = patch;
globalThis.window.curve = curve;
globalThis.window.pixel = pixel;
globalThis.window.triangles = triangles;
globalThis.window.sphere = sphere;
globalThis.window.disk = disk;
globalThis.window.cylinder = cylinder;
globalThis.window.tube = tube;
globalThis.window.Positions = Positions;
globalThis.window.Normals = Normals;
globalThis.window.Colors = Colors;
globalThis.window.Indices = Indices;
globalThis.window.initTransform = initTransform;
globalThis.window.beginTransform = beginTransform;
globalThis.window.endTransform = endTransform;
globalThis.window.interp = interp;
globalThis.window.updateScene = updateScene;
}
