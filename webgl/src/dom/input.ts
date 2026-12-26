
// AsyGL -- DOM input handling (mouse, touch, keyboard)

import { mat4 } from "gl-matrix";
import {
  Zoom,
  MaxZoom,
  setZoom,
  setZoomValue,
  ArcballFactor,
  rotMat,
  shift,
  halfCanvasWidth,
  halfCanvasHeight,
  viewParam,
  wireframe,
  setWireframe,
  center,
  remesh,
  setRemesh,
  capzoom,
  setProjection,
  home,
  arcball,
  expand,
  shrink,
  showCamera,
  updateViewMatrix,
  size2,
  Temp,
} from "../core/camera";
import { W } from "../core/types";

// The orchestrator's drawScene (engine frame), injected to keep dom
// engine-agnostic.
let drawScene: () => void;
export function setDrawScene(fn: () => void) {
  drawScene = fn;
}
import {
  playbackDirection,
  setPlaybackDirection,
  activeAnimation,
  setActiveAnimation,
  animationPaused,
  setAnimationPaused,
  lastTimestamp,
  setLastTimestamp,
  animate,
} from "../core/animate";
import { initSlider, deleteSlider, activeSlider } from "./slider";

// ---------------------------------------------------------------------------
// Input state
// ---------------------------------------------------------------------------
export let mouseDownOrTouchActive = false;
export let lastMouseX = null;
export let lastMouseY = null;
export let touchID = null;

let pinch = false;
let pinchStart;
let touchStartTime;
let touchId = null;

export let zooming = false;
let swipe = false;
let rotate = false;

let zoomEnabled = 0;

// Drag modes
const DRAGMODE_ROTATE = 1;
const DRAGMODE_SHIFT = 2;
const DRAGMODE_ZOOM = 3;
const DRAGMODE_PAN = 4;

// ---------------------------------------------------------------------------
// Mouse handlers
// ---------------------------------------------------------------------------
export function handleMouseDown(event) {
  if (!zoomEnabled) enableZoom();
  mouseDownOrTouchActive = true;
  lastMouseX = event.clientX;
  lastMouseY = event.clientY;
}

export function handleMouseUpOrTouchEnd(event) {
  mouseDownOrTouchActive = false;
}

export function handleMouseMove(event) {
  if (!mouseDownOrTouchActive) return;

  let newX = event.clientX;
  let newY = event.clientY;

  let mode;
  if (event.getModifierState("Control")) mode = DRAGMODE_SHIFT;
  else if (event.getModifierState("Shift")) mode = DRAGMODE_ZOOM;
  else if (event.getModifierState("Alt")) mode = DRAGMODE_PAN;
  else mode = DRAGMODE_ROTATE;

  processDrag(newX, newY, mode);
}

export function handleMouseWheel(event) {
  event.preventDefault();

  if (event.deltaY < 0) setZoomValue(Zoom * W.zoomFactor);
  else setZoomValue(Zoom / W.zoomFactor);

  setZoom();
}

// ---------------------------------------------------------------------------
// Touch handlers
// ---------------------------------------------------------------------------
export function handleTouchStart(event) {
  event.preventDefault();
  if (!zoomEnabled) enableZoom();
  let touches = event.targetTouches;
  swipe = rotate = pinch = false;
  if (zooming) return;

  if (touches.length == 1 && !mouseDownOrTouchActive) {
    touchStartTime = new Date().getTime();
    touchId = touches[0].identifier;
    lastMouseX = touches[0].pageX;
    lastMouseY = touches[0].pageY;
  }

  if (touches.length == 2 && !mouseDownOrTouchActive) {
    touchId = touches[0].identifier;
    pinchStart = pinchDistance(touches);
    pinch = true;
  }
}

export function handleTouchMove(event) {
  event.preventDefault();
  if (zooming) return;
  let touches = event.targetTouches;

  if (!pinch && touches.length == 1 && touchId == touches[0].identifier) {
    let newX = touches[0].pageX;
    let newY = touches[0].pageY;
    let dx = newX - lastMouseX;
    let dy = newY - lastMouseY;
    let stationary = dx * dx + dy * dy <= W.shiftHoldDistance * W.shiftHoldDistance;
    if (stationary) {
      if (!swipe && !rotate && new Date().getTime() - touchStartTime > W.shiftWaitTime) {
        if (navigator.vibrate) window.navigator.vibrate(W.vibrateTime);
        swipe = true;
      }
    }
    if (swipe) processDrag(newX, newY, DRAGMODE_SHIFT);
    else if (!stationary) {
      rotate = true;
      let newX = touches[0].pageX;
      let newY = touches[0].pageY;
      processDrag(newX, newY, DRAGMODE_ROTATE, 0.5);
    }
  }

  if (pinch && !swipe && touches.length == 2 && touchId == touches[0].identifier) {
    let distance = pinchDistance(touches);
    let diff = distance - pinchStart;
    zooming = true;
    diff *= W.zoomPinchFactor;
    if (diff > W.zoomPinchCap) diff = W.zoomPinchCap;
    if (diff < -W.zoomPinchCap) diff = -W.zoomPinchCap;
    zoomImage(diff / size2);
    pinchStart = distance;
    swipe = rotate = zooming = false;
    setProjection();
    drawScene();
  }
}

// ---------------------------------------------------------------------------
// Keyboard handler
// ---------------------------------------------------------------------------
export function handleKey(event) {
  let ESC = 27;

  if (!zoomEnabled) enableZoom();

  if (W.embedded && zoomEnabled && event.keyCode == ESC) {
    disableZoom();
    return;
  }

  let keycode = event.key;
  let axis: any | null = null;

  switch (keycode) {
    case "x":
      axis = [1, 0, 0];
      break;
    case "y":
      axis = [0, 1, 0];
      break;
    case "z":
      axis = [0, 0, 1];
      break;
    case "h":
      home();
      break;
    case "m": {
      const newWireframe = wireframe + 1;
      setWireframe(newWireframe == 3 ? 0 : newWireframe);
      setRemesh(true);
      drawScene();
      break;
    }
    case "+":
    case "=":
    case ">":
      expand();
      break;
    case "-":
    case "_":
    case "<":
      shrink();
      break;
    case "c":
      showCamera();
      break;
    case "b":
      if (activeSlider) {
        deleteSlider();
      } else {
        initSlider();
      }
      break;
    default:
      break;
  }

  if (keycode == "ArrowRight" && playbackDirection != "forward") {
    document.asy.autoplay = false;
    setPlaybackDirection("forward");
    setActiveAnimation(true);
    setAnimationPaused(false);
    setLastTimestamp(null);
    requestAnimationFrame(animate);
  } else if (keycode == "ArrowLeft" && playbackDirection != "backward") {
    document.asy.autoplay = false;
    setPlaybackDirection("backward");
    setActiveAnimation(true);
    setAnimationPaused(false);
    setLastTimestamp(null);
    requestAnimationFrame(animate);
  }

  if (axis !== null) {
    mat4.rotate(rotMat, rotMat, 0.1, axis);
    updateViewMatrix();
    drawScene();
  }
}

// ---------------------------------------------------------------------------
// Drag processing
// ---------------------------------------------------------------------------
export function rotateScene(lastX, lastY, rawX, rawY, factor) {
  if (lastX == rawX && lastY == rawY) return;
  const { angle, axis } = arcball([lastX, -lastY], [rawX, -rawY]);

  mat4.fromRotation(Temp, (2 * factor * ArcballFactor * angle) / Zoom, axis);
  mat4.multiply(rotMat, Temp, rotMat);
}

export function shiftScene(lastX, lastY, rawX, rawY) {
  let Zoominv = 1 / Zoom;
  shift.x += (rawX - lastX) * Zoominv * halfCanvasWidth;
  shift.y -= (rawY - lastY) * Zoominv * halfCanvasHeight;
}

export function panScene(lastX, lastY, rawX, rawY) {
  if (W.orthographic) {
    shiftScene(lastX, lastY, rawX, rawY);
  } else {
    center.x += (rawX - lastX) * (viewParam.xmax - viewParam.xmin);
    center.y -= (rawY - lastY) * (viewParam.ymax - viewParam.ymin);
  }
}

export function zoomScene(lastX, lastY, rawX, rawY) {
  zoomImage(lastY - rawY);
}

export function zoomImage(diff) {
  // Mirrors AsyRender::zoom() in renderBase.cc, which skips a non-positive
  // factor: it has no logarithm to bound the step by, so let the guard decide
  // rather than a NaN comparison.
  if (!(W.zoomFactor > 0)) return;
  let stepPower = W.zoomStep * halfCanvasHeight * diff;
  if (Math.abs(stepPower * Math.log(W.zoomFactor)) < Math.log(MaxZoom)) {
    setZoomValue(Zoom * W.zoomFactor ** stepPower);
    capzoom();
  }
}

export function pinchDistance(touches) {
  return Math.hypot(
    touches[0].pageX - touches[1].pageX,
    touches[0].pageY - touches[1].pageY
  );
}

export function processDrag(newX, newY, mode, factor = 1) {
  let dragFunc;
  switch (mode) {
    case DRAGMODE_ROTATE:
      dragFunc = rotateScene;
      break;
    case DRAGMODE_SHIFT:
      dragFunc = shiftScene;
      break;
    case DRAGMODE_ZOOM:
      dragFunc = zoomScene;
      break;
    case DRAGMODE_PAN:
      dragFunc = panScene;
      break;
    default:
      dragFunc = (_a, _b, _c, _d) => {};
      break;
  }

  let lastX = (lastMouseX - halfCanvasWidth) / halfCanvasWidth;
  let lastY = (lastMouseY - halfCanvasHeight) / halfCanvasHeight;
  let rawX = (newX - halfCanvasWidth) / halfCanvasWidth;
  let rawY = (newY - halfCanvasHeight) / halfCanvasHeight;

  dragFunc(lastX, lastY, rawX, rawY, factor);

  lastMouseX = newX;
  lastMouseY = newY;

  setProjection();
  drawScene();
}

// ---------------------------------------------------------------------------
// Zoom enable/disable
// ---------------------------------------------------------------------------
export function enableZoom() {
  zoomEnabled = 1;
  W.canvas.addEventListener("wheel", handleMouseWheel, false);
}

export function disableZoom() {
  zoomEnabled = 0;
  W.canvas.removeEventListener("wheel", handleMouseWheel, false);
}

export function stopAnimation(event) {
  setActiveAnimation(false);
  setPlaybackDirection(null);
}
