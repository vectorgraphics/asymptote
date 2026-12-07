
// AsyGL -- animation transforms and playback state

import { vec3, vec4, mat4 } from "gl-matrix";
import { min } from "./math";
import { setRemesh } from "./camera";
import { W } from "./types";

// ---------------------------------------------------------------------------
// Transform state
// ---------------------------------------------------------------------------
let T: any;
let Tinv: any;

export let maxDuration: number = 0;

type Transformation = {
  geometryTransform?: (v: vec3, t: number) => vec3;
  colorTransform?: (v: vec3, c: vec4, t: number) => vec4;
  durationInv: number;
};

export let transformStack: Transformation[] = [];
export let now: number;
export function setNow(v: number) { now = v; }

// ---------------------------------------------------------------------------
// Transform helpers
// ---------------------------------------------------------------------------
export function toUser(controlpoints: vec3[]) {
  return controlpoints.map(function (v: vec3) {
    let V: vec4 = [v[0], v[1], v[2], 1];
    let U: vec4 = vec4.create();
    vec4.transformMat4(U, V, T);
    let u: vec3 = [U[0], U[1], U[2]];
    return u;
  });
}

export function transformCP(controlpoints: vec3[], t: number, f: (v: vec3, t: number) => vec3) {
  return controlpoints.map(function (v: vec3) {
    return f(v, t) as [number, number, number];
  });
}

export function fromUser(controlpoints: vec3[]) {
  return controlpoints.map(function (v: vec3) {
    let V: vec4 = [v[0], v[1], v[2], 1];
    let U: vec4 = vec4.create();
    vec4.transformMat4(U, V, Tinv);
    let u: vec3 = [U[0], U[1], U[2]];
    return u;
  });
}

export function transformColor(nodes: any[], t: number, f: (v: vec3, c: vec4, t: number) => vec4) {
  return nodes.map(function (n: any) {
    return f(n[0], n[1], t) as vec4;
  });
}

// ---------------------------------------------------------------------------
// Animation stack
// ---------------------------------------------------------------------------
export function animatedGeometry() {
  if (transformStack.length == 0) return;
  let stack = transformStack.filter((f) => f.geometryTransform != null);

  return function (controlpoints: vec3[]): vec3[] {
    let cp = toUser(controlpoints);
    for (let i = stack.length - 1; i >= 0; i--) {
      const { geometryTransform, durationInv } = stack[i];
      const t = min(playbackTime * durationInv, 1.0);
      cp = transformCP(cp, t, geometryTransform);
    }
    return fromUser(cp);
  };
}

export function animatedColor() {
  if (transformStack.length == 0) return;
  let stack = transformStack.filter((f) => f.colorTransform != null);

  return function (color, p) {
    let P = toUser([p[0], p[12], p[15], p[3]]);
    for (let i = stack.length - 1; i >= 0; i--) {
      const { colorTransform, durationInv } = stack[i];
      const t = min(playbackTime * durationInv, 1.0);
      color = transformColor(
        [
          [P[0], color[0]],
          [P[1], color[1]],
          [P[2], color[2]],
          [P[3], color[3]],
        ],
        t,
        colorTransform
      );
    }
    return color;
  };
}

// ---------------------------------------------------------------------------
// Playback state
// ---------------------------------------------------------------------------
export let playbackDirection: "forward" | "backward" | null = null;
export let playbackTime: number = 0;
export let playbackSpeed: number = 1;
export let lastTimestamp: number | null = null;
export let activeAnimation = false;
export let animationPaused = false;

// Setters for cross-module mutation (ES module imports are read-only)
export function setPlaybackDirection(v: "forward" | "backward" | null) { playbackDirection = v; }
export function setPlaybackTime(v: number) { playbackTime = v; }
export function setLastTimestamp(v: number | null) { lastTimestamp = v; }
export function setActiveAnimation(v: boolean) { activeAnimation = v; }
export function setAnimationPaused(v: boolean) { animationPaused = v; }

let position;
let maxDurationInv;

// ---------------------------------------------------------------------------
// Animate loop
// ---------------------------------------------------------------------------
export function animate(timestamp: number) {
  position = timestamp;
  if (!lastTimestamp) lastTimestamp = timestamp;

  const t = timestamp - lastTimestamp;
  lastTimestamp = timestamp;

  if (playbackDirection == null && document.asy.autoplay) playbackDirection = "forward";

  if (playbackDirection == "forward") {
    playbackTime += t * playbackSpeed;
    if (playbackTime > maxDuration) {
      playbackTime = maxDuration;
      playbackDirection = null;
      activeAnimation = false;
      animationPaused = true;
    }
  } else if (playbackDirection == "backward") {
    playbackTime = playbackTime - t * playbackSpeed;
    if (playbackTime <= 0) {
      playbackTime = 0;
      playbackDirection = null;
      activeAnimation = false;
      animationPaused = true;
    }
  }

  if (slider && !animationPaused && playbackDirection != null) {
    slider.value = (playbackTime * maxDurationInv).toString();
  }

  setRemesh(true);

  drawScene();

  const continued =
    (document.asy.autoplay && playbackTime < maxDuration && !animationPaused) || activeAnimation;
  if (continued) {
    requestAnimationFrame(animate);
  } else {
    lastTimestamp = null;
    if (!activeAnimation) animationPaused = false;
  }
}

// ---------------------------------------------------------------------------
// Transform init
// ---------------------------------------------------------------------------
export function initTransform() {
  T = mat4.create();
  mat4.transpose(T, document.asy.Transform);
  Tinv = mat4.create();
  mat4.invert(Tinv, T);
}

export function beginTransform(geometry, color, duration) {
  const msDuration = duration * 1000;
  if (duration > maxDuration) maxDuration = msDuration;

  transformStack.push({
    geometryTransform: geometry,
    colorTransform: color,
    durationInv: msDuration > 0 ? 1 / msDuration : 0,
  });
}

export function endTransform() {
  transformStack.pop();
}

// ---------------------------------------------------------------------------
// Cross-module imports (circular imports are safe: usage is at runtime only)
// ---------------------------------------------------------------------------
import { slider } from "../dom/slider";

// The orchestrator's drawScene (engine frame), injected to keep core
// engine-agnostic.
let drawScene: () => void;
export function setDrawScene(fn: () => void) {
  drawScene = fn;
}

