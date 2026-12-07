import { describe, it, expect, beforeAll } from 'vitest';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
// webgl/tests/contract -> repo root is three levels up.
const bundlePath = path.resolve(here, '../../../base/webgl/asygl.js');

// The built IIFE (an IIFE with no module exports) assigns the frozen contract
// to `globalThis.window.*` and `globalThis.document.asy` when it executes.
// This guard asserts that contract: it must stay green through every refactor
// phase (Invariant 1). It is intentionally run against the *built* bundle so
// it is immune to source reorganization in webgl/src.
let W: Record<string, unknown>;
let asy: Record<string, unknown>;

beforeAll(() => {
  if (!existsSync(bundlePath)) {
    throw new Error(
      'Built renderer bundle not found at ' + bundlePath + '. ' +
        'Run `npm run build` first (Plan 0 requires a fresh build).'
    );
  }
  // jsdom provides `window`/`document`; vitest mirrors them onto globalThis.
  // The bundle references `globalThis.window` explicitly, so make sure that
  // alias resolves to an object before the IIFE runs.
  (globalThis as any).window ??= (globalThis as any);
  // Execute the bundle (a CommonJS-compatible IIFE) to install the globals.
  require(bundlePath);
  W = (globalThis as any).window;
  asy = (globalThis as any).document.asy;
});

describe('frozen C++<->JS contract (Invariant 1)', () => {
  it('exposes the scene-building functions the C++ emitter calls', () => {
    const fns = [
      'webGLStart', 'light', 'material', 'patch', 'curve', 'pixel',
      'triangles', 'sphere', 'disk', 'cylinder', 'tube',
      'initTransform', 'beginTransform', 'endTransform', 'interp', 'updateScene',
    ];
    for (const name of fns) {
      expect(typeof (W as any)[name], `window.${name} should be a function`).toBe('function');
    }
  });

  it('exposes the vertex/index buffer globals as arrays', () => {
    const arrays = ['Positions', 'Normals', 'Colors', 'Indices'];
    for (const name of arrays) {
      expect(Array.isArray((W as any)[name]), `window.${name} should be an array`).toBe(true);
    }
  });

  it('initializes document.asy with every config field the emitter writes', () => {
    expect(asy, 'document.asy should be set by the bundle').toBeTruthy();
    expect(typeof asy, 'document.asy should be an object').toBe('object');
    const fields = [
      'canvasWidth', 'canvasHeight', 'minBound', 'maxBound', 'orthographic',
      'angleOfView', 'initialZoom', 'viewportShift', 'viewportMargin',
      'background', 'Transform', 'webgl2', 'ibl', 'absolute',
    ];
    for (const field of fields) {
      expect(
        Object.prototype.hasOwnProperty.call(asy, field),
        `document.asy.${field} should exist`
      ).toBe(true);
    }
  });

  it('types the document.asy config fields the way the emitter expects', () => {
    expect(typeof asy.canvasWidth).toBe('number');
    expect(typeof asy.canvasHeight).toBe('number');
    expect(typeof asy.orthographic).toBe('boolean');
    expect(typeof asy.angleOfView).toBe('number');
    expect(typeof asy.initialZoom).toBe('number');
    expect(typeof asy.webgl2).toBe('boolean');
    expect(typeof asy.ibl).toBe('boolean');
    expect(typeof asy.absolute).toBe('boolean');
    expect(Array.isArray(asy.minBound)).toBe(true);
    expect(Array.isArray(asy.maxBound)).toBe(true);
    expect(Array.isArray(asy.viewportShift)).toBe(true);
    expect(Array.isArray(asy.viewportMargin)).toBe(true);
    expect(Array.isArray(asy.background)).toBe(true);
    expect(Array.isArray(asy.Transform)).toBe(true);
  });
});
