// AsyGL -- structural WebGPU gate (phase 4)
//
// Asserts that the WebGPU engine initialises and draws against a real Dawn
// device, headlessly, without a single validation error.
//
// Why "structural" and not "golden": headless Chromium + SwiftShader does not
// composite WebGPU output into a screenshot, so pixels cannot be compared
// here. What CAN be checked headlessly is everything the naga validator
// cannot reach -- bind group layouts, pipeline descriptors, vertex buffer
// layouts, the render pass -- because `requestAdapter()` does work once the
// browser is given `--enable-unsafe-webgpu`.
//
// The load-bearing assertion is the *negative* one: that the WebGL delegate
// was never used. Without it, a browser with no adapter would sail through
// every check here by silently rendering WebGL, which is precisely the
// failure mode phase 4 warns about.

import { test, expect } from '@playwright/test';
import path from 'node:path';

const fixturesDir = path.join(__dirname, '..', 'golden', 'fixtures');

const fixtures = ['cube', 'sphere', 'tube', 'colored', 'points', 'ortho', 'beziertriangle'];

for (const name of fixtures) {
  test(`webgpu structural: ${name}`, async ({ page }) => {
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    const warnings: string[] = [];

    page.on('pageerror', (err) => pageErrors.push(String(err)));
    page.on('console', (msg) => {
      const text = msg.text();
      if (msg.type() === 'error') consoleErrors.push(text);
      if (msg.type() === 'warning') warnings.push(text);
    });

    await page.addInitScript(() => {
      // WebGPU validation errors surface here, not on the console.
      (window as any).__gpuErrors = [];
      window.addEventListener('uncapturederror', (e: any) => {
        (window as any).__gpuErrors.push(String(e?.error?.message ?? e));
      });

      // Record every canvas context type handed out. "webgpu" proves the
      // engine configured a real surface; "webgl"/"webgl2" would mean the D0
      // delegate took over.
      (window as any).__ctxLog = [];
      const orig = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...rest: any[]) {
        (window as any).__ctxLog.push(type);
        return (orig as any).apply(this, [type, ...rest]);
      };

      // asygl.js assigns `document.asy = <config>` at load; trap it so the
      // engine choice is set before createRenderer() reads it.
      let v: any;
      Object.defineProperty(document, 'asy', {
        configurable: true,
        get: () => v,
        set: (o: any) => {
          v = o;
          if (o) o.engine = 'webgpu';
        },
      });
    });

    await page.goto('file://' + path.join(fixturesDir, `${name}.html`), {
      waitUntil: 'load',
    });

    // Device acquisition is async (D0). Wait for the engine to claim a webgpu
    // context, which only happens after the adapter, device, WGSL modules and
    // all nine pipelines have been created successfully.
    const claimed = await page
      .waitForFunction(() => (window as any).__ctxLog?.includes('webgpu'), undefined, {
        timeout: 15_000,
      })
      .then(() => true)
      .catch(() => false);

    if (!claimed) {
      const ctxLog = await page.evaluate(() => (window as any).__ctxLog ?? []);
      throw new Error(
        `WebGPU engine never claimed a webgpu context for ${name}. ` +
          `Contexts handed out: ${JSON.stringify(ctxLog)}. ` +
          `An empty list means the engine fell back before configuring a ` +
          `surface -- is --enable-unsafe-webgpu taking effect?`
      );
    }

    // Force one full drawScene() cycle now that the device is up. Pipeline and
    // render-pass descriptors are only validated when a draw is issued, so
    // without this the gate would miss the entire draw path.
    await page.evaluate(() => {
      (window as any).updateScene?.();
    });
    await page.waitForTimeout(500);

    const state = await page.evaluate(() => ({
      gpuErrors: (window as any).__gpuErrors ?? [],
      ctxLog: (window as any).__ctxLog ?? [],
      engine: (document as any).asy?.engine,
    }));

    // --- the assertions ---------------------------------------------------

    // 1. Real WebGPU, not the delegate. A "webgl"/"webgl2" context in the log
    //    means WebGPUEngine fell back and this test proved nothing.
    expect(state.ctxLog, 'engine must not fall back to WebGL').not.toContain('webgl');
    expect(state.ctxLog, 'engine must not fall back to WebGL2').not.toContain('webgl2');
    expect(state.ctxLog).toContain('webgpu');
    expect(state.engine).toBe('webgpu');

    // 2. No fallback warning. WebGPUEngine.fallbackToWebGL always logs one.
    expect(
      warnings.filter((w) => /falling back|webgpu unavailable/i.test(w)),
      `unexpected fallback warning:\n${warnings.join('\n')}`
    ).toEqual([]);

    // 3. No WebGPU validation errors -- this is the coverage naga cannot give.
    expect(state.gpuErrors, 'uncaptured WebGPU errors').toEqual([]);

    // 4. No uncaught JS errors and no console errors.
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
}
