import { test, expect } from '@playwright/test';
import path from 'node:path';

// Golden render test (Invariant 2). One test per fixture: load the checked-in
// HTML (which references the locally-built base/webgl/asygl.js by relative
// path) over file://, let the renderer draw its single static frame, then assert
// the <canvas> pixels match the committed baseline *exactly*.
//
// Engine pin (phase 5). These baselines are the WebGL pixel net, so the track
// pins `engine='webgl'` rather than inheriting the new `'auto'` default. Since
// D1 a page that sets no engine gets WebGPU where one exists, which would
// silently re-point this net at a second backend and hide WebGL regressions.
//
// The pin lives in the harness, NOT in the fixture HTML, for three reasons:
//
//   1. the fixtures are generated output (`tests/gen-fixtures.sh` runs the `asy`
//      emitter). Hand-editing committed HTML would make them diverge from what
//      the emitter produces, and would need a matching injection step to
//      survive regeneration;
//   2. `tools/make-preview.sh` injects its own `document.asy.engine='<engine>'`
//      immediately before the first `^document\.asy\.` line. A fixture-level
//      engine line would land *after* it and win, so the WebGPU preview column
//      -- the only way anyone can see WebGPU pixels -- would render WebGL;
//   3. `tests/webgpu/structural.spec.ts` traps the `document.asy` setter to
//      force `engine='webgpu'`. A fixture-level assignment runs after that trap
//      and would override it, breaking the structural gate.
//
// Trapping the setter here is the same mechanism the structural track uses, so
// the two tracks stay symmetric and neither can override the other.
const fixturesDir = path.join(__dirname, 'fixtures');

const fixtures = ['cube', 'sphere', 'tube', 'colored', 'points', 'ortho', 'beziertriangle'];

for (const name of fixtures) {
  test(`golden: ${name}`, async ({ page }) => {
    const errors: string[] = [];
    // Fail loudly if the renderer throws while building/drawing the scene
    // (e.g. the SwiftShader WebGL context fails) instead of capturing a blank.
    page.on('pageerror', (err) => errors.push(String(err)));

    await page.addInitScript(() => {
      // asygl.js assigns `document.asy = <config>` at load; trap it so the
      // engine choice is pinned before createRenderer() reads it.
      let v: any;
      Object.defineProperty(document, 'asy', {
        configurable: true,
        get: () => v,
        set: (o: any) => {
          v = o;
          if (o) o.engine = 'webgl';
        },
      });

      // Record every canvas context type handed out, so the assertion below can
      // prove the pixels came from WebGL instead of trusting the config.
      (window as any).__ctxLog = [];
      const orig = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        type: string,
        ...rest: any[]
      ) {
        (window as any).__ctxLog.push(type);
        return (orig as any).apply(this, [type, ...rest]);
      };
    });

    await page.goto('file://' + path.join(fixturesDir, `${name}.html`), {
      waitUntil: 'load',
    });

    // The renderer draws one frame, then stops its animation-frame loop for
    // non-animated scenes. Wait a few frames so that final frame is committed
    // to the canvas before capturing.
    await page.waitForFunction(
      () =>
        new Promise<void>((resolve) =>
          requestAnimationFrame(() =>
            requestAnimationFrame(() =>
              requestAnimationFrame(() => resolve())
            ))
        )
    );

    if (errors.length > 0) {
      throw new Error(
        `Page raised JS errors while rendering ${name}:\n` + errors.join('\n')
      );
    }

    // The pin is only worth having if it actually took effect: a fixture that
    // drifted to WebGPU would re-baseline this net against the wrong backend.
    // Assert on the context the browser really handed out, not on the config,
    // and check it *before* the pixel comparison so a wrong-engine run reports
    // "wrong engine" instead of a misleading pixel diff.
    const state = await page.evaluate(() => ({
      ctxLog: (window as any).__ctxLog ?? [],
      engine: (document as any).asy?.engine,
    }));
    expect(state.engine, `${name} must render through WebGL`).toBe('webgl');
    expect(state.ctxLog, `${name} must not claim a WebGPU context`).not.toContain('webgpu');
    expect(
      state.ctxLog.some((t: string) => t === 'webgl' || t === 'webgl2'),
      `${name} never created a WebGL context (got ${JSON.stringify(state.ctxLog)})`
    ).toBe(true);

    await expect(page.locator('canvas#Asymptote')).toHaveScreenshot(`${name}.png`);
  });
}
