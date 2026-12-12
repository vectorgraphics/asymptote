// AsyGL -- the shipped default, left to its own devices (phase 5).
//
// `golden.spec.ts` pins `engine='webgl'` so the WebGL pixel net stays a WebGL
// net. That is necessary but not sufficient: since D1 a page that sets no
// engine gets WebGPU where one exists, and on a browser without an adapter it
// gets there through the D0 fallback. Nothing else in the suite exercises that
// path *without forcing a redraw*.
//
// It matters because device acquisition is asynchronous. `init()` returns
// before the engine can draw, and a static scene draws exactly one frame before
// stopping its requestAnimationFrame loop -- so the early frames are no-ops and,
// without a redraw signal, nothing ever replaces them. The canvas is left
// untouched: opaque black, because `background[3] === 1` makes the context
// opaque. Every fixture rendered blank that way before `Renderer.onReady`
// existed, and every automated gate stayed green, because the structural WebGPU
// track forces `updateScene()` and the golden track pins WebGL.
//
// So: load a fixture with NO engine pin, let the fallback land on its own, and
// require the pixels to match the very same committed baseline. This is the gate
// that would have caught it.
import { test, expect } from '@playwright/test';
import path from 'node:path';

const fixturesDir = path.join(__dirname, 'fixtures');

const fixtures = ['cube', 'sphere', 'tube', 'colored', 'points', 'ortho', 'beziertriangle'];

for (const name of fixtures) {
  test(`default engine renders the WebGL baseline: ${name}`, async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(String(err)));

    await page.addInitScript(() => {
      // Record every canvas context type, so the test can prove which engine
      // actually ran instead of assuming the environment has no adapter.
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

    // Deliberately no `document.asy` trap and no engine pin: whatever the
    // factory picks for an absent `engine` is what gets tested.
    await page.goto('file://' + path.join(fixturesDir, `${name}.html`), {
      waitUntil: 'load',
    });

    // Acquisition is async (D0). Wait for it to settle and hand the canvas to
    // whichever engine won, rather than racing it with a fixed timeout.
    await page.waitForFunction(
      () => {
        const log = (window as any).__ctxLog ?? [];
        return log.some((t: string) => t === 'webgl' || t === 'webgl2' || t === 'webgpu');
      },
      undefined,
      { timeout: 15_000 }
    );

    // Let the redraw that `onReady` triggered actually commit.
    await page.waitForFunction(
      () =>
        new Promise<void>((resolve) =>
          requestAnimationFrame(() =>
            requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
          )
        )
    );

    if (errors.length > 0) {
      throw new Error(
        `Page raised JS errors while rendering ${name}:\n` + errors.join('\n')
      );
    }

    const state = await page.evaluate(() => ({
      ctxLog: (window as any).__ctxLog ?? [],
      engine: (document as any).asy?.engine,
    }));

    // The fixture sets no engine, so the field must still be unset -- if this
    // ever fails, something started writing the choice and this test is no
    // longer testing the default.
    expect(state.engine, `${name} must not pin an engine`).toBeUndefined();

    // This config launches without --enable-unsafe-webgpu, so there is no
    // adapter and the default must arrive here through the D0 fallback. If a
    // future environment does expose one, the pixels below would be WebGPU's,
    // which headless cannot composite -- fail loudly instead of comparing
    // garbage.
    expect(
      state.ctxLog,
      `${name}: expected the D0 WebGL fallback, got ${JSON.stringify(state.ctxLog)}`
    ).not.toContain('webgpu');
    expect(
      state.ctxLog.some((t: string) => t === 'webgl' || t === 'webgl2'),
      `${name} never reached a WebGL context (got ${JSON.stringify(state.ctxLog)})`
    ).toBe(true);

    // The actual regression: the default path must produce the same pixels as
    // the pinned WebGL track, from the same committed baseline.
    await expect(page.locator('canvas#Asymptote')).toHaveScreenshot(`${name}.png`);
  });
}
