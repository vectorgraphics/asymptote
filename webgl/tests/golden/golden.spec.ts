import { test, expect } from '@playwright/test';
import path from 'node:path';

// Golden render test (Invariant 2). One test per fixture: load the checked-in
// HTML (which references the locally-built base/webgl/asygl.js by relative
// path) over file://, let the renderer draw its single static frame, then assert
// the <canvas> pixels match the committed baseline *exactly*.
const fixturesDir = path.join(__dirname, 'fixtures');

const fixtures = ['cube', 'sphere', 'tube', 'colored', 'points', 'ortho', 'beziertriangle'];

for (const name of fixtures) {
  test(`golden: ${name}`, async ({ page }) => {
    const errors: string[] = [];
    // Fail loudly if the renderer throws while building/drawing the scene
    // (e.g. the SwiftShader WebGL context fails) instead of capturing a blank.
    page.on('pageerror', (err) => errors.push(String(err)));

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

    await expect(page.locator('canvas#Asymptote')).toHaveScreenshot(`${name}.png`);
  });
}
