import { defineConfig } from '@playwright/test';

// Structural WebGPU gate (phase 4).
//
// This is NOT a pixel gate. Headless Chromium + SwiftShader does not composite
// WebGPU output into a screenshot -- verified three ways: Playwright's
// screenshot (headless and headed-under-Xvfb both blank, while WebGL captures
// correctly in the same setup) and in-page readback via createImageBitmap /
// drawImage (blank for both engines). So pixel parity cannot be asserted here.
//
// What this DOES assert, against real Dawn, is everything naga cannot reach:
// bind group layouts, pipeline descriptors, vertex buffer layouts and the
// render pass. `requestAdapter()` works headlessly with
// `--enable-unsafe-webgpu`, so the engine genuinely initialises and draws --
// it is only the compositor capture that is unavailable.
//
// Kept in its own config (rather than a project in playwright.config.ts) so
// `npm run test:golden` keeps meaning exactly "WebGL goldens" and cannot
// silently start depending on a browser that happens to have WebGPU.
export default defineConfig({
  testDir: 'tests/webgpu',
  timeout: 30_000,
  use: {
    viewport: { width: 480, height: 360 },
    deviceScaleFactor: 1,
  },
  projects: [
    {
      name: 'webgpu',
      use: {
        browserName: 'chromium',
        launchOptions: {
          args: [
            // Without this the adapter is null and every test below would pass
            // vacuously via the WebGL delegate. The spec asserts the delegate
            // was NOT used, which is what keeps that honest.
            '--enable-unsafe-webgpu',
            '--enable-unsafe-swiftshader',
            '--force-color-profile=srgb',
            // Fixtures load from file:// and pull asygl.js from a sibling path.
            '--allow-file-access-from-files',
            '--hide-scrollbars',
            '--force-device-scale-factor=1',
          ],
        },
      },
    },
  ],
});
