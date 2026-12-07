import { defineConfig } from '@playwright/test';

// Golden render harness (Invariant 2). It loads the checked-in HTML fixtures
// (which reference the locally-built base/webgl/asygl.js by relative path) in
// a headless Chromium and asserts the <canvas> pixels match committed baselines
// *exactly*.
//
// Determinism: the launch args pin the software WebGL (SwiftShader) path and a
// fixed sRGB color profile so renders do not vary with the local GPU. Combined
// with a fixed viewport + deviceScaleFactor 1 and maxDiffPixelRatio 0, a golden
// mismatch is a real renderer regression, not platform noise.
export default defineConfig({
  testDir: 'tests/golden',
  timeout: 30_000,
  // Commit baseline screenshots under tests/golden/__screenshots__/ (see plan).
  // {testDir} resolves to an absolute path, so this whole path is absolute.
  snapshotPathTemplate:
    '{testDir}/__screenshots__/{arg}-{projectName}-{platform}{ext}',
  // Exact pixel match: prefer forcing the software path over loosening this.
  expect: {
    toHaveScreenshot: {
      maxDiffPixelRatio: 0,
    },
  },
  use: {
    viewport: { width: 480, height: 360 },
    deviceScaleFactor: 1,
  },
  projects: [
    {
      name: 'chromium',
      use: {
        browserName: 'chromium',
        launchOptions: {
          args: [
            // Pinned software GL (SwiftShader) for deterministic WebGL output.
            '--use-angle=swiftshader-webgl',
            '--enable-unsafe-swiftshader',
            '--force-color-profile=srgb',
            '--disable-gpu',
            // Fixtures are loaded from file:// and load asygl.js from a sibling
            // file:// path, so cross-file access must be allowed.
            '--allow-file-access-from-files',
            // Keep the captured canvas free of scrollbars / DPR surprises.
            '--hide-scrollbars',
            '--force-device-scale-factor=1',
          ],
        },
      },
    },
  ],
});
