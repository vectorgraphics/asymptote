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

      // ...but that listener is NOT enough on its own. Verified against Dawn:
      // a storage buffer over `maxStorageBufferBindingSize` is reported to the
      // error scope and the browser console, yet never raises `uncapturederror`
      // -- and `createBindGroup()` then returns an invalid object without
      // throwing, so the engine reaches "ready" and every draw silently fails.
      // That is exactly how a scene buffer 2048 B past Chrome's 128 MiB limit
      // once reached a real browser with this gate green.
      //
      // So record every buffer the engine allocates and check the size
      // invariant directly, independent of however Dawn chooses to report.
      (window as any).__gpuBuffers = [];
      if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createBuffer) {
        const origCreateBuffer = GPUDevice.prototype.createBuffer;
        GPUDevice.prototype.createBuffer = function (this: any, d: any) {
          // The device is the receiver of the first allocation; capturing it
          // here avoids wrapping navigator.gpu at all, so this works no matter
          // how the engine obtains its device.
          (window as any).__gpuDevice ??= this;
          (window as any).__gpuBuffers.push({
            label: d?.label ?? '',
            size: d?.size ?? 0,
            usage: d?.usage ?? 0,
          });
          return origCreateBuffer.call(this, d);
        };
      }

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
      gpuBuffers: (window as any).__gpuBuffers ?? [],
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

    // 3b. Every storage buffer fits the limits it was derived from. This is the
    //     invariant whose absence let an over-limit scene buffer through: the
    //     allocation succeeds, `createBindGroup()` silently returns an invalid
    //     object, and every draw fails behind a green gate. Asserting the sizes
    //     catches it even if a future Dawn stops surfacing the error anywhere.
    const limits = await page.evaluate(() => {
      const device = (window as any).__gpuDevice;
      if (!device) return null;
      return {
        maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
        maxBufferSize: device.limits.maxBufferSize,
      };
    });
    expect(limits, 'no GPUDevice was created -- did the engine fall back?').not.toBeNull();

    // GPUBufferUsage.STORAGE (spec value), so this selects the scene buffer and
    // any future storage allocation without hard-coding a label.
    const GPUBufferUsageSTORAGE = 0x0080;
    const storageBuffers = state.gpuBuffers.filter(
      (b: any) => (b.usage & GPUBufferUsageSTORAGE) !== 0
    );
    expect(storageBuffers.length, 'the engine allocated no storage buffer').toBeGreaterThan(0);
    for (const b of storageBuffers) {
      expect(
        b.size,
        `storage buffer "${b.label}" is ${b.size} B, over maxStorageBufferBindingSize ` +
          `(${limits.maxStorageBufferBindingSize})`
      ).toBeLessThanOrEqual(limits.maxStorageBufferBindingSize);
      expect(
        b.size,
        `storage buffer "${b.label}" is ${b.size} B, over maxBufferSize (${limits.maxBufferSize})`
      ).toBeLessThanOrEqual(limits.maxBufferSize);
    }

    // 4. No uncaught JS errors and no console errors.
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
}

// ---------------------------------------------------------------------------
// Phase 6: IBL over WebGPU
// ---------------------------------------------------------------------------
//
// The same structural gate, but with the scene asking for image-based lighting:
// the path phase 6 opened up, and the only one here that exercises the
// Float32->Float16 conversion, the mip-chain `writeTexture` calls and the
// shader's IBL sampling branch against real GPU textures.
//
// The EXR assets are stubbed, deliberately: `tinyexr.wasm` is not built anywhere
// in this repo (only `tinyexr.js`), the `.exr` files are not reachable from a
// file:// fixture, and a network dependency would make the gate flaky. What is
// stubbed is the *fetch and decode* layers; everything phase 6 actually changed
// -- conversion, texture creation, the queue writes, the bind group rebuild and
// the sampling -- is real engine code against a real Dawn device.

test('webgpu structural: ibl=true uploads the reflection mip chain and draws', async ({
  page,
}) => {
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
    // WebGPU validation and device errors surface here, not on the console --
    // the same listener the fixture tests above install, and for the same
    // reason. Without it this test would pass over a Dawn error silently,
    // which is precisely the failure mode the structural gate exists to catch.
    (window as any).__gpuErrors = [];
    window.addEventListener('uncapturederror', (e: any) => {
      (window as any).__gpuErrors.push(String(e?.error?.message ?? e));
    });

    // One log recording decodes, texture creation and canvas claims in the
    // order they happened, so the test can prove the maps were queued (see
    // assertion 3 below).
    (window as any).__order = [];
    (window as any).__textures = [];
    (window as any).__writes = [];

    const meta = new WeakMap<any, any>();

    if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createTexture) {
      const origCreateTexture = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (this: any, d: any) {
        const texture = origCreateTexture.call(this, d);
        meta.set(texture, d);
        (window as any).__textures.push({
          label: d?.label ?? '',
          size: d?.size ? Array.from(d.size) : null,
          mipLevelCount: d?.mipLevelCount ?? 1,
          format: d?.format ?? '',
        });
        (window as any).__order.push('texture:' + (d?.label ?? ''));
        return texture;
      };
    }

    if (typeof GPUQueue !== 'undefined' && GPUQueue.prototype?.writeTexture) {
      const origWriteTexture = GPUQueue.prototype.writeTexture;
      GPUQueue.prototype.writeTexture = function (
        this: any,
        dest: any,
        data: any,
        dataLayout: any,
        size: any
      ) {
        const label = meta.get(dest?.texture)?.label ?? '?';
        (window as any).__writes.push({
          label,
          mipLevel: dest?.mipLevel,
          size: size ? Array.from(size) : null,
          bytes: data?.byteLength ?? 0,
        });
        return origWriteTexture.call(this, dest, data, dataLayout, size);
      };
    }

    const origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      this: HTMLCanvasElement,
      type: string,
      ...rest: any[]
    ) {
      (window as any).__order.push('context:' + type);
      return (origGetContext as any).apply(this, [type, ...rest]);
    };

    // --- the stubbed asset library ---------------------------------------
    const dimsFor = (url: string): [number, number] => {
      const base = url.slice(url.lastIndexOf('/') + 1);
      if (base === 'refl.exr') return [4, 4]; // BRDF integration map
      if (base === 'diffuse.exr') return [16, 8]; // irradiance
      const m = /^refl(\d+)w?\.exr$/.exec(base);
      if (!m) return [1, 1];
      // The real `w` set is a mipmap pyramid (1024x512 down to 4x2). A smaller
      // one keeps the test fast, but the base still has to support nine mip
      // levels -- a 64x32 base only derives seven, and the engine would clamp
      // the chain and warn -- so this uses 256x128, whose natural chain is
      // exactly nine. Self-consistency with the derived sizes is what the
      // upload validates, not the absolute resolution.
      const level = parseInt(m[1], 10);
      return [Math.max(1, 256 >> level), Math.max(1, 128 >> level)];
    };

    (window as any).fetch = (req: any) => {
      const url = String(typeof req === 'string' ? req : req?.url ?? '');
      const bytes = new TextEncoder().encode(url);
      return Promise.resolve({ arrayBuffer: () => Promise.resolve(bytes.buffer) });
    };

    (window as any).Module = {
      EXRLoader: class {
        private w: number;
        private h: number;
        constructor(buf: ArrayBuffer) {
          const url = new TextDecoder().decode(buf);
          (window as any).__order.push('decode:' + url.slice(url.lastIndexOf('/') + 1));
          [this.w, this.h] = dimsFor(url);
        }
        width() {
          return this.w;
        }
        height() {
          return this.h;
        }
        // RGBA bytes, because dom/ibl-fetch's rgb() drops every fourth one and
        // the engine must therefore expand 3 -> 4 channels itself.
        getBytes() {
          return new Uint8Array(this.w * this.h * 4).fill(128);
        }
      },
    };

    // --- force the scene to request IBL ----------------------------------
    let v: any;
    Object.defineProperty(document, 'asy', {
      configurable: true,
      get: () => v,
      set: (o: any) => {
        v = o;
        if (!o) return;
        o.engine = 'webgpu';
        // The fixture writes `document.asy.ibl = false` *after* the bundle has
        // installed this object, and the gate reads W.ibl at webGLStart(). Pin
        // the property so no page write can switch IBL back off.
        Object.defineProperty(o, 'ibl', {
          configurable: true,
          get: () => true,
          set: () => {},
        });
      },
    });
  });

  await page.goto('file://' + path.join(fixturesDir, 'cube.html'), {
    waitUntil: 'load',
  });

  const claimed = await page
    .waitForFunction(
      () => (window as any).__order?.some((s: string) => s === 'context:webgpu'),
      undefined,
      { timeout: 15_000 }
    )
    .then(() => true)
    .catch(() => false);

  if (!claimed) {
    const order = await page.evaluate(() => (window as any).__order ?? []);
    throw new Error(`WebGPU engine never claimed a webgpu context: ${JSON.stringify(order)}`);
  }

  // Force one full drawScene() cycle: the IBL branch of fragment_lit only runs
  // when a draw is issued, and it is the part that samples the uploaded maps.
  await page.evaluate(() => {
    (window as any).updateScene?.();
  });
  await page.waitForTimeout(500);

  const state = await page.evaluate(() => ({
    gpuErrors: (window as any).__gpuErrors ?? [],
    order: (window as any).__order ?? [],
    textures: (window as any).__textures ?? [],
    writes: (window as any).__writes ?? [],
  }));

  // --- the assertions ---------------------------------------------------

  // 1. Real WebGPU, not the delegate (the same rule the fixture tests above
  //    enforce; without it a browser with no adapter would pass vacuously).
  expect(state.order).toContain('context:webgpu');
  expect(state.order).not.toContain('context:webgl');
  expect(state.order).not.toContain('context:webgl2');

  // 2. The whole asset library was fetched and decoded: 9 reflection levels
  //    plus the irradiance and BRDF maps.
  const decodes = state.order.filter((s: string) => s.startsWith('decode:'));
  expect(decodes.length, 'the IBL bootstrap did not run').toBe(11);

  // 3. THE TIMING FIX, observed. Every decode finished before the engine
  //    created its first IBL texture, so `setIBLMaps` necessarily landed on an
  //    engine with no device yet and had to be queued. This is not a race the
  //    test hopes to win: the bootstrap runs entirely on microtasks during
  //    webGLStart(), while device acquisition cannot resume until the adapter
  //    IPC callback runs, which is a later task. An engine that dropped the
  //    maps instead of queueing them would fail here.
  const lastDecode = state.order.map((s: string) => s.startsWith('decode:')).lastIndexOf(true);
  const firstIblTexture = state.order
    .map((s: string) => s === 'texture:asygl-ibl-refl')
    .indexOf(true);
  expect(firstIblTexture, 'no IBL texture was ever created').toBeGreaterThan(-1);
  expect(
    lastDecode,
    'IBL maps were decoded after the device came up -- the queue path was not exercised'
  ).toBeLessThan(firstIblTexture);

  // 4. The reflection environment is one texture_2d with a mip level per
  //    roughness step, in rgba16float -- not a 2d-array, not a 1x1 placeholder.
  const reflUploads = state.textures.filter(
    (t: any) => t.label === 'asygl-ibl-refl' && t.mipLevelCount > 1
  );
  expect(reflUploads.length, 'no reflection mip chain was uploaded').toBe(1);
  expect(reflUploads[0].size).toEqual([256, 128]);
  expect(reflUploads[0].mipLevelCount).toBe(9);
  expect(reflUploads[0].format).toBe('rgba16float');

  // 5. One write per mip level, each at the size the chain derives for it.
  const reflWrites = state.writes.filter((w: any) => w.label === 'asygl-ibl-refl');
  expect(reflWrites.map((w: any) => w.mipLevel)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
  expect(reflWrites.map((w: any) => w.size)).toEqual([
    [256, 128, 1],
    [128, 64, 1],
    [64, 32, 1],
    [32, 16, 1],
    [16, 8, 1],
    [8, 4, 1],
    [4, 2, 1],
    [2, 1, 1],
    [1, 1, 1],
  ]);
  // rgba16float is 8 bytes per texel, so this is the evidence that the
  // conversion ran and really expanded the decoder's 3 channels to 4.
  for (const w of reflWrites) {
    expect(w.bytes).toBe(w.size[0] * w.size[1] * 8);
  }

  // 6. The two single-level maps are present at their decoded sizes.
  const diffuse = state.textures.filter((t: any) => t.label === 'asygl-ibl-diffuse');
  const brdf = state.textures.filter((t: any) => t.label === 'asygl-ibl-brdf');
  expect(diffuse[diffuse.length - 1].size).toEqual([16, 8]);
  expect(brdf[brdf.length - 1].size).toEqual([4, 4]);

  // 7. No validation errors, no JS errors, and no engine complaints -- in
  //    particular the "level N is WxH, expected WxH" warning, which is how a
  //    dimension mismatch in the chain would surface.
  expect(
    warnings.filter((w) => /IBL reflection|asygl/i.test(w)),
    `unexpected IBL warnings:\n${warnings.join('\n')}`
  ).toEqual([]);
  // Dawn reports texture/validation failures to the error scope, which neither
  // `console` nor `pageerror` sees. This is the assertion that would have
  // caught an allocation failure on the uploaded maps.
  expect(state.gpuErrors, 'uncaptured WebGPU errors').toEqual([]);
  expect(pageErrors).toEqual([]);
  expect(consoleErrors).toEqual([]);
});
