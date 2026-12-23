// AsyGL -- structural WebGPU gate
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
// failure mode this gate exists to catch.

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
// OIT: the opaque pass's two colour attachments
// ---------------------------------------------------------------------------
//
// The opaque pass carries *two* colour attachments -- the surface plus the
// opaque-capture texture -- and the WebGPU rule that follows from it is that a
// pipeline may not declare fewer fragment targets than the pass has attachments,
// while declaring both with no mask while the shader only outputs `@location(0)`
// makes the pipeline itself invalid. So two targets with `writeMask: 0` on the
// second is the only shape that works.
//
// The fixture tests above would already fail if Dawn rejected any of that (a
// validation error reaches `uncapturederror`), but "did not error" does not show
// that the attachment was allocated at the canvas size in `rgba32float`, nor
// that it is really the *second* attachment of the pass. This test asserts the
// shape directly, the way the IBL test below asserts exact mip levels.
//
// Measured on this device (Dawn/SwiftShader, headless), with a validation error
// scope pushed around each case:
//
//   1 target,  2 attachments            -> "Attachment state ... is not
//                                           compatible ... expects ...
//                                           colorTargets: [0=BGRA8Unorm,
//                                           1=RGBA32Float] ... has ...
//                                           colorTargets: [0=BGRA8Unorm]"
//   2 targets, second writeMask 0       -> no error            (what we build)
//   2 targets, no mask, one shader output -> invalid pipeline
//
// The same mismatch raised with *no* scope pushed produced nothing JS could see:
// no `uncapturederror` on the device or on `window`, no console error. So the
// "no uncaptured errors" assertion in the fixture tests cannot catch this class
// of problem -- which is why the assertions below are about descriptors rather
// than about the absence of an error. Do not weaken them into one.

test('webgpu structural: opaque pass carries surface + rgba32float capture', async ({ page }) => {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];

  page.on('pageerror', (err) => pageErrors.push(String(err)));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });

  await page.addInitScript(() => {
    (window as any).__gpuErrors = [];
    window.addEventListener('uncapturederror', (e: any) => {
      (window as any).__gpuErrors.push(String(e?.error?.message ?? e));
    });

    // Pass descriptors, recorded at the prototype so this works no matter how
    // the engine obtains its encoder -- the same trick the fixture tests use for
    // createBuffer. Only the fields the assertions read are copied out: a
    // descriptor holds live GPU objects that cannot cross the boundary.
    (window as any).__passes = [];
    if (typeof GPUCommandEncoder !== 'undefined' && GPUCommandEncoder.prototype?.beginRenderPass) {
      const origBegin = GPUCommandEncoder.prototype.beginRenderPass;
      GPUCommandEncoder.prototype.beginRenderPass = function (this: any, d: any) {
        (window as any).__passes.push({
          colorAttachments: (d?.colorAttachments ?? []).map((a: any) => ({
            clearValue: a?.clearValue ? { ...a.clearValue } : null,
            loadOp: a?.loadOp ?? '',
            storeOp: a?.storeOp ?? '',
          })),
          colorAttachmentCount: (d?.colorAttachments ?? []).length,
          hasDepth: !!d?.depthStencilAttachment,
          depthLoadOp: d?.depthStencilAttachment?.depthLoadOp ?? '',
        });
        return origBegin.call(this, d);
      };
    }

    // Texture descriptors, for the capture allocation itself.
    (window as any).__textures = [];
    if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createTexture) {
      const origCreateTexture = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (this: any, d: any) {
        (window as any).__textures.push({
          label: d?.label ?? '',
          format: d?.format ?? '',
          size: d?.size ? Array.from(d.size) : null,
          usage: d?.usage ?? 0,
        });
        return origCreateTexture.call(this, d);
      };
    }

    // Pipeline descriptors, for the two-target rule.
    (window as any).__pipelines = [];
    if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createRenderPipeline) {
      const origCreatePipeline = GPUDevice.prototype.createRenderPipeline;
      GPUDevice.prototype.createRenderPipeline = function (this: any, d: any) {
        (window as any).__pipelines.push({
          label: d?.label ?? '',
          fragmentEntryPoint: d?.fragment?.entryPoint ?? '',
          targets: (d?.fragment?.targets ?? []).map((t: any) => ({
            format: t?.format ?? '',
            writeMask: t?.writeMask ?? null,
            hasBlend: !!t?.blend,
          })),
        });

        return origCreatePipeline.call(this, d);
      };
    }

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

  await page.goto('file://' + path.join(fixturesDir, 'cube.html'), {
    waitUntil: 'load',
  });

  const claimed = await page
    .waitForFunction(() => (window as any).__pipelines?.length > 0, undefined, { timeout: 15_000 })
    .then(() => true)
    .catch(() => false);
  if (!claimed) throw new Error('no render pipeline was ever created for cube.html');

  // Force a full frame: the pass descriptors only exist once something draws.
  await page.evaluate(() => {
    (window as any).updateScene?.();
  });
  await page.waitForTimeout(500);

  const state = await page.evaluate(() => ({
    gpuErrors: (window as any).__gpuErrors ?? [],
    passes: (window as any).__passes ?? [],
    textures: (window as any).__textures ?? [],
    pipelines: (window as any).__pipelines ?? [],
    canvasWidth: (document.getElementById('Asymptote') as HTMLCanvasElement)?.width,
    canvasHeight: (document.getElementById('Asymptote') as HTMLCanvasElement)?.height,
  }));

  // 1. The capture attachment exists: rgba32float (5 -- no half-float, because
  //    alpha carries the depth sentinel), canvas-sized, and usable as an
  //    attachment.
  const capture = state.textures.filter((t: any) => t.label === 'asygl-opaque-capture');
  expect(capture.length, 'no opaque-capture texture was allocated').toBe(1);
  expect(capture[0].format).toBe('rgba32float');
  expect(capture[0].size).toEqual([state.canvasWidth, state.canvasHeight]);
  expect(capture[0].usage & 0x00000010 /* RENDER_ATTACHMENT */).toBeTruthy();

  // 2. Every pipeline declares both targets -- a pipeline may not declare fewer
  //    than the pass has attachments -- and every one of them belongs to the opaque
  //    pass, so all of them write the second: they name capture.wgsl's entry points
  //    and leave attachment 1 unmasked. Nothing is drawn inside the transparency
  //    window any more, so no variant masks it off. Dawn would have rejected an
  //    incompatible pairing at draw time; this says which shape was built.
  expect(state.pipelines.length).toBe(7);
  for (const p of state.pipelines) {
    expect(p.targets, p.label).toHaveLength(2);
    expect(p.targets[1].format, p.label).toBe('rgba32float');
    expect(p.targets[1].hasBlend, p.label).toBe(false);
    expect(p.targets[0].writeMask, p.label).toBeNull();
    // Everything blends over what is already in the frame except pixel markers,
    // which GL and Vulkan draw opaque.
    expect(p.targets[0].hasBlend, p.label).toBe(p.label !== 'asygl-pixel');
    expect(p.targets[1].writeMask, p.label).toBeNull();
    // An unmasked attachment 1 needs a shader that outputs @location(1), which only
    // a `*_capture` entry point does.
    expect(p.fragmentEntryPoint.endsWith('_capture'), p.label).toBe(true);
  }
  // cube.html is opaque, so nothing here builds the OIT pipelines at all -- the
  // count and store ones are lazy, and an opaque-only scene pays for neither.
  expect(state.pipelines.map((p: any) => p.label)).not.toContain('asygl-oit-store');


  // 3. The opaque pass carries two colour attachments, the second cleared to the
  //    `a == 0` "nothing opaque here" sentinel (2) and stored for a later pass.
  //    Filtered on the attachment count rather than taken as passes[0]: the
  //    format probe opens its own 1x1 pass, which legitimately has one.
  const opaque = state.passes.filter((p: any) => p.colorAttachmentCount === 2);
  expect(opaque.length, 'no two-attachment render pass was opened').toBeGreaterThan(0);
  for (const p of opaque) {
    expect(p.colorAttachments[1].clearValue.a).toBe(0);
    expect(p.colorAttachments[1].storeOp).toBe('store');
    // 6: only the opaque pass touches depth, and it clears it.
    expect(p.hasDepth).toBe(true);
    expect(p.depthLoadOp).toBe('clear');
  }

  // 4. Nothing else regressed: no validation errors, no JS or console errors.
  expect(state.gpuErrors, 'uncaptured WebGPU errors').toEqual([]);
  expect(pageErrors).toEqual([]);
  expect(consoleErrors).toEqual([]);
});

// ---------------------------------------------------------------------------
// The same gate for a scene Asymptote says has nothing to composite
// ---------------------------------------------------------------------------
//
// Such a scene needs no opaque base, so the engine builds its pipelines without one
// and draws with capture.wgsl's other pair of entry points. That is only correct if a
// pass and the pipelines drawing into it agree on how many attachments there are,
// which is a device-side question -- naga validates a module on its own, and says
// nothing about a pass. Here it is Dawn answering.

test('webgpu structural: an opaque scene draws without the capture attachment', async ({
  page,
}) => {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];

  page.on('pageerror', (err) => pageErrors.push(String(err)));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });

  await page.addInitScript(() => {
    (window as any).__gpuErrors = [];
    window.addEventListener('uncapturederror', (e: any) => {
      (window as any).__gpuErrors.push(String(e?.error?.message ?? e));
    });

    (window as any).__passes = [];
    const origBegin = GPUCommandEncoder.prototype.beginRenderPass;
    GPUCommandEncoder.prototype.beginRenderPass = function (this: any, d: any) {
      (window as any).__passes.push({
        label: d?.label ?? '',
        colorAttachmentCount: (d?.colorAttachments ?? []).length,
      });
      return origBegin.call(this, d);
    };

    (window as any).__textures = [];
    const origCreateTexture = GPUDevice.prototype.createTexture;
    GPUDevice.prototype.createTexture = function (this: any, d: any) {
      (window as any).__textures.push({ label: d?.label ?? '', format: d?.format ?? '' });
      return origCreateTexture.call(this, d);
    };

    (window as any).__pipelines = [];
    const origCreatePipeline = GPUDevice.prototype.createRenderPipeline;
    GPUDevice.prototype.createRenderPipeline = function (this: any, d: any) {
      (window as any).__pipelines.push({
        label: d?.label ?? '',
        fragmentEntryPoint: d?.fragment?.entryPoint ?? '',
        targetCount: (d?.fragment?.targets ?? []).length,
      });
      return origCreatePipeline.call(this, d);
    };

    // The emitter's verdict on this page, and WebGPU by name so the fast path cannot
    // decide it for us: the point is what the engine does *with* the flag.
    let v: any;
    Object.defineProperty(document, 'asy', {
      configurable: true,
      get: () => v,
      set: (o: any) => {
        v = o;
        if (o) {
          o.engine = 'webgpu';
          o.opaque = true;
        }
      },
    });
  });

  await page.goto('file://' + path.join(fixturesDir, 'cube.html'), {
    waitUntil: 'load',
  });

  const claimed = await page
    .waitForFunction(() => (window as any).__pipelines?.length > 0, undefined, { timeout: 15_000 })
    .then(() => true)
    .catch(() => false);
  if (!claimed) throw new Error('no render pipeline was ever created for cube.html');

  await page.evaluate(() => {
    (window as any).updateScene?.();
  });
  await page.waitForTimeout(500);

  const state = await page.evaluate(() => ({
    gpuErrors: (window as any).__gpuErrors ?? [],
    passes: (window as any).__passes ?? [],
    textures: (window as any).__textures ?? [],
    pipelines: (window as any).__pipelines ?? [],
  }));

  // 1. No opaque base, and no question about its format either: not one rgba32float
  //    texture, not even the probe's 1x1. The verdict is read by `createCaptureView()`
  //    alone, and this scene builds no attachment for it to guard.
  expect(
    state.textures.filter((t: any) => /capture/.test(t.label)),
    'an opaque scene still asked the device about the capture format'
  ).toHaveLength(0);
  expect(state.textures.filter((t: any) => t.format === 'rgba32float')).toHaveLength(0);


  // 2. Every pipeline declares one target and names a fragment stage that writes only
  //    it -- the pair has to agree, or Dawn rejects the pass.
  expect(state.pipelines.length).toBeGreaterThan(0);
  for (const p of state.pipelines) {
    expect(p.targetCount, p.label).toBe(1);
    expect(p.fragmentEntryPoint, p.label).not.toContain('_capture');
  }

  // 3. The passes that drew agree with them: one colour attachment each.
  const opaque = state.passes.filter((p: any) => p.label === 'asygl-opaque');
  expect(opaque.length, 'the frame never opened an opaque pass').toBeGreaterThan(0);
  for (const p of opaque) expect(p.colorAttachmentCount).toBe(1);

  // 4. And Dawn had nothing to say about it.
  expect(state.gpuErrors, 'uncaptured WebGPU errors').toEqual([]);
  expect(pageErrors).toEqual([]);
  expect(consoleErrors).toEqual([]);
});

// ---------------------------------------------------------------------------
// Phase 6: IBL over WebGPU
// ---------------------------------------------------------------------------
//
// The same structural gate, but with the scene asking for image-based lighting:
// the path IBL opened up, and the only one here that exercises the
// Float32->Float16 conversion, the mip-chain `writeTexture` calls and the
// shader's IBL sampling branch against real GPU textures.
//
// The EXR assets are stubbed, deliberately: `tinyexr.wasm` is not built anywhere
// in this repo (only `tinyexr.js`), the `.exr` files are not reachable from a
// file:// fixture, and a network dependency would make the gate flaky. What is
// stubbed is the *fetch and decode* layers; everything else the engine actually changed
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

  // Force one full drawScene() cycle: the IBL branch of `shadeLit` only runs when
  // a draw is issued, and it is the part that samples the uploaded maps.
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

// ---------------------------------------------------------------------------
// OIT: the count pass and the three reductions actually run
// ---------------------------------------------------------------------------
//
// "Counters and offsets match a CPU reference on a synthetic scene" is carried by
// `tests/engine/webgpu-oit-count.test.ts`. What that cannot show is whether the
// engine reaches the kernels at all -- and a previous phase measured that "no
// uncaptured errors" proves very little on this device, so a frame that silently
// skipped the whole prepass would sail through the fixture tests above.
//
// This asserts the shape instead, against real Dawn: that a transparent frame
// opens a render pass with no attachments of any kind -- no colour, and
// deliberately no depth, which is what makes it count every fragment rather than
// depend on two sets of depth state agreeing -- that the OIT buffers exist at a
// size consistent with the `(width+1)*(height+1)` rule these buffers are sized
// from, and that all three reductions dispatched.
//
// `colored` is the fixture: its patches are drawn with `opacity(0.3)`, so core
// routes them to `transparentData` and opens the window.

test('webgpu structural: a transparent frame counts, reduces, stores and composites', async ({
  page,
}) => {

  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];
  const warnings: string[] = [];

  page.on('pageerror', (err) => pageErrors.push(String(err)));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
    if (msg.type() === 'warning') warnings.push(msg.text());
  });

  await page.addInitScript(() => {
    (window as any).__gpuErrors = [];
    window.addEventListener('uncapturederror', (e: any) => {
      (window as any).__gpuErrors.push(String(e?.error?.message ?? e));
    });


    // --- the one stubbed layer in this test ---------------------------------
    //
    // This environment cannot map a buffer *at all*: `mapAsync` rejects with "A
    // valid external Instance reference no longer exists" for any freshly created
    // MAP_READ buffer, whether the engine made it or a bare test did. The feedback
    // read-back is how `sum3`'s total reaches the CPU, so without it the PSI arrays
    // are never sized and the store pass never opens -- the rest of the frame would
    // still be real, and the one thing this gate checks would go unverified.

    //
    // So the transport is stubbed and only the transport: it supplies a total, and
    // everything downstream of it -- the growth, the real fragment/depth
    // allocations, the store pipeline's bind group and the draw itself -- runs
    // against real Dawn objects on real buffers.
    if (typeof GPUBuffer !== 'undefined' && GPUBuffer.prototype?.mapAsync) {
      const mapped = new WeakMap<object, ArrayBuffer>();
      GPUBuffer.prototype.mapAsync = async function (this: object) {
        const range = new ArrayBuffer(8);
        // `size` then `fragments`, the two u32 sum3 writes. 64 fragments is more
        // than this fixture's two patches produce, so the growth it drives is not
        // tuned to make an assertion pass.
        new DataView(range).setUint32(4, 64, true);
        mapped.set(this, range);
      };
      GPUBuffer.prototype.getMappedRange = function (this: object) {
        return mapped.get(this) ?? new ArrayBuffer(8);
      };
      GPUBuffer.prototype.unmap = function () {};
    }

    // Pass structure, recorded at the prototype so it holds however the engine
    // obtains its encoder. Only plain data crosses the boundary.


    (window as any).__passes = [];
    (window as any).__computePasses = [];
    // One interleaved log of every pass, so the *order* the frame opens them in is
    // assertable and not merely inferable from two separate lists.
    (window as any).__order = [];
    if (typeof GPUCommandEncoder !== 'undefined') {
      const origRender = GPUCommandEncoder.prototype.beginRenderPass;

      GPUCommandEncoder.prototype.beginRenderPass = function (this: any, d: any) {
        const record: any = {
          label: d?.label ?? '',
          colorAttachmentCount: (d?.colorAttachments ?? []).length,
          // Phase 5's composite loads the surface rather than clearing it -- a pixel with
          // no list is discarded and has to keep the opaque pass's work -- so the load op
          // is part of what this gate asserts, not incidental.
          colorAttachmentLoadOps: (d?.colorAttachments ?? []).map((a: any) => a?.loadOp ?? ''),
          // ...and the count/store passes discard theirs: they exist to make the pass
          // legal, not to write anything.
          colorAttachmentStoreOps: (d?.colorAttachments ?? []).map((a: any) => a?.storeOp ?? ''),
          hasDepth: !!d?.depthStencilAttachment,
          pipelines: [] as string[],
          draws: 0,
          /** `draw()` calls, as opposed to `drawIndexed()`: the composite is the one pass
           *  here that draws a bare triangle with no index buffer. */
          plainDraws: 0,
        };
        (window as any).__passes.push(record);
        (window as any).__order.push('render:' + (d?.label ?? ''));
        const pass = origRender.call(this, d);

        const origSetPipeline = pass.setPipeline.bind(pass);
        pass.setPipeline = (p: any) => {
          record.pipelines.push(p?.label ?? '?');
          return origSetPipeline(p);
        };
        const origDrawIndexed = pass.drawIndexed.bind(pass);
        pass.drawIndexed = (...args: any[]) => {
          record.draws++;
          return origDrawIndexed(...args);
        };
        const origDraw = pass.draw.bind(pass);
        pass.draw = (...args: any[]) => {
          record.draws++;
          record.plainDraws++;
          return origDraw(...args);
        };
        return pass;
      };

      const origCompute = GPUCommandEncoder.prototype.beginComputePass;
      GPUCommandEncoder.prototype.beginComputePass = function (this: any, d: any) {
        const record: any = { label: d?.label ?? '', dispatches: [] as number[][] };
        (window as any).__computePasses.push(record);
        (window as any).__order.push('compute:' + (d?.label ?? ''));
        const pass = origCompute.call(this, d);

        const origDispatch = pass.dispatchWorkgroups.bind(pass);
        pass.dispatchWorkgroups = (x: number, y: number, z: number) => {
          record.dispatches.push([x, y, z]);
          return origDispatch(x, y, z);
        };
        return pass;
      };
    }

    (window as any).__buffers = [];
    if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createBuffer) {
      const origCreateBuffer = GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer = function (this: any, d: any) {
        (window as any).__buffers.push({
          label: d?.label ?? '',
          size: d?.size ?? 0,
          usage: d?.usage ?? 0,
        });
        return origCreateBuffer.call(this, d);
      };
    }

    // The capture attachment, so the counter buffer's size can be checked against
    // the *same* canvas rather than against a recomputed layout. Its usage is recorded
    // too: the composite binds it as a texture, which the descriptor has to have asked for.
    (window as any).__capture = null;
    (window as any).__captureUsage = 0;
    if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createTexture) {
      const origCreateTexture = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (this: any, d: any) {
        if ((d?.label ?? '') === 'asygl-opaque-capture') {
          (window as any).__capture = d?.size ? Array.from(d.size) : null;
          (window as any).__captureUsage = d?.usage ?? 0;
        }
        return origCreateTexture.call(this, d);
      };
    }


    let v: any;
    Object.defineProperty(document, 'asy', {
      configurable: true,
      get: () => v,
      set: (o: any) => {
        v = o;
        if (o) o.engine = 'webgpu';
      },
    });

    // "webgpu" in this log proves the engine configured a real surface; a
    // "webgl"/"webgl2" entry would mean the D0 delegate took over and none of
    // the assertions below could mean anything.
    (window as any).__ctxLog = [];
    const origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (
      this: HTMLCanvasElement,
      type: string,
      ...rest: any[]
    ) {
      (window as any).__ctxLog.push(type);
      return (origGetContext as any).apply(this, [type, ...rest]);
    };
  });

  await page.goto('file://' + path.join(fixturesDir, 'colored.html'), {
    waitUntil: 'load',
  });

  // Device acquisition is async (D0), and the first frame is drawn before it
  // settles. Wait for the surface to be claimed, then force one more full cycle
  // -- pipelines and pass descriptors are only validated when a draw is issued,
  // so without this the gate would not see the prepass at all.
  const claimed = await page
    .waitForFunction(() => (window as any).__ctxLog?.includes('webgpu'), undefined, {
      timeout: 15_000,
    })
    .then(() => true)
    .catch(() => false);

  if (!claimed) {
    const ctxLog = await page.evaluate(() => (window as any).__ctxLog ?? []);
    throw new Error(
      `WebGPU engine never claimed a webgpu context. Contexts handed out: ` +
        `${JSON.stringify(ctxLog)}. An empty list means the engine fell back ` +
        `before configuring a surface.`
    );
  }

  // Several frames, not one. The PSI fragment arrays are allocated from a frame's
  // feedback read back after its submit, and a static scene stops asking for frames
  // once it is drawn -- so the store pass can only appear on a frame that follows
  // the read-back, which means poking the scene rather than waiting for a loop that
  // will not come.
  for (let frame = 0; frame < 4; ++frame) {
    await page.evaluate(() => {
      (window as any).updateScene?.();
    });
    await page.waitForTimeout(80);
  }

  const state = await page.evaluate(() => ({
    gpuErrors: (window as any).__gpuErrors ?? [],
    buffers: (window as any).__buffers ?? [],

    passes: (window as any).__passes ?? [],
    computePasses: (window as any).__computePasses ?? [],
    order: (window as any).__order ?? [],
    capture: (window as any).__capture ?? null,
    captureUsage: (window as any).__captureUsage ?? 0,
    ctxLog: (window as any).__ctxLog ?? [],
  }));



  // 1. Real WebGPU, not the D0 delegate -- without this every assertion below
  //    could be describing a WebGL frame.
  expect(state.ctxLog).toContain('webgpu');
  expect(state.ctxLog, 'engine must not fall back to WebGL').not.toContain('webgl');
  expect(state.ctxLog, 'engine must not fall back to WebGL2').not.toContain('webgl2');
  expect(state.gpuErrors, 'uncaptured WebGPU errors').toEqual([]);

  // That last line is weaker than it looks, and the reason is worth knowing before
  // trying to strengthen it. Every validation error this frame produced so far -- an
  // attachment-free render pass, an unbound compute dispatch, a capture binding declared
  // with the wrong sample type -- invalidated the command buffer while raising nothing on
  // `uncapturederror`, and an explicit error scope is no better here: with the engine's
  // acquisition sequence this backend answers `popErrorScope()` with an OperationError
  // ("Instance dropped") instead of a verdict, so a gate cannot ask. What follows therefore
  // asserts the *descriptors* -- what the engine builds -- rather than the absence of an
  // error, which is the only channel that has ever worked on this device.

  // 2. The count pass ran, and it writes nothing: one colour target, discarded, and
  //    no depth attachment -- which is what makes it see every fragment rather than
  //    depending on two sets of depth state agreeing. A pass with *no* attachment is
  //    not an option; Dawn rejects it and takes the frame with it.
  const countPasses = state.passes.filter((p: any) => p.label === 'asygl-oit-count');
  expect(
    countPasses.length,
    'no count pass was opened. Render passes seen: ' +
      JSON.stringify(state.passes) +
      '; OIT buffers seen: ' +
      JSON.stringify(state.buffers.filter((b: any) => b.label.startsWith('asygl-oit')))
  ).toBeGreaterThan(0);
  for (const p of countPasses) {
    expect(p.colorAttachmentCount, 'count pass attachments').toBe(1);
    expect(p.colorAttachmentStoreOps).toEqual(['discard']);
    expect(p.hasDepth, 'count pass must not test depth').toBe(false);
  }

  // 3. All three reductions dispatched, in order, and sum2 is the single-workgroup
  //    scan whatever the canvas is. More than one frame may have been drawn --
  //    acquisition settles after the first -- so the triples repeat; what matters
  //    is that every group of three is in that order and none is skipped.
  const labels: string[] = state.computePasses.map((p: any) => p.label);
  expect(labels.length, 'no reduction dispatched').toBeGreaterThan(0);
  expect(labels.length % 3).toBe(0);
  for (let i = 0; i < labels.length; i += 3) {
    expect(labels.slice(i, i + 3)).toEqual([
      'asygl-oit-sum1',
      'asygl-oit-sum2',
      'asygl-oit-sum3',
    ]);
  }
  const [sum1, sum2, sum3] = state.computePasses;
  expect(sum1.dispatches).toHaveLength(1);
  expect(sum2.dispatches).toEqual([[1, 1, 1]]);
  expect(sum3.dispatches).toEqual(sum1.dispatches);
  // One workgroup per GROUP_SIZE span of count[], so a non-empty canvas is at
  // least one -- and the two that scale with the pixel count agree.
  expect(sum1.dispatches[0][0]).toBeGreaterThanOrEqual(1);

  // 3b. Phase 4: the store pass ran too, over the same geometry and after the
  //     reductions. `lastIndexOf` per needle because several frames were drawn --
  //     acquisition settles after the first -- and what matters is that the last
  //     complete one opened them in 6's order.
  const order: string[] = state.order;
  const at = (needle: string) => order.lastIndexOf(needle);
  const storePasses = state.passes.filter((p: any) => p.label === 'asygl-oit-store');
  expect(storePasses.length, 'no store pass was opened').toBeGreaterThan(0);

  for (const p of storePasses) {
    // Writes nothing exactly like the count pass: one discarded target and no depth
    // to test against, which is what makes the two passes see the same fragment set
    // instead of depending on two sets of depth state agreeing.
    expect(p.colorAttachmentCount).toBe(1);
    expect(p.colorAttachmentStoreOps).toEqual(['discard']);
    expect(p.hasDepth).toBe(false);
    expect(p.pipelines).toEqual(['asygl-oit-store']);
    expect(p.draws).toBeGreaterThan(0);
  }
  expect(at('render:asygl-oit-store')).toBeGreaterThan(-1);
  expect(at('render:asygl-oit-count')).toBeLessThan(at('compute:asygl-oit-sum1'));
  expect(at('compute:asygl-oit-sum3')).toBeLessThan(at('render:asygl-oit-store'));

  // 3c. And the arrays it wrote into exist, as storage, at the strides oit.ts
  //     derives them from: 16 B of colour per fragment, 4 B of depth.
  const STORAGE = 0x0080;
  const psiArrays = (label: string) => state.buffers.filter((b: any) => b.label === label);
  const colors = psiArrays('asygl-oit-fragment');
  const depths = psiArrays('asygl-oit-depth');
  expect(colors.length, 'no PSI fragment array was allocated').toBeGreaterThan(0);
  expect(depths.length).toBe(colors.length);
  for (let i = 0; i < colors.length; ++i) {
    expect(colors[i].size % 16).toBe(0);
    expect(depths[i].size).toBe(colors[i].size / 4);
    expect(colors[i].usage & STORAGE, 'PSI colour array is not storage').toBeTruthy();
    expect(depths[i].usage & STORAGE, 'PSI depth array is not storage').toBeTruthy();
    // The 11/10 growth applied to the total that came back, so it holds at least
    // what was reported -- a short array would mean the store pass writing past
    // its end, which WebGPU neither reports nor prevents.
    expect(colors[i].size).toBeGreaterThanOrEqual(64 * 16);
  }
  // And the read-back itself did not fail: a rejected mapping is reported as a
  // warning, and a scene that silently stops growing is exactly what that hides.
  expect(
    warnings.filter((w) => /asygl/i.test(w)),
    'the engine reported a transparency problem:\n' + warnings.join('\n')
  ).toEqual([]);

  // 3d. Phase 5: the composite pass ran too, and it is the first of the sequence that
  // writes pixels -- so its shape is the whole assertion available here. One colour
  // attachment (the surface, loaded: a pixel with no list is discarded and must keep the
  // opaque pass's work), no depth at all because `cap.a` carries the opaque depth, one
  // bare triangle, and one of the two ARRAYSIZE variants.
  const blendPasses = state.passes.filter((p: any) => p.label === 'asygl-oit-blend');
  expect(blendPasses.length, 'no composite pass was opened').toBeGreaterThan(0);
  for (const p of blendPasses) {
    expect(p.colorAttachmentCount).toBe(1);
    expect(p.colorAttachmentLoadOps).toEqual(['load']);
    expect(p.hasDepth).toBe(false);
    expect(p.plainDraws).toBe(1);

    expect(
      p.pipelines.filter((label: string) => /^asygl-oit-blend-(small|big)$/.test(label))
    ).toHaveLength(1);
  }
  // After the store pass, never before: blend reads each pixel's list at the offsets the
  // store left them, which are region *starts* only because every fragment decremented.
  expect(at('render:asygl-oit-store')).toBeLessThan(at('render:asygl-oit-blend'));

  // 3e. And the attachment it samples is bindable: the opaque pass writes into the capture,
  // the composite reads it back, and a texture cannot be bound where its descriptor
  // did not ask (TEXTURE_BINDING = 0x04).
  expect(state.captureUsage & 0x00000004, 'the capture attachment is not bindable').toBeTruthy();
  expect(state.captureUsage & 0x00000010, 'the capture attachment is not renderable').toBeTruthy();

  // 4. The counters exist, as storage a fragment shader can atomically add to,

  //    and are sized for the same canvas the capture attachment uses: 7's
  //    `(width+1)*(height+1)` pixels at four bytes each. Checked against the
  //    recorded capture size rather than a recomputed layout, so the two
  //    canvas-sized allocations cannot disagree without failing here.
  expect(state.capture, 'no opaque-capture texture was allocated').not.toBeNull();
  const [cw, ch] = state.capture as number[];
  const GPUBufferUsageSTORAGE = 0x0080;
  const counters = state.buffers.filter((b: any) => b.label === 'asygl-oit-count');
  expect(counters.length, 'no OIT counter buffer was allocated').toBeGreaterThanOrEqual(1);
  for (const b of counters) {
    expect(b.usage & GPUBufferUsageSTORAGE, 'counter buffer is not storage').toBeTruthy();
    expect(
      b.size,
      `counter buffer is ${b.size} B, below (w+1)*(h+1)*4 = ${4 * (cw + 1) * (ch + 1)} B`
    ).toBeGreaterThanOrEqual(4 * (cw + 1) * (ch + 1));
  }

  // 5. No JS or console errors.
  expect(pageErrors).toEqual([]);
  expect(consoleErrors).toEqual([]);
});
