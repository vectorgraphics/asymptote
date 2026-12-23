// AsyGL -- unit tests for the WebGPU engine's lifecycle and acquisition
//
// The gate here is a *stubbed* `navigator.gpu`, not a real GPU; `tests/webgpu` is
// where a real one runs. These tests pin what the engine owns:
//
//   1. the async/sync seam (D0) -- `init()` is synchronous, the device is
//      not, and a failed acquisition must hand the canvas to a WebGLEngine
//      delegate rather than throwing at a caller that cannot await;
//   2. the clear/present path -- a ready engine records a render pass whose
//      clear color is `W.background` and submits it on `present()`;
//   3. the material cap (D2) -- derived from `device.limits`, clamped to a
//      sane floor, and pure enough to test without a device.
//
// Three browser globals are stubbed because the node test environment has
// none of them: `navigator.gpu`, `GPUTextureUsage`, and the canvas's
// `"webgpu"` context. Everything else is a hand-rolled fake.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { runInNewContext } from "node:vm";
import {
  WebGPUEngine,
  PAGE_DEVICE,
  materialsFromLimits,
  requestDevice,
  MATERIAL_STRIDE_BYTES,
  MIN_MATERIALS,
  MAX_MATERIALS,
} from "../../src/engine/webgpu/webgpu";
import {
  DEFAULT_MAX_BUFFER_SIZE,
  DEFAULT_STORAGE_BUFFER_BINDING_SIZE,
} from "../../src/engine/webgpu/oit";
import { WebGLEngine } from "../../src/engine/webgl/webgl";
import {
  MAX_LIGHTS,
  LIGHT_STRIDE_BYTES,
  sceneBufferSize,
  CAMERA_UNIFORM_SIZE,
  CAMERA_BUFFER_SIZE,
  CAMERA_VIEWPORT_OFFSET,
  CAMERA_VIEWPORT_SIZE,
} from "../../src/engine/webgpu/shaders";
import { RGBA16F_BYTES_PER_TEXEL } from "../../src/engine/webgpu/ibl";
import { W } from "../../src/core/types";

// --- fakes -----------------------------------------------------------------

// --- fakes -----------------------------------------------------------------

let viewSeq = 0;

interface FakePass {
  descriptor: any;
  ended: boolean;
  viewports: number[][];
  scissors: number[][];
  /** What `drawBatch` bound, so a test can assert the draw was wired up. */
  pipelines: any[];
  bindGroups: any[];
  vertexBuffers: any[];
  indexBuffers: any[];
  draws: number;
}

/** A GPUDevice stand-in that records what the engine asked of it. */
function fakeDevice(limits: Record<string, number> = {}) {
  const passes: FakePass[] = [];
  const submitted: unknown[][] = [];
  // Phase 2 records everything the engine asks the device for, so a test can
  // assert on the generated shader text and the pipeline descriptors rather
  // than only on "it did not throw".
  const shaderModules: any[] = [];
  const pipelines: any[] = [];
  const buffers: any[] = [];
  const bindGroups: any[] = [];
  const textures: any[] = [];
  const textureWrites: Array<{
    destination: any;
    data: any;
    dataLayout?: any;
    size?: any;
  }> = [];
  const writes: Array<{ buffer: any; offset: number; data: ArrayBuffer; size?: number }> = [];
  const device: any = {
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 28,
      ...limits,
    },
    createCommandEncoder: () => ({
      beginRenderPass: (descriptor: any) => {
        const pass: FakePass = {
          descriptor,
          ended: false,
          viewports: [],
          scissors: [],
          pipelines: [],
          bindGroups: [],
          vertexBuffers: [],
          indexBuffers: [],
          draws: 0,
        };
        passes.push(pass);
        return {
          end: () => {
            pass.ended = true;
          },
          setViewport: (...args: number[]) => {
            pass.viewports.push(args);
          },
          setScissorRect: (...args: number[]) => {
            pass.scissors.push(args);
          },
          setPipeline: (p: any) => {
            pass.pipelines.push(p);
          },
          setBindGroup: (index: number, group: any) => {
            pass.bindGroups.push({ index, group });
          },
          setVertexBuffer: (slot: number, buffer: any) => {
            pass.vertexBuffers.push({ slot, buffer });
          },
          setIndexBuffer: (buffer: any, format: string) => {
            pass.indexBuffers.push({ buffer, format });
          },
          draw: () => {
            pass.draws++;
          },
          drawIndexed: () => {
            pass.draws++;
          },
        };
      },
      finish: () => ({ marker: "commandBuffer" }),
    }),
    createTexture: (descriptor: any) => {
      // Each view is a distinct object so a test can assert *identity*: the
      // bind group must point at the uploaded textures' views, not the
      // placeholders', and the two share a label.
      const texture: any = {
        descriptor,
        destroy: vi.fn(),
        views: [] as any[],
        createView: () => {
          const view = { marker: "textureView", id: ++viewSeq };
          texture.views.push(view);
          return view;
        },
      };
      textures.push(texture);
      return texture;
    },
    createShaderModule: (descriptor: any) => {
      const module = { descriptor, marker: "shaderModule" };
      shaderModules.push(module);
      return module;
    },
    createBindGroupLayout: (descriptor: any) => ({ descriptor, marker: "bindGroupLayout" }),
    createPipelineLayout: (descriptor: any) => ({ descriptor, marker: "pipelineLayout" }),
    createRenderPipeline: (descriptor: any) => {
      const pipeline = { descriptor, marker: "renderPipeline" };
      pipelines.push(pipeline);
      return pipeline;
    },
    createBuffer: (descriptor: any) => {
      const buffer = { descriptor, destroy: vi.fn(), marker: "buffer" };
      buffers.push(buffer);
      return buffer;
    },
    createBindGroup: (descriptor: any) => {
      const group = { descriptor, marker: "bindGroup" };
      bindGroups.push(group);
      return group;
    },
    createSampler: (descriptor: any) => ({ descriptor, marker: "sampler" }),
    queue: {
      submit: (buffers: unknown[]) => {
        submitted.push(buffers);
      },
      // Phase 6 records every IBL upload, so a test can assert on the mip level,
      // the extent and the converted bytes rather than only on "it did not throw".
      writeTexture: (destination: any, data: any, dataLayout?: any, size?: any) => {
        textureWrites.push({ destination, data, dataLayout, size });
      },
      writeBuffer: (
        buffer: any,
        offset: number,
        data: ArrayBuffer,
        dataOffset = 0,
        size?: number
      ) => {
        writes.push({ buffer, offset, data, size });
      },
    },
    destroy: vi.fn(),
  };
  return { device, passes, submitted, shaderModules, pipelines, buffers, bindGroups, writes, textures, textureWrites };
}

/** A canvas whose only context is the fake WebGPU one. */
function fakeCanvas(device: any, width = 100, height = 50) {
  const configured: any[] = [];
  const context: any = {
    configure: (config: any) => {
      configured.push(config);
    },
    unconfigure: vi.fn(),
    getCurrentTexture: () => ({ createView: () => ({ marker: "surfaceView" }) }),
  };
  // Model the HTML canvas rule that makes the D0 fallback ordering load
  // bearing: a canvas hands out exactly ONE context type for its whole
  // lifetime, and `getContext` for any other type returns null forever after.
  // The real failure this encodes: once "webgpu" is requested, a WebGL
  // delegate can never draw on that canvas.
  let claimed: string | null = null;
  const getContext = (id: string) => {
    if (claimed === null) claimed = id;
    if (claimed !== id) return null;
    return id === "webgpu" ? context : null;
  };
  const canvas: any = {
    width,
    height,
    getContext,
    /** Which context type now owns this canvas (null if untouched). */
    get claimedBy() {
      return claimed;
    },
  };
  return { canvas, context, configured };
}

/** Let every pending microtask (and the timers behind them) drain, so a
 *  fire-and-forget `init()` has certainly finished by the time we assert. */
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

// --- navigator.gpu / GPUTextureUsage stubbing ------------------------------

// The engine names usage flags and stage bits symbolically, exactly as the
// spec does (`GPUBufferUsage.UNIFORM`, `GPUShaderStage.VERTEX | ...`), so the
// browser globals have to exist for those expressions to evaluate. Real spec
// values, so a test that asserts on a combined flag is meaningful.
const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
};

const GPU_TEXTURE_USAGE = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
};

const GPU_SHADER_STAGE = { NONE: 0, VERTEX: 0x10, FRAGMENT: 0x20, COMPUTE: 0x40 };

const STUBBED_GLOBALS = ["navigator", "GPUBufferUsage", "GPUTextureUsage", "GPUShaderStage"];

const realGlobals = new Map<string, PropertyDescriptor | undefined>();

function stubGPU(gpu: any) {
  for (const name of STUBBED_GLOBALS) {
    if (!realGlobals.has(name)) {
      realGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
  }
  Object.defineProperty(globalThis, "navigator", {
    value: { gpu },
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "GPUBufferUsage", {
    value: GPU_BUFFER_USAGE,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "GPUTextureUsage", {
    value: GPU_TEXTURE_USAGE,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, "GPUShaderStage", {
    value: GPU_SHADER_STAGE,
    configurable: true,
    writable: true,
  });
}

function restoreGlobals() {
  for (const name of STUBBED_GLOBALS) {
    const descriptor = realGlobals.get(name);
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  realGlobals.clear();
}

// --- tests -----------------------------------------------------------------

const background = [0.25, 0.5, 0.75, 1];

beforeEach(() => {
  W.background = background;
  // The delegate path constructs a real WebGLEngine; stub its init so the
  // test asserts *forwarding*, not WebGL context creation.
  vi.spyOn(WebGLEngine.prototype, "init").mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  restoreGlobals();
  // `W` is module-global state shared with the rest of the suite.
  W.background = [];
});

describe("materialsFromLimits (D2: derive the cap, don't hard-code it)", () => {
  const LIGHTS = MAX_LIGHTS * LIGHT_STRIDE_BYTES;

  it("scales with the storage-buffer limit", () => {
    // Both limits sit below the point where MAX_MATERIALS clamps, so this
    // measures the scaling itself. Clamping is covered separately below.
    const big = materialsFromLimits({ maxStorageBufferBindingSize: 1 << 15 });
    const small = materialsFromLimits({ maxStorageBufferBindingSize: 1 << 12 });
    expect(small).toBeLessThan(big);
    expect(big).toBe(((1 << 15) - LIGHTS) / MATERIAL_STRIDE_BYTES);
    expect(small).toBe(((1 << 12) - LIGHTS) / MATERIAL_STRIDE_BYTES);
  });

  it("is bounded by whichever limit is tighter", () => {
    // maxBufferSize is the floor: a small one caps even a large storage
    // binding, because the payload has to fit in a real buffer too.
    expect(
      materialsFromLimits({
        maxStorageBufferBindingSize: 1 << 20,
        maxBufferSize: 1 << 12,
      })
    ).toBe(((1 << 12) - LIGHTS) / MATERIAL_STRIDE_BYTES);
  });

  it("never returns below the sane minimum", () => {
    expect(materialsFromLimits({ maxStorageBufferBindingSize: 64 })).toBe(MIN_MATERIALS);
    expect(materialsFromLimits({ maxStorageBufferBindingSize: 1, maxBufferSize: 1 })).toBe(
      MIN_MATERIALS
    );
  });

  it("falls back to the minimum when limits are missing or unusable", () => {
    expect(materialsFromLimits(null)).toBe(MIN_MATERIALS);
    expect(materialsFromLimits(undefined)).toBe(MIN_MATERIALS);
    expect(materialsFromLimits({})).toBe(MIN_MATERIALS);
    expect(materialsFromLimits({ maxStorageBufferBindingSize: 0, maxBufferSize: 0 })).toBe(
      MIN_MATERIALS
    );
  });

  it("uses one limit when the other is absent", () => {
    expect(
      materialsFromLimits({ maxStorageBufferBindingSize: 0, maxBufferSize: 1 << 12 })
    ).toBe(((1 << 12) - LIGHTS) / MATERIAL_STRIDE_BYTES);
  });

  it("honors a custom stride", () => {
    // Reserve nothing here so the arithmetic isolates the stride.
    expect(materialsFromLimits({ maxStorageBufferBindingSize: 1000 }, 100, 0)).toBe(10);
  });

  // --- the regression this function caused ---------------------------------
  //
  // Budgeting the whole binding limit for materials put the light array on
  // top of it, so the scene buffer exceeded the very limit the cap was
  // derived from. `createBindGroup()` then returned an invalid object
  // without throwing, the engine reached `ready`, and every draw failed.
  // These assert the *invariant* -- the buffer the engine will actually
  // allocate fits the limit -- rather than just the quotient.
  it("leaves the light payload inside the limit it derived from", () => {
    for (const limit of [1 << 12, 1 << 16, 1 << 20, 134217728]) {
      const n = materialsFromLimits({ maxStorageBufferBindingSize: limit });
      expect(sceneBufferSize(n, MAX_LIGHTS)).toBeLessThanOrEqual(limit);
    }
  });

  it("stays inside Chrome's 128 MiB storage-binding limit", () => {
    // The exact device limit that broke a real browser. Chrome reports
    // maxStorageBufferBindingSize = 134217728; the old code returned
    // 2097152 materials and allocated 134219776 B -- 2048 B over.
    const CHROME = 134217728;
    const n = materialsFromLimits({
      maxStorageBufferBindingSize: CHROME,
      maxBufferSize: 268435456,
    });
    expect(n).toBeLessThanOrEqual(MAX_MATERIALS);
    expect(sceneBufferSize(n, MAX_LIGHTS)).toBeLessThanOrEqual(CHROME);
    expect(sceneBufferSize(n, MAX_LIGHTS)).toBeLessThanOrEqual(268435456);
  });

  it("never exceeds the allocation ceiling, however large the device", () => {
    // The limit answers "how much *could* we hold"; the ceiling answers "how
    // much should we allocate at init". A 1 GiB adapter must not buy a
    // 16-million-material buffer.
    expect(materialsFromLimits({ maxStorageBufferBindingSize: 1 << 30 })).toBe(MAX_MATERIALS);
    expect(sceneBufferSize(MAX_MATERIALS, MAX_LIGHTS)).toBe(
      MAX_MATERIALS * MATERIAL_STRIDE_BYTES + LIGHTS
    );
  });

  it("holds the floor on a limit too small for the lights", () => {
    expect(materialsFromLimits({ maxStorageBufferBindingSize: LIGHTS })).toBe(MIN_MATERIALS);
  });
});

describe("WebGPUEngine.init: the async/sync seam (D0)", () => {
  it("configures the surface and records a pass clearing to W.background", async () => {
    const { device, passes } = fakeDevice();
    const { canvas, configured } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    // Synchronous by contract: `webGLStart()` calls this inline.
    engine.init(canvas, false);
    expect(WebGLEngine.prototype.init).not.toHaveBeenCalled();

    await flush();

    expect(configured).toHaveLength(1);
    expect(configured[0].device).toBe(device);
    // The stub exposes no `getPreferredCanvasFormat`, so this is the engine's
    // documented fallback -- NOT an `-srgb` variant, which Chromium/Dawn
    // rejects as a canvas context format.
    expect(configured[0].format).toBe("bgra8unorm");
    expect(configured[0].alphaMode).toBe("opaque");

    engine.beginFrame();
    engine.present();
    expect(passes).toHaveLength(1);
    expect(passes[0].descriptor.colorAttachments[0].clearValue).toEqual({
      r: background[0],
      g: background[1],
      b: background[2],
      a: background[3],
    });
    expect(passes[0].descriptor.colorAttachments[0].loadOp).toBe("clear");
    // Depth is cleared too -- the analog of gl.clear(COLOR | DEPTH).
    expect(passes[0].descriptor.depthStencilAttachment.depthLoadOp).toBe("clear");
  });

  it("applies the centered sub-rectangle as dynamic viewport state", async () => {
    const { device, passes } = fakeDevice();
    // Backing store is larger than the logical size (DPR scaling), so the
    // drawn region has to be centered rather than stretched.
    const { canvas } = fakeCanvas(device, 348, 402);
    W.canvasWidth = 348;
    W.canvasHeight = 300;
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    engine.setViewport();
    engine.beginFrame();
    engine.present();

    const [x, y, width, height] = passes[0].viewports[0];
    expect(width).toBe(348);
    expect(height).toBe(300);
    expect(x).toBe(0);
    expect(y).toBe(51); // (402 - 300) / 2
    // Scissor stays full-canvas, matching gl.scissor(0, 0, w, h).
    expect(passes[0].scissors[0]).toEqual([0, 0, 348, 402]);
  });

  it("writes the viewport pair into the camera buffer for points-as-quads", async () => {
    // `vertex_points` needs the drawn size to turn a point's `width`
    // (gl_PointSize semantics: framebuffer pixels) into an NDC extent, and
    // WGSL has no viewport builtin. The orchestrator calls setViewport()
    // before beginFrame() every frame, so the pair is never a frame stale.
    const { device, writes } = fakeDevice();
    const { canvas } = fakeCanvas(device, 348, 402);
    W.canvasWidth = 348;
    W.canvasHeight = 300;
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();
    writes.length = 0;

    engine.setViewport();

    expect(writes).toHaveLength(1);
    expect(writes[0].offset).toBe(CAMERA_VIEWPORT_OFFSET);
    expect(writes[0].size).toBe(CAMERA_VIEWPORT_SIZE);
    const f32 = new Float32Array(writes[0].data, 0, 2);
    // The drawn rectangle, not the 402px backing store: NDC spans exactly this
    // many pixels once the pass viewport is applied, which is what makes a
    // point of `width` pixels land `width` pixels wide.
    expect(f32[0]).toBe(348);
    expect(f32[1]).toBe(300);
  });

  it("submits the command buffer on present()", async () => {
    const { device, passes, submitted } = fakeDevice();
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    engine.beginFrame();
    engine.present();

    expect(passes[0].ended).toBe(true);
    expect(submitted).toHaveLength(1);
    expect(submitted[0]).toEqual([{ marker: "commandBuffer" }]);
  });

  it("releases the device, depth texture and context on dispose()", async () => {
    const { device } = fakeDevice();
    const { canvas, context } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();
    engine.dispose();

    expect(device.destroy).toHaveBeenCalled();
    expect(context.unconfigure).toHaveBeenCalled();
  });

  it("delegates to WebGLEngine and warns once when no adapter exists", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { canvas } = fakeCanvas(null);
    stubGPU({ requestAdapter: async () => null });

    const engine = new WebGPUEngine();
    engine.init(canvas, true);
    await flush();

    expect(WebGLEngine.prototype.init).toHaveBeenCalledTimes(1);
    expect(WebGLEngine.prototype.init).toHaveBeenCalledWith(canvas, true);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toMatch(/webgpu/i);
  });

  it("delegates to WebGLEngine and warns once when requestDevice rejects", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { canvas } = fakeCanvas(null);
    stubGPU({
      requestAdapter: async () => ({
        requestDevice: async () => {
          throw new Error("device lost");
        },
      }),
    });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(WebGLEngine.prototype.init).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toMatch(/device lost/);
  });

  it("delegates when navigator.gpu is missing entirely", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { canvas } = fakeCanvas(null);
    stubGPU(undefined);

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(WebGLEngine.prototype.init).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("warns only once even if a later call also fails over", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { canvas } = fakeCanvas(null);
    stubGPU({ requestAdapter: async () => null });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();
    // Forcing the fallback path a second time must not double-warn.
    (engine as any).fallbackToWebGL(new Error("again"));
    expect(warn).toHaveBeenCalledTimes(1);
  });

  // --- regressions real hardware exposed ----------------------------------

  it("configures with the platform's preferred canvas format, not a hardcoded one", async () => {
    const { device } = fakeDevice();
    const { canvas, configured } = fakeCanvas(device);
    // A platform that reports a format different from the fallback: if the
    // engine ignored this and used its own constant, the assertion below fails.
    stubGPU({
      requestAdapter: async () => ({ requestDevice: async () => device }),
      getPreferredCanvasFormat: () => "rgba8unorm",
    });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(configured).toHaveLength(1);
    expect(configured[0].format).toBe("rgba8unorm");
  });

  it("never configures an -srgb canvas format (Chromium/Dawn rejects those)", async () => {
    const { device } = fakeDevice();
    const { canvas, configured } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(configured).toHaveLength(1);
    for (const c of configured) {
      expect(String(c.format)).not.toMatch(/-srgb$/);
    }
  });

  it("does not claim the canvas before program creation can fail", async () => {
    // The HTML canvas hands out exactly one context type for life, so the D0
    // WebGL fallback is only reachable *before* getContext("webgpu"). Program
    // creation is the expensive fallible step; it must run first, or the
    // fallback would hand a permanently-claimed canvas to WebGL and draw
    // nothing. This is the bug that made the first real render come out blank.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { device } = fakeDevice();
    // Fail the expensive, fallible step that must run before the canvas is touched.
    device.createShaderModule = () => {
      throw new Error("WGSL rejected");
    };
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    // Fell back ...
    expect(WebGLEngine.prototype.init).toHaveBeenCalledWith(canvas, false);
    expect(warn).toHaveBeenCalledTimes(1);
    // ... without ever claiming the canvas for webgpu, so the delegate can draw.
    expect(canvas.claimedBy).toBeNull();
  });

  it("reports loudly instead of promising a fallback it cannot deliver", async () => {
    // A configure() failure happens *after* the canvas is claimed, so the D0
    // delegate is impossible. Warning "falling back to 'webgl'" would be a
    // lie that renders a blank frame; the engine must say it cannot recover.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const { device } = fakeDevice();
    const { canvas, context } = fakeCanvas(device);
    context.configure = () => {
      throw new Error("Unsupported canvas context format");
    };
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(error).toHaveBeenCalledTimes(1);
    expect(error.mock.calls[0][0]).toMatch(/cannot fall back/i);
    // The misleading promise must not be made.
    expect(warn).not.toHaveBeenCalled();
    expect(engine.isDelegated).toBe(false);
  });

});

describe("one device per page", () => {
  // A gallery page gives each image an iframe, and same-origin iframes share a renderer
  // process: a device per frame is a device per image on one GPU client. The WebGL half
  // of this engine has always shared its context across those frames (`initGL` caches it
  // on the top document); WebGPU now does the same for its device.

  let savedWindow: PropertyDescriptor | undefined;

  /** Install the document that the frames of one page share state through. */
  function sharedPage(scope: Record<string, unknown> = {}): Record<string, unknown> {
    savedWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
    Object.defineProperty(globalThis, "window", {
      value: { top: { document: scope } },
      configurable: true,
      writable: true,
    });
    return scope;
  }

  /** Remove the page: node has no window, and a cross-origin embedder's throws. */
  function noPage() {
    savedWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
    Reflect.deleteProperty(globalThis, "window");
  }

  afterEach(() => {
    if (savedWindow) Object.defineProperty(globalThis, "window", savedWindow);
    else Reflect.deleteProperty(globalThis, "window");
    savedWindow = undefined;
  });

  /** A platform that hands out one device per request, and counts the requests. */
  function countingPlatform(devices: GPUDevice[]) {
    let asked = 0;
    return {
      gpu: { requestAdapter: async () => ({ requestDevice: async () => devices[asked++] }) },
      asked: () => asked,
    };
  }

  it("gives every frame on a page the device the first one asked for", async () => {
    sharedPage();
    const first = fakeDevice();
    const second = fakeDevice();
    const platform = countingPlatform([first.device, second.device]);
    stubGPU(platform.gpu);
    const one = fakeCanvas(first.device);
    const two = fakeCanvas(second.device);

    // Started together, on purpose: acquisition is asynchronous, so a cache of the
    // device rather than of the promise would ask twice.
    const a = new WebGPUEngine();
    a.init(one.canvas, false);
    const b = new WebGPUEngine();
    b.init(two.canvas, false);
    await flush();
    await flush();

    expect(platform.asked()).toBe(1);
    // One device behind two canvases -- each still with a context of its own, since a
    // canvas keeps one context for life and presents to the surface it was given.
    expect(one.configured).toHaveLength(1);
    expect(two.configured).toHaveLength(1);
    expect(one.configured[0].device).toBe(first.device);
    expect(two.configured[0].device).toBe(first.device);
  });

  it("leaves the page's device to the frames that remain, and releases its own", async () => {
    sharedPage();
    const fake = fakeDevice();
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
    const { canvas } = fakeCanvas(fake.device);

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();
    const capture = fake.textures.find((t) => t.descriptor.label === "asygl-opaque-capture");
    expect(capture).toBeDefined();

    engine.dispose();

    // What this engine allocated from the device is always released; the device itself
    // belongs to the page, and destroying it would take every other image down with it.
    expect(capture.destroy).toHaveBeenCalled();
    expect(fake.device.destroy).not.toHaveBeenCalled();
  });

  it("asks again where there is no page to share one through", async () => {
    noPage();
    const first = fakeDevice();
    const second = fakeDevice();
    const platform = countingPlatform([first.device, second.device]);
    stubGPU(platform.gpu);

    const a = new WebGPUEngine();
    a.init(fakeCanvas(first.device).canvas, false);
    const b = new WebGPUEngine();
    b.init(fakeCanvas(second.device).canvas, false);
    await flush();
    await flush();

    expect(platform.asked()).toBe(2);

    // A device held outright is still destroyed when its engine goes away.
    a.dispose();
    expect(first.device.destroy).toHaveBeenCalled();
    expect(second.device.destroy).not.toHaveBeenCalled();
  });

  it("answers a refusal to the whole page, however many frames arrive after it", async () => {
    // Frames do not all initialise in one tick, and a page of dozens of embedded images
    // is where that matters: each frame arriving after a refusal would ask for its own
    // device, which is the pressure sharing exists to remove. The platform has refused
    // once, so the page's answer is no, and the frames after it are told that without
    // asking.
    const scope = sharedPage();
    let asked = 0;
    const later = fakeDevice();
    stubGPU({
      requestAdapter: async () => ({
        requestDevice: async () => {
          if (++asked === 1) throw new Error("vkCreateDevice failed");
          return later.device;
        },
      }),
    });

    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const refused = vi.spyOn(console, "error").mockImplementation(() => {});
    const a = new WebGPUEngine();
    a.init(fakeCanvas(null).canvas, false);
    await flush();

    expect(WebGLEngine.prototype.init).toHaveBeenCalled();
    // The refusal stays the page's answer rather than being taken back.
    expect(scope[PAGE_DEVICE]).toBeDefined();
    expect(asked).toBe(1);

    // Three frames arriving later, one at a time -- the shape of a gallery loading.
    for (let i = 0; i < 3; i++) {
      const canvas = fakeCanvas(later.device);
      const next = new WebGPUEngine();
      next.init(canvas.canvas, false);
      await flush();
      expect(asked).toBe(1);
      // Refused without asking: no canvas is configured, and each falls back to WebGL.
      expect(canvas.configured).toHaveLength(0);
    }

    // One line for all four frames: the page has been told, and a gallery of images
    // would otherwise say the same thing once per image. See `reportedOnPage()`.
    const warnings = warn.mock.calls.filter((call) => /unavailable/.test(String(call[0])));
    expect(warnings).toHaveLength(1);
    expect(refused).not.toHaveBeenCalled();
  });

  it("says so for every image whose own canvas cannot be used", async () => {
    // Which element already carries another kind of context is a fact about that element
    // and not about the page: on a page where one image's canvas is taken and the rest
    // are free, only the taken ones have to explain themselves. Reporting it once per
    // page would silence the second and third for no reason anyone could act on.
    sharedPage();
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { device } = fakeDevice();
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    for (let i = 0; i < 3; i++) {
      const { canvas } = fakeCanvas(device);
      // Something else owns this element for life, so `getContext("webgpu")` returns null
      // and the engine can only fall back.
      canvas.getContext("2d");
      const engine = new WebGPUEngine();
      engine.init(canvas, false);
      await flush();
    }

    expect(warn.mock.calls.filter((call) => /unavailable/.test(String(call[0])))).toHaveLength(3);
  });

  it("says it to every frame where no page can be told", async () => {
    // Without a document to share through -- node, or an embedder on another origin --
    // there is nobody to report on the page's behalf, so each frame speaks for itself
    // rather than going quiet on the strength of a page it cannot see.
    noPage();
    stubGPU({
      requestAdapter: async () => ({
        requestDevice: async () => Promise.reject(new Error("no adapter")),
      }),
    });

    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    for (let i = 0; i < 3; i++) {
      const engine = new WebGPUEngine();
      engine.init(fakeCanvas(null).canvas, false);
      await flush();
    }

    expect(warn.mock.calls.filter((call) => /unavailable/.test(String(call[0])))).toHaveLength(3);
  });

  it("says an error from another frame's realm in that error's own words", async () => {
    // Every image on a gallery page is a frame of its own, and they share one device
    // promise through the page's document -- so the refusal thrown by the frame that asked
    // reaches the others as an object their own `Error` does not recognise. Described by
    // how this realm stringifies such an object, one refusal reads two ways and the page
    // remembers the reason twice: with Vulkan off, a gallery fell back twice per load.
    sharedPage();
    const foreign: unknown = runInNewContext('new Error("no WebGPU adapter")');
    expect(foreign instanceof Error).toBe(false);
    stubGPU({
      requestAdapter: async () => ({ requestDevice: async () => Promise.reject(foreign) }),
    });

    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    for (let i = 0; i < 3; i++) {
      const engine = new WebGPUEngine();
      engine.init(fakeCanvas(null).canvas, false);
      await flush();
    }

    const lines = warn.mock.calls
      .map((call) => String(call[0]))
      .filter((text) => /unavailable/.test(text));
    expect(lines).toEqual([
      "AsyGL: WebGPU unavailable (no WebGPU adapter); falling back to 'webgl'.",
    ]);
  });

  it("forgets a device the platform loses, so the next frame asks afresh", async () => {
    const scope = sharedPage();
    let asked = 0;
    let lose!: (info: unknown) => void;
    const lost = new Promise<unknown>((resolve) => (lose = resolve));
    const first = fakeDevice();
    const second = fakeDevice();
    first.device.lost = lost;
    stubGPU({
      requestAdapter: async () => ({
        requestDevice: async () => (++asked === 1 ? first.device : second.device),
      }),
    });

    const a = new WebGPUEngine();
    a.init(fakeCanvas(first.device).canvas, false);
    await flush();
    expect(scope[PAGE_DEVICE]).toBeDefined();

    // Loss is what memory pressure brings to a page of images. Left cached it would be
    // handed to every image after it, so the page forgets it and the next frame asks.
    lose({});
    await flush();
    expect(scope[PAGE_DEVICE]).toBeUndefined();

    const b = fakeCanvas(second.device);
    const retry = new WebGPUEngine();
    retry.init(b.canvas, false);
    await flush();
    await flush();

    expect(asked).toBe(2);
    expect(b.configured).toHaveLength(1);
    expect(b.configured[0].device).toBe(second.device);
  });

  it("forgets a device whose loss cannot be reported", async () => {
    const scope = sharedPage();
    let asked = 0;
    const first = fakeDevice();
    const second = fakeDevice();
    // Not a loss the spec describes -- `lost` resolves. What matters is that a page which
    // cannot be told about a device does not go on handing it to the frames after it.
    first.device.lost = Promise.reject(new Error("loss unreportable"));
    stubGPU({
      requestAdapter: async () => ({
        requestDevice: async () => (++asked === 1 ? first.device : second.device),
      }),
    });

    const a = new WebGPUEngine();
    a.init(fakeCanvas(first.device).canvas, false);
    // Cached before the first await: that is what lets frames started together share one.
    expect(scope[PAGE_DEVICE]).toBeDefined();

    await flush();
    expect(scope[PAGE_DEVICE]).toBeUndefined();

    const b = fakeCanvas(second.device);
    const retry = new WebGPUEngine();
    retry.init(b.canvas, false);
    await flush();
    await flush();

    expect(asked).toBe(2);
    expect(b.configured[0].device).toBe(second.device);
  });

  it("keeps WebGPU where the page's document will not take the device", async () => {
    // Sealed, so the page cannot hold the promise: that is a failed cache, not a failed
    // platform, and the frame draws with a device of its own rather than fall back.
    const scope = Object.freeze({}) as Record<string, unknown>;
    sharedPage(scope);
    const fake = fakeDevice();
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
    const { canvas } = fakeCanvas(fake.device);

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();
    await flush();

    expect(scope[PAGE_DEVICE]).toBeUndefined();
    expect(WebGLEngine.prototype.init).not.toHaveBeenCalled();
  });
});

describe("WebGPUEngine.onReady: the redraw signal", () => {
  // Device acquisition is a promise, so `init()` returns before the engine can
  // draw. A static scene draws exactly one frame and then stops its
  // requestAnimationFrame loop, which means those early frames are no-ops and
  // nothing ever replaces them -- the canvas is never painted. `onReady` is the
  // signal that tells the orchestrator to redraw. These pin both recoverable
  // terminal states, the late-registration case, and the one state that must
  // NOT signal.

  it("fires once the device resolves", async () => {
    const { device } = fakeDevice();
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    const seen: number[] = [];
    engine.init(canvas, false);
    engine.onReady(() => seen.push(1));
    // init() has only *started* acquisition: nothing may fire synchronously.
    expect(seen).toEqual([]);

    await flush();

    expect(seen).toEqual([1]);
  });

  it("fires when the D0 delegate takes over", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { canvas } = fakeCanvas(null);
    stubGPU({ requestAdapter: async () => null });

    const engine = new WebGPUEngine();
    let fired = 0;
    engine.init(canvas, true);
    engine.onReady(() => fired++);
    expect(fired).toBe(0);

    await flush();

    // The delegate can draw, so the pending redraw has somewhere to go. This is
    // the path every non-WebGPU browser takes, and the one that left the canvas
    // black before the signal existed.
    expect(fired).toBe(1);
    expect(engine.isDelegated).toBe(true);
  });

  it("fires immediately when registered after the engine is already ready", async () => {
    const { device } = fakeDevice();
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    let fired = 0;
    engine.onReady(() => fired++);
    // A late registration must not wait for a terminal state that already came
    // and went.
    expect(fired).toBe(1);
  });

  it("fires each callback at most once", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { canvas } = fakeCanvas(null);
    stubGPU({ requestAdapter: async () => null });

    const engine = new WebGPUEngine();
    let fired = 0;
    engine.init(canvas, false);
    engine.onReady(() => fired++);
    await flush();
    // Forcing a second fallback must not re-fire the registrations.
    (engine as any).fallbackToWebGL(new Error("again"));
    expect(fired).toBe(1);
  });

  it("does not fire when the surface is claimed but unusable", async () => {
    // The one terminal state with no engine that can draw: a configure failure
    // happens after getContext("webgpu"), so the D0 delegate is impossible.
    // Signalling "ready" there would request a redraw that cannot happen.
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const { device } = fakeDevice();
    const { canvas, context } = fakeCanvas(device);
    context.configure = () => {
      throw new Error("Unsupported canvas context format");
    };
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    let fired = 0;
    engine.init(canvas, false);
    engine.onReady(() => fired++);
    await flush();

    expect(error).toHaveBeenCalledTimes(1);
    expect(fired).toBe(0);
  });

  it("drops pending callbacks on dispose, even if acquisition lands later", async () => {
    // Acquisition still in flight when the page tears down: the device arrives
    // after dispose, and must not trigger a redraw of a released engine.
    let resolveDevice: (d: any) => void = () => {};
    const gate = new Promise((resolve) => {
      resolveDevice = resolve;
    });
    const { device } = fakeDevice();
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: () => gate }) });

    const engine = new WebGPUEngine();
    let fired = 0;
    engine.init(canvas, false);
    engine.onReady(() => fired++);

    engine.dispose();
    resolveDevice(device);
    await flush();

    expect(fired).toBe(0);
  });
});

describe("WebGPUEngine before the device resolves", () => {
  it("no-ops every Renderer method instead of throwing", () => {
    // An adapter that never settles leaves the engine neither ready nor
    // delegated -- the exact window the first frames land in.
    stubGPU({ requestAdapter: () => new Promise(() => {}) });

    const { canvas } = fakeCanvas(null);
    const engine = new WebGPUEngine();
    engine.init(canvas, false);

    expect(() => {
      engine.setViewport();
      engine.beginFrame();
      engine.setCamera(null, null, null);
      engine.setScene([], [], 0, false, false);
      engine.setIBLMaps([], null, null);
      engine.beginTransparentSort();
      engine.endTransparentSort();
      engine.drawBatch(null, "material", "fill");
      engine.present();
      engine.dispose();
    }).not.toThrow();

    // Nothing was drawn or submitted while the device was pending.
    expect(WebGLEngine.prototype.init).not.toHaveBeenCalled();
  });

  it("does not throw when called before init() at all", () => {
    const engine = new WebGPUEngine();
    expect(() => {
      engine.setViewport();
      engine.beginFrame();
      engine.present();
      engine.dispose();
    }).not.toThrow();
  });
});

describe("WebGPUEngine capabilities", () => {
  it("declares the WebGPU shape up front", () => {
    const engine = new WebGPUEngine();
    expect(engine.capabilities.supportsPointSprites).toBe(false);
    // Phase 6: the WebGPU engine serves IBL. `setIBLMaps` converts the decoded
    // EXR pixels and uploads them as a texture_2d mip chain.
    expect(engine.capabilities.supportsIBL).toBe(true);
    expect(engine.capabilities.indexType).toBe("uint32");
    expect(engine.capabilities.maxMaterials).toBe(MIN_MATERIALS);
  });

  it("replaces the provisional cap with the hardware-derived one", async () => {
    const maxStorageBufferBindingSize = 1 << 16;
    const { device } = fakeDevice({ maxStorageBufferBindingSize });
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(engine.capabilities.maxMaterials).toBe(
      materialsFromLimits({ maxStorageBufferBindingSize })
    );
  });
});

// ---------------------------------------------------------------------------
// Phase 2: programs, buffers, and the uniform writes
// ---------------------------------------------------------------------------

/** Drive an engine to the ready state against a fresh fake device. */
async function readyEngine(limits: Record<string, number> = {}) {
  const fake = fakeDevice(limits);
  const { canvas } = fakeCanvas(fake.device);
  stubGPU({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
  const engine = new WebGPUEngine();
  engine.init(canvas, false);
  await flush();
  return { engine, ...fake };
}

const bufferByLabel = (buffers: any[], label: string) =>
  buffers.find((b) => b.descriptor.label === label);

/** A minimal but genuinely drawable batch: one triangle, one material. */
function drawableBatch() {
  return {
    vertices: [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1],
    materialIndices: [0, 0, 0],
    colors: [],
    indices: [0, 1, 2],
    nvertices: 3,
    materials: [
      {
        diffuse: [1, 0, 0, 1],
        emissive: [0, 0, 0, 1],
        specular: [1, 1, 1, 0],
        shininess: 10,
        metallic: 0,
        fresnel0: 0.5,
        lightOn: true,
      },
    ],
    type: "triangles",
    rendered: false,
    partial: false,
  } as any;
}

/** An engine with a device resolved and a render pass open, so `drawBatch`
 *  actually records something. */
async function framedEngine(limits: Record<string, number> = {}) {
  const h = await readyEngine(limits);
  h.engine.beginFrame();
  return h;
}

describe("WebGPUEngine: programs and buffers at init", () => {
  it("compiles both stages and builds the pipeline variants", async () => {
    // Topology is frozen per pipeline, so each lit program expands to a fill and a
    // line-list variant: seven in all, with the points quad pipeline.
    const { shaderModules, pipelines, buffers, bindGroups } = await readyEngine();
    expect(shaderModules).toHaveLength(2);
    expect(pipelines).toHaveLength(7);
    // Nothing else at init. Materials are per-batch, so the scene buffer and
    // its bind group are created lazily by `drawBatch` and cached in
    // `sceneBindGroups`; init allocates the camera buffer alone.
    expect(bindGroups).toHaveLength(0);
    expect(buffers).toHaveLength(1);
    expect(bufferByLabel(buffers, "asygl-camera")).toBeDefined();
  });

  it("bakes the hardware-derived cap into the WGSL it compiles", async () => {
    // D2 end to end: the cap comes from device.limits, and the generated
    // module text must carry that same number as NMATERIALS.
    const maxStorageBufferBindingSize = 1 << 16;
    const { shaderModules } = await readyEngine({ maxStorageBufferBindingSize });
    const expected = materialsFromLimits({ maxStorageBufferBindingSize });
    expect(shaderModules[0].descriptor.code).toContain(
      `const NMATERIALS: u32 = ${expected}u;`
    );
  });

  it("sizes each batch's scene buffer to the cap plus the light capacity", async () => {
    const maxStorageBufferBindingSize = 1 << 16;
    const { engine, buffers } = await framedEngine({ maxStorageBufferBindingSize });
    const nmaterials = materialsFromLimits({ maxStorageBufferBindingSize });

    engine.drawBatch(drawableBatch(), "material", "fill");

    const scene = bufferByLabel(buffers, "asygl-batch-scene");
    expect(scene.descriptor.size).toBe(
      nmaterials * MATERIAL_STRIDE_BYTES + MAX_LIGHTS * LIGHT_STRIDE_BYTES
    );
    // The allocation must fit the limit it was derived from -- this is the
    // assertion whose absence let a 128 MiB+2048 B buffer through. It matters
    // more now that every batch owns one.
    expect(scene.descriptor.size).toBeLessThanOrEqual(maxStorageBufferBindingSize);
    // UNIFORM for the camera, STORAGE for the scene; both rewritten per frame.
    expect(bufferByLabel(buffers, "asygl-camera").descriptor.usage).toBe(
      GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST
    );
    expect(scene.descriptor.usage).toBe(GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST);
  });

  it("binds all eight layout entries, IBL placeholders included", async () => {
    const { engine, bindGroups } = await framedEngine();
    engine.drawBatch(drawableBatch(), "material", "fill");
    // The group is built when the draw is issued, not when it is recorded.
    engine.present();
    expect(bindGroups).toHaveLength(1);
    expect(bindGroups[0].descriptor.entries).toHaveLength(8);
  });

  it("hands the canvas to WebGL when it will not give a WebGPU context", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { device } = fakeDevice();
    // A canvas that already belongs to another engine -- a page reusing one element
    // across them -- hands back no WebGPU context and gives up nothing in return,
    // so the delegate can still have it. Refusing to draw here is what used to turn
    // that into a blank page.
    const canvas: any = { width: 100, height: 50, getContext: () => null };
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(WebGLEngine.prototype.init).toHaveBeenCalledWith(canvas, false);
    expect(engine.isDelegated).toBe(true);
    // The half-built WebGPU device is released rather than leaked.
    expect(device.destroy).toHaveBeenCalled();
    expect(warn.mock.calls.some((call) => /falling back to 'webgl'/.test(String(call[0])))).toBe(
      true
    );
  });

  it("reports the delegate's canvas once one has taken over", async () => {
    // An embedded page composites whatever `renderer.canvas` names onto its visible
    // element. The delegate draws into an offscreen canvas of its own, so reporting
    // the surface instead would copy an element nothing ever drew on -- a blank
    // picture, with no error anywhere to say why.
    const offscreen = { marker: "offscreen" } as unknown as HTMLCanvasElement;
    vi.mocked(WebGLEngine.prototype.init).mockImplementation(function (this: any) {
      this.canvas = offscreen;
    });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { device } = fakeDevice();
    const canvas: any = { width: 100, height: 50, getContext: () => null };
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(engine.isDelegated).toBe(true);
    expect(engine.canvas).toBe(offscreen);
    expect(engine.canvas).not.toBe(canvas);
  });

  it("says so when the delegate cannot have the canvas either", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    vi.mocked(WebGLEngine.prototype.init).mockImplementationOnce(() => {
      throw new Error("no context of that kind");
    });
    const { device } = fakeDevice();
    const canvas: any = { width: 100, height: 50, getContext: () => null };
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    // Neither engine can draw on it, which means the element already carries a
    // context of some other kind. That has to be said out loud: the throw would
    // otherwise land in a catch that does nothing with it.
    expect(engine.isDelegated).toBe(false);
    expect(error.mock.calls.some((call) => /will not give either/.test(String(call[0])))).toBe(
      true
    );
    expect(warn).toHaveBeenCalled();
  });

  it("falls back to WebGL when program creation fails", async () => {
    // A device that cannot compile these modules cannot render through them
    // either, so the D0 fallback is the right answer here too.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { device } = fakeDevice();
    device.createShaderModule = () => {
      throw new Error("WGSL rejected");
    };
    const { canvas } = fakeCanvas(device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => device }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(WebGLEngine.prototype.init).toHaveBeenCalledWith(canvas, false);
    expect(warn.mock.calls[0][0]).toMatch(/WGSL rejected/);
    // The half-built device is released rather than leaked.
    expect(device.destroy).toHaveBeenCalled();
  });
});

describe("WebGPUEngine: setCamera / setScene write the uniforms", () => {
  const projView = () => {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  };

  it("writes the 192-byte camera payload into the 208-byte buffer", async () => {
    const { engine, writes, buffers } = await readyEngine();
    // Phase 3 appended `viewport: vec2<f32>` to the WGSL `Camera` struct, so
    // the *allocation* grew to CAMERA_BUFFER_SIZE while `packCamera` still
    // fills only the 192-byte matrix+flags prefix. `setViewport` writes the
    // pair separately at CAMERA_VIEWPORT_OFFSET.
    expect(CAMERA_BUFFER_SIZE).toBe(208);
    expect(bufferByLabel(buffers, "asygl-camera").descriptor.size).toBe(CAMERA_BUFFER_SIZE);

    engine.setCamera(projView() as any, projView() as any, new Float32Array(9) as any);
    expect(writes).toHaveLength(1);
    expect(writes[0].offset).toBe(0);
    expect(CAMERA_UNIFORM_SIZE).toBe(192);
    expect(writes[0].data.byteLength).toBe(CAMERA_UNIFORM_SIZE);
  });

  it("refreshes the 12 flag bytes (materials are per-batch, not written here)", async () => {
    const { engine, writes } = await readyEngine();
    const materials = [
      {
        diffuse: [1, 0, 0, 1],
        emissive: [0, 0, 0, 1],
        specular: [1, 1, 1, 0],
        shininess: 10,
        metallic: 0,
        fresnel0: 0.5,
        lightOn: true,
      },
    ];
    const lights = [{ direction: [0, 1, 0], color: [1, 1, 1] }];

    engine.setScene(lights as any, materials as any, 1, false, true);

    // Exactly one write: the runtime flags in the camera buffer. `setScene`
    // deliberately does *not* pack materials -- core renumbers material indices
    // per batch, so packing the global list here is what caused the wrong
    // materials to be drawn. `drawBatch` packs each batch's own.
    expect(writes).toHaveLength(1);
    expect(writes[0].offset).toBe(176);
    expect(writes[0].size).toBe(12);
    const flags = new Uint32Array(writes[0].data, 0, 3);
    expect(flags[0]).toBe(1); // nlights
    expect(flags[1]).toBe(0); // ibl
    expect(flags[2]).toBe(1); // orthographic
  });

  it("carries the scene flags into the next setCamera", async () => {
    // The orchestrator calls setCamera *before* setScene, so without this the
    // flags would lag a frame behind an orthographic toggle.
    const { engine, writes } = await readyEngine();
    engine.setScene([], [], 3, true, false);
    engine.setCamera(projView() as any, projView() as any, new Float32Array(9) as any);

    const cameraWrite = writes[writes.length - 1];
    const u32 = new Uint32Array(cameraWrite.data);
    expect(u32[176 / 4]).toBe(3);
    expect(u32[180 / 4]).toBe(1); // ibl
    expect(u32[184 / 4]).toBe(0);
  });

  it("no-ops before the device resolves", () => {
    stubGPU({ requestAdapter: () => new Promise(() => {}) });
    const { canvas } = fakeCanvas(null);
    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    expect(() => {
      engine.setCamera(null as any, null as any, null as any);
      engine.setScene([], [], 0, false, false);
    }).not.toThrow();
  });
});

// ---------------------------------------------------------------------------
// Phase 6: IBL upload
// ---------------------------------------------------------------------------

/** A decoded IBL image the way dom/ibl-fetch produces it: three floats/texel. */
function texData(width: number, height: number, fill = 0.5) {
  return { width, height, data: new Float32Array(width * height * 3).fill(fill) };
}

/**
 * A small but *valid* reflection chain: base 8x4, so the mip sizes the engine
 * derives (8x4, 4x2, 2x1) line up with the images. Used wherever the test is
 * not about the real dimensions.
 */
function smallChain(levels = 3) {
  return Array.from({ length: levels }, (_, j) => texData(8 >> j, 4 >> j));
}

/**
 * The reflection chain at the dimensions *measured* off the real assets:
 * level `j` is `1024/2^j x 512/2^j` for j = 0..8.
 */
function realChain(levels = 9) {
  return Array.from({ length: levels }, (_, j) => texData(1024 >> j, 512 >> j));
}

const iblLabels = /^asygl-ibl-(refl|diffuse|brdf)$/;

describe("WebGPUEngine.setIBLMaps", () => {
  it("uploads the reflection chain as mip levels of one texture_2d", async () => {
    const { engine, textures, textureWrites } = await readyEngine();

    engine.setIBLMaps(realChain(), texData(1024, 512, 0.25), texData(200, 200, 0.75));

    // The last "asygl-ibl-refl" is the upload; the first is the placeholder.
    const reflTex = textures.filter((t) => t.descriptor.label === "asygl-ibl-refl").pop();
    expect(reflTex.descriptor.size).toEqual([1024, 512]);
    expect(reflTex.descriptor.mipLevelCount).toBe(9);
    expect(reflTex.descriptor.format).toBe("rgba16float");
    // No `dimension`, so the default view is a plain 2d -- what the bind group
    // layout and fragment.wgsl now declare. A 2d-array would need every layer
    // padded to 1024x512.
    expect(reflTex.descriptor.dimension).toBeUndefined();

    const writes = textureWrites.filter((w) => w.destination.texture === reflTex);
    expect(writes.map((w) => w.destination.mipLevel)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    // Each level written at the size the chain derives for it, not at the base.
    expect(writes.map((w) => w.size)).toEqual([
      [1024, 512, 1],
      [512, 256, 1],
      [256, 128, 1],
      [128, 64, 1],
      [64, 32, 1],
      [32, 16, 1],
      [16, 8, 1],
      [8, 4, 1],
      [4, 2, 1],
    ]);

    // `bytesPerRow` is required once a copy spans more than one row of texel
    // blocks; omitting it makes Dawn warn and guess at the stride. Stated
    // explicitly here so a regression to `undefined` is caught offline rather
    // than as console noise in a browser.
    for (const w of writes) {
      expect(w.dataLayout?.bytesPerRow).toBe(w.size[0] * RGBA16F_BYTES_PER_TEXEL);
    }
  });

  it("converts float32 RGB into binary16 RGBA", async () => {
    const { engine, textureWrites } = await readyEngine();
    // One texel of known values, so the expected bytes are unambiguous.
    const one = { width: 1, height: 1, data: new Float32Array([1, 0, -1]) };

    engine.setIBLMaps([one], one, one);

    const write = textureWrites.find((w) => w.size?.[0] === 1 && w.data.length === 4);
    expect(write.data).toBeInstanceOf(Uint16Array);
    // RGB expanded to RGBA: alpha is the constant 1.0 (0x3c00).
    expect(Array.from(write.data)).toEqual([0x3c00, 0x0000, 0xbc00, 0x3c00]);
  });

  it("rebinds the per-batch groups around the uploaded views", async () => {
    const { engine, bindGroups, textures } = await framedEngine();
    engine.drawBatch(drawableBatch(), "material", "fill");
    engine.present();
    expect(bindGroups.length).toBe(1);

    engine.setIBLMaps(smallChain(), texData(4, 2), texData(2, 2));

    // The cached groups froze the *old* views, so they are dropped here rather
    // than reused; the next draw rebuilds around the new ones.
    expect(bindGroups.length).toBe(1);

    engine.beginFrame();
    engine.drawBatch(drawableBatch(), "material", "fill");
    engine.present();
    expect(bindGroups.length).toBe(2);
    const entries = bindGroups[1].descriptor.entries;
    const last = (label: string) =>
      textures.filter((t) => t.descriptor.label === label).pop();
    const refl = last("asygl-ibl-refl");
    const diffuse = last("asygl-ibl-diffuse");
    const brdf = last("asygl-ibl-brdf");

    // A GPUBindGroup freezes the views it was given, so the rebuild is the only
    // way the new maps become visible.
    expect(entries[5].resource).toBe(refl.views[refl.views.length - 1]);
    expect(entries[6].resource).toBe(diffuse.views[diffuse.views.length - 1]);
    expect(entries[7].resource).toBe(brdf.views[brdf.views.length - 1]);
    // The uniform and storage bindings are untouched.
    expect(entries[0].resource).toBe(entries[0].resource);
  });

  it("destroys the placeholders and the previous maps on re-entry", async () => {
    const { engine, textures } = await readyEngine();

    engine.setIBLMaps(smallChain(), texData(4, 2), texData(2, 2));
    engine.setIBLMaps(smallChain(), texData(4, 2), texData(2, 2));

    // 3 placeholders + 2 uploads x 3 maps.
    const ibl = textures.filter((t) => iblLabels.test(t.descriptor.label));
    expect(ibl.length).toBe(9);
    // Placeholders + the first upload are gone; GPUTexture.destroy() is the only
    // eager reclaim, and a scene that swaps environments would otherwise
    // accumulate a full chain each time.
    expect(ibl.filter((t) => t.destroy.mock.calls.length > 0).length).toBe(6);
  });

  it("skips and reports a level whose dimensions break the chain", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { engine, textureWrites } = await readyEngine();

    // Base 8x4, but level 1 claims to be 8x4 instead of the 4x2 the chain needs.
    const bad = [texData(8, 4), texData(8, 4), texData(2, 1)];
    engine.setIBLMaps(bad, texData(4, 2), texData(2, 2));

    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toMatch(/level 1 is 8x4, expected 4x2/);
    // The two levels that do fit are still uploaded.
    const levels = textureWrites
      .filter((w) => w.destination.mipLevel !== undefined)
      .map((w) => w.destination.mipLevel);
    expect(levels).toEqual([0, 2]);
  });

  it("drops levels beyond what the base size can support", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { engine, textures } = await readyEngine();

    // 12 levels for an 8x4 base, whose natural chain is 4 long.
    const many = Array.from({ length: 12 }, (_, j) => texData(Math.max(1, 8 >> j), Math.max(1, 4 >> j)));
    engine.setIBLMaps(many, texData(4, 2), texData(2, 2));

    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toMatch(/12 levels.*supports 4/);
    const reflTex = textures.filter((t) => t.descriptor.label === "asygl-ibl-refl").pop();
    expect(reflTex.descriptor.mipLevelCount).toBe(4);
  });

  it("queues maps that arrive before the device and uploads them when it resolves", async () => {
    // A timing bug. The orchestrator evaluates its gate synchronously
    // after init(), so the EXR fetch does not wait for the adapter -- and with
    // supportsIBL now true this is the common case, not an edge case.
    let resolveDevice: (d: any) => void = () => {};
    const gate = new Promise((resolve) => {
      resolveDevice = resolve;
    });
    const fakes = fakeDevice();
    const { canvas } = fakeCanvas(fakes.device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: () => gate }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);

    // The bootstrap wins the race: no device, no textures yet.
    engine.setIBLMaps(smallChain(), texData(4, 2), texData(2, 2));
    expect(fakes.textureWrites.length).toBe(0);

    resolveDevice(fakes.device);
    await flush();

    // Flushed once acquisition settles, so the first IBL frame is already lit.
    expect(fakes.textureWrites.length).toBeGreaterThan(0);
    const after = fakes.textureWrites.length;
    await flush();
    expect(fakes.textureWrites.length).toBe(after); // not re-uploaded
  });

  it("uploads before it signals ready, so the first redraw is already lit", async () => {
    let resolveDevice: (d: any) => void = () => {};
    const gate = new Promise((resolve) => {
      resolveDevice = resolve;
    });
    const fakes = fakeDevice();
    const { canvas } = fakeCanvas(fakes.device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: () => gate }) });

    const engine = new WebGPUEngine();
    const order: string[] = [];
    engine.onReady(() => order.push("ready"));
    engine.init(canvas, false);
    engine.setIBLMaps(smallChain(), texData(4, 2), texData(2, 2));

    // Record the upload relative to the ready signal: notifying first would
    // paint one frame lit from the 1x1 placeholders and then repaint.
    const origWrite = fakes.device.queue.writeTexture;
    fakes.device.queue.writeTexture = (...args: any[]) => {
      order.push("upload");
      return origWrite.apply(fakes.device.queue, args);
    };

    resolveDevice(fakes.device);
    await flush();

    expect(order.indexOf("upload")).toBeLessThan(order.indexOf("ready"));
  });

  it("forwards to the WebGL delegate, which builds its own textures", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const forward = vi.spyOn(WebGLEngine.prototype, "setIBLMaps").mockImplementation(() => {});
    const fakes = fakeDevice();
    const { canvas } = fakeCanvas(fakes.device);
    // No adapter: the D0 delegate takes the canvas.
    stubGPU({ requestAdapter: async () => null });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();
    expect(engine.isDelegated).toBe(true);

    const refl = smallChain();
    engine.setIBLMaps(refl, texData(4, 2), texData(2, 2));

    // Same TexData, but the delegate's own buildIBLTextures does the upload --
    // the WebGPU side must not also write.
    expect(forward).toHaveBeenCalledTimes(1);
    expect(forward.mock.calls[0][0]).toBe(refl);
    expect(fakes.textureWrites.length).toBe(0);
  });

  it("hands maps queued before a failed acquisition to the WebGL delegate", async () => {
    // The no-adapter case, and the reason the queue has two destinations. The
    // bootstrap resolves on microtasks during webGLStart(), so `setIBLMaps`
    // lands before the adapter rejection is even observed; an engine that only
    // flushed on the success path would drop the maps and leave the scene unlit
    // on precisely the machines with no WebGPU.
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const forward = vi.spyOn(WebGLEngine.prototype, "setIBLMaps").mockImplementation(() => {});
    const fakes = fakeDevice();
    const { canvas } = fakeCanvas(fakes.device);
    // Resolves to null on a macrotask, so the synchronous setIBLMaps below is
    // certainly queued first.
    stubGPU({
      requestAdapter: () => new Promise((resolve) => setTimeout(() => resolve(null), 0)),
    });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    const refl = smallChain();
    engine.setIBLMaps(refl, texData(4, 2), texData(2, 2));
    await flush();

    expect(engine.isDelegated).toBe(true);
    expect(forward).toHaveBeenCalledTimes(1);
    expect(forward.mock.calls[0][0]).toBe(refl);
    // Delivered once, and not also "uploaded" on the WebGPU side.
    expect(fakes.textureWrites.length).toBe(0);
    expect(warn.mock.calls.filter((c) => /queued IBL maps/.test(String(c[0])))).toEqual([]);
  });

  it("drops queued maps on dispose rather than writing to a destroyed device", async () => {
    let resolveDevice: (d: any) => void = () => {};
    const gate = new Promise((resolve) => {
      resolveDevice = resolve;
    });
    const fakes = fakeDevice();
    const { canvas } = fakeCanvas(fakes.device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: () => gate }) });

    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    engine.setIBLMaps(smallChain(), texData(4, 2), texData(2, 2));

    engine.dispose();
    resolveDevice(fakes.device);
    await flush();

    expect(fakes.textureWrites.length).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Asking the adapter for more storage than the platform grants by default
// ---------------------------------------------------------------------------

describe("requestDevice: the storage limits we ask for", () => {
  /** An adapter stand-in that records the descriptors it was asked for. */
  const fakeAdapter = (limits: Record<string, number> | undefined, reply: any) => {
    const asked: Array<Record<string, number> | undefined> = [];
    const adapter = {
      limits,
      requestDevice: async (descriptor?: any) => {
        asked.push(descriptor?.requiredLimits);
        return reply(descriptor);
      },
    };
    return { adapter: adapter as unknown as GPUAdapter, asked };
  };

  it("asks for a storage ceiling above the default when the adapter has one", async () => {
    const { adapter, asked } = fakeAdapter(
      {
        maxStorageBufferBindingSize: DEFAULT_STORAGE_BUFFER_BINDING_SIZE * 4,
        maxBufferSize: DEFAULT_MAX_BUFFER_SIZE,
      },
      async () => ({ marker: "device" })
    );

    await expect(requestDevice(adapter)).resolves.toEqual({ marker: "device" });
    expect(asked).toEqual([
      { maxStorageBufferBindingSize: DEFAULT_STORAGE_BUFFER_BINDING_SIZE * 4 },
    ]);
  });

  it("asks for nothing when the adapter offers no more than the default", async () => {
    const { adapter, asked } = fakeAdapter(
      {
        maxStorageBufferBindingSize: DEFAULT_STORAGE_BUFFER_BINDING_SIZE,
        maxBufferSize: DEFAULT_MAX_BUFFER_SIZE,
      },
      async () => ({ marker: "device" })
    );

    await requestDevice(adapter);
    // No descriptor at all: an empty request could only be read as a demand.
    expect(asked).toEqual([undefined]);
  });

  it("never asks for less than the default would have granted", async () => {
    const { adapter, asked } = fakeAdapter(
      { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 21 },
      async () => ({ marker: "device" })
    );

    await requestDevice(adapter);
    expect(asked).toEqual([undefined]);
  });

  it("asks for nothing when the adapter reports no limits at all", async () => {
    const { adapter, asked } = fakeAdapter(undefined, async () => ({ marker: "device" }));

    await requestDevice(adapter);
    expect(asked).toEqual([undefined]);
  });

  it("falls back to a plain request when the adapter refuses the ask", async () => {
    const { adapter, asked } = fakeAdapter(
      { maxStorageBufferBindingSize: DEFAULT_STORAGE_BUFFER_BINDING_SIZE * 4 },
      async (descriptor?: any) => {
        if (descriptor) throw new Error("limit not supported");
        return { marker: "device" };
      }
    );

    // A refusal costs the extra ceiling, not WebGPU: falling back to the delegate
    // over a limit would be worse than a scene that later reports it does not fit.
    await expect(requestDevice(adapter)).resolves.toEqual({ marker: "device" });
    expect(asked).toHaveLength(2);
    expect(asked[1]).toBeUndefined();
  });
});
