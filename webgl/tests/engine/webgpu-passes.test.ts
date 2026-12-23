// AsyGL -- unit tests for the WebGPU frame/pass structure
//
// Splitting the frame into passes in `webgpu.ts`/`draw.ts` has to leave an
// opaque-only scene rendering byte-identically to before. Pixels cannot be
// compared here (the Playwright WebGPU gate documents why: headless Chromium does
// not composite WebGPU output), so what these tests pin is what the splitting
// actually changed, and what it must not have changed:
//
//   1. **the frame's pass structure** -- `beginFrame()` opens the opaque pass
//      through a named lifecycle (`beginOpaquePass`/`applyPassState`/`endPass`)
//      instead of inlining one descriptor, and that pass carries the *two*
//      colour attachments the opaque pass needs: the surface and the opaque
//      capture;
//   2. **the capture attachment** -- allocated at canvas size in `rgba32float`
//      (5), cleared to `alpha = 0` (the 2 "nothing here" sentinel), rebuilt on
//      resize, destroyed on dispose;
//   3. **the draw path is untouched** -- every batch, transparent ones included,
//      still lands in that single pass with the pipeline it always resolved to.
//      That third item is the byte-identity gate expressed as structure.
//
// The fakes model `tests/engine/webgpu-draw.test.ts`: `navigator.gpu`,
// `GPUBufferUsage`, `GPUTextureUsage` and `GPUShaderStage` are stubbed because
// the node environment has none of them, and the device records what the engine
// asked of it rather than pretending to execute anything.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { WebGPUEngine } from "../../src/engine/webgpu/webgpu";
import { WebGLEngine } from "../../src/engine/webgl/webgl";
import { createShaders, MAX_LIGHTS, OIT_PASS_TARGET_FORMAT } from "../../src/engine/webgpu/shaders";
import { BLEND_BIG_SIZE, BLEND_SMALL_SIZE, BLEND_SWITCH_UP } from "../../src/engine/webgpu/oit";


import { CAPTURE_FORMAT } from "../../src/engine/webgpu/capture";
import type { BatchData, DrawKind } from "../../src/engine/renderer";
import { W } from "../../src/core/types";

// --- fakes -----------------------------------------------------------------

/** A render pass as the engine sees it: the descriptor it was opened with, plus
 *  everything recorded into it. */
interface FakePass {
  descriptor: any;
  ended: boolean;
  viewports: number[][];
  scissors: number[][];
  pipelines: any[];
  /** `[group, bindGroup]` pairs, in the order they were set. Phase 4's store pass
   *  is the first to set more than one, so recording them is what makes that
   *  assertable rather than merely silent. */
  bindGroups: Array<{ group: number; bindGroup: any }>;
  draws: number;
}


/** A compute pass as the engine sees it: which pipeline, and how many times it
 *  dispatched. Phase 3's reductions are three dispatches, so recording both is
 *  what makes their order assertable. */
interface FakeComputePass {
  label?: string;
  pipelines: any[];
  /** `[group, bindGroup]` in the order they were set. A compute pass dispatched with
   *  no bind group at an index its shader declares is a validation error, and without
   *  a GPU this is the only place that can be seen. */
  bindGroups: Array<{ group: number; bindGroup: any }>;
  dispatches: Array<[number, number, number]>;
  ended: boolean;
}

/** Copy whatever `queue.writeBuffer` was handed, so a test can read it back later. */
function copyOf(data: any, offset: number, size?: number): Uint8Array {
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data.slice(offset, size === undefined ? undefined : offset + size));
  }
  const view = data as ArrayBufferView;
  const begin = view.byteOffset;
  return new Uint8Array(view.buffer.slice(begin, begin + view.byteLength));
}

function fakeDevice() {
  const passes: FakePass[] = [];
  const computePasses: FakeComputePass[] = [];
  const submitted: unknown[][] = [];
  const textures: any[] = [];
  const pipelines: any[] = [];
  const shaderModules: any[] = [];
  /** `clearBuffer` calls, in order. The OIT per-frame reset is two of them, and
   *  their position relative to the count pass is the whole point of it. */
  const clears: Array<{ buffer: any; offset?: number; size?: number }> = [];
  /** What the feedback staging buffer maps to: `size` then `fragments`, two u32.
   *  Phase 4's growth path reads it back after a submit, so a test drives it by
   *  writing here rather than by mocking `readFeedback`. */
  const feedback = new Uint8Array(8);
  /** Every buffer the engine allocated, so a test can assert on sizes and labels. */
  const buffers: any[] = [];
  /** Every `copyBufferToBuffer`, so a test can see which buffer a frame wrote into. */
  const copies: Array<{ src: any; dst: any; size: number }> = [];
  /** The feedback read-back's mapping, held or released by a test. The staging buffer
   *  is reused between frames, so whether a copy may be encoded depends on whether the
   *  previous one has finished -- which only happens if a test can stop it finishing. */
  const maps = {
    /** Set to make the next `mapAsync` hang until {@link maps.release} is called. */
    held: false,
    release: () => {},
  };
  /** Every bind group the device created, labelled as the engine labelled it. */
  const bindGroups: any[] = [];
  /** Every `queue.writeBuffer`, so a test can see what a uniform was given. */
  const writes: Array<{ buffer: any; offset: number; bytes: Uint8Array }> = [];

  let viewSeq = 0;


  const device: any = {
    limits: { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 28 },
    createCommandEncoder: (descriptor?: any) => ({
      beginRenderPass: (descriptor: any) => {
        const pass: FakePass = {
          descriptor,
          ended: false,
          viewports: [],
          scissors: [],
          pipelines: [],
          bindGroups: [],
          draws: 0,
        };

        passes.push(pass);
        return {
          end: () => {
            pass.ended = true;
          },
          setViewport: (...args: number[]) => pass.viewports.push(args),
          setScissorRect: (...args: number[]) => pass.scissors.push(args),
          setPipeline: (p: any) => pass.pipelines.push(p),
          setBindGroup: (group: number, bindGroup: any) =>
            pass.bindGroups.push({ group, bindGroup }),

          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          draw: () => pass.draws++,
          drawIndexed: () => pass.draws++,
        };
      },
      beginComputePass: (descriptor?: any) => {
        const pass: FakeComputePass = {
          label: descriptor?.label,
          pipelines: [],
          bindGroups: [],
          dispatches: [],
          ended: false,
        };
        computePasses.push(pass);
        return {
          end: () => {
            pass.ended = true;
          },
          setPipeline: (p: any) => pass.pipelines.push(p),
          setBindGroup: (group: number, bindGroup: any) =>
            pass.bindGroups.push({ group, bindGroup }),
          dispatchWorkgroups: (x: number, y: number, z: number) =>
            pass.dispatches.push([x, y, z]),
        };
      },
      clearBuffer: (buffer: any, offset?: number, size?: number) =>
        clears.push({ buffer, offset, size }),
      copyBufferToBuffer: (src: any, _srcOffset: number, dst: any, _dstOffset: number, size: number) =>
        copies.push({ src, dst, size }),
      // Labelled, because a transparent frame now has two of these and *which* ones
      // reach `submit()` is what the drop-the-frame behaviour turns on.
      finish: () => ({ marker: "commandBuffer", label: descriptor?.label ?? "" }),
    }),
    createTexture: (descriptor: any) => {
      // Views are distinct objects, so a test can assert *identity* between the
      // attachment in a pass descriptor and the texture it came from.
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
    createShaderModule: (d: any) => {
      const m = { descriptor: d, marker: "shaderModule" };
      shaderModules.push(m);
      return m;
    },
    createBindGroupLayout: (d: any) => ({ descriptor: d, marker: "bindGroupLayout" }),
    createPipelineLayout: (d: any) => ({ descriptor: d, marker: "pipelineLayout" }),
    createRenderPipeline: (d: any) => {
      const p = { descriptor: d, marker: "renderPipeline" };
      pipelines.push(p);
      return p;
    },
    createComputePipeline: (d: any) => {
      const p = { descriptor: d, marker: "computePipeline" };
      pipelines.push(p);
      return p;
    },
    createBuffer: (d: any) => {
      const buffer = {
        descriptor: d,
        label: d?.label ?? "",
        size: d.size,
        destroy: vi.fn(),


        // The feedback readback maps a staging buffer (5.1.2 will not let a storage
        // buffer be MAP_READ). Without these the engine's `readFeedback()` rejects,
        // and the growth path would go untested behind a swallowed error.
        mapAsync: async () => {
          if (!maps.held) return;
          await new Promise<void>((resolve) => (maps.release = resolve));
        },
        getMappedRange: () => feedback.buffer,
        unmap: () => {},
      };
      buffers.push(buffer);
      return buffer;
    },


    createBindGroup: (d: any) => {
      // Recorded with its label, so a test can assert *which* group a pass bound
      // rather than merely that it bound something.
      const group = { descriptor: d, marker: "bindGroup" };
      bindGroups.push(group);
      return group;
    },
    createSampler: (d: any) => ({ descriptor: d, marker: "sampler" }),
    // Recorded rather than dropped: the composite's background uniform is written
    // through here, and whether a changed `W.background` reaches it is the assertion.
    queue: {
      submit: (...args: unknown[]) => submitted.push(args),
      // The real signature takes a view or an ArrayBuffer with an optional range.
      writeBuffer: (buffer: any, offset: number, data: any, dataOffset = 0, size?: number) =>
        writes.push({ buffer, offset, bytes: copyOf(data, dataOffset, size) }),
    },
    destroy: vi.fn(),
  };
  return {
    device,
    passes,
    computePasses,
    clears,
    submitted,
    textures,
    pipelines,
    shaderModules,
    buffers,
    bindGroups,
    copies,
    maps,
    feedback,
    writes,
  };


}

function fakeCanvas(device: any, width = 100, height = 50) {
  const surfaceViews: any[] = [];
  const context: any = {
    configure: () => {},
    unconfigure: vi.fn(),
    getCurrentTexture: () => ({
      createView: () => {
        const view = { marker: "surfaceView", id: surfaceViews.length };
        surfaceViews.push(view);
        return view;
      },
    }),
  };
  const canvas: any = {
    width,
    height,
    getContext: (id: string) => (id === "webgpu" ? context : null),
  };
  return { canvas, context, surfaceViews };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

// Real spec values, so an assertion on a combined usage flag is meaningful.
const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
const GPU_TEXTURE_USAGE = { COPY_DST: 0x02, TEXTURE_BINDING: 0x04, RENDER_ATTACHMENT: 0x10 };
const GPU_SHADER_STAGE = { NONE: 0, VERTEX: 0x10, FRAGMENT: 0x20, COMPUTE: 0x40 };
// The OIT feedback readback names the map mode symbolically.
const GPU_MAP_MODE = { READ: 0x0001, WRITE: 0x0002 };

const realGlobals = new Map<string, PropertyDescriptor | undefined>();

/** Install the browser globals the engine names symbolically.
 *
 *  `gpu` may be `null` when only the usage and stage constants are needed --
 *  `createShaders` never touches `navigator` -- in which case nothing is saved
 *  for it and nothing is torn down for it. */
function stubGPU(gpu: any | null) {
  const values: Record<string, any> = {
    GPUBufferUsage: GPU_BUFFER_USAGE,
    GPUTextureUsage: GPU_TEXTURE_USAGE,
    GPUShaderStage: GPU_SHADER_STAGE,
    GPUMapMode: GPU_MAP_MODE,
  };
  if (gpu !== null) values.navigator = { gpu };
  for (const name of Object.keys(values)) {
    if (!realGlobals.has(name)) {
      realGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
  }
  for (const [name, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
}

/** Restore exactly what {@link stubGPU} saved -- a name it never stubbed is left
 *  alone rather than deleted. */
function restoreGlobals() {
  for (const [name, descriptor] of realGlobals) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  realGlobals.clear();
}

// --- batch fixtures --------------------------------------------------------

function makeBatch(kind: DrawKind): BatchData {
  const base = { materials: [], rendered: false, partial: false };
  if (kind === "points") {
    return {
      ...base,
      type: "points",
      vertices: [0, 0, 0, 2, 1, 1, 1, 3],
      materialIndices: [0, 0],
      colors: [],
      indices: [0, 1],
      nvertices: 2,
    };
  }
  const colored = kind === "colored" || kind === "transparent";
  return {
    ...base,
    type: "triangles",
    vertices: new Array(18).fill(0.5),
    materialIndices: [0, 0, 0],
    colors: colored ? new Array(12).fill(0.25) : [],
    indices: [0, 1, 2],
    nvertices: 3,
  };
}

// --- harness ---------------------------------------------------------------

interface Harness {
  engine: WebGPUEngine;
  fake: ReturnType<typeof fakeDevice>;
  canvas: any;
  surfaceViews: any[];
}

/** Drive an engine to the ready state without opening a frame. */
async function acquiredEngine(width = 100, height = 50): Promise<Harness> {
  const fake = fakeDevice();
  const { canvas, surfaceViews } = fakeCanvas(fake.device, width, height);
  stubGPU({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
  const engine = new WebGPUEngine();
  engine.init(canvas, false);
  await flush();
  return { engine, fake, canvas, surfaceViews };
}

const captureTextures = (h: Harness) =>
  h.fake.textures.filter((t) => t.descriptor.label === "asygl-opaque-capture");

/** The count/store passes' attachment, canvas-sized like the capture. */
const passTargets = (h: Harness) =>
  h.fake.textures.filter((t) => t.descriptor.label === "asygl-oit-pass-target");

/** The pipeline label `drawBatch` selected. */
const selectedLabel = (pass: FakePass) => pass.pipelines[0]?.descriptor?.label;

/** The most recently selected pipeline in a pass -- which pass a batch drew with
 *  when more than one has drawn into it. */
const lastLabel = (pass: FakePass) =>
  pass.pipelines[pass.pipelines.length - 1]?.descriptor?.label;

/** Write the two u32 the read-back reports: `size`, the deepest per-pixel count,
 *  and `fragments`, the frame's total. This is the only way a test can drive the
 *  growth and the composite-variant choice, since both come out of `sum3`. */
function setFeedback(h: Harness, size: number, fragments: number): void {
  const view = new DataView(h.fake.feedback.buffer);
  view.setUint32(0, size, true);
  view.setUint32(4, fragments, true);
}

/** Open a frame, draw one opaque batch and submit it: the smallest frame that
 *  still produces a surface pass to inspect. */
async function opaqueFrame(): Promise<Harness> {
  const h = await acquiredEngine();
  h.engine.beginFrame();
  h.engine.drawBatch(makeBatch("material"), "material", "fill");
  await h.engine.present();
  return h;
}

beforeEach(() => {
  W.background = [0.25, 0.5, 0.75, 1];
  W.opaque = false; // the capture decision reads it; keep it from leaking between tests
  vi.spyOn(WebGLEngine.prototype, "init").mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  restoreGlobals();
  W.background = [];
  W.opaque = false;
});

// ---------------------------------------------------------------------------
// 1. the frame is a sequence of passes, and today it has one
// ---------------------------------------------------------------------------

describe("present: the opaque pass", () => {
  it("issues a frame's recorded draws into exactly one pass", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");
    h.engine.drawBatch(makeBatch("transparent"), "transparent", "fill");
    h.engine.present();

    // A frame with nothing in the transparency window is one submission and one
    // pass, every batch in it. Asserting the count is what makes "the same image
    // as before" checkable as structure.
    expect(h.fake.passes).toHaveLength(1);
    expect(h.fake.passes[0].ended).toBe(true);
    expect(h.fake.passes[0].draws).toBe(2);
  });

  it("clears the surface to W.background and stores it", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    const attachment = h.fake.passes[0].descriptor.colorAttachments[0];
    expect(attachment.clearValue).toEqual({
      r: W.background[0],
      g: W.background[1],
      b: W.background[2],
      a: W.background[3],
    });
    expect(attachment.loadOp).toBe("clear");
    expect(attachment.storeOp).toBe("store");
  });

  it("keeps depth in the opaque pass alone: cleared here, to 1", async () => {
    // Only this pass touches the depth attachment. The clear value belongs to it
    // rather than to the view, which is what lets a later pass load it.
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    const depth = h.fake.passes[0].descriptor.depthStencilAttachment;
    expect(depth.depthLoadOp).toBe("clear");
    expect(depth.depthClearValue).toBe(1);
    expect(depth.depthStoreOp).toBe("store");
  });

  it("applies the centered sub-rectangle as dynamic state on the pass", async () => {
    // Dynamic state is per *pass*, so `applyPassState` has to run for every pass
    // a frame opens -- this is the assertion that keeps it attached to each pass
    // opener rather than to the frame.
    const h = await acquiredEngine(348, 402);
    W.canvasWidth = 348;
    W.canvasHeight = 300;
    h.engine.setViewport();
    h.engine.beginFrame();
    h.engine.present();

    expect(h.fake.passes[0].viewports[0][2]).toBe(348);
    expect(h.fake.passes[0].viewports[0][3]).toBe(300);
    expect(h.fake.passes[0].scissors[0]).toEqual([0, 0, 348, 402]);
  });

  it("ends the pass and submits the frame once", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    expect(h.fake.passes[0].ended).toBe(true);
    // One submit per frame however many passes it holds: the encoder, not the
    // pass, is what crosses the queue.
    expect(h.fake.submitted).toHaveLength(1);
  });

  it("encodes nothing before present(), so a transparent frame can wait for its count", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");

    // Recording is not encoding: which submission a frame belongs to is not known
    // until its transparency window has been seen.
    expect(h.fake.passes).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 2. two colour attachments in the opaque pass
// ---------------------------------------------------------------------------

describe("the capture attachment", () => {
  it("attaches the surface first and the capture second", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    const attachments = h.fake.passes[0].descriptor.colorAttachments;
    expect(attachments).toHaveLength(2);

    const capture = captureTextures(h);
    expect(capture).toHaveLength(1);
    // Identity, not equality of shape: the second attachment really is the view
    // of the texture the engine allocated.
    expect(capture[0].views).toContain(attachments[1].view);
    expect(capture[0].views).not.toContain(attachments[0].view);
  });

  it("allocates it rgba32float, canvas-sized, as a render attachment", async () => {
    const h = await acquiredEngine(174, 201);
    h.engine.beginFrame();

    const capture = captureTextures(h)[0];
    expect(CAPTURE_FORMAT).toBe("rgba32float");
    expect(capture.descriptor.format).toBe(CAPTURE_FORMAT);
    expect(Array.from(capture.descriptor.size)).toEqual([174, 201]);
    expect(capture.descriptor.usage & GPU_TEXTURE_USAGE.RENDER_ATTACHMENT).toBeTruthy();
  });

  it("clears its alpha to 0 -- the 'nothing opaque here' sentinel", async () => {
    // `capture.a == 0.0` is what tells the composite there is no opaque geometry
    // under a pixel, and `gl_FragCoord.z == 0` would mean a fragment on the near
    // plane. The clear value is load-bearing, so it is pinned here.
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    expect(h.fake.passes[0].descriptor.colorAttachments[1].clearValue).toEqual({
      r: 0,
      g: 0,
      b: 0,
      a: 0,
    });
  });

  it("stores it, so a later pass may read it", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    expect(h.fake.passes[0].descriptor.colorAttachments[1].storeOp).toBe("store");
  });

  it("is rebuilt when the canvas moves, and the old one released", async () => {
    const h = await acquiredEngine(100, 50);
    h.engine.beginFrame();
    const first = captureTextures(h)[0];
    expect(Array.from(first.descriptor.size)).toEqual([100, 50]);

    // Core sizes the element itself and reports nothing, so this is what a window
    // resize looks like from here: the element moves, and the next frame notices.
    h.canvas.width = 240;
    h.canvas.height = 120;
    h.engine.beginFrame();

    const all = captureTextures(h);
    expect(all).toHaveLength(2);
    expect(Array.from(all[1].descriptor.size)).toEqual([240, 120]);
    // A GPUTexture's size is fixed at creation, so the stale one has to go.
    expect(first.destroy).toHaveBeenCalled();
  });

  it("allocates nothing across frames while the canvas stands still", async () => {
    // Every frame of an interaction opens on a canvas that has not moved. A rebuild
    // paid for each of them is paid for again: the capture, the depth attachment beside
    // it, and the OIT pass target for a transparent scene -- each allocated and
    // destroyed once more for nothing.
    const h = await acquiredEngine(100, 50);
    h.engine.beginFrame();
    h.engine.present();
    const before = h.fake.textures.length;

    for (let i = 0; i < 3; i++) {
      h.engine.beginFrame();
      h.engine.present();
    }

    expect(h.fake.textures).toHaveLength(before);
    expect(captureTextures(h)).toHaveLength(1);
  });

  it("is destroyed on dispose()", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    const capture = captureTextures(h)[0];

    h.engine.dispose();

    expect(capture.destroy).toHaveBeenCalled();
    expect(h.fake.device.destroy).toHaveBeenCalled();
  });

  it("exists before the first frame, so configure and a size change are its rebuild points", async () => {
    const h = await acquiredEngine();
    // Allocated with the surface at configuration time rather than lazily on the
    // first `beginFrame()`: an attachment that appears mid-frame would have to be
    // threaded through every code path that opens a pass.
    expect(captureTextures(h)).toHaveLength(1);
  });

  it("is rebuilt when the canvas changes size without being reported", async () => {
    // Core resizes the canvas element directly (core/camera.ts) and tells no engine
    // about it, so the engine learns of a change here rather than being notified. Since
    // the surface follows the canvas by itself, every attachment it owns would be left at
    // the old size: blend samples the capture at integer screen coordinates, an
    // out-of-range `textureLoad` reads as zero alpha, and zero is this engine's "nothing
    // opaque here" -- so transparency would composite over opaque geometry with no depth
    // test across the grown region. Measured as a wrong rectangle of the screen that a
    // later redraw appeared to cure, when in fact only moved geometry out of it.
    const h = await acquiredEngine(100, 50);
    h.engine.beginFrame();
    expect(captureTextures(h)).toHaveLength(1);

    // A window resize with no `resize()` call: the canvas element alone changes.
    h.canvas.width = 240;
    h.canvas.height = 120;
    h.engine.beginFrame();

    const all = captureTextures(h);
    expect(all, "the capture was not rebuilt for the new canvas size").toHaveLength(2);
    expect(Array.from(all[1].descriptor.size)).toEqual([240, 120]);
    expect(all[0].destroy).toHaveBeenCalled();

    // And the first frame after acquisition must *not* rebuild: acquisition built these
    // at configuration time, so a size it does not recognise would be a wasted recreate.
    const fresh = await acquiredEngine(80, 60);
    fresh.engine.beginFrame();
    expect(captureTextures(fresh)).toHaveLength(1);
  });

  it("is left out for a scene Asymptote says has nothing to composite", async () => {
    // The flag is the emitter's own verdict on the scene, and its rule is the wider of
    // the two -- any alpha below 1 anywhere in a patch's corner colours, a mesh's vertex
    // colours or a primitive's material -- so a scene it calls opaque cannot produce a
    // transparent batch by the page's reckoning either. An attachment costing
    // `rgba32float` at canvas size for the life of the frame is then pure overhead, and
    // leaving it out also frees a device that rejected the format to draw the scene:
    // the refusal is only fatal to a frame that reads it.
    W.opaque = true;
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");
    await h.engine.present();

    expect(captureTextures(h)).toHaveLength(0);
    const opaque = h.fake.passes.find((p) => passLabel(p) === "asygl-opaque");
    // The pass and the pipelines have to agree on how many attachments there are: one
    // here, and one target where it drew from.
    expect(opaque.descriptor.colorAttachments).toHaveLength(1);
    expect(opaque.pipelines[0].descriptor.fragment.targets).toHaveLength(1);

    // Nor is the question asked. A verdict about the format is read by
    // `createCaptureView()` alone, so probing would cost a 1x1 pass and an error scope
    // pair -- and, worse, the await that holds one open across a frame's first draws.
    expect(h.engine.captureProbe).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// 3. the pipelines match the pass they draw into
// ---------------------------------------------------------------------------

describe("createShaders: two colour targets, and which variants write the second", () => {
  const SURFACE = "bgra8unorm-srgb";

  function build() {
    // Only the usage/stage constants: `createShaders` never reaches for a device
    // adapter, so there is no `navigator.gpu` to stub. Stubbed per test rather
    // than in a `beforeAll` because the file-level `afterEach` restores the
    // globals after every test, including these.
    stubGPU(null);
    const fake = fakeDevice();
    const shaders = createShaders(fake.device, {
      nmaterials: 8,
      nlights: MAX_LIGHTS,
      surfaceFormat: SURFACE,
      depthFormat: "depth24plus",
      capture: true,
    });
    return { shaders, pipelines: fake.pipelines };
  }

  it("declares both targets on every variant", () => {
    const { pipelines } = build();
    expect(pipelines).toHaveLength(7);
    for (const p of pipelines) {
      const targets = p.descriptor.fragment.targets;
      expect(targets, p.descriptor.label).toHaveLength(2);
    }
  });

  it("writes the capture from every variant", () => {
    // Every one of these belongs to the frame's opaque pass, and a pipeline may not
    // declare fewer targets than the pass has attachments -- so all of them declare
    // both, and all of them write the second through capture.wgsl's entry points.
    const { pipelines } = build();
    expect(pipelines).toHaveLength(7);
    for (const p of pipelines) {
      const [surface, capture] = p.descriptor.fragment.targets;
      expect(surface.format, p.descriptor.label).toBe(SURFACE);
      expect(surface.writeMask, p.descriptor.label).toBeUndefined();
      expect(capture.format, p.descriptor.label).toBe(CAPTURE_FORMAT);
      expect(capture.writeMask, p.descriptor.label).toBeUndefined();
      // An unmasked target needs a shader that outputs @location(1), which is
      // exactly what the `*_capture` entry points do.
      expect(p.descriptor.fragment.entryPoint.endsWith("_capture"), p.descriptor.label).toBe(true);
    }
  });

  it("leaves blending off for the capture target", () => {
    // Vulkan requires blendEnable = VK_FALSE for an attachment without
    // COLOR_ATTACHMENT_BLEND_BIT, which RGBA32F generally lacks. Undefined here
    // means disabled. The surface target blends for every variant except pixel
    // markers, which GL and Vulkan draw opaque.
    const { pipelines } = build();
    for (const p of pipelines) {
      expect(p.descriptor.fragment.targets[1].blend, p.descriptor.label).toBeUndefined();
      const isPixel = p.descriptor.label === "asygl-pixel";
      expect(
        p.descriptor.fragment.targets[0].blend !== undefined,
        p.descriptor.label
      ).toBe(!isPixel);
    }
  });

  it("keeps the surface target's blend state", () => {
    // Regression: the masked second target must not have displaced the first.
    const { shaders } = build();
    const blend = (shaders.material as any).descriptor.fragment.targets[0].blend;
    expect(blend.color.srcFactor).toBe("src-alpha");
    expect(blend.color.dstFactor).toBe("one-minus-src-alpha");
  });
});

// ---------------------------------------------------------------------------
// 4. what a frame encodes, and when
// ---------------------------------------------------------------------------

describe("a transparent frame is two submissions", () => {
  it("counts in the first and draws the image in the second", async () => {
    const h = await acquiredEngine();
    setFeedback(h, 1, 4);
    h.engine.beginFrame();

    h.engine.drawBatch(makeBatch("material"), "material", "fill");
    h.engine.beginTransparentSort();
    h.engine.drawBatch(makeBatch("transparent"), "transparent", "fill");
    h.engine.endTransparentSort();
    h.engine.drawBatch(makeBatch("points"), "points", "fill");

    // The window's own work is encoded as it closes -- and nothing else is. No
    // pixel has been written, because the fragment arrays cannot be sized until
    // this frame's total comes back.
    expect(h.fake.passes.map(passLabel)).toEqual(["asygl-oit-count"]);

    // The count pass writes nothing: its one colour target is discarded and carries
    // no depth attachment, which together are what make it count every fragment
    // rather than depending on two sets of depth state agreeing.
    expect(h.fake.passes[0].descriptor.colorAttachments).toHaveLength(1);
    expect(h.fake.passes[0].descriptor.colorAttachments[0].storeOp).toBe("discard");
    expect(h.fake.passes[0].descriptor.depthStencilAttachment).toBeUndefined();
    // One draw: the transparent batch, replayed with the count pipeline.
    expect(h.fake.passes[0].draws).toBe(1);

    await h.engine.present();

    // The second half draws the whole image: opaque base, store, composite. The
    // transparent geometry never reaches the surface pass -- the composite writes
    // those pixels, which is what makes the result order-independent.
    expect(h.fake.passes.map(passLabel)).toEqual([
      "asygl-oit-count",
      "asygl-opaque",
      "asygl-oit-store",
      "asygl-oit-blend",
    ]);
    // The opaque base carries what was drawn outside the window, in order.
    expect(selectedLabel(h.fake.passes[1])).toBe("asygl-material-fill");
    expect(lastLabel(h.fake.passes[1])).toBe("asygl-pixel");

    // Three compute passes, one per reduction, in dispatch order -- separate
    // passes so each kernel's output is visible to the next at a pass boundary.
    expect(h.fake.computePasses.map((p) => p.label)).toEqual([
      "asygl-oit-sum1",
      "asygl-oit-sum2",
      "asygl-oit-sum3",
    ]);
    // Each one bound before it dispatched: a compute pass with no bind group at an
    // index its shader declares is a validation error, which invalidates the command
    // buffer and takes the frame with it. Dawn reports that on real hardware; nothing
    // in this environment surfaces it, so the binding is asserted here instead.
    const computeGroup = h.fake.bindGroups.find(
      (b: any) => b.descriptor.label === "asygl-oit-compute-bind-group"
    );
    expect(computeGroup, "the reductions' bind group was never created").toBeDefined();
    for (const p of h.fake.computePasses) {
      expect(p.bindGroups.map((b) => b.group), `${p.label} dispatched unbound`).toEqual([0]);
      expect(p.bindGroups[0].bindGroup, `${p.label} bound the wrong group`).toBe(computeGroup);
    }
    // sum2 is a single workgroup whatever the canvas is; sum1 and sum3 each cover
    // one workgroup per GROUP_SIZE span of count[], so they agree with each other.
    expect(h.fake.computePasses[1].dispatches).toEqual([[1, 1, 1]]);
    expect(h.fake.computePasses[0].dispatches).toHaveLength(1);
    expect(h.fake.computePasses[2].dispatches).toEqual(h.fake.computePasses[0].dispatches);
    // And the counters were cleared before the count pass that accumulates into
    // them, which is the whole reason the reset is encoded here rather than at
    // frame start.
    expect(h.fake.clears).toHaveLength(2);
  });

  it("issues the recorded draws into the surface pass in draw order", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();

    for (const [kind, mode] of [
      ["points", "fill"],
      ["material", "wireframe"],
      ["colored", "fill"],
      ["triangles", "fill"],
    ] as Array<[DrawKind, "fill" | "wireframe"]>) {
      h.engine.drawBatch(makeBatch(kind), kind, mode);
    }
    await h.engine.present();

    // Recorded in draw order and issued in that order: the surface pass replays
    // exactly what core drew.
    expect(h.fake.passes[0].pipelines.map((p: any) => p.descriptor.label)).toEqual([
      "asygl-pixel",
      "asygl-material-line",
      "asygl-color-fill",
      "asygl-transparent-fill",
    ]);
  });

  it("draws nothing once the frame is presented", async () => {
    // A batch drawn after present() has no frame to be recorded into: `beginFrame`
    // starts a new one, and nothing else encodes.
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.present();

    expect(() => h.engine.drawBatch(makeBatch("material"), "material", "fill")).not.toThrow();
    expect(h.fake.passes[0].draws).toBe(0);
  });

  it("survives dispose() mid-frame", async () => {
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");

    expect(() => h.engine.dispose()).not.toThrow();
  });
});

// ---------------------------------------------------------------------------
// 5. the store pass, and the buffers it needs
// ---------------------------------------------------------------------------
//
// The count and reduction passes decide where each transparent fragment goes;
// `oit-fragment.wgsl` is what puts it there. What these tests pin is the wiring
// around that shader -- which passes a transparent frame opens, in what order, with
// which pipelines and bind groups -- because the arithmetic itself is checked
// against a CPU reference in `webgpu-oit-count.test.ts`.
//
// The fact that shapes every test below: the fragment arrays have to be at least as
// large as the frame's own total, and a total only comes back after the submission
// carrying it. So a transparent frame is two submissions -- counts, then image --
// and both halves belong to one image with nothing moving between them.

/** Drive one transparent frame: open the window, draw the batch, run the count,
 *  and let the second half finish. */
async function transparentFrame(h: Harness): Promise<void> {
  h.engine.beginFrame();
  h.engine.beginTransparentSort();
  h.engine.drawBatch(makeBatch("transparent"), "transparent", "fill");
  h.engine.endTransparentSort();
  await h.engine.present();
}

/** The label a recorded render pass was opened with. */
const passLabel = (p: FakePass) => p.descriptor.label ?? "";

/** The two passes that rasterize without writing: count and store.
 *
 *  Identified by label rather than by "has no attachment", because a pass with no
 *  attachment at all is invalid -- Dawn rejects it, the command buffer around it is
 *  invalidated and the frame submits nothing. Both now carry the masked-off target
 *  (`OIT_PASS_TARGET_FORMAT`). What still has to hold for them is asserted next to
 *  each use: no depth attachment, and a colour target discarded rather than stored. */
const NON_WRITING_PASSES = ["asygl-oit-count", "asygl-oit-store"];
const nonWritingPasses = (h: Harness) => h.fake.passes.filter((p) => NON_WRITING_PASSES.includes(passLabel(p)));

/** Both write no pixel and test against nothing: one masked colour target, discarded,
 *  and no depth attachment at all. */
function expectWritesNothing(h: Harness, passes: FakePass[]) {
  for (const p of passes) {
    const attachments = p.descriptor.colorAttachments ?? [];
    expect(attachments, `${passLabel(p)} should carry exactly one target`).toHaveLength(1);
    expect(attachments[0].storeOp).toBe("discard");
    expect(p.descriptor.depthStencilAttachment).toBeUndefined();
  }
}

describe("the store pass", () => {
  it("sizes the lists from this frame's own count, and stores into them", async () => {
    const h = await acquiredEngine();
    // What `sum3` reports for this frame: a largest per-pixel count and a total.
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    const sizes = (label: string) =>
      h.fake.buffers.filter((b: any) => b.label === label).map((b: any) => b.size);
    // floor(100 * 11/10) slots, from the total this frame's reduction reported --
    // not from an earlier frame's, which is what let a zoom outrun the allocation.
    expect(sizes("asygl-oit-fragment")).toEqual([110 * 16]);
    expect(sizes("asygl-oit-depth")).toEqual([110 * 4]);

    const free = nonWritingPasses(h);
    expect(free.map(passLabel)).toEqual(["asygl-oit-count", "asygl-oit-store"]);
    expectWritesNothing(h, free);

    // The store pass replays the batch with its own pipeline and sets *two* bind
    // groups: the batch's scene at 0, the PSI lists at 1.
    const store = free[1];
    expect(store.pipelines.map((p: any) => p.descriptor.label)).toEqual(["asygl-oit-store"]);
    expect(store.draws).toBe(1);
    expect(store.bindGroups.map((b) => b.group)).toEqual([0, 1]);

    // Three compute passes in dispatch order: the store pass consumes what sum3
    // wrote, so it cannot come before them.
    expect(h.fake.computePasses.map((p) => p.label)).toEqual([
      "asygl-oit-sum1",
      "asygl-oit-sum2",
      "asygl-oit-sum3",
    ]);
  });

  it("draws only the opaque base when the count comes back zero", async () => {
    const h = await acquiredEngine();
    setFeedback(h, 0, 0);
    await transparentFrame(h);

    // Nothing rasterized: no lists, nothing to composite, and no fragment array
    // allocated for a scene that has none.
    expect(nonWritingPasses(h)).toHaveLength(1);
    expect(h.fake.buffers.filter((b: any) => b.label === "asygl-oit-fragment")).toHaveLength(0);
    const labels = h.fake.passes.map(passLabel);
    expect(labels).toContain("asygl-opaque");
    expect(labels).not.toContain("asygl-oit-store");
    expect(labels).not.toContain("asygl-oit-blend");
  });

  it("gives the store pipeline no colour target, and depth state that writes nothing", async () => {
    const h = await acquiredEngine();
    await transparentFrame(h);
    const store = h.fake.pipelines.find((p: any) => p.descriptor.label === "asygl-oit-store");
    expect(store, "the store pipeline was never built").toBeDefined();
    // 6 step 4 and nointerlock3 1: a fragment shader writing a storage buffer
    // cannot use early-Z, so a depth test here would mask nothing while making this
    // pass's fragment set depend on depth state the count pass does not have.
    expect(store.descriptor.fragment.targets).toEqual([
      { format: OIT_PASS_TARGET_FORMAT, writeMask: 0 },
    ]);
    // No depth state: the pass has no depth attachment to declare against, and
    // declaring any would make this pipeline's fragment set depend on depth state the
    // count pass does not have. The masked colour target above is what makes the
    // descriptor legal -- a pipeline producing no attachment of any kind is rejected
    // with "No attachment was specified." -- while writing no pixel.
    expect(store.descriptor.depthStencil).toBeUndefined();
    // The count pipeline has to agree with it, or the two passes see different
    // fragment sets -- the silent-wrong-pixels case.
    const count = h.fake.pipelines.find(
      (p: any) => p.descriptor.label === "asygl-pipeline-oit-count"
    );
    expect(count.descriptor.fragment.targets).toEqual(store.descriptor.fragment.targets);
    expect(count.descriptor.depthStencil).toBeUndefined();
    // It draws the geometry the surface draw used, so the vertex stage is the
    // frame's own module -- reused rather than compiled a second time.
    expect(store.descriptor.vertex.entryPoint).toBe("vertex_transparent");
    const vertexModules = h.fake.shaderModules.filter(
      (m: any) => m.descriptor.label === "asygl-vertex"
    );
    expect(vertexModules).toHaveLength(1);
    expect(store.descriptor.vertex.module).toBe(vertexModules[0]);
  });

  it("gives the passes that write no pixel a real target, not phantom depth state", async () => {
    // Dawn rejects two things here, and only the first was ever measured. A render
    // *pipeline* producing no attachment of any kind is invalid -- "No attachment was
    // specified." -- and a render *pass* with no attachments is invalid too: "Render
    // pass has no attachments.", which invalidates the command buffer and takes the
    // whole frame down with it. Satisfying the first rule by giving the count and
    // store pipelines depth state they have no attachment to use left the second
    // failing on every device, so a transparent frame rendered nothing at all.
    //
    // Neither error reached the console, an `uncapturederror` event or Playwright's
    // console channel on this backend -- which is why this asserts both halves over
    // what the frame actually builds.
    const h = await acquiredEngine();
    await transparentFrame(h);

    const byLabel = (label: string) =>
      h.fake.pipelines.find((p: any) => p.descriptor.label === label);
    for (const label of ["asygl-pipeline-oit-count", "asygl-oit-store"]) {
      const p = byLabel(label);
      expect(p, `${label} was never built`).toBeDefined();
      // Exactly the target its pass attaches, in that format, and masked off on both
      // sides -- so the pass is legal and no pixel changes.
      expect(p.descriptor.fragment.targets, label).toEqual([
        { format: OIT_PASS_TARGET_FORMAT, writeMask: 0 },
      ]);
      // And no depth state to declare against an attachment the pass does not have.
      expect(p.descriptor.depthStencil, label).toBeUndefined();
    }

    // The half that shipped broken: no pass this frame opens may be without one.
    for (const p of h.fake.passes) {
      const attachments = (p.descriptor.colorAttachments ?? []).length;
      const depth = p.descriptor.depthStencilAttachment ? 1 : 0;
      expect(attachments + depth, `${passLabel(p) || "unlabelled"} has no attachment`).toBeGreaterThan(0);
    }
  });

});

// ---------------------------------------------------------------------------
// 6. the composite pass
// ---------------------------------------------------------------------------
//
// The count and reduce passes decide where each transparent fragment goes, the store
// pass puts it there, and `blend.wgsl` is what reads the lists back and writes pixels --
// so it is the first pass of this sequence whose output is a picture. Its arithmetic is
// checked against a CPU reference in `webgpu-oit-blend.test.ts`; what these tests pin is
// the wiring around it, and the two facts that make it possible at all: the capture
// attachment has to be bindable as a texture, and the pass has to read the offsets *after*
// the store pass decremented them.

describe("the composite pass", () => {
  it("opens after the store pass, over the surface alone", async () => {
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    const blendPass = h.fake.passes.find((p) => passLabel(p) === "asygl-oit-blend");
    expect(blendPass, "no composite pass was opened").toBeDefined();

    // One colour attachment -- the surface, loaded, not cleared: a pixel with no list is
    // discarded by the shader and has to keep the opaque pass's work.
    const attachments = blendPass.descriptor.colorAttachments;
    expect(attachments).toHaveLength(1);
    expect(attachments[0].loadOp).toBe("load");
    expect(attachments[0].storeOp).toBe("store");
    // And that attachment is this frame's own surface, by identity with the opaque
    // pass's: both were acquired in the task that drew the image.
    const opaque = h.fake.passes.find((p) => passLabel(p) === "asygl-opaque");
    expect(attachments[0].view).toBe(opaque.descriptor.colorAttachments[0].view);

    // No depth: `cap.a` carries the opaque depth, and both C++ backends run the
    // composite with depth testing disabled.
    expect(blendPass.descriptor.depthStencilAttachment).toBeUndefined();

    // One fullscreen triangle, one bind group, no vertex buffers to bind.
    expect(blendPass.draws).toBe(1);
    expect(blendPass.bindGroups.map((b) => b.group)).toEqual([0]);

    // The order: counts first, then the opaque base, the lists it composites, and the
    // composite -- which reads the offsets *as the store left them*, a region start only
    // because every fragment decremented its pixel's counter.
    expect(h.fake.passes.map(passLabel)).toEqual([
      "asygl-oit-count",
      "asygl-opaque",
      "asygl-oit-store",
      "asygl-oit-blend",
    ]);
  });

  it("samples the capture attachment, which has to be bindable as a texture", async () => {
    const h = await acquiredEngine();
    await transparentFrame(h);

    // A texture cannot be bound where its descriptor did not ask for it, so this flag is
    // what lets the opaque pass and the composite meet in one attachment.
    const capture = captureTextures(h)[0];
    expect(capture.descriptor.usage & GPU_TEXTURE_USAGE.TEXTURE_BINDING).toBeTruthy();
    expect(capture.descriptor.usage & GPU_TEXTURE_USAGE.RENDER_ATTACHMENT).toBeTruthy();
  });

  it("compiles both ARRAYSIZE variants, and starts on the small one", async () => {
    const h = await acquiredEngine();
    // `size` stays 0, so nothing has asked for the deep stack yet.
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    const modules = h.fake.shaderModules.filter((m: any) =>
      /^asygl-oit-blend-(small|big)$/.test(m.descriptor.label)
    );
    expect(modules.map((m: any) => m.descriptor.label)).toEqual([
      "asygl-oit-blend-small",
      "asygl-oit-blend-big",
    ]);
    expect(modules[0].descriptor.code).toContain(`const ARRAYSIZE: u32 = ${BLEND_SMALL_SIZE}u;`);
    expect(modules[1].descriptor.code).toContain(`const ARRAYSIZE: u32 = ${BLEND_BIG_SIZE}u;`);

    const blendPass = h.fake.passes.find((p) => passLabel(p) === "asygl-oit-blend");
    expect(blendPass?.pipelines[0].descriptor.label).toBe("asygl-oit-blend-small");
  });


  it("switches to the big variant once feedback reports a deeper stack", async () => {
    const h = await acquiredEngine();
    // `size` is the largest per-pixel count; past BLEND_SWITCH_UP that is the deep
    // stack's territory. This frame's own number chooses this frame's pipeline.
    setFeedback(h, BLEND_SWITCH_UP + 4, 100);
    await transparentFrame(h);

    const blendPass = h.fake.passes.find((p) => passLabel(p) === "asygl-oit-blend");
    expect(blendPass.pipelines[0].descriptor.label).toBe("asygl-oit-blend-big");
  });

  it("gives the composite no hardware blending", async () => {
    const h = await acquiredEngine();
    await transparentFrame(h);

    // The shader composites with `mix` per fragment, back to front; hardware blending on
    // top of that would blend the composite with itself.
    for (const label of ["asygl-oit-blend-small", "asygl-oit-blend-big"]) {
      const pipeline = h.fake.pipelines.find((p: any) => p.descriptor.label === label);
      expect(pipeline, `${label} was never built`).toBeDefined();
      expect(pipeline.descriptor.fragment.targets).toHaveLength(1);
      expect(pipeline.descriptor.fragment.targets[0].blend).toBeUndefined();
      expect(pipeline.descriptor.depthStencil).toBeUndefined();
      expect(pipeline.descriptor.vertex.entryPoint).toBe("vertex_blend");
    }
  });

  it("follows a change of W.background between frames", async () => {
    // A bind group carries the buffer, not its contents, so the composite would keep
    // compositing onto whatever was written when the PSI arrays last grew -- except that
    // the engine rewrites the uniform per transparent frame. A pixel with no opaque
    // geometry takes its base from here, so a stale one is a halo around every patch.
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    const background = h.fake.buffers.find((b: any) => b.label === "asygl-oit-blend-background");
    const valuesOf = () =>
      h.fake.writes
        .filter((w) => w.buffer === background)
        .map((w) => Array.from(new Float32Array(w.bytes.buffer)));

    // The first composite writes the background the frame was cleared to...
    expect(valuesOf()[0]).toEqual(W.background.slice(0, 4));
    const before = valuesOf().length;

    // ...and an unchanged background is not rewritten, so this cannot race a frame that
    // is still in flight with the previous value.
    await transparentFrame(h);
    expect(valuesOf()).toHaveLength(before);

    W.background = [0.125, 0.25, 0.5, 1];
    await transparentFrame(h);
    expect(valuesOf().at(-1)).toEqual([0.125, 0.25, 0.5, 1]);
  });

  it("releases the background uniform with the rest of the OIT set", async () => {
    const h = await acquiredEngine();
    await transparentFrame(h);
    const background = h.fake.buffers.find((b: any) => b.label === "asygl-oit-blend-background");
    expect(background, "the composite's background uniform was never allocated").toBeDefined();
    expect(background.size).toBe(16);

    h.engine.dispose();
    expect(background.destroy).toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// 7. what a transparent frame submits, and when
// ---------------------------------------------------------------------------
//
// Two submissions per transparent frame: the counts, which touch nothing the canvas
// owns, and then the image. Neither half is dropped, because the lists are sized
// from the frame's own total before the second one is encoded.

describe("the two submissions of a transparent frame", () => {
  /** The labels of every command buffer that reached `submit()`, in submission order.
   *
   *  A transparent frame has two: the counts and the image. Which ones reach the
   *  queue, and in what order, is asserted by label. */
  // `submit` records its argument list, which is itself `[buffers]`, so this is two
  // levels down before a command buffer's label.
  const submittedLabels = (h: Harness) =>
    h.fake.submitted.flatMap((call) =>
      (call as unknown[][]).flatMap((buffers) => (buffers as any[]).map((b) => b?.label))
    );

  it("submits the counts on their own, and nothing that touches the surface", async () => {
    // The first half goes out before the total is known, so it must not carry the
    // image: presenting it would put submission-ordered transparency on screen.
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);

    h.engine.beginFrame();
    h.engine.beginTransparentSort();
    h.engine.drawBatch(makeBatch("transparent"), "transparent", "fill");
    h.engine.endTransparentSort();
    h.engine.present();

    expect(submittedLabels(h)).toEqual(["asygl-oit"]);

    // The second half follows once the total is back, and is the whole image.
    await flush();
    expect(submittedLabels(h)).toEqual(["asygl-oit", "asygl-frame"]);
  });

  it("submits both halves in order, counts first", async () => {
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    // The store pass writes the lists the composite reads, and both are in the second
    // buffer; the counts have to be visible before it runs.
    expect(submittedLabels(h)).toEqual(["asygl-oit", "asygl-frame"]);
  });

  const stagingCopies = (h: Harness) =>
    h.fake.copies.filter((c) => c.dst.label === "asygl-oit-feedback-staging");

  it("copies the feedback out in the same buffer as the reductions that wrote it", async () => {
    // The copy is ordered after sum3 by being in the same command buffer, which is
    // what makes a resolved mapping mean "the count has finished".
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    expect(stagingCopies(h)).toHaveLength(1);
  });

  it("stands the transparency passes up once, not once per frame", async () => {
    // Every frame that enters the window asks for them, and the stand-up ends by
    // recreating a canvas-sized texture and rebuilding the bind groups around it.
    // Repeated per frame that is an allocation and a free per frame for a scene whose
    // canvas has not moved -- which is every frame of an interaction.
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    const targets = passTargets(h);
    expect(targets).toHaveLength(1);

    await transparentFrame(h);

    expect(passTargets(h)).toHaveLength(1);
    expect(targets[0].destroy).not.toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// 7. a frame that cannot be composited shows nothing rather than part of an image
// ---------------------------------------------------------------------------

describe("a frame that cannot be composited", () => {
  /** Every render pass the frame submitted, by label. */
  const labels = (h: Harness) => h.fake.passes.map(passLabel);

  /** Open a transparent frame and submit its counts, handing back the pending
   *  second half so a test can interleave with it. */
  function openTransparentFrame(h: Harness): Promise<void> {
    h.engine.beginFrame();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");
    h.engine.beginTransparentSort();
    h.engine.drawBatch(makeBatch("transparent"), "transparent", "fill");
    h.engine.endTransparentSort();
    return h.engine.present() as Promise<void>;
  }

  it("clears to the background instead of drawing the opaque half", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const h = await acquiredEngine();
    h.engine.beginFrame();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");
    h.engine.beginTransparentSort();
    // Wireframe resolves to a line-list key, which the count pipeline cannot
    // rasterize. Core never opens the window like this, but if it ever did the
    // frame must be refused rather than counted from two disagreeing fragment sets.
    h.engine.drawBatch(makeBatch("transparent"), "transparent", "wireframe");
    h.engine.endTransparentSort();
    await h.engine.present();

    // Nothing of the scene went out: no opaque pass, no store, no composite. The
    // recorded opaque batch is still recorded -- it simply is not drawn, because
    // showing it alone would hide the transparent geometry instead of drawing it.
    // And the canvas is cleared rather than left holding a picture this scene never
    // produced, because nothing about this failure heals on the next frame.
    expect(labels(h)).toEqual(["asygl-blank"]);
    expect(h.fake.passes[0].pipelines).toHaveLength(0);
    expect(h.fake.passes[0].descriptor.colorAttachments[0].clearValue).toEqual({
      r: 0.25,
      g: 0.5,
      b: 0.75,
      a: 1,
    });
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("reports a scene that will not fit as an error", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const h = await acquiredEngine();
    // The fake device grants 1 MiB of storage binding: 65536 fragments, so this
    // frame's total is far past what it can hold.
    setFeedback(h, 1, 200_000);
    await openTransparentFrame(h);

    // The counts went out -- they touch no attachment the canvas owns -- and then
    // the image was refused rather than drawn minus its transparency.
    expect(labels(h)).toEqual(["asygl-oit-count", "asygl-blank"]);
    // A device that cannot hold this scene will not hold it next frame either, so
    // this is louder than a warning about something that might pass.
    expect(error).toHaveBeenCalledTimes(1);
    expect(warn).not.toHaveBeenCalled();
    expect(error.mock.calls[0].join(" ")).toContain("does not fit");
  });

  it("leaves the canvas alone when the next frame will be correct", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const h = await acquiredEngine();
    setFeedback(h, 1, 4);
    h.fake.maps.held = true;

    const frame = openTransparentFrame(h);
    // Core resizes the element itself on a window resize, so the engine learns of the
    // change here rather than being told.
    h.canvas.width = 200;
    h.canvas.height = 100;
    h.fake.maps.release();
    await frame;

    // The counts, the offsets and the attachments all belonged to the old size, so
    // compositing across two of them would index lists by the wrong stride. But the
    // frame after this one is counted at the new size, so submitting a clear would
    // replace an image worth keeping with a blank one for nothing.
    expect(labels(h)).toEqual(["asygl-oit-count"]);

    // Submitting nothing is only safe because a resize arrives with a redraw request,
    // so the correct frame follows at once instead of leaving the canvas holding a
    // stale one. That is what this pins: the next frame draws in full, and the report
    // was for that one episode rather than for every frame since.
    h.fake.maps.held = false;
    await openTransparentFrame(h);
    expect(labels(h)).toEqual([
      "asygl-oit-count",
      "asygl-oit-count",
      "asygl-opaque",
      "asygl-oit-store",
      "asygl-oit-blend",
    ]);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it("says so once per episode, not once per frame", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const h = await acquiredEngine();
    setFeedback(h, 1, 200_000);

    for (let i = 0; i < 3; ++i) await openTransparentFrame(h);

    // A scene that will not fit fails the same way every frame.
    expect(error).toHaveBeenCalledTimes(1);
    expect(labels(h)).toEqual([
      "asygl-oit-count",
      "asygl-blank",
      "asygl-oit-count",
      "asygl-blank",
      "asygl-oit-count",
      "asygl-blank",
    ]);

    // A frame that draws ends the episode, so a problem that comes and goes is
    // reported each time it starts rather than only the first time.
    setFeedback(h, 1, 4);
    await openTransparentFrame(h);
    expect(error).toHaveBeenCalledTimes(1);
    setFeedback(h, 1, 200_000);
    await openTransparentFrame(h);
    expect(error).toHaveBeenCalledTimes(2);
  });
});

describe("capabilities.exactTransparency", () => {
  it("is claimed by the first frame that runs OIT at all", async () => {
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);

    // Nothing this engine draws depends on submission order any more: the count
    // decides where each fragment goes and the composite sorts what it finds there.
    // So core may skip its centroid sort from the first transparent frame, not the
    // second -- there is no longer a frame that would ship draw order while the
    // lists caught up.
    expect(nonWritingPasses(h).map(passLabel)).toEqual(["asygl-oit-count", "asygl-oit-store"]);
    expectWritesNothing(h, nonWritingPasses(h));
    expect(h.fake.passes.some((p) => passLabel(p) === "asygl-oit-blend")).toBe(true);
    expect(h.engine.capabilities.exactTransparency).toBe(true);
  });

  it("goes false again when the OIT set is released", async () => {
    const h = await acquiredEngine();
    setFeedback(h, 0, 100);
    await transparentFrame(h);
    expect(h.engine.capabilities.exactTransparency).toBe(true);

    h.engine.dispose();
    expect(h.engine.capabilities.exactTransparency).toBe(false);
  });

  it("WebGL never claims it", () => {
    // The other side of the same contract, and the one the goldens depend on:
    // there are no PSI lists to composite, so core's sort is the only thing
    // ordering transparency in that engine.
    expect(new WebGLEngine().capabilities.exactTransparency).toBe(false);
  });
});



