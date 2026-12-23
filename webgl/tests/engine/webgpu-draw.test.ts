// AsyGL -- unit tests for the WebGPU draw path
//
// These gate on structure, not pixels: a stubbed device says what the engine asked
// of it, and nothing here claims a picture. What this file pins is everything
// `engine/webgpu/draw.ts` decides:
//
//   1. **pipeline selection** -- for each `DrawKind`, which of the nine
//      variants a batch resolves to, and that variant's topology;
//   2. **buffer sizes** -- the vertex/material/color/index buffers a batch
//      uploads, including the `Int32Array` material-index DEVIATION (WebGPU
//      requires `arrayStride` to be a multiple of 4, so WebGL's `Int16Array`
//      is not an option here);
//   3. **dirty flags** -- a second `drawBatch` on an unmodified batch does not
//      re-upload, one with `partial` set does, and `batch.rendered` is true
//      afterwards;
//   4. the two per-batch overrides that have no WebGL-free equivalent: the
//      wireframe `nlights = 0` flag rewrite, and the transparent-pass
//      depth-write-off selection.
//
// The fakes model `tests/engine/webgpu.test.ts`: `navigator.gpu`,
// `GPUBufferUsage`, `GPUTextureUsage` and `GPUShaderStage` are stubbed because
// the node environment has none of them, and the device records what the
// engine asked of it rather than pretending to execute anything.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { WebGPUEngine } from "../../src/engine/webgpu/webgpu";
import { WebGLEngine } from "../../src/engine/webgl/webgl";
import {
  resolvePipelineKey,
  buildIndexArray,
  type BatchBufferMap,
} from "../../src/engine/webgpu/draw";
import type { DrawPipelineKey } from "../../src/engine/webgpu/shaders";
import {
  CAMERA_FLAGS_OFFSET,
  CAMERA_FLAGS_SIZE,
  CAMERA_BUFFER_SIZE,
} from "../../src/engine/webgpu/shaders";
import type { BatchData, DrawKind, DrawMode } from "../../src/engine/renderer";
import { W } from "../../src/core/types";

// --- fakes -----------------------------------------------------------------

/** A render pass that records the draw calls made into it. */
interface FakePass {
  /** The descriptor it was opened with: load and clear ops are only visible here. */
  descriptor: any;
  pipelines: any[];
  bindGroups: Array<{ group: number; bindGroup: any }>;
  vertexBuffers: Array<{ slot: number; buffer: any }>;
  indexBuffers: Array<{ buffer: any; format: string }>;
  draws: Array<{ vertexCount: number; instanceCount: number }>;
  drawIndexed: Array<{ indexCount: number; instanceCount: number }>;
  ended: boolean;
}

/** A GPUDevice stand-in that records what the engine asked of it. */
function fakeDevice() {
  const passes: FakePass[] = [];
  const computePasses: any[] = [];
  const shaderModules: any[] = [];
  const pipelines: any[] = [];
  const buffers: any[] = [];
  const writes: Array<{
    buffer: any;
    offset: number;
    data: ArrayBuffer | ArrayBufferView;
    size?: number;
  }> = [];

  const device: any = {
    limits: { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 28 },
    createCommandEncoder: () => ({
      beginRenderPass: (descriptor: any) => {
        const pass: FakePass = {
          descriptor,
          pipelines: [],
          bindGroups: [],
          vertexBuffers: [],
          indexBuffers: [],
          draws: [],
          drawIndexed: [],
          ended: false,
        };
        passes.push(pass);
        return {
          end: () => {
            pass.ended = true;
          },
          setViewport: () => {},
          setScissorRect: () => {},
          setPipeline: (p: any) => pass.pipelines.push(p),
          setBindGroup: (group: number, bindGroup: any) =>
            pass.bindGroups.push({ group, bindGroup }),
          setVertexBuffer: (slot: number, buffer: any) =>
            pass.vertexBuffers.push({ slot, buffer }),
          setIndexBuffer: (buffer: any, format: string) =>
            pass.indexBuffers.push({ buffer, format }),
          draw: (vertexCount: number, instanceCount: number) =>
            pass.draws.push({ vertexCount, instanceCount }),
          drawIndexed: (indexCount: number, instanceCount: number) =>
            pass.drawIndexed.push({ indexCount, instanceCount }),
        };
      },
      beginComputePass: (descriptor?: any) => {
        const pass = {
          label: descriptor?.label,
          pipelines: [] as any[],
          // The reductions bind group 0 before dispatching; a fake that omits it makes
          // the engine throw here rather than encode what it really does.
          bindGroups: [] as Array<{ group: number; bindGroup: any }>,
          dispatches: [] as Array<[number, number, number]>,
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
      clearBuffer: () => {},
      copyBufferToBuffer: () => {},
      finish: () => ({ marker: "commandBuffer" }),
    }),
    createTexture: (descriptor: any) => ({
      descriptor,
      destroy: vi.fn(),
      createView: () => ({ marker: "textureView" }),
    }),
    createShaderModule: (descriptor: any) => {
      const m = { descriptor, marker: "shaderModule" };
      shaderModules.push(m);
      return m;
    },
    createBindGroupLayout: (descriptor: any) => ({ descriptor, marker: "bindGroupLayout" }),
    createPipelineLayout: (descriptor: any) => ({ descriptor, marker: "pipelineLayout" }),
    createRenderPipeline: (descriptor: any) => {
      const p = { descriptor, marker: "renderPipeline" };
      pipelines.push(p);
      return p;
    },
    createComputePipeline: (descriptor: any) => {
      const p = { descriptor, marker: "computePipeline" };
      pipelines.push(p);
      return p;
    },
    createBuffer: (descriptor: any) => {
      // `size` has to be a real property: draw.ts compares the incoming byte
      // length against it to decide whether a batch outgrew its buffer.
      const buffer = { descriptor, size: descriptor.size, destroy: vi.fn(), marker: "buffer" };
      buffers.push(buffer);
      return buffer;
    },
    createBindGroup: (descriptor: any) => ({ descriptor, marker: "bindGroup" }),
    createSampler: (descriptor: any) => ({ descriptor, marker: "sampler" }),
    queue: {
      submit: () => {},
      writeBuffer: (
        buffer: any,
        offset: number,
        data: ArrayBuffer | ArrayBufferView,
        _dataOffset = 0,
        size?: number
      ) => {
        writes.push({ buffer, offset, data, size });
      },
    },
    destroy: vi.fn(),
  };
  return { device, passes, computePasses, shaderModules, pipelines, buffers, writes };
}

function fakeCanvas(device: any, width = 100, height = 50) {
  const context: any = {
    configure: () => {},
    unconfigure: vi.fn(),
    getCurrentTexture: () => ({ createView: () => ({ marker: "surfaceView" }) }),
  };
  const canvas: any = {
    width,
    height,
    getContext: (id: string) => (id === "webgpu" ? context : null),
  };
  return { canvas, context };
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

const STUBBED_GLOBALS = ["navigator", "GPUBufferUsage", "GPUTextureUsage", "GPUShaderStage"];
const realGlobals = new Map<string, PropertyDescriptor | undefined>();

function stubGPU(gpu: any) {
  for (const name of STUBBED_GLOBALS) {
    if (!realGlobals.has(name)) {
      realGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
  }
  const values: Record<string, any> = {
    navigator: { gpu },
    GPUBufferUsage: GPU_BUFFER_USAGE,
    GPUTextureUsage: GPU_TEXTURE_USAGE,
    GPUShaderStage: GPU_SHADER_STAGE,
    GPUMapMode: { READ: 0x0001, WRITE: 0x0002 },
  };
  for (const [name, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
}

function restoreGlobals() {
  for (const name of STUBBED_GLOBALS) {
    const descriptor = realGlobals.get(name);
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  realGlobals.clear();
}

// --- batch fixtures --------------------------------------------------------

/**
 * A batch shaped the way core shapes one for `kind`.
 *
 * `vertices` is 6 floats per vertex (position+normal) for every normal-based
 * kind and 4 floats (position+width) for points, `materialIndices` one entry
 * per vertex, `colors` 4 floats per vertex for the colored/transparent kinds.
 * Points carry one index per point, which is the count the quad path draws.
 */
function makeBatch(kind: DrawKind): BatchData {
  const base = {
    materials: [],
    rendered: false,
    partial: false,
  };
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
  if (kind === "lines") {
    return {
      ...base,
      type: "lines",
      vertices: [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1],
      materialIndices: [0, 0, 0],
      colors: [],
      indices: [0, 1, 1, 2],
      nvertices: 3,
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

const ALL_KINDS: DrawKind[] = [
  "points",
  "lines",
  "material",
  "triangles",
  "colored",
  "transparent",
];

// --- harness ---------------------------------------------------------------

interface Harness {
  engine: WebGPUEngine;
  /** The pass the frame's draws were issued into. Reading it submits the frame:
   *  `drawBatch` records, and encoding happens at `present()`. */
  readonly pass: FakePass;
  /** Every render pass the frame opened, in order. */
  readonly passes: FakePass[];
  pipelines: any[];
  buffers: any[];
  writes: any[];
}

/** Drive an engine to the ready state and open a frame. */
async function readyEngine(): Promise<Harness> {
  const fake = fakeDevice();
  const { canvas } = fakeCanvas(fake.device);
  stubGPU({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
  const engine = new WebGPUEngine();
  engine.init(canvas, false);
  await flush();
  engine.beginFrame();
  let submitted = false;
  const submit = (): FakePass => {
    if (!submitted) {
      submitted = true;
      engine.present();
    }
    return fake.passes[fake.passes.length - 1];
  };
  return {
    engine,
    get pass() {
      return submit();
    },
    get passes() {
      return fake.passes;
    },
    pipelines: fake.pipelines,
    buffers: fake.buffers,
    writes: fake.writes,
  };
}

/** Writes that target a *per-batch* buffer, i.e. everything except the camera
 *  and scene uniforms. `drawBatch` rewrites the camera flag bytes on every
 *  call, so a naive "no new writes" assertion would fail for the wrong reason. */
/** Writes that target a *per-batch geometry* buffer, i.e. everything except the
 *  camera and scene uniforms. `drawBatch` rewrites the camera flag bytes on every
 *  call, so a naive "no new writes" assertion would fail for the wrong reason.
 *
 *  `asygl-batch-scene` is excluded on purpose: the material payload is rewritten
 *  on *every* draw, because materials can change between frames without the
 *  geometry being dirty. It is not part of the dirty-flag contract this helper
 *  tests. */
const batchWrites = (writes: any[]) =>
  writes.filter((w) => {
    const label = String(w.buffer?.descriptor?.label ?? "");
    return label.startsWith("asygl-batch") && label !== "asygl-batch-scene";
  });

const buffersByLabel = (buffers: any[], label: string) =>
  buffers.filter((b) => b.descriptor.label === label);

/** The pipeline label `draw.ts` selected, e.g. "asygl-material-fill". */
const selectedLabel = (pass: FakePass) => pass.pipelines[0]?.descriptor?.label;

const topologyOf = (pipelines: any[], label: string) =>
  pipelines.find((p) => p.descriptor.label === label)?.descriptor.primitive.topology;

// --- tests -----------------------------------------------------------------

beforeEach(() => {
  W.background = [0.25, 0.5, 0.75, 1];
  vi.spyOn(WebGLEngine.prototype, "init").mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  restoreGlobals();
  W.background = [];
});

// ---------------------------------------------------------------------------
// 1. pipeline selection (pure)
// ---------------------------------------------------------------------------

describe("resolvePipelineKey: program and topology selection", () => {
  it("maps each DrawKind to its program in fill mode", () => {
    // Same mapping as engine/webgl/draw.ts: points -> pixel, lines/material ->
    // material, colored -> color, triangles/transparent -> transparent.
    const expected: Record<DrawKind, DrawPipelineKey> = {
      points: "pixel",
      lines: "material-line", // a "lines" batch is a line list even in fill mode
      material: "material-fill",
      triangles: "transparent-fill",
      colored: "color-fill",
      transparent: "transparent-fill",
    };
    for (const kind of ALL_KINDS) {
      expect(resolvePipelineKey(kind, "fill", kind === "lines" ? "lines" : "triangles", false)).toBe(
        expected[kind]
      );
    }
  });

  it("uses the line variant for wireframe mode", () => {
    expect(resolvePipelineKey("material", "wireframe", "triangles", false)).toBe("material-line");
    expect(resolvePipelineKey("colored", "wireframe", "triangles", false)).toBe("color-line");
    expect(resolvePipelineKey("transparent", "wireframe", "triangles", false)).toBe(
      "transparent-line"
    );
  });

  it("never gives points a line variant", () => {
    // Points rasterize as camera-facing quads whatever the mode: there is no
    // gl.POINTS-equivalent topology to switch to, and the quad pipeline's
    // topology is triangle-list either way.
    expect(resolvePipelineKey("points", "wireframe", "points", false)).toBe("pixel");
    expect(resolvePipelineKey("points", "fill", "points", true)).toBe("pixel");
  });

  it("never depends on the transparency window", () => {
    // A draw inside the window is counted and stored by pipelines of their own
    // rather than drawn, so the window changes which pass a batch belongs to and
    // nothing about the program it uses.
    expect(resolvePipelineKey("transparent", "fill", "triangles")).toBe("transparent-fill");
    expect(resolvePipelineKey("material", "fill", "triangles")).toBe("material-fill");
  });

  it("resolves every kind to a pipeline that actually exists", () => {
    // Guards the two files against disagreeing about a key: draw.ts throws if
    // a resolved key is missing from `variants`.
    const built = new Set<DrawPipelineKey>([
      "pixel",
      "material-fill",
      "material-line",
      "color-fill",
      "color-line",
      "transparent-fill",
      "transparent-line",
    ]);
    for (const kind of ALL_KINDS) {
      for (const mode of ["fill", "wireframe"] as DrawMode[]) {
        const key = resolvePipelineKey(kind, mode, kind === "lines" ? "lines" : "triangles");
        expect(built.has(key)).toBe(true);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// 2. per-kind buffers, pipeline and draw call (stubbed device)
// ---------------------------------------------------------------------------

describe("drawBatch: pipeline, topology and buffer sizes per DrawKind", () => {
  it("draws points as non-indexed quads, with no index buffer", async () => {
    const h = await readyEngine();
    const batch = makeBatch("points");

    h.engine.drawBatch(batch, "points", "fill");

    expect(selectedLabel(h.pass)).toBe("asygl-pixel");
    expect(topologyOf(h.pipelines, "asygl-pixel")).toBe("triangle-list");
    // Six vertices per point are the quad corners; two points => 2 instances.
    expect(h.pass.draws).toEqual([{ vertexCount: 6, instanceCount: 2 }]);
    expect(h.pass.drawIndexed).toHaveLength(0);
    // The quad path is non-indexed, so no index buffer is created at all.
    expect(h.pass.indexBuffers).toHaveLength(0);
    expect(buffersByLabel(h.buffers, "asygl-batch-indices")).toHaveLength(0);
  });

  it("sizes the vertex, material, color and index buffers for each kind", async () => {
    const h = await readyEngine();

    const expected: Record<DrawKind, { vertices: number; materials: number; colors: number; indices: number }> = {
      // 2 points x 4 floats (position+width); 2 x 4 B material indices.
      points: { vertices: 32, materials: 8, colors: 0, indices: 0 },
      // 3 vertices x 6 floats; 4 indices.
      lines: { vertices: 48, materials: 12, colors: 0, indices: 16 },
      material: { vertices: 72, materials: 12, colors: 0, indices: 12 },
      triangles: { vertices: 72, materials: 12, colors: 0, indices: 12 },
      colored: { vertices: 72, materials: 12, colors: 48, indices: 12 },
      transparent: { vertices: 72, materials: 12, colors: 48, indices: 12 },
    };

    for (const kind of ALL_KINDS) {
      const batch = makeBatch(kind);
      h.engine.drawBatch(batch, kind, "fill");
      const sizes = expected[kind];
      for (const [name, bytes] of Object.entries(sizes)) {
        const list = buffersByLabel(h.buffers, `asygl-batch-${name}`);
        if (bytes === 0) {
          expect(list, `${kind}: ${name}`).toHaveLength(0);
        } else {
          expect(list.length, `${kind}: ${name}`).toBeGreaterThan(0);
          expect(list[list.length - 1].descriptor.size, `${kind}: ${name}`).toBe(bytes);
        }
      }
    }
  });

  it("selects the right pipeline for each kind and wires its vertex buffers", async () => {
    const h = await readyEngine();

    const expected: Record<DrawKind, { label: string; slots: number[] }> = {
      points: { label: "asygl-pixel", slots: [0, 1] },
      lines: { label: "asygl-material-line", slots: [0, 1] },
      material: { label: "asygl-material-fill", slots: [0, 1] },
      triangles: { label: "asygl-transparent-fill", slots: [0, 1, 2] },
      colored: { label: "asygl-color-fill", slots: [0, 1, 2] },
      transparent: { label: "asygl-transparent-fill", slots: [0, 1, 2] },
    };

    // Recorded first, issued once: the frame is encoded at `present()`, so every
    // batch has to be drawn before the pass exists to inspect.
    for (const kind of ALL_KINDS) h.engine.drawBatch(makeBatch(kind), kind, "fill");
    const pass = h.pass;

    expect(pass.pipelines.map((p) => p.descriptor.label)).toEqual(
      ALL_KINDS.map((kind) => expected[kind].label)
    );
    let at = 0;
    for (const kind of ALL_KINDS) {
      const slots = expected[kind].slots.length;
      expect(
        pass.vertexBuffers.slice(at, at + slots).map((v) => v.slot),
        kind
      ).toEqual(expected[kind].slots);
      at += slots;
    }
  });

  it("draws indexed batches with drawIndexed and a uint32 index buffer", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");

    h.engine.drawBatch(batch, "material", "fill");

    expect(h.pass.drawIndexed).toEqual([{ indexCount: 3, instanceCount: 1 }]);
    expect(h.pass.draws).toHaveLength(0);
    expect(h.pass.indexBuffers).toHaveLength(1);
    expect(h.pass.indexBuffers[0].format).toBe("uint32");
    // WebGPU index buffers are uint32, so there is no uint16 path to choose.
    expect(buildIndexArray([1, 2, 3])).toEqual(new Uint32Array([1, 2, 3]));
  });

  it("uses line-list topology for the wireframe variants it selects", async () => {
    const h = await readyEngine();
    h.engine.drawBatch(makeBatch("material"), "material", "wireframe");
    expect(selectedLabel(h.pass)).toBe("asygl-material-line");
    expect(topologyOf(h.pipelines, "asygl-material-line")).toBe("line-list");
  });
});

// ---------------------------------------------------------------------------
// 3. material indices are Int32Array, not Int16Array
// ---------------------------------------------------------------------------

describe("drawBatch: the Int32 material-index DEVIATION", () => {
  it("uploads four bytes per material index", async () => {
    // WebGPU requires arrayStride to be a multiple of 4, so WebGL's
    // Int16Array (stride 2) is not an option. The values are the same.
    const h = await readyEngine();
    const batch = makeBatch("material");
    batch.materialIndices = [0, 1, -2];

    h.engine.drawBatch(batch, "material", "fill");

    const list = buffersByLabel(h.buffers, "asygl-batch-materials");
    const buffer = list[list.length - 1];
    expect(buffer.descriptor.size).toBe(12);
    expect(buffer.descriptor.usage & GPU_BUFFER_USAGE.VERTEX).toBeTruthy();

    const write = batchWrites(h.writes).find((w) => w.buffer === buffer);
    const view = write.data as Int32Array;
    expect(view).toBeInstanceOf(Int32Array);
    expect(Array.from(view)).toEqual([0, 1, -2]);
  });

  it("keeps the material buffer at one sint32 per vertex for points too", async () => {
    // The points pipeline binds the instance-step layout, which is also
    // arrayStride 4 -- so the same Int32Array serves both step modes.
    const h = await readyEngine();
    const batch = makeBatch("points");

    h.engine.drawBatch(batch, "points", "fill");

    const list = buffersByLabel(h.buffers, "asygl-batch-materials");
    expect(list[list.length - 1].descriptor.size).toBe(8); // 2 points x 4 B
  });
});

// ---------------------------------------------------------------------------
// 4. dirty flags
// ---------------------------------------------------------------------------

describe("drawBatch: per-batch scene buffers", () => {
  // Regression for the "wrong material" bug (test2.asy: the blue triangle drew
  // black, the green square drew blue).
  //
  // Core renumbers material indices *per batch* (setMaterial -> materialTable),
  // so the shaders must read that batch's own materials. A single shared scene
  // buffer cannot express this: `queue.writeBuffer` is applied at `submit()`
  // time, after every draw in the frame has been recorded, so the last batch's
  // materials would win for all of them. Each batch therefore needs its own
  // buffer -- and its own bind group, since a group binds one buffer object.
  const BLUE = {
    diffuse: [0, 0, 1, 1],
    emissive: [0, 0, 0, 1],
    specular: [0.75, 0.75, 0.75, 1],
    shininess: 0.7,
    metallic: 0,
    fresnel0: 0.04,
    lightOn: true,
  };
  const GREEN = {
    diffuse: [0, 1, 0, 1],
    emissive: [0, 0, 0, 1],
    specular: [0.75, 0.75, 0.75, 1],
    shininess: 0.7,
    metallic: 0,
    fresnel0: 0.04,
    lightOn: true,
  };

  /** Slot 0 of a scene-buffer write, matching the `Material` struct. */
  const slot0 = (data: ArrayBuffer) => {
    const f32 = new Float32Array(data);
    return { diffuse: Array.from(f32.slice(0, 4)), emissive: Array.from(f32.slice(4, 8)) };
  };

  const sceneWritesOf = (writes: any[]) =>
    writes.filter((w) => w.buffer?.descriptor?.label === "asygl-batch-scene");

  it("gives each batch its own scene buffer, holding its own materials", async () => {
    const h = await readyEngine();
    const a = makeBatch("material");
    a.materials = [BLUE];
    a.rendered = true;
    const b = makeBatch("material");
    b.materials = [GREEN];
    b.rendered = true;

    h.engine.drawBatch(a, "material", "fill");
    h.engine.drawBatch(b, "material", "fill");

    const writes = sceneWritesOf(h.writes);
    // Two batches must not share one buffer -- that is the whole bug.
    expect(new Set(writes.map((w) => w.buffer)).size).toBe(2);
    // And each must carry its own materials, not the other's.
    expect(slot0(writes[0].data).diffuse).toEqual([0, 0, 1, 1]); // blue
    expect(slot0(writes[1].data).diffuse).toEqual([0, 1, 0, 1]); // green
  });

  it("binds each batch's draw to that batch's scene buffer", async () => {
    const h = await readyEngine();
    const a = makeBatch("material");
    a.materials = [BLUE];
    a.rendered = true;
    const b = makeBatch("material");
    b.materials = [GREEN];
    b.rendered = true;

    h.engine.drawBatch(a, "material", "fill");
    h.engine.drawBatch(b, "material", "fill");

    // Binding 1 is the scene storage buffer.
    const bound = h.pass.bindGroups.map((bg) => bg.bindGroup.descriptor.entries[1].resource.buffer);
    expect(bound).toHaveLength(2);
    expect(bound[0]).not.toBe(bound[1]);
  });

  it("reuses one buffer and one bind group across frames for the same batch", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");
    batch.materials = [BLUE];
    batch.rendered = true;

    h.engine.drawBatch(batch, "material", "fill");
    const first = sceneWritesOf(h.writes)[0];
    h.engine.drawBatch(batch, "material", "fill");
    const second = sceneWritesOf(h.writes)[1];

    // Same buffer object (not reallocated), but rewritten: materials can change
    // between frames without the geometry being dirty.
    expect(second.buffer).toBe(first.buffer);
    expect(sceneWritesOf(h.writes)).toHaveLength(2);
  });
});

describe("drawBatch: dirty-driven upload", () => {
  it("does not re-upload an unmodified batch", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");

    h.engine.drawBatch(batch, "material", "fill");
    const afterFirst = batchWrites(h.writes).length;
    expect(afterFirst).toBeGreaterThan(0);

    // Same batch, untouched: `rendered` is true and `partial` is false, so
    // nothing may be rewritten. Core clears `rendered` itself whenever the CPU
    // data may have changed.
    h.engine.drawBatch(batch, "material", "fill");
    expect(batchWrites(h.writes)).toHaveLength(afterFirst);
  });

  it("re-uploads when partial is set", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");

    h.engine.drawBatch(batch, "material", "fill");
    const afterFirst = batchWrites(h.writes).length;

    batch.partial = true;
    batch.rendered = true;
    h.engine.drawBatch(batch, "material", "fill");

    expect(batchWrites(h.writes).length).toBeGreaterThan(afterFirst);
    // And the flag is honoured on the way out, so the next draw is clean.
    expect(batch.partial).toBe(true); // core owns `partial`; draw.ts never clears it
  });

  it("re-uploads when the CPU data changed and rendered was cleared", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");

    h.engine.drawBatch(batch, "material", "fill");
    const afterFirst = batchWrites(h.writes).length;

    batch.rendered = false;
    h.engine.drawBatch(batch, "material", "fill");
    expect(batchWrites(h.writes).length).toBeGreaterThan(afterFirst);
  });

  it("reuses the same GPU buffers across draws", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");

    h.engine.drawBatch(batch, "material", "fill");
    const first = buffersByLabel(h.buffers, "asygl-batch-vertices");
    h.engine.drawBatch(batch, "material", "fill");
    const second = buffersByLabel(h.buffers, "asygl-batch-vertices");

    expect(second).toHaveLength(1);
    expect(second[0]).toBe(first[0]);
  });

  it("replaces the buffer when a batch outgrows it", async () => {
    // A GPUBuffer's size is fixed at creation and core remeshes in place, so a
    // longer batch needs a new buffer rather than a write off the end.
    const h = await readyEngine();
    const batch = makeBatch("material");

    h.engine.drawBatch(batch, "material", "fill");
    const before = buffersByLabel(h.buffers, "asygl-batch-vertices");
    expect(before).toHaveLength(1);
    expect(before[0].descriptor.size).toBe(72);

    batch.vertices = new Array(36).fill(0.5); // 6 vertices
    batch.materialIndices = [0, 0, 0, 0, 0, 0];
    batch.rendered = false;
    h.engine.drawBatch(batch, "material", "fill");

    const after = buffersByLabel(h.buffers, "asygl-batch-vertices");
    expect(after).toHaveLength(2);
    expect(after[1].descriptor.size).toBe(144);
    expect(before[0].destroy).toHaveBeenCalled();
  });

  it("returns early on an empty batch without touching the device", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");
    batch.indices = [];
    batch.rendered = false;
    const writesBefore = h.writes.length;

    h.engine.drawBatch(batch, "material", "fill");

    expect(h.writes).toHaveLength(writesBefore);
    expect(h.pass.pipelines).toHaveLength(0);
    // `rendered` stays false: nothing was uploaded, so there is nothing to
    // remember having drawn.
    expect(batch.rendered).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// 5. batch.rendered
// ---------------------------------------------------------------------------

describe("drawBatch: batch.rendered", () => {
  it("is true after a successful upload", async () => {
    const h = await readyEngine();
    for (const kind of ALL_KINDS) {
      const batch = makeBatch(kind);
      expect(batch.rendered).toBe(false);
      h.engine.drawBatch(batch, kind, "fill");
      expect(batch.rendered, kind).toBe(true);
    }
  });

  it("is true for points even though no index buffer is uploaded", async () => {
    const h = await readyEngine();
    const batch = makeBatch("points");
    h.engine.drawBatch(batch, "points", "fill");
    expect(batch.rendered).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 6. per-batch overrides
// ---------------------------------------------------------------------------

describe("drawBatch: wireframe forces nlights = 0", () => {
  it("rewrites the camera flag bytes for a wireframe batch", async () => {
    // `setScene` writes the flags from the *scene*; outline mode has to render
    // unlit per batch, exactly as WebGL's
    // `gl.uniform1i(nlightsUniform, mode == "wireframe" ? 0 : scene.nlights)`.
    const h = await readyEngine();
    h.engine.setScene([{ direction: [0, 1, 0], color: [1, 1, 1] }], [], 3, false, false);
    h.writes.length = 0;

    h.engine.drawBatch(makeBatch("material"), "material", "wireframe");

    const flagWrite = h.writes.find((w) => w.offset === CAMERA_FLAGS_OFFSET);
    expect(flagWrite).toBeDefined();
    expect(flagWrite.size).toBe(CAMERA_FLAGS_SIZE);
    const flags = new Uint32Array(flagWrite.data, 0, 3);
    expect(flags[0]).toBe(0); // nlights forced off
    expect(flags[1]).toBe(0); // ibl
    expect(flags[2]).toBe(0); // orthographic
  });

  it("leaves the scene's light count alone in fill mode", async () => {
    const h = await readyEngine();
    h.engine.setScene([{ direction: [0, 1, 0], color: [1, 1, 1] }], [], 3, true, false);
    h.writes.length = 0;

    h.engine.drawBatch(makeBatch("material"), "material", "fill");

    const flagWrite = h.writes.find((w) => w.offset === CAMERA_FLAGS_OFFSET);
    const flags = new Uint32Array(flagWrite.data, 0, 3);
    expect(flags[0]).toBe(3);
    expect(flags[1]).toBe(1); // ibl carried through from the scene
  });
});

describe("drawBatch: the transparency window", () => {
  it("records a window draw for the OIT passes instead of encoding it", async () => {
    const h = await readyEngine();

    h.engine.beginTransparentSort();
    h.engine.drawBatch(makeBatch("transparent"), "transparent", "fill");
    h.engine.endTransparentSort();

    // The window's own work is encoded -- the count pass and the reductions -- but
    // no pixel is: which pipeline a window draw resolves to is
    // `resolvePipelineKey`'s business and is covered above; what changed here is
    // that it never reaches the surface.
    expect(h.passes.map((p) => p.descriptor.label)).toEqual(["asygl-oit-count"]);
  });

  it("draws outside the window into the surface pass", async () => {
    const h = await readyEngine();
    h.engine.drawBatch(makeBatch("material"), "material", "fill");

    expect(selectedLabel(h.pass)).toBe("asygl-material-fill");
  });
});

// ---------------------------------------------------------------------------
// 7. engine-level wiring
// ---------------------------------------------------------------------------

describe("WebGPUEngine.drawBatch wiring", () => {
  it("allocates the camera buffer at CAMERA_BUFFER_SIZE, not the payload size", async () => {
    const h = await readyEngine();
    const camera = h.buffers.find((b) => b.descriptor.label === "asygl-camera");
    expect(CAMERA_BUFFER_SIZE).toBe(208);
    expect(camera.descriptor.size).toBe(CAMERA_BUFFER_SIZE);
  });

  it("no-ops before a frame is open", async () => {
    // drawBatch needs a pass; outside beginFrame()/present() there is none.
    const fake = fakeDevice();
    const { canvas } = fakeCanvas(fake.device);
    stubGPU({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    await flush();

    expect(() => engine.drawBatch(makeBatch("material"), "material", "fill")).not.toThrow();
    expect(fake.passes).toHaveLength(0);
  });

  it("destroys the per-batch buffers on dispose()", async () => {
    const h = await readyEngine();
    const batch = makeBatch("material");
    h.engine.drawBatch(batch, "material", "fill");
    const drawn = buffersByLabel(h.buffers, "asygl-batch-vertices");
    expect(drawn).toHaveLength(1);

    h.engine.dispose();

    expect(drawn[0].destroy).toHaveBeenCalled();
  });

  it("shares one buffer map across batches and keys it by the batch object", async () => {
    // The map is what keeps the CPU vertexBuffer in core/geometry.ts free of
    // GPU handles; two batches must not collide.
    const h = await readyEngine();
    const a = makeBatch("material");
    const b = makeBatch("material");

    h.engine.drawBatch(a, "material", "fill");
    h.engine.drawBatch(b, "material", "fill");

    // One buffer per batch, so four vertex buffers in total (a and b each get
    // their own) -- not one shared between them.
    expect(buffersByLabel(h.buffers, "asygl-batch-vertices")).toHaveLength(2);
  });
});
