// AsyGL -- unit tests for the WebGPU WGSL programs, pipelines, and uniform
// packing
//
// Two things gate this phase, and this file covers both:
//
//   1. the generated module text carries the right baked-in `const` values for
//      a given `maxMaterials` and `ROUGHNESS_STEP_COUNT` (the WGSL analog of
//      the GLSL `#define` block);
//   2. that text actually **validates**. This is the real wgpu `naga`
//      validator compiled to WebAssembly -- not a stub. Asserting that a shader
//      module was constructed says nothing about its contents; this proves the WGSL
//      is well-formed, which is the part a stub cannot reach.
//
// Validation method: **naga 31.x via the `naga-wasm` devDependency.** Offline, on
// the CPU, no GPU required.
//
// Why not a real device: measured on this machine, Playwright's Chromium does
// expose `navigator.gpu` on a secure origin but `requestAdapter()` always
// returns null ("No available adapters."), across old-headless, new-headless
// and headed-under-Xvfb, and with ~20 flag combinations including an isolated
// Mesa lavapipe ICD. Dawn is compiled in; it simply has no adapter here. So a
// browser-track validation gate is not available, and naga is the real
// validator that is.
//
// Scope limit, stated plainly: naga validates the *shader module*. It does not
// validate bind group layouts, pipeline descriptors, or vertex buffer layouts
// -- those are covered by `tsc` against `@webgpu/types` plus the descriptor
// assertions below, not by a validator.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import * as naga from "naga-wasm";
import {
  buildVertexModuleText,
  buildFragmentModuleText,
  shaderPrelude,
  createShaders,
  createBindGroupLayout,
  createOITBlendBindGroupLayout,
  packCamera,
  packScene,
  MATERIAL_STRIDE_BYTES,
  LIGHT_STRIDE_BYTES,
  CAMERA_UNIFORM_SIZE,
  CAMERA_FLAGS_OFFSET,
  ROUGHNESS_STEP_COUNT,
  IBL_MIP_LEVELS,
  MAX_LIGHTS,
  POSITION_NORMAL_LAYOUT,
  POSITION_WIDTH_LAYOUT,
  MATERIAL_INDEX_LAYOUT,
  COLOR_LAYOUT,
} from "../../src/engine/webgpu/shaders";

// --- fakes -----------------------------------------------------------------

// The engine names usage flags and stage bits symbolically, exactly as the
// spec does, so those browser globals have to exist in the node environment.
// Real spec values, so an assertion on a combined flag is meaningful.
const STUBS: Record<string, Record<string, number>> = {
  GPUShaderStage: { NONE: 0x0, VERTEX: 0x10, FRAGMENT: 0x20, COMPUTE: 0x40 },
  GPUBufferUsage: {
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
  },
  GPUTextureUsage: {
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    RENDER_ATTACHMENT: 0x10,
  },
};

const savedGlobals = new Map<string, PropertyDescriptor | undefined>();

beforeAll(() => {
  for (const [name, value] of Object.entries(STUBS)) {
    savedGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
});

afterAll(() => {
  for (const [name, descriptor] of savedGlobals) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  savedGlobals.clear();
});

/** The slice of GPUDevice `createShaders` needs. */
function fakeDevice() {
  const shaderModules: any[] = [];
  const pipelines: any[] = [];
  const layouts: any[] = [];
  const device: any = {
    createShaderModule: (d: any) => {
      const m = { descriptor: d };
      shaderModules.push(m);
      return m;
    },
    createBindGroupLayout: (d: any) => {
      const l = { descriptor: d };
      layouts.push(l);
      return l;
    },
    createPipelineLayout: (d: any) => ({ descriptor: d, marker: "pipelineLayout" }),
    createRenderPipeline: (d: any) => {
      const p = { descriptor: d };
      pipelines.push(p);
      return p;
    },
  };
  return { device, shaderModules, pipelines, layouts };
}

const SURFACE: GPUTextureFormat = "bgra8unorm-srgb";
const DEPTH: GPUTextureFormat = "depth24plus";

const opts = (nmaterials = 8, nlights = MAX_LIGHTS, capture = true) => ({
  nmaterials,
  nlights,
  surfaceFormat: SURFACE,
  depthFormat: DEPTH,
  capture,
});

/** Look up one built pipeline by its `asygl-<key>` label.
 *
 *  Asserting on these by creation index (`pipelines[0..3]`) is only unambiguous
 *  when there are exactly as many pipelines as there are programs; keying on the
 *  label keeps each assertion about the variant it names. */
const byLabel = (pipelines: any[], key: string) =>
  pipelines.find((p) => p.descriptor.label === `asygl-${key}`);

/** Every pipeline variant `createShaders` builds, in `DrawPipelineKey` order. */
const PIPELINE_KEYS = [
  "pixel",
  "material-fill",
  "material-line",
  "color-fill",
  "color-line",
  "transparent-fill",
  "transparent-line",
] as const;

/** Parse + validate a generated module with the real naga validator. */
function expectValid(source: string, label: string) {
  let module;
  expect(() => {
    module = naga.parseWgsl(source);
  }, `${label}: naga parse failed`).not.toThrow();
  expect(() => {
    naga.validate(module);
  }, `${label}: naga validation failed`).not.toThrow();
}

// --- 1. baked-in constants -------------------------------------------------

describe("shaderPrelude: the WGSL stand-in for the GLSL #define block", () => {
  it("bakes maxMaterials in as NMATERIALS", () => {
    const text = shaderPrelude({ nmaterials: 32, nlights: 4 });
    expect(text).toContain("const NMATERIALS: u32 = 32u;");
    expect(text).toContain("const NLIGHTS: u32 = 4u;");
  });

  it("tracks the material cap rather than hard-coding one", () => {
    // D2: the cap is derived from device.limits, so the generated text must
    // follow it. A stale constant here would silently truncate every batch.
    for (const n of [1, 8, 64, 1024]) {
      expect(shaderPrelude({ nmaterials: n, nlights: 4 })).toContain(
        `const NMATERIALS: u32 = ${n}u;`
      );
    }
  });

  it("bakes ROUGHNESS_STEP_COUNT and the reflection mip-level count", () => {
    const text = shaderPrelude({ nmaterials: 8, nlights: 4 });
    expect(text).toContain(
      `const ROUGHNESS_STEP_COUNT: f32 = ${ROUGHNESS_STEP_COUNT.toFixed(2)};`
    );
    expect(text).toContain(`const IBL_MIP_LEVELS: u32 = ${IBL_MIP_LEVELS}u;`);
    // The reflection chain is mip levels 0..ROUGHNESS_STEP_COUNT inclusive.
    expect(IBL_MIP_LEVELS).toBe(ROUGHNESS_STEP_COUNT + 1);
    // Phase 6 renamed this from ROUGHNESS_LEVELS: the images are mip levels of
    // one texture_2d, not layers of a texture_2d_array.
    expect(text).not.toContain("ROUGHNESS_LEVELS");
  });

  it("never emits a zero or negative array length", () => {
    // A zero-length array is legal WGSL but would make every material lookup
    // clamp to an empty range; the prelude floors at 1 instead.
    const text = shaderPrelude({ nmaterials: 0, nlights: -5 });
    expect(text).toContain("const NMATERIALS: u32 = 1u;");
    expect(text).toContain("const NLIGHTS: u32 = 1u;");
  });

  it("uses `const`, not `override`", () => {
    // `override` cannot size a WGSL array (it is a variable, and array
    // lengths must be const-expressible). That is the whole reason the module
    // text is generated rather than declared once.
    const text = shaderPrelude({ nmaterials: 8, nlights: 4 });
    expect(text).not.toContain("override");
  });
});

describe("generated module text", () => {
  it("carries the prelude into both stages", () => {
    const v = buildVertexModuleText({ nmaterials: 16, nlights: 2 });
    const f = buildFragmentModuleText({ nmaterials: 16, nlights: 2 });
    expect(v.startsWith(shaderPrelude({ nmaterials: 16, nlights: 2 }))).toBe(true);
    expect(f.startsWith(shaderPrelude({ nmaterials: 16, nlights: 2 }))).toBe(true);
    expect(v).toContain("const NMATERIALS: u32 = 16u;");
    expect(f).toContain("const NMATERIALS: u32 = 16u;");
  });

  it("declares four vertex entry points and the fragment shading they share", () => {
    const v = buildVertexModuleText({ nmaterials: 8, nlights: 4 });
    const f = buildFragmentModuleText({ nmaterials: 8, nlights: 4 });
    for (const name of [
      "vertex_points",
      "vertex_material",
      "vertex_color",
      "vertex_transparent",
    ]) {
      expect(v).toContain(`fn ${name}(`);
    }
    expect(v).not.toContain("fn fragment_");
    for (const name of [
      // The opaque-capture entry points, composed in from capture.wgsl. They are the
      // only entry points this module has: a transparent fragment must not write the
      // opaque base, so the store pass gets a module of its own.
      "fragment_points_capture",
      "fragment_lit_capture",
      // The shading itself, split out so those entry points can share it: a WGSL
      // module cannot call an entry point.
      "fn shadePoints(",
      "fn shadeLit(",
    ]) {
      expect(f).toContain(name);
    }
    expect(f).not.toContain("fn vertex_");
  });

  it("gives both stages the same binding numbers", () => {
    // A GPUShaderModule compiles on its own, so the two files duplicate the
    // declarations; if the numbers drift the bind group silently mismatches.
    const v = buildVertexModuleText({ nmaterials: 8, nlights: 4 });
    const f = buildFragmentModuleText({ nmaterials: 8, nlights: 4 });
    expect(v).toContain("@group(0) @binding(0) var<uniform> camera");
    expect(f).toContain("@group(0) @binding(0) var<uniform> camera");
    expect(v).toContain("@group(0) @binding(1) var<storage, read> scene");
    expect(f).toContain("@group(0) @binding(1) var<storage, read> scene");
  });
});

// --- 2. real validation ----------------------------------------------------

describe("WGSL validation (real naga, offline)", () => {
  it("validates the vertex module", () => {
    expectValid(buildVertexModuleText({ nmaterials: 8, nlights: MAX_LIGHTS }), "vertex");
  });

  it("validates the fragment module", () => {
    expectValid(buildFragmentModuleText({ nmaterials: 8, nlights: MAX_LIGHTS }), "fragment");
  });

  it("validates at several material capacities", () => {
    // The array sizes come from the prelude, so a bad capacity would surface
    // at some limits and not others.
    for (const nmaterials of [1, 2, 8, 64]) {
      expectValid(
        buildVertexModuleText({ nmaterials, nlights: 4 }),
        `vertex nmaterials=${nmaterials}`
      );
      expectValid(
        buildFragmentModuleText({ nmaterials, nlights: 4 }),
        `fragment nmaterials=${nmaterials}`
      );
    }
  });

  it("the validator actually rejects bad WGSL (negative control)", () => {
    // Without this, a green suite above could just mean the validator is a
    // no-op.
    let threw = false;
    try {
      naga.validate(
        naga.parseWgsl("@vertex fn v() -> @builtin(position) vec4f { return nope; }")
      );
    } catch {
      threw = true;
    }
    expect(threw).toBe(true);
  });

  it("catches the two mistakes this port actually made", () => {
    // Regression guards for errors naga found in this WGSL. Each is
    // plausible-looking WGSL that a stubbed device would have accepted.
    const prelude = shaderPrelude({ nmaterials: 8, nlights: 4 });

    // (a) a `var<uniform>` with no @group/@binding annotation
    const noBinding =
      prelude +
      "struct S { a: f32 }\nvar<uniform> s: S;\n" +
      "@fragment fn f() -> @location(0) vec4f { return vec4f(s.a); }";
    expect(() => naga.validate(naga.parseWgsl(noBinding))).toThrow();

    // (b) an integer inter-stage variable without @interpolate(flat)
    const notFlat =
      prelude +
      "struct O { @builtin(position) p: vec4f, @location(0) i: i32 }\n" +
      "@vertex fn v() -> O { var o: O; o.p = vec4f(0.0); o.i = 1; return o; }\n";
    expect(() => naga.validate(naga.parseWgsl(notFlat))).toThrow();
  });
});

// --- 3. pipelines ----------------------------------------------------------

describe("createShaders: modules, layout, and the pipeline variants", () => {
  it("creates two shader modules carrying the generated text", () => {
    const { device, shaderModules } = fakeDevice();
    createShaders(device, opts(8));
    expect(shaderModules).toHaveLength(2);
    expect(shaderModules[0].descriptor.label).toBe("asygl-vertex");
    expect(shaderModules[1].descriptor.label).toBe("asygl-fragment");
    expect(shaderModules[0].descriptor.code).toContain("const NMATERIALS: u32 = 8u;");
    expect(shaderModules[1].descriptor.code).toContain("const NMATERIALS: u32 = 8u;");
  });

  it("creates one variant per program and topology, with the right entry points", () => {
    const { device, pipelines } = fakeDevice();
    const shaders = createShaders(device, opts(8));
    // A GPURenderPipeline freezes its topology, so each lit program needs a fill
    // and a line-list variant: seven in all, with the quad pipeline for points.
    expect(pipelines).toHaveLength(7);
    expect(shaders.variants.size).toBe(7);
    for (const key of PIPELINE_KEYS) expect(byLabel(pipelines, key)).toBeDefined();

    const entryPoints = (p: any) => [
      p.descriptor.vertex.entryPoint,
      p.descriptor.fragment.entryPoint,
    ];
    // COLOR and GENERAL are vertex-only options, so every lit variant shares one
    // fragment entry point; only the points variant gets its own. Each names a
    // `*_capture` entry point, which is what also outputs the opaque base.
    expect(entryPoints(shaders.pixel)).toEqual([
      "vertex_points",
      "fragment_points_capture",
    ]);
    expect(entryPoints(shaders.material)).toEqual(["vertex_material", "fragment_lit_capture"]);
    expect(entryPoints(shaders.color)).toEqual(["vertex_color", "fragment_lit_capture"]);
    expect(entryPoints(shaders.transparent)).toEqual([
      "vertex_transparent",
      "fragment_lit_capture",
    ]);
    // The line variants reuse their program's entry points verbatim: only the
    // topology differs.
    expect(entryPoints(byLabel(pipelines, "material-line"))).toEqual([
      "vertex_material",
      "fragment_lit_capture",
    ]);
    expect(entryPoints(byLabel(pipelines, "color-line"))).toEqual([
      "vertex_color",
      "fragment_lit_capture",
    ]);
    for (const base of ["transparent-fill", "transparent-line"] as const) {
      expect(entryPoints(byLabel(pipelines, base))).toEqual([
        "vertex_transparent",
        "fragment_lit_capture",
      ]);
    }
  });

  it("writes the opaque capture from every variant", () => {
    // Every variant belongs to the frame's opaque pass, whose second attachment is
    // the capture. A variant that named a `*_capture` entry point against a masked
    // target would write nothing, and one naming a surface-only fragment stage
    // against an unmasked target would be invalid: its shader has no @location(1).
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    for (const key of PIPELINE_KEYS) {
      const target = byLabel(pipelines, key).descriptor.fragment.targets[1];
      expect(target.writeMask, key).toBeUndefined();
    }
  });

  it("leaves the capture out of every variant when nothing will be composited", () => {
    // A scene Asymptote says has no transparency gets one attachment and the entry
    // points that write only that: a pipeline and its pass have to agree on how many
    // attachments there are, and the one left out is a canvas-sized rgba32float this
    // frame would never read.
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8, MAX_LIGHTS, false));
    for (const key of PIPELINE_KEYS) {
      const p: any = byLabel(pipelines, key);
      expect(p.descriptor.fragment.targets, key).toHaveLength(1);
      expect(p.descriptor.fragment.entryPoint, key).not.toContain("_capture");
    }
  });

  it("gives every wireframe variant line-list topology and the rest triangle-list", () => {
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    const topology = (key: string) => byLabel(pipelines, key).descriptor.primitive.topology;
    for (const key of PIPELINE_KEYS) {
      const expected = key.includes("-line") ? "line-list" : "triangle-list";
      expect(topology(key)).toBe(expected);
    }
    // Points rasterize as camera-facing quads -- two triangles -- so the
    // topology stays triangle-list even though the draw is `draw(6, n)`.
    expect(topology("pixel")).toBe("triangle-list");
  });

  it("turns depth writes on for every variant", () => {
    // Nothing suppresses depth writes any more: a draw inside the transparency
    // window is counted and stored by pipelines of their own rather than drawn, so
    // no variant needs its writes turned off.
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    for (const key of PIPELINE_KEYS) {
      expect(byLabel(pipelines, key).descriptor.depthStencil.depthWriteEnabled, key).toBe(true);
    }
  });

  it("makes the points buffers instance-step and every lit buffer vertex-step", () => {
    // Points rasterize as quads: attributes must advance once per *point*
    // while `@builtin(vertex_index)` runs 0..5 to pick the quad corner, so the
    // points pipeline is the only one with `stepMode: "instance"`.
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    const steps = (key: string) =>
      byLabel(pipelines, key).descriptor.vertex.buffers.map((b: any) => b.stepMode);
    expect(steps("pixel")).toEqual(["instance", "instance"]);
    for (const key of PIPELINE_KEYS) {
      if (key === "pixel") continue;
      for (const step of steps(key)) expect(step).toBe("vertex");
    }
  });

  it("does not blend pixel markers, which GL and Vulkan draw opaque", () => {
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    // Transparency is implemented for materials in the other backends and markers
    // are not among them, so blending here would make one scene look different
    // depending on which engine drew it.
    expect(byLabel(pipelines, "pixel").descriptor.fragment.targets[0].blend).toBeUndefined();
    for (const key of PIPELINE_KEYS) {
      if (key === "pixel") continue;
      expect(byLabel(pipelines, key).descriptor.fragment.targets[0].blend, key).toBeDefined();
    }
  });

  it("blends the lit programs with SRC_ALPHA / ONE_MINUS_SRC_ALPHA", () => {
    const { device } = fakeDevice();
    const shaders = createShaders(device, opts(8));
    const blend = (shaders.material as any).descriptor.fragment.targets[0].blend;
    expect(blend.color).toEqual({
      srcFactor: "src-alpha",
      dstFactor: "one-minus-src-alpha",
      operation: "add",
    });
    // gl.blendFunc applies to the alpha channel too.
    expect(blend.alpha.srcFactor).toBe("src-alpha");
    expect(blend.alpha.dstFactor).toBe("one-minus-src-alpha");
  });

  it("enables depth writes with a less comparison", () => {
    const { device } = fakeDevice();
    const shaders = createShaders(device, opts(8));
    const depth = (shaders.material as any).descriptor.depthStencil;
    expect(depth.format).toBe(DEPTH);
    expect(depth.depthWriteEnabled).toBe(true);
    expect(depth.depthCompare).toBe("less");
  });

  it("culls nothing, so the fragment stage's own facing test decides", () => {
    // WGSL has no @builtin(front_face), so culling is off and the capture entry
    // point flips the normal from dot(normal, viewDirection).
    const { device } = fakeDevice();
    const shaders = createShaders(device, opts(8));
    for (const key of ["pixel", "material", "color", "transparent"] as const) {
      expect((shaders[key] as any).descriptor.primitive.cullMode).toBe("none");
    }
  });

  it("targets the configured surface format", () => {
    const { device } = fakeDevice();
    const shaders = createShaders(device, opts(8));
    for (const key of ["pixel", "material", "color", "transparent"] as const) {
      expect((shaders[key] as any).descriptor.fragment.targets[0].format).toBe(SURFACE);
    }
  });

  it("every vertex buffer arrayStride is a multiple of 4", () => {
    // WebGPU rejects any other stride. What the layouts carry forward
    // "{arrayStride: 2} for int16 material indices", mirroring WebGL's
    // Int16Array -- which is not legal here. Material indices are sint32.
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    for (const p of pipelines) {
      for (const layout of p.descriptor.vertex.buffers) {
        expect(layout.arrayStride % 4).toBe(0);
      }
    }
    expect(MATERIAL_INDEX_LAYOUT.arrayStride).toBe(4);
    expect(MATERIAL_INDEX_LAYOUT.attributes[0].format).toBe("sint32");
  });

  it("binds position+width for points and position+normal elsewhere", () => {
    const { device, pipelines } = fakeDevice();
    createShaders(device, opts(8));
    const strides = (key: string) =>
      byLabel(pipelines, key).descriptor.vertex.buffers.map((b: any) => b.arrayStride);
    // points: position+width (16), then the material index (4). Strides are
    // unchanged by the instance step mode -- only `stepMode` differs.
    expect(strides("pixel")).toEqual([16, 4]);
    // The lit variants: position+normal (24), material index (4), plus color
    // (16) for the two that read it. Every variant of a program binds the same
    // groups, so the fill and line variants agree.
    for (const key of ["material-fill", "material-line"] as const) {
      expect(strides(key)).toEqual([24, 4]);
    }
    for (const key of [
      "color-fill",
      "color-line",
      "transparent-fill",
      "transparent-line",
    ] as const) {
      expect(strides(key)).toEqual([24, 4, 16]);
    }
  });

  it("mirrors the WebGL attribute locations", () => {
    // engine/webgl/draw.ts: position 0, normal 1, materialIndex 2, color 3,
    // width 4. Note width is location 4, not 2 -- the points variant has no
    // normal, so `width` keeps its own WebGL location rather than filling the
    // gap.
    expect(POSITION_NORMAL_LAYOUT.attributes.map((a) => a.shaderLocation)).toEqual([0, 1]);
    expect(POSITION_WIDTH_LAYOUT.attributes.map((a) => a.shaderLocation)).toEqual([0, 4]);
    expect(MATERIAL_INDEX_LAYOUT.attributes.map((a) => a.shaderLocation)).toEqual([2]);
    expect(COLOR_LAYOUT.attributes.map((a) => a.shaderLocation)).toEqual([3]);
  });

  it("builds one bind group layout shared by every pipeline", () => {
    const { device, layouts, pipelines } = fakeDevice();
    const shaders = createShaders(device, opts(8));
    expect(layouts).toHaveLength(1);
    expect(shaders.bindGroupLayout.descriptor.entries).toHaveLength(8);
    for (const p of pipelines) {
      expect(p.descriptor.layout).toBeDefined();
    }
  });
});

describe("createBindGroupLayout", () => {
  it("declares the uniform, the storage buffer, and the IBL bindings", () => {
    const { device } = fakeDevice();
    const entries = createBindGroupLayout(device).descriptor.entries;
    expect(entries.map((e: any) => e.binding)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(entries[0].buffer.type).toBe("uniform");
    // WGSL declares `var<storage, read>`, which needs read-only-storage.
    expect(entries[1].buffer.type).toBe("read-only-storage");
    // The reflection environment is a `texture_2d` sampled at an explicit LOD,
    // one mip level per roughness step -- not a 2d-array. The nine refl*.exr
    // images are a real size pyramid (1024x512 down to 4x2), so they are valid
    // mip levels of one texture; an array would force every layer to the largest
    // size and waste ~36 MiB. Must agree with the WGSL declaration in
    // fragment.wgsl, which naga checks but the layout does not.
    expect(entries[5].texture.viewDimension).toBe("2d");
    expect(entries[6].texture.viewDimension).toBe("2d");
    expect(entries[7].texture.viewDimension).toBe("2d");
  });

  it("agrees with the WGSL declarations of the IBL bindings", () => {
    // naga validates fragment.wgsl on its own and the layout on its own, and
    // neither sees the other: a shader that declares `texture_2d_array` against a
    // layout entry saying `2d` compiles fine here and fails at device time. This
    // is the cheap cross-check that ties the two halves together.
    const wgsl = buildFragmentModuleText({ nmaterials: 8, nlights: 4 });
    const decl = (binding: number) =>
      wgsl.match(new RegExp(`@group\\(0\\) @binding\\(${binding}\\) var[^;]*?:\\s*(\\w+)`))?.[1];

    expect(decl(5)).toBe("texture_2d");
    expect(decl(6)).toBe("texture_2d");
    expect(decl(7)).toBe("texture_2d");
    // And no *declaration* anywhere may be an array texture. Comments are
    // stripped first: fragment.wgsl's header discusses texture_2d_array at
    // length to explain why the mip chain replaced it.
    const code = wgsl.replace(/\/\/[^\n]*/g, " ");
    expect(code).not.toContain("texture_2d_array");
  });

  it("exposes the camera and scene buffers to both stages", () => {
    const { device } = fakeDevice();
    const entries = createBindGroupLayout(device).descriptor.entries;
    const vertex = 0x10;
    const fragment = 0x20;
    for (const binding of [0, 1]) {
      expect(entries[binding].visibility & vertex).toBeTruthy();
      expect(entries[binding].visibility & fragment).toBeTruthy();
    }
  });
});

// --- 4. uniform packing ----------------------------------------------------

describe("packCamera", () => {
  const identity4 = () => {
    const m = new Float32Array(16);
    m[0] = m[5] = m[10] = m[15] = 1;
    return m;
  };

  it("is exactly the declared uniform size", () => {
    const size = packCamera(identity4(), identity4(), new Float32Array(9), 0, false, false)
      .byteLength;
    expect(size).toBe(CAMERA_UNIFORM_SIZE);
    expect(CAMERA_UNIFORM_SIZE).toBe(192);
  });

  it("copies projView and view straight through at 0 and 64", () => {
    const projView = new Float32Array(16).fill(1);
    const view = new Float32Array(16).fill(2);
    const f32 = new Float32Array(packCamera(projView, view, new Float32Array(9), 0, false, false));
    for (let i = 0; i < 16; ++i) expect(f32[i]).toBe(1);
    for (let i = 16; i < 32; ++i) expect(f32[i]).toBe(2);
  });

  it("pads each mat3 column to a 16-byte stride", () => {
    // A WGSL mat3x3 has a 16-byte column stride, so gl-matrix's 9 contiguous
    // floats must be spread over 12 with a zero in every 4th slot. Getting
    // this wrong shears every normal.
    const norm = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    const f32 = new Float32Array(packCamera(identity4(), identity4(), norm, 0, false, false));
    expect(Array.from(f32.slice(32, 44))).toEqual([1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0]);
  });

  it("writes the three u32 flags at 176, 180 and 184", () => {
    const on = new Uint32Array(
      packCamera(identity4(), identity4(), new Float32Array(9), 5, true, false)
    );
    expect(on[CAMERA_FLAGS_OFFSET / 4]).toBe(5);
    expect(on[CAMERA_FLAGS_OFFSET / 4 + 1]).toBe(1);
    expect(on[CAMERA_FLAGS_OFFSET / 4 + 2]).toBe(0);

    const ortho = new Uint32Array(
      packCamera(identity4(), identity4(), new Float32Array(9), 0, false, true)
    );
    expect(ortho[CAMERA_FLAGS_OFFSET / 4 + 2]).toBe(1);
  });

  it("zero-fills short matrices before the emitter has run", () => {
    const empty = new Float32Array(0);
    const f32 = new Float32Array(packCamera(empty, empty, empty, -3, false, false));
    expect(Array.from(f32.slice(0, 32)).every((v) => v === 0)).toBe(true);
    // A negative light count clamps to 0 rather than wrapping to a huge u32.
    expect(f32[CAMERA_FLAGS_OFFSET / 4]).toBe(0);
  });
});

describe("packScene", () => {
  /** Round to f32 so a Float32Array round-trip compares exactly. */
  const f32v = (xs: number[]) => xs.map((x) => Math.fround(x));

  const material = (over: any = {}) => ({
    diffuse: [0.1, 0.2, 0.3, 0.4],
    emissive: [0.5, 0.6, 0.7, 0.8],
    specular: [0.9, 1.0, 1.1, 1.2],
    shininess: 2,
    metallic: 3,
    fresnel0: 4,
    lightOn: true,
    ...over,
  });

  it("sizes the buffer as materials then lights", () => {
    const size = packScene([material()], [{ direction: [1, 0, 0], color: [1, 1, 1] }], 4, 2)
      .byteLength;
    expect(size).toBe(4 * MATERIAL_STRIDE_BYTES + 2 * LIGHT_STRIDE_BYTES);
    expect(MATERIAL_STRIDE_BYTES).toBe(64);
    expect(LIGHT_STRIDE_BYTES).toBe(32);
  });

  it("lays a material out as diffuse, emissive, specular, parameters", () => {
    // Mirrors uploadMaterial in engine/webgl/draw.ts, including
    // parameters = (shininess, metallic, fresnel0, lightOn).
    const f32 = new Float32Array(packScene([material()], [], 1, 1));
    // Compared against f32-rounded expectations: the buffer is Float32Array,
    // so 0.1 comes back as 0.10000000149011612 by definition.
    expect(Array.from(f32.slice(0, 4))).toEqual(f32v([0.1, 0.2, 0.3, 0.4]));
    expect(Array.from(f32.slice(4, 8))).toEqual(f32v([0.5, 0.6, 0.7, 0.8]));
    expect(Array.from(f32.slice(8, 12))).toEqual(f32v([0.9, 1.0, 1.1, 1.2]));
    expect(Array.from(f32.slice(12, 16))).toEqual([2, 3, 4, 1]);
  });

  it("writes lightOn as 1/0 in parameters.w", () => {
    const f32 = new Float32Array(packScene([material({ lightOn: false })], [], 1, 1));
    expect(f32[15]).toBe(0);
  });

  it("places lights after the material array, direction then color", () => {
    const f32 = new Float32Array(
      packScene([material(), material()], [{ direction: [1, 2, 3], color: [4, 5, 6] }], 2, 1)
    );
    const base = (2 * MATERIAL_STRIDE_BYTES) / 4;
    expect(Array.from(f32.slice(base, base + 4))).toEqual([1, 2, 3, 0]);
    expect(Array.from(f32.slice(base + 4, base + 8))).toEqual([4, 5, 6, 0]);
  });

  it("clips materials to the compiled-in capacity", () => {
    // Core flushes a batch that overflows maxMaterials (D2); the payload must
    // still never be written past the buffer.
    const many = Array.from({ length: 100 }, () => material());
    const buf = packScene(many, [], 4, MAX_LIGHTS);
    expect(buf.byteLength).toBe(4 * MATERIAL_STRIDE_BYTES + MAX_LIGHTS * LIGHT_STRIDE_BYTES);
    // Nothing beyond the fourth material slot was written.
    const f32 = new Float32Array(buf);
    expect(f32.slice(4 * 16).every((v) => v === 0)).toBe(true);
  });
});

// --- the composite's capture binding ---------------------------------------

describe("the composite's capture binding", () => {
  it("is declared unfilterable, because rgba32float is not filterable by default", () => {
    // `sampleType: "float"` is a demand that the texture be *filterable*, and the opaque
    // capture is `rgba32float` -- UnfilterableFloat unless the device happens to have
    // `float32-filterable`. Declaring it that way made Dawn reject the whole bind group
    // ("None of the supported sample types (UnfilterableFloat) ... match the expected
    // sample types (Float)"), which invalidated the composite and every frame with it.
    //
    // Measured on Intel UHD 770, and reproduced here on SwiftShader by binding an
    // `rgba32float` view to a `"float"` entry. No gate in this port could see it:
    // SwiftShader advertises the feature on some machines and hides it on others, naga
    // never looks at a bind group layout, and validation errors do not reach the console
    // or `uncapturederror` on the backend these gates run. So the declaration is pinned.
    const { device } = fakeDevice();
    const layout = createOITBlendBindGroupLayout(device);

    expect(layout.descriptor.label).toBe("asygl-oit-blend-bind-group-layout");
    const capture = layout.descriptor.entries[0];
    expect(capture.binding).toBe(0);
    // No sampler beside it either: blend reads the capture with `textureLoad` only, so
    // there is nothing here that needs filtering (5).
    expect(capture.texture.sampleType).toBe("unfilterable-float");
    expect(capture.sampler).toBeUndefined();
  });
});
