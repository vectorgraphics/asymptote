// AsyGL -- WebGPU engine: WGSL modules, bind group layout, and pipelines
// (phase 2 of the WebGPU port)
//
// The WebGL engine builds four programs from one GLSL source by prepending a
// `#define` block (`getShader()` in engine/webgl/shaders.ts) and letting the
// preprocessor pick a path. WGSL has no preprocessor, and -- more
// fundamentally -- **`override` cannot size a WGSL array**: array lengths must
// be const-expressible, and an `override` declaration is a variable. So this
// module takes the fallback the phase-2 plan names: it generates the module
// text with `NMATERIALS` / `NLIGHTS` / `ROUGHNESS_STEP_COUNT` substituted as
// `const`, mirroring exactly what the GLSL `#define` block does.
//
// The *active* counts stay runtime `u32` uniforms (`camera.nlights`), as they
// are in the WebGL fragment shader: the array is sized for the maximum, the
// loop bound is the active count.
//
// ---------------------------------------------------------------------------
// Entry point / pipeline mapping
// ---------------------------------------------------------------------------
// Four vertex entry points, two fragment entry points, four pipelines. The
// GLSL `COLOR` and `GENERAL` options affect only the vertex stage, so the
// fragment source is byte-identical for the material/color/transparent
// variants and they share `fragment_lit`:
//
//   pipeline      vertex entry point    fragment entry    GLSL options
//   ------------  --------------------  ----------------  -----------------------
//   pixel         vertex_points         fragment_points   WIDTH
//   material      vertex_material       fragment_lit      NORMAL
//   color         vertex_color          fragment_lit      NORMAL, COLOR
//   transparent   vertex_transparent    fragment_lit      NORMAL, COLOR, GENERAL

import vertexSource from "./vertex.wgsl";
import fragmentSource from "./fragment.wgsl";

// ---------------------------------------------------------------------------
// Buffer layout constants (the CPU half of the shader contract)
// ---------------------------------------------------------------------------

/** Bytes per material: four `vec4<f32>`. Must match the `Material` struct in
 *  both .wgsl files. Phase 1's `materialsFromLimits()` divides by this. */
export const MATERIAL_STRIDE_BYTES = 64;

/** Bytes per light: two `vec4<f32>`. `vec4` rather than two `vec3` so the
 *  stride has no padding ambiguity. Must match the `Light` struct. */
export const LIGHT_STRIDE_BYTES = 32;

/** Reflection roughness levels, mirroring `roughnessStepCount` in
 *  engine/webgl/ibl.ts. Deliberately not imported: that module drags in
 *  dom/ibl-fetch.ts (network + the page's tinyexr Module), and the two engine
 *  directories are meant to stand alone. Change both or neither. */
export const ROUGHNESS_STEP_COUNT = 8;

/** Number of reflection *mip levels*: levels 0..ROUGHNESS_STEP_COUNT inclusive.
 *
 *  Renamed from `ROUGHNESS_LEVELS` in phase 6, and the meaning changed with it.
 *  The nine reflection images are a genuine mipmap pyramid -- measured against
 *  the assets themselves (see engine/webgpu/ibl.ts): level `j` is
 *  `1024/2^j x 512/2^j`, so level 8 is 4x2. They are therefore mip levels of a
 *  single `texture_2d`, not layers of a `texture_2d_array` (whose layers must
 *  all share a size), and that is what the shader samples. */
export const IBL_MIP_LEVELS = ROUGHNESS_STEP_COUNT + 1;

/** Compiled-in light array capacity (`NLIGHTS`).
 *
 *  The GLSL baked `max(Lights.length, 1)` into the shader and *recompiled*
 *  when a scene needed more (`WebGLEngine.initEngineShaders`). WebGPU can't
 *  cheaply recompile mid-frame, so the light array gets a fixed compile-time
 *  capacity instead and `setScene` clamps beyond it. Real scenes use a handful
 *  of lights; 64 is far above that and costs 2 KiB of storage.
 *
 *  NOTE FOR PHASE 3: the scene storage buffer holds materials *and* lights,
 *  so its size is `maxMaterials * 64 + NLIGHTS * 32`. `materialsFromLimits()`
 *  in webgpu.ts budgets the whole `maxStorageBufferBindingSize` for materials
 *  alone, so on a device reporting the absolute guaranteed *minimum* storage
 *  binding the buffer could exceed that minimum by up to `NLIGHTS * 32` bytes.
 *  `maxStorageBufferBindingSize` is a floor that real devices clear by orders
 *  of magnitude (Chrome allows 128 MiB), so this is theoretical -- but if a
 *  device ever rejects the bind group, this is the knob to turn. */
export const MAX_LIGHTS = 64;

/** Size of the payload `packCamera()` writes: the three matrices plus the
 *  three scene flags.
 *
 *  mat4x4 @0 (64) + mat4x4 @64 (64) + mat3x3 @128 (48) + three u32 @176/180/
 *  184 = 188 bytes. Note a WGSL `mat3x3<f32>` has a 16-byte *column stride*,
 *  so it occupies 48 bytes, not 36 -- `packCamera()` below pads each column to
 *  match.
 *
 *  Deliberately NOT the allocation size: phase 3 appended a
 *  `viewport: vec2<f32>` to the WGSL `Camera` struct, so the buffer is
 *  `CAMERA_BUFFER_SIZE` bytes while `packCamera` still fills only this
 *  192-byte prefix. `setViewport()` writes the viewport pair separately. */
export const CAMERA_UNIFORM_SIZE = 192;

/** Byte offset and size of the `viewport: vec2<f32>` pair that phase 3
 *  appended to the WGSL `Camera` struct.
 *
 *  `vertex_points` rasterizes points as camera-facing quads, and a point's
 *  `width` carries `gl_PointSize` semantics -- framebuffer pixels -- so the
 *  vertex stage needs the framebuffer size to turn pixels into an NDC extent.
 *  Bytes 188..191 of the buffer are struct padding: `vec2<f32>` needs
 *  8-byte alignment, which pushes the pair out to 192.
 *
 *  The orchestrator calls `setViewport()` before `beginFrame()` every frame
 *  (`index.ts`), so the pair is never a frame stale. */
export const CAMERA_VIEWPORT_OFFSET = 192;
export const CAMERA_VIEWPORT_SIZE = 8;

/** Total allocation for the camera uniform buffer: the 192-byte packed payload
 *  plus the viewport pair, padded to the struct's 16-byte alignment (200 ->
 *  208). Bytes 200..207 are WGSL padding and are never written. */
export const CAMERA_BUFFER_SIZE = 208;

/** Byte offset of the three `u32` scene flags (`nlights`, `ibl`,
 *  `orthographic`) inside the camera buffer.
 *
 *  The orchestrator calls `setCamera` *before* `setScene` each frame
 *  (`index.ts`), so `setScene` re-writes just these 12 bytes to keep them
 *  current; otherwise the flags would lag a frame behind an orthographic or
 *  IBL toggle. */
export const CAMERA_FLAGS_OFFSET = 176;
export const CAMERA_FLAGS_SIZE = 12;

/** Byte offset of the first light in the scene storage buffer. Materials come
 *  first, at offset 0. */
export function lightsOffset(nmaterials: number): number {
  return nmaterials * MATERIAL_STRIDE_BYTES;
}

/** Total size of the scene storage buffer for `nmaterials` materials and
 *  `nlights` lights. */
export function sceneBufferSize(nmaterials: number, nlights: number): number {
  return nmaterials * MATERIAL_STRIDE_BYTES + nlights * LIGHT_STRIDE_BYTES;
}

// ---------------------------------------------------------------------------
// Vertex attribute locations
// ---------------------------------------------------------------------------
// Mirror `bindAttribLocation` in engine/webgl/draw.ts so the two engines agree
// on what core's arrays mean. Defined here rather than imported for the same
// reason as ROUGHNESS_STEP_COUNT: engine/webgpu stands alone.
export const POSITION_ATTRIBUTE = 0;
export const NORMAL_ATTRIBUTE = 1;
export const MATERIAL_ATTRIBUTE = 2;
export const COLOR_ATTRIBUTE = 3;
export const WIDTH_ATTRIBUTE = 4;

// ---------------------------------------------------------------------------
// Vertex buffer layouts
// ---------------------------------------------------------------------------
//
// DEVIATION FROM THE PLAN (recorded for phase 3): the phase-2 handoff carried
// forward "{arrayStride: 2} for int16 material indices", mirroring WebGL's
// `Int16Array`. **WebGPU does not allow that.** `arrayStride` must be a
// multiple of 4 -- it is a hard validation rule (see the `maxVertexBufferArrayStride`
// limit in the WebGPU spec, and Chrome's own "Vertex buffer arrayStride (n) is
// not a multiple of 4").
//
// So material indices are uploaded as a 4-byte-per-vertex array (`sint32`,
// `arrayStride: 4`) instead of int16. The values are the same; only the
// storage width differs. Phase 3 must upload `Int32Array`/`Uint32Array` here,
// not `Int16Array`.
//
// Everything else keeps the WebGL four-buffer map: one vertex buffer per
// attribute group, matching core's own arrays.
//
//   buffer 0  position+normal  arrayStride 24  (or position+width, 16)
//   buffer 1  material index   arrayStride 4   (sint32)
//   buffer 2  color            arrayStride 16  (float32x4)

type VertexBufferLayout = GPUVertexBufferLayout;

/** position (vec3f @0) + normal (vec3f @1), 24 bytes per vertex. */
export const POSITION_NORMAL_LAYOUT: VertexBufferLayout = {
  arrayStride: 24,
  stepMode: "vertex",
  attributes: [
    { shaderLocation: POSITION_ATTRIBUTE, offset: 0, format: "float32x3" },
    { shaderLocation: NORMAL_ATTRIBUTE, offset: 12, format: "float32x3" },
  ],
};

/** position (vec3f @0) + width (f32 @2), 16 bytes per vertex. The points
 *  variant's second float is `width`, not a normal. */
export const POSITION_WIDTH_LAYOUT: VertexBufferLayout = {
  arrayStride: 16,
  stepMode: "vertex",
  attributes: [
    { shaderLocation: POSITION_ATTRIBUTE, offset: 0, format: "float32x3" },
    { shaderLocation: WIDTH_ATTRIBUTE, offset: 12, format: "float32" },
  ],
};

/** Material index, one `sint32` per vertex. See the DEVIATION note above. */
export const MATERIAL_INDEX_LAYOUT: VertexBufferLayout = {
  arrayStride: 4,
  stepMode: "vertex",
  attributes: [
    { shaderLocation: MATERIAL_ATTRIBUTE, offset: 0, format: "sint32" },
  ],
};

// ---------------------------------------------------------------------------
// Instance-step layouts (phase 3: points as camera-facing quads)
// ---------------------------------------------------------------------------
//
// WebGPU has no point sprites, so `vertex_points` emits one quad per point.
// Option (a) from plan-3 expands in the vertex shader -- no CPU work -- which
// needs the point's attributes fetched once per *point* while
// `@builtin(vertex_index)` runs 0..5 to pick the quad corner. That is exactly
// what `stepMode: "instance"` buys: attributes advance per instance, and the
// engine draws `pass.draw(6, nPoints)`.
//
// The strides, formats and shader locations are identical to the vertex-step
// layouts above; only `stepMode` differs. Core's points batch is unchanged --
// it still holds one (position, width) and one material index per point.

/** position + width, one entry per point, fetched per instance. */
export const POSITION_WIDTH_INSTANCE_LAYOUT: VertexBufferLayout = {
  arrayStride: 16,
  stepMode: "instance",
  attributes: [
    { shaderLocation: POSITION_ATTRIBUTE, offset: 0, format: "float32x3" },
    { shaderLocation: WIDTH_ATTRIBUTE, offset: 12, format: "float32" },
  ],
};

/** Material index, one `sint32` per point, fetched per instance. */
export const MATERIAL_INDEX_INSTANCE_LAYOUT: VertexBufferLayout = {
  arrayStride: 4,
  stepMode: "instance",
  attributes: [
    { shaderLocation: MATERIAL_ATTRIBUTE, offset: 0, format: "sint32" },
  ],
};

/** Vertex color, four floats per vertex. */
export const COLOR_LAYOUT: VertexBufferLayout = {
  arrayStride: 16,
  stepMode: "vertex",
  attributes: [{ shaderLocation: COLOR_ATTRIBUTE, offset: 0, format: "float32x4" }],
};

// ---------------------------------------------------------------------------
// Module text generation
// ---------------------------------------------------------------------------

export interface WGSLShaderOptions {
  /** Compiled-in material cap -- `capabilities.maxMaterials`, itself derived
   *  from `device.limits` (decision D2). Sizes the material array. */
  nmaterials: number;
  /** Compiled-in light array capacity. Sizes the light array; the *active*
   *  count is the runtime `camera.nlights` uniform. */
  nlights: number;
}

/** The `const` prelude prepended to both stages. This is the WGSL equivalent
 *  of the GLSL `#define Nmaterials/Nlights/ROUGHNESS_STEP_COUNT` block. */
export function shaderPrelude(opts: WGSLShaderOptions): string {
  const nmaterials = Math.max(1, Math.floor(opts.nmaterials));
  const nlights = Math.max(1, Math.floor(opts.nlights));
  return [
    "// Generated by engine/webgpu/shaders.ts -- do not edit by hand.",
    `const NMATERIALS: u32 = ${nmaterials}u;`,
    `const NLIGHTS: u32 = ${nlights}u;`,
    `const ROUGHNESS_STEP_COUNT: f32 = ${ROUGHNESS_STEP_COUNT.toFixed(2)};`,
    `const IBL_MIP_LEVELS: u32 = ${IBL_MIP_LEVELS}u;`,
    "",
  ].join("\n");
}

/** Full vertex module text: prelude + source. */
export function buildVertexModuleText(opts: WGSLShaderOptions): string {
  return shaderPrelude(opts) + vertexSource;
}

/** Full fragment module text: prelude + source. */
export function buildFragmentModuleText(opts: WGSLShaderOptions): string {
  return shaderPrelude(opts) + fragmentSource;
}

// ---------------------------------------------------------------------------
// Bind group layout
// ---------------------------------------------------------------------------

/** One layout, one bind group, reused by all four pipelines: the per-program
 *  differences are the entry point and which vertex attributes are read, not
 *  the layout. Binding numbers match the `@group(0) @binding(n)` annotations
 *  in vertex.wgsl and fragment.wgsl. */
export function createBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({
    label: "asygl-bind-group-layout",
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: "uniform" },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: "read-only-storage" },
      },
      // IBL samplers and maps. All three are bound from the first frame; the
      // shader gates the IBL path on the runtime `ibl` uniform, so the maps can
      // be 1x1 placeholders until `setIBLMaps` replaces them.
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      {
        // The reflection environment is a `texture_2d` sampled at an explicit
        // LOD, one mip level per roughness step -- not a 2d-array. The nine
        // `refl*.exr` images are a real size pyramid (1024x512 down to 4x2),
        // so they are valid mip levels of one texture; an array would force
        // every layer to the largest size and waste ~36 MiB.
        binding: 5,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "float", viewDimension: "2d" },
      },
      {
        binding: 6,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "float", viewDimension: "2d" },
      },
      {
        binding: 7,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: "float", viewDimension: "2d" },
      },
    ],
  });
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

export type PipelineKey = "pixel" | "material" | "color" | "transparent";

/** Identifies one render pipeline in the set `createShaders` builds.
 *
 *  A `GPURenderPipeline` freezes both its primitive topology and its
 *  depth-write state, and neither can be changed per draw. So every
 *  (program, topology, depth-write) combination a batch can legitimately ask
 *  for needs a pipeline of its own. Phase 2 built four -- one topology, depth
 *  writes always on -- which is why the phase-2 handoff records that phase 3
 *  needs more than it built. */
export type DrawPipelineKey =
  /** `DrawKind.points`, rasterized as camera-facing quads. */
  | "pixel"
  /** `DrawKind.lines` / `DrawKind.material`, fill mode. */
  | "material-fill"
  /** Same program, `mode == "wireframe"` or `batch.type == "lines"`. */
  | "material-line"
  /** `DrawKind.colored`, fill mode. */
  | "color-fill"
  | "color-line"
  /** `DrawKind.triangles` / `DrawKind.transparent`, fill mode. */
  | "transparent-fill"
  /** Same, with depth writes disabled by `beginTransparentSort()`. */
  | "transparent-fill-no-depth-write"
  | "transparent-line"
  | "transparent-line-no-depth-write";

export interface WebGPUPipelines {
  vertexModule: GPUShaderModule;
  fragmentModule: GPUShaderModule;
  bindGroupLayout: GPUBindGroupLayout;
  pipelineLayout: GPUPipelineLayout;
  /** Every pipeline the draw path can select. `draw.ts` resolves a batch to a
   *  `DrawPipelineKey` and looks it up here; this is the only accessor it
   *  needs. */
  variants: Map<DrawPipelineKey, GPURenderPipeline>;
  // Phase-2 named accessors, kept as aliases into `variants` so the programs
  // built in phase 2 stay reachable by name. Each is the fill-mode,
  // depth-write-on pipeline for its program -- i.e. the one phase 2 built.
  pixel: GPURenderPipeline;
  material: GPURenderPipeline;
  color: GPURenderPipeline;
  transparent: GPURenderPipeline;
}

export interface PipelineOptions extends WGSLShaderOptions {
  /** The configured canvas format; the pipelines must target it. */
  surfaceFormat: GPUTextureFormat;
  /** The depth-stencil attachment format (must match the render pass). */
  depthFormat: GPUTextureFormat;
}

/** The direct analog of the WebGL blend set in `WebGLEngine.init`
 *  (`gl.blendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)`), which applies to both the
 *  color and alpha channels. */
const BLEND_STATE: GPUBlendState = {
  color: {
    srcFactor: "src-alpha",
    dstFactor: "one-minus-src-alpha",
    operation: "add",
  },
  alpha: {
    srcFactor: "src-alpha",
    dstFactor: "one-minus-src-alpha",
    operation: "add",
  },
};

/** `DEPTH_TEST` with writes enabled; the transparent pass toggles writes off
 *  in phase 3 by building a second variant of these pipelines. */
function depthStencil(depthFormat: GPUTextureFormat, writeEnabled: boolean): GPUDepthStencilState {
  return {
    format: depthFormat,
    depthWriteEnabled: writeEnabled,
    depthCompare: "less",
  };
}

/**
 * Compile the two shader modules and build the render pipelines.
 *
 * Phase 2 built four -- one per program, all `triangle-list` with depth writes
 * on. Phase 3 needs more than that, because a `GPURenderPipeline` freezes its
 * topology and its depth-write state and neither can be varied per draw:
 *
 *   * `mode == "wireframe"` is a line list, not a triangle list;
 *   * `DrawKind.points` rasterizes as camera-facing quads, which needs the
 *     instance-step vertex layouts;
 *   * `beginTransparentSort()` disables depth *writes*, which WebGPU expresses
 *     as pipeline state rather than a `depthMask` toggle.
 *
 * So this builds every combination the draw path can reach and files them in
 * `variants` under a `DrawPipelineKey`. `draw.ts` resolves a batch to a key and
 * looks it up -- it never constructs a pipeline itself.
 */
export function createShaders(device: GPUDevice, opts: PipelineOptions): WebGPUPipelines {
  const shaderOpts: WGSLShaderOptions = {
    nmaterials: opts.nmaterials,
    nlights: opts.nlights,
  };

  const vertexModule = device.createShaderModule({
    label: "asygl-vertex",
    code: buildVertexModuleText(shaderOpts),
  });
  const fragmentModule = device.createShaderModule({
    label: "asygl-fragment",
    code: buildFragmentModuleText(shaderOpts),
  });

  const bindGroupLayout = createBindGroupLayout(device);
  const pipelineLayout = device.createPipelineLayout({
    label: "asygl-pipeline-layout",
    bindGroupLayouts: [bindGroupLayout],
  });

  const target: GPUColorTargetState = {
    format: opts.surfaceFormat,
    blend: BLEND_STATE,
  };

  /** Build one pipeline and file it under `key`.
   *
   *  `buffers` must list the attribute groups that entry point reads, in
   *  buffer-slot order. `topology` and `depthWriteEnabled` are the two pieces
   *  of state that force separate pipelines, so they are parameters rather
   *  than fixed here. */
  const variants = new Map<DrawPipelineKey, GPURenderPipeline>();
  const make = (
    key: DrawPipelineKey,
    vertexEntryPoint: string,
    fragmentEntryPoint: string,
    buffers: GPUVertexState["buffers"],
    topology: GPUPrimitiveTopology = "triangle-list",
    depthWriteEnabled = true
  ): GPURenderPipeline => {
    const pipeline = device.createRenderPipeline({
      label: `asygl-${key}`,
      layout: pipelineLayout,
      vertex: {
        module: vertexModule,
        entryPoint: vertexEntryPoint,
        buffers,
      },
      fragment: {
        module: fragmentModule,
        entryPoint: fragmentEntryPoint,
        targets: [target],
      },
      // Decision (a): no culling, so the fragment stage's own facing test is
      // what flips normals on back faces (see fragment.wgsl's header).
      primitive: {
        topology,
        cullMode: "none",
      },
      depthStencil: depthStencil(opts.depthFormat, depthWriteEnabled),
      multisample: { count: 1 },
    });
    variants.set(key, pipeline);
    return pipeline;
  };

  // Points: the GLSL `pixel` variant drew gl.POINTS with `gl_PointSize`.
  // WebGPU has no point sprites, so this rasterizes camera-facing quads:
  // `vertex_points` derives the corner from `@builtin(vertex_index)` and the
  // point buffers are instance-step, drawn as `pass.draw(6, nPoints)`. The
  // topology stays `triangle-list` -- a quad is two triangles.
  const pixel = make("pixel", "vertex_points", "fragment_points", [
    POSITION_WIDTH_INSTANCE_LAYOUT,
    MATERIAL_INDEX_INSTANCE_LAYOUT,
  ]);

  // The three lit programs. Each needs a fill (triangle list) and a wireframe
  // (line list) variant; the transparent program additionally needs the
  // depth-write-off pair for `beginTransparentSort()`.
  const materialBuffers: GPUVertexState["buffers"] = [
    POSITION_NORMAL_LAYOUT,
    MATERIAL_INDEX_LAYOUT,
  ];
  const colorBuffers: GPUVertexState["buffers"] = [
    POSITION_NORMAL_LAYOUT,
    MATERIAL_INDEX_LAYOUT,
    COLOR_LAYOUT,
  ];

  const material = make("material-fill", "vertex_material", "fragment_lit", materialBuffers);
  make("material-line", "vertex_material", "fragment_lit", materialBuffers, "line-list");

  const color = make("color-fill", "vertex_color", "fragment_lit", colorBuffers);
  make("color-line", "vertex_color", "fragment_lit", colorBuffers, "line-list");

  const transparent = make(
    "transparent-fill",
    "vertex_transparent",
    "fragment_lit",
    colorBuffers
  );
  make(
    "transparent-fill-no-depth-write",
    "vertex_transparent",
    "fragment_lit",
    colorBuffers,
    "triangle-list",
    false
  );
  make("transparent-line", "vertex_transparent", "fragment_lit", colorBuffers, "line-list");
  make(
    "transparent-line-no-depth-write",
    "vertex_transparent",
    "fragment_lit",
    colorBuffers,
    "line-list",
    false
  );

  return {
    vertexModule,
    fragmentModule,
    bindGroupLayout,
    pipelineLayout,
    variants,
    // Aliases to the fill-mode, depth-write-on pipeline of each program -- the
    // four phase 2 built, now reachable by name.
    pixel,
    material,
    color,
    transparent,
  };
}

// ---------------------------------------------------------------------------
// Camera packing
// ---------------------------------------------------------------------------

/**
 * Pack the three camera matrices and the scene flags into the 192-byte
 * camera uniform buffer, in the layout `Camera` in vertex.wgsl declares.
 *
 * gl-matrix stores mat4/mat3 column-major, which is exactly what a WGSL
 * `mat4x4<f32>` / `mat3x3<f32>` expects -- no transpose. The one wrinkle is
 * that a WGSL `mat3x3` uses a 16-byte column stride, so each gl-matrix mat3
 * column of 3 floats is padded out to 4.
 *
 * Returns a fresh `ArrayBuffer` each call: `setCamera` runs once per frame and
 * `GPUQueue.writeBuffer` wants a contiguous typed array anyway.
 */
export function packCamera(
  projView: ArrayLike<number>,
  view: ArrayLike<number>,
  norm: ArrayLike<number>,
  nlights: number,
  ibl: boolean,
  orthographic: boolean
): ArrayBuffer {
  const buffer = new ArrayBuffer(CAMERA_UNIFORM_SIZE);
  const f32 = new Float32Array(buffer);

  // projView @0, view @64: 16 floats each, copied straight through.
  for (let i = 0; i < 16; ++i) f32[i] = projView[i] ?? 0;
  for (let i = 0; i < 16; ++i) f32[16 + i] = view[i] ?? 0;

  // norm @128: three columns of 3 floats, each padded to a 4-float stride.
  for (let col = 0; col < 3; ++col) {
    const src = col * 3;
    const dst = 32 + col * 4;
    f32[dst] = norm[src] ?? 0;
    f32[dst + 1] = norm[src + 1] ?? 0;
    f32[dst + 2] = norm[src + 2] ?? 0;
    f32[dst + 3] = 0;
  }

  // nlights @176, ibl @180, orthographic @184 -- u32, so a separate view.
  const u32 = new Uint32Array(buffer, CAMERA_FLAGS_OFFSET, 3);
  u32[0] = Math.max(0, Math.floor(nlights)) >>> 0;
  u32[1] = ibl ? 1 : 0;
  u32[2] = orthographic ? 1 : 0;

  return buffer;
}

/**
 * Pack the material and light payload into the scene storage buffer, in the
 * layout `SceneBuffer` in both .wgsl files declares: `array<Material,
 * nmaterials>` at offset 0, then `array<Light, nlights>`.
 *
 * This replaces the ~30 individual `uniform4fv`/`uniform3fv` calls the WebGL
 * layer makes through `uploadMaterial`/`uploadLight` (engine/webgl/draw.ts).
 * The field order matches those uploads exactly, including
 * `parameters = (shininess, metallic, fresnel0, lightOn)`.
 *
 * Both arrays are clipped to their compiled-in capacities: a batch that
 * overflows `maxMaterials` is flushed by core (decision D2), and lights beyond
 * `MAX_LIGHTS` are dropped rather than written past the buffer.
 */
export function packScene(
  materials: ArrayLike<{
    diffuse: number[];
    emissive: number[];
    specular: number[];
    shininess: number;
    metallic: number;
    fresnel0: number;
    lightOn: boolean;
  }>,
  lights: ArrayLike<{ direction: number[]; color: number[] }>,
  nmaterials: number,
  nlights: number
): ArrayBuffer {
  const materialCount = Math.min(materials.length, nmaterials);
  const lightCount = Math.min(lights.length, nlights);
  const buffer = new ArrayBuffer(sceneBufferSize(nmaterials, nlights));
  const f32 = new Float32Array(buffer);

  for (let i = 0; i < materialCount; ++i) {
    const m = materials[i];
    const base = i * MATERIAL_STRIDE_BYTES;
    const floatBase = base / 4;
    copy4(f32, floatBase, m.diffuse);
    copy4(f32, floatBase + 4, m.emissive);
    copy4(f32, floatBase + 8, m.specular);
    f32[floatBase + 12] = m.shininess ?? 0;
    f32[floatBase + 13] = m.metallic ?? 0;
    f32[floatBase + 14] = m.fresnel0 ?? 0;
    f32[floatBase + 15] = m.lightOn ? 1 : 0;
  }

  const lightBase = (nmaterials * MATERIAL_STRIDE_BYTES) / 4;
  for (let j = 0; j < lightCount; ++j) {
    const l = lights[j];
    const base = lightBase + j * (LIGHT_STRIDE_BYTES / 4);
    copy4(f32, base, l.direction);
    copy4(f32, base + 4, l.color);
  }

  return buffer;
}

/** Copy up to four components of `src` into `dst` at `offset` (in floats),
 *  zero-filling anything the source is short of. Core's arrays are plain
 *  `number[]` and may be short before the emitter has run. */
function copy4(dst: Float32Array, offset: number, src: ArrayLike<number>): void {
  dst[offset] = src[0] ?? 0;
  dst[offset + 1] = src[1] ?? 0;
  dst[offset + 2] = src[2] ?? 0;
  dst[offset + 3] = src[3] ?? 0;
}
