// AsyGL -- WebGPU engine: WGSL modules, bind group layout, and pipelines
//
// The WebGL engine builds four programs from one GLSL source by prepending a
// `#define` block (`getShader()` in engine/webgl/shaders.ts) and letting the
// preprocessor pick a path. WGSL has no preprocessor, and -- more
// fundamentally -- **`override` cannot size a WGSL array**: array lengths must
// be const-expressible, and an `override` declaration is a variable. So this
// module takes the fallback described here: it generates the module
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
// Four vertex entry points and one shading path per kind. The GLSL `COLOR` and
// `GENERAL` options affect only the vertex stage, so the material, color and
// transparent variants share `shadeLit`. Every pipeline built here belongs to the
// opaque pass, whose fragment stages come from capture.wgsl:
//
//   pipeline          vertex entry point    GLSL options
//   ----------------  --------------------  -----------------------
//   pixel             vertex_points         WIDTH
//   material          vertex_material       NORMAL
//   color             vertex_color          NORMAL, COLOR
//   transparent       vertex_transparent    NORMAL, COLOR, GENERAL

import vertexSource from "./vertex.wgsl";
import fragmentSource from "./fragment.wgsl";
import captureSource from "./capture.wgsl";
import oitFragmentSource from "./oit-fragment.wgsl";
import countSource from "./count.wgsl";
import sumSource from "./sum.wgsl";
import blendSource from "./blend.wgsl";
// The two ARRAYSIZE variants the composite is compiled in. Imported from `oit`, which
// owns the switch that picks between them, so a module and its selector cannot drift.
import { BLEND_BIG_SIZE, BLEND_SMALL_SIZE } from "./oit";
import type { OITWorkgroupSizes } from "./oit";
// The opaque-capture attachment's format, shared with the pass that attaches it
// and the probe that asked the device about it. Imported rather than
// restated so no two of the three can drift to different formats -- see the
// `captureTarget` note in `createShaders`.
import { CAPTURE_FORMAT } from "./capture";

// ---------------------------------------------------------------------------
// Buffer layout constants (the CPU half of the shader contract)
// ---------------------------------------------------------------------------

/** Bytes per material: four `vec4<f32>`. Must match the `Material` struct in
 *  both .wgsl files. `materialsFromLimits()` in webgpu.ts divides by this. */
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
 *  Renamed from `ROUGHNESS_LEVELS`, and the meaning changed with it.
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
 *  Deliberately NOT the allocation size: a `viewport: vec2<f32>` was appended to the
 *  WGSL `Camera` struct, so the buffer is `CAMERA_BUFFER_SIZE` bytes while
 *  `packCamera` still fills only this 192-byte prefix. `setViewport()` writes the
 *  viewport pair separately. */
export const CAMERA_UNIFORM_SIZE = 192;

/** Byte offset and size of the `viewport: vec2<f32>` pair appended to the WGSL
 *  `Camera` struct.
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
// DEVIATION from WebGL: it forwards "{arrayStride: 2} for int16 material
// indices", mirroring its `Int16Array`. **WebGPU does not allow that.**
// `arrayStride` must be a multiple of 4 -- a hard validation rule (see the
// `maxVertexBufferArrayStride` limit in the WebGPU spec, and Chrome's own
// "Vertex buffer arrayStride (n) is not a multiple of 4").
//
// So material indices are uploaded as a 4-byte-per-vertex array (`sint32`,
// `arrayStride: 4`) instead of int16. The values are the same; only the storage
// width differs.
//
// Everything else keeps the WebGL four-buffer map: one vertex buffer per
// attribute group, matching core's own arrays.
//
//   buffer 0  position+normal  arrayStride 24  (or position+width, 16)
//   buffer 1  material index   arrayStride 4   (sint32)
//   buffer 2  color            arrayStride 16  (float32x4)

type VertexBufferLayout = GPUVertexBufferLayout;

/** The frame's depth attachment format.
 *
 *  Lives here because `webgpu.ts` builds the depth view with it and the pipelines
 *  that draw into it declare it. Defined once so the two cannot drift; `webgpu.ts`
 *  imports it from here rather than the other way round. */
export const DEPTH_FORMAT: GPUTextureFormat = "depth24plus";

/** The OIT count/store passes' single colour target -- one that nothing writes.
 *
 *  A render pass has to have at least one attachment: Dawn answers an empty
 *  `colorAttachments` with "Render pass has no attachments.", invalidates the
 *  command buffer around it, and the whole frame then submits nothing. Measured on
 *  SwiftShader and on real hardware alike, so this is not a device quirk.
 *
 *  Both passes must write no pixels and neither test nor write depth -- counting has
 *  to see exactly the fragments the store pass will place, or `offset[]` gets
 *  decremented a different number of times than it was allocated -- so the target
 *  carries `writeMask: 0` on the pipeline *and* the pass, with `storeOp: "discard"`.
 *  Full canvas size is not optional either: the render area comes from the
 *  attachment, so a smaller sentinel makes Dawn reject the scissor, and leaving the
 *  scissor unset to fit would clip the very fragments this pass exists to count. */
export const OIT_PASS_TARGET_FORMAT: GPUTextureFormat = "r8unorm";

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
// Instance-step layouts (points as camera-facing quads)
// ---------------------------------------------------------------------------
//
// WebGPU has no point sprites, so `vertex_points` emits one quad per point.
// The quad corners expand in the vertex shader -- no CPU work -- which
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

/** The three buffer groups the programs that read vertex color declare, in slot
 *  order -- the color and transparent variants of the lit program.
 *
 *  A named constant rather than an array spelled out at each pipeline, because a
 *  second consumer needs *exactly* this: the PSI store pass replays a
 *  transparency-window batch with the vertex state it was drawn with, and
 *  taking the layouts from the thing that defines them keeps the two from drifting
 *  into describing one batch two different ways. */
export const VERTEX_COLOR_BUFFERS: GPUVertexState["buffers"] = [
  POSITION_NORMAL_LAYOUT,
  MATERIAL_INDEX_LAYOUT,
  COLOR_LAYOUT,
];

// ---------------------------------------------------------------------------
// Module text generation
// ---------------------------------------------------------------------------

export interface WGSLShaderOptions {
  /** Compiled-in material cap -- `capabilities.maxMaterials`, itself derived
   *  from `device.limits`. Sizes the material array. */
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

/** Full fragment module text: prelude + shading + the capture entry points.
 *
 *  Three sources, one module. capture.wgsl is appended rather than compiled on its
 *  own because it calls `shadeLit`, and a WGSL module cannot import -- so a
 *  separate module would mean a second copy of the BRDF. Every pipeline that uses
 *  this module names a `fragment_*_capture` entry point; the store pass composes
 *  onto `buildOITStoreModuleText` instead, because it writes no colour. */
export function buildFragmentModuleText(opts: WGSLShaderOptions): string {
  return shaderPrelude(opts) + fragmentSource + captureSource;
}

// ---------------------------------------------------------------------------
// OIT modules
// ---------------------------------------------------------------------------
//
// `count.wgsl` and `sum.wgsl` need their own generated prelude for the same
// reason vertex.wgsl needs one: WGSL array lengths must be const-expressible and
// an `override` declaration is a variable, so neither the workgroup size nor the
// params layout can be runtime values inside the shader.
//
// The difference from `shaderPrelude` is *where* the numbers come from. Those
// bake in compile-time scene capacities; these bake in the compute geometry
// `resolveWorkgroupSizes` derived from `device.limits`, so a device that offers
// only 128 threads per workgroup gets a module whose `@workgroup_size` matches
// the dispatch. Copying the C++ `GPUlocalSize` default into the shader is the
// trap this avoids: it would be wider than some devices accept.

/** The `const` prelude for both OIT modules.
 *
 *  `OITParams` lives here rather than in the two .wgsl files so that one source
 *  fixes its field offsets for both -- `count.wgsl` reads `stride`, `sum.wgsl`
 *  reads `blockSize` and `final`, and a drift between the two would silently
 *  misread the buffer. `pad` makes the struct a whole 16 bytes, the alignment a
 *  uniform variable wants. */
export function oitPrelude(sizes: OITWorkgroupSizes): string {
  const localSize = Math.max(1, Math.floor(sizes.localSize));
  const blockSize = Math.max(1, Math.floor(sizes.blockSize));
  return [
    "// Generated by engine/webgpu/shaders.ts -- do not edit by hand.",
    `const LOCAL_SIZE: u32 = ${localSize}u;`,
    `const BLOCK_SIZE: u32 = ${blockSize}u;`,
    `const GROUP_SIZE: u32 = ${localSize * blockSize}u;`,
    oitParamsStruct(),
  ].join("\n");
}

/** The `OITParams` struct alone, with no workgroup geometry.
 *
 *  Split out because the store pass needs the params layout but runs no compute:
 *  it composes onto fragment.wgsl, so it takes the scene prelude *and* this and
 *  nothing else. One source still fixes the field offsets for every module that
 *  binds the buffer. */
export function oitParamsStruct(): string {
  return [
    "struct OITParams {",
    "  stride: u32,",
    "  blockSize: u32,",
    "  finalIndex: u32,",
    "  pad: u32,",
    "}",
    "",
  ].join("\n");
}

/** Full `count.wgsl` module text: prelude + source. */
export function buildCountModuleText(sizes: OITWorkgroupSizes): string {
  return oitPrelude(sizes) + countSource;
}

/** Full `sum.wgsl` module text: prelude + source. */
export function buildSumModuleText(sizes: OITWorkgroupSizes): string {
  return oitPrelude(sizes) + sumSource;
}

/** Full module text for the PSI store pass: scene prelude, params struct,
 *  shading, then the store entry point.
 *
 *  Four sources in one module, and the reason is the same each time:
 *  oit-fragment calls `shadeLit`, so it needs fragment.wgsl, and both need the
 *  numbers their array lengths and struct offsets come from. `capture.wgsl` is
 *  deliberately *not* part of it -- the store pass writes no colour, so it has no
 *  use for the capture entry points, and leaving them out keeps this module's
 *  fragment outputs to nothing at all, which is what its attachment-free pass
 *  requires. */
export function buildOITStoreModuleText(opts: WGSLShaderOptions): string {
  return shaderPrelude(opts) + oitParamsStruct() + fragmentSource + oitFragmentSource;
}

// ---------------------------------------------------------------------------
// The blend module
// ---------------------------------------------------------------------------

/** The `const ARRAYSIZE` baked into one of the two blend modules.
 *
 *  Split out from {@link buildBlendModuleText} because it is the only difference
 *  between the small and big variants, and because it names what the reference
 *  compiles twice: `blend.glsl` sorts at most ARRAYSIZE fragments in private
 *  memory per pixel and falls back to sorting the list in place beyond that. */
export function blendPrelude(arraySize: number): string {
  const size = Math.max(1, Math.floor(arraySize));
  return [
    "// Generated by engine/webgpu/shaders.ts -- do not edit by hand.",
    `const ARRAYSIZE: u32 = ${size}u;`,
    "",
  ].join("\n");
}

/** Full `blend.wgsl` module text for one ARRAYSIZE.
 *
 *  Two sources and no scene prelude: the composite reads PSI lists, so it needs
 *  `OITParams` for the same `stride` every other OIT module uses, and nothing else
 *  from the shading side -- there is no BRDF here to reuse or duplicate. */
export function buildBlendModuleText(arraySize: number): string {
  return oitParamsStruct() + blendPrelude(arraySize) + blendSource;
}

// ---------------------------------------------------------------------------
// OIT bind group layouts
// ---------------------------------------------------------------------------
//
// Two layouts, not one, and neither is the scene layout `createBindGroupLayout`
// builds. The count pass needs the camera and the counter buffer but none of the
// IBL maps or per-batch materials; the compute passes need six OIT buffers and no
// camera at all. Sharing the scene layout would mean adding a counter binding to
// every batch's bind group -- and rebuilding all of them whenever a resize
// recreated the counter buffer -- for a binding nine of the ten pipelines never
// read.

/** Bind group layout for the OIT count pass: camera, counters, params.
 *
 *  Stage visibilities are per binding rather than uniform across the group: only
 *  the vertex stage transforms, and only the fragment stage counts. */
export function createOITCountBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({
    label: "asygl-oit-count-bind-group-layout",
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "storage" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
    ],
  });
}

/** Bind group layout for the three reduction entry points.
 *
 *  One layout for all three, so one bind group serves all three dispatches: an
 *  entry point may ignore bindings its layout declares, which is what lets sum1
 *  (counts only), sum2 (global sums only) and sum3 (everything) share it. */
export function createOITComputeBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  const compute = GPUShaderStage.COMPUTE;
  return device.createBindGroupLayout({
    label: "asygl-oit-compute-bind-group-layout",
    entries: [
      { binding: 0, visibility: compute, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: compute, buffer: { type: "storage" } },
      { binding: 2, visibility: compute, buffer: { type: "storage" } },
      { binding: 3, visibility: compute, buffer: { type: "storage" } },
      { binding: 4, visibility: compute, buffer: { type: "storage" } },
      { binding: 5, visibility: compute, buffer: { type: "uniform" } },
    ],
  });
}

/** Bind group layout for the PSI store pass: list offsets, fragment colours,
 *  fragment depths, and the params uniform.
 *
 *  This is bind group **1** of the store pipeline's layout; group 0 is
 *  {@link createBindGroupLayout} unchanged, because the pass draws with the same
 *  per-batch scene buffer the surface draw used. Adding the four here instead of
 *  widening that layout would make every opaque batch bind buffers it never reads
 *  -- and rebuild every one of its groups when a resize recreates them.
 *
 *  Fragment stage only: nothing in this pass has a vertex-side use for a PSI
 *  buffer, which is also why the count pass gets its own narrower layout. */
export function createOITStoreBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  const fragment = GPUShaderStage.FRAGMENT;
  return device.createBindGroupLayout({
    label: "asygl-oit-store-bind-group-layout",
    entries: [
      // `storage`, not read-only: the shader decrements offset[] in place to take
      // a slot, which is an atomic read-modify-write.
      { binding: 0, visibility: fragment, buffer: { type: "storage" } },
      // Both arrays are written and never read, but the access mode has to be
      // `read_write`: naga rejects a `var<storage, write>` field. The layout is the
      // same either way -- plain storage.
      { binding: 1, visibility: fragment, buffer: { type: "storage" } },
      { binding: 2, visibility: fragment, buffer: { type: "storage" } },
      // The same uniform `count.wgsl` reads `stride` from, so the two passes index
      // count[] and offset[] identically by construction.
      { binding: 3, visibility: fragment, buffer: { type: "uniform" } },
    ],
  });
}

// ---------------------------------------------------------------------------
// OIT pipelines
// ---------------------------------------------------------------------------

/** The count and reduction pipelines `webgpu.ts` drives at the head of a
 *  transparent frame.
 *
 *  Built lazily, on the first frame that reaches `beginTransparentSort()`, so an
 *  opaque-only scene never compiles them and never allocates an OIT buffer: a
 *  frame with no transparency should not pay for a feature it never enters. */
export interface WebGPUOITPipelines {
  countModule: GPUShaderModule;
  sumModule: GPUShaderModule;
  countBindGroupLayout: GPUBindGroupLayout;
  computeBindGroupLayout: GPUBindGroupLayout;
  /** Pipeline layout for `count`; its single bind group is the OIT one. */
  countPipelineLayout: GPUPipelineLayout;
  /** Pipeline layout for all three reductions. */
  computePipelineLayout: GPUPipelineLayout;
  count: GPURenderPipeline;
  sum1: GPUComputePipeline;
  sum2: GPUComputePipeline;
  sum3: GPUComputePipeline;
}

/** Compile the two OIT modules and build the count plus three reduction
 *  pipelines.
 *
 *  `sizes` must be the same geometry the dispatches use -- it is what
 *  `oitPrelude` baked into the modules, so passing anything else would produce a
 *  workgroup size the shader does not have. */
export function createOITShaders(
  device: GPUDevice,
  sizes: OITWorkgroupSizes
): WebGPUOITPipelines {
  const countModule = device.createShaderModule({
    label: "asygl-oit-count",
    code: buildCountModuleText(sizes),
  });
  const sumModule = device.createShaderModule({
    label: "asygl-oit-sum",
    code: buildSumModuleText(sizes),
  });

  const countBindGroupLayout = createOITCountBindGroupLayout(device);
  const computeBindGroupLayout = createOITComputeBindGroupLayout(device);
  const countPipelineLayout = device.createPipelineLayout({
    label: "asygl-oit-count-pipeline-layout",
    bindGroupLayouts: [countBindGroupLayout],
  });
  const computePipelineLayout = device.createPipelineLayout({
    label: "asygl-oit-compute-pipeline-layout",
    bindGroupLayouts: [computeBindGroupLayout],
  });

  /**
   * The count pass: transparent batches only. Its one colour target is masked off on
   * both the pipeline and the pass, so this rasterizes without writing anything --
   * see {@link OIT_PASS_TARGET_FORMAT} for why a pass has to carry an attachment at
   * all, and why it can be neither smaller nor absent.
   *
   * There is no depth attachment and no depth state, which is what makes this pass
   * agree with the store pass by construction: every fragment the rasterizer produces
   * is counted, because nothing can test against or write a depth buffer that is not
   * there.
   *
   * Topology is fixed to `triangle-list`, matching the transparent program's fill
   * variant. That is the only shape the window can produce: core's
   * `drawTransparent()` returns before opening it in wireframe mode, and
   * `transparentData` is always a triangle batch -- so a line variant here would
   * be unreachable. `webgpu.ts` says so loudly instead if that ever changes,
   * because counting a different fragment set than the store pass will place is
   * exactly the case that produces wrong pixels without reporting anything.
   */
  const count = device.createRenderPipeline({
    label: "asygl-pipeline-oit-count",
    layout: countPipelineLayout,
    vertex: {
      module: countModule,
      entryPoint: "vertex_count",
      // Position+normal, the same slot-0 layout `drawBatch` uploads for a
      // triangle batch. The normal is read by nobody here; declaring the layout
      // rather than a narrower one keeps the two draws' vertex state identical.
      buffers: [POSITION_NORMAL_LAYOUT],
    },
    fragment: {
      module: countModule,
      entryPoint: "fragment_count",
      // Masked off on the pipeline and on the pass: this stage exists to run its
      // atomics, not to produce a colour.
      targets: [{ format: OIT_PASS_TARGET_FORMAT, writeMask: 0 }],
    },
    primitive: {
      topology: "triangle-list",
      cullMode: "none",
    },
    multisample: { count: 1 },
  });

  const compute = (entryPoint: string): GPUComputePipeline =>
    device.createComputePipeline({
      label: `asygl-pipeline-oit-${entryPoint}`,
      layout: computePipelineLayout,
      compute: { module: sumModule, entryPoint },
    });

  return {
    countModule,
    sumModule,
    countBindGroupLayout,
    computeBindGroupLayout,
    countPipelineLayout,
    computePipelineLayout,
    count,
    sum1: compute("sum1"),
    sum2: compute("sum2"),
    sum3: compute("sum3"),
  };
}

// ---------------------------------------------------------------------------
// The PSI store pipeline
// ---------------------------------------------------------------------------

/** What building the store pipeline needs beyond its own module. */
export interface OITStoreOptions {
  /** Compiled-in scene capacities, for the prelude this module's copy of the
   *  shading is generated with. Must be the frame's, not new ones. */
  nmaterials: number;
  nlights: number;
  /** The frame's own vertex module, reused rather than rebuilt: the store pass
   *  pushes the same geometry through the same transform as the surface draw it
   *  replays, so `vertex_transparent` is exactly right and a second copy of it
   *  could only drift. */
  vertexModule: GPUShaderModule;
  /** The buffer layouts that vertex stage declares -- the transparency-window
   *  variant's, i.e. {@link VERTEX_COLOR_BUFFERS}. */
  vertexBuffers: GPUVertexState["buffers"];
  /** Group 0 of the pipeline layout: the scene's own layout, unchanged. */
  sceneBindGroupLayout: GPUBindGroupLayout;
}

/** The store pass's module, layouts and pipeline.
 *
 *  Built lazily with the rest of the OIT set, for the same reason as the count
 *  pipeline: a scene with no transparency compiles none of it. */
export interface WebGPUOITStore {
  module: GPUShaderModule;
  /** Bind group 1 -- list offsets, fragment arrays and the params uniform. */
  storeBindGroupLayout: GPUBindGroupLayout;
  /** `[scene, PSI storage]`, so one draw can set both groups. */
  pipelineLayout: GPUPipelineLayout;
  pipeline: GPURenderPipeline;
}

/** Compile the store module and build its pipeline.
 *
 *  The fragment stage's one colour target is masked off, as it is on the count
 *  pipeline, and the pass carries no depth attachment -- so this pass writes no
 *  pixel and tests against nothing. That is deliberate rather than an omission: a
 *  fragment shader that writes a storage buffer cannot use early-Z anyway, so a
 *  depth test here would mask nothing while making this pass's fragment set depend
 *  on depth state the count pass does not have -- and the two seeing exactly the same
 *  fragments is what keeps `offset[]` from being decremented a different number of
 *  times than it was allocated. Occlusion culling belongs in blend. */
export function createOITStore(device: GPUDevice, opts: OITStoreOptions): WebGPUOITStore {
  const module = device.createShaderModule({
    label: "asygl-oit-store",
    code: buildOITStoreModuleText({ nmaterials: opts.nmaterials, nlights: opts.nlights }),
  });
  const storeBindGroupLayout = createOITStoreBindGroupLayout(device);
  const pipelineLayout = device.createPipelineLayout({
    label: "asygl-oit-store-pipeline-layout",
    bindGroupLayouts: [opts.sceneBindGroupLayout, storeBindGroupLayout],
  });

  const pipeline = device.createRenderPipeline({
    label: "asygl-oit-store",
    layout: pipelineLayout,
    vertex: {
      module: opts.vertexModule,
      // The transparency window is triangle-list by construction -- core's
      // `drawTransparent()` returns before opening it in wireframe mode -- and
      // the count pass says so loudly if that ever stops being true.
      entryPoint: "vertex_transparent",
      buffers: opts.vertexBuffers,
    },
    fragment: {
      module,
      entryPoint: "fragment_oit_store",
      // Masked off on the pipeline and on the pass, exactly as the count pipeline's
      // is: this stage stores into `fragment[]`/`depth[]`, not into a colour.
      targets: [{ format: OIT_PASS_TARGET_FORMAT, writeMask: 0 }],
    },
    // Same as the surface variants it replays: no culling, one sample.
    primitive: { topology: "triangle-list", cullMode: "none" },
    multisample: { count: 1 },
  });

  return { module, storeBindGroupLayout, pipelineLayout, pipeline };
}

// ---------------------------------------------------------------------------
// The blend pipelines
// ---------------------------------------------------------------------------

/** Bind group layout for the composite pass: the captured opaque base, the three
 *  PSI arrays, the params uniform and the background colour.
 *
 *  Own layout rather than a widening of the scene's, for the same reason as the
 *  store pass's: no opaque batch should bind buffers it cannot read.
 *
 *  `read-only-storage` on `offset[]`, plain `storage` on the other two -- blend
 *  reads the offsets and sorts the fragment lists in place, which is what the
 *  deep-stack branch of `blend.glsl` does and the only reason two of these are not
 *  read-only. */
export function createOITBlendBindGroupLayout(device: GPUDevice): GPUBindGroupLayout {
  const fragment = GPUShaderStage.FRAGMENT;
  return device.createBindGroupLayout({
    label: "asygl-oit-blend-bind-group-layout",
    entries: [
      // `textureLoad` only, so no sampler and no filtering feature. The capture
      // attachment has to carry TEXTURE_BINDING for this -- see `createCaptureView`.
      //
      // And the sample type has to say so as well: `"float"` is a *demand* that the
      // texture be filterable, which `rgba32float` is not unless the device happens to
      // have `float32-filterable`. Dawn rejects the binding outright otherwise -- "None
      // of the supported sample types (UnfilterableFloat) ... match the expected sample
      // types (Float)" -- which invalidates the composite and every frame with it.
      // Measured on Intel UHD 770; SwiftShader hides the difference because it advertises
      // that feature. `"unfilterable-float"` matches the format exactly, needs no
      // feature, and is still loadable -- verified to validate on a device that has the
      // feature as well, so one spelling covers both.
      {
        binding: 0,
        visibility: fragment,
        texture: { sampleType: "unfilterable-float", viewDimension: "2d" },
      },
      { binding: 1, visibility: fragment, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: fragment, buffer: { type: "storage" } },
      { binding: 3, visibility: fragment, buffer: { type: "storage" } },
      { binding: 4, visibility: fragment, buffer: { type: "uniform" } },
      { binding: 5, visibility: fragment, buffer: { type: "uniform" } },
    ],
  });
}

/** What building the blend pipelines needs beyond their own modules. */
export interface OITBlendOptions {
  /** The configured canvas format: the composite writes the surface directly. */
  surfaceFormat: GPUTextureFormat;
}

/** The two blend pipelines and their shared layout.
 *
 *  Both are built together rather than compiled on demand: switching is a runtime
 *  choice from the previous frame's feedback, and compiling lazily would mean a
 *  frame that crossed the threshold skipped compositing entirely. */
export interface WebGPUOITBlend {
  moduleSmall: GPUShaderModule;
  moduleBig: GPUShaderModule;
  bindGroupLayout: GPUBindGroupLayout;
  pipelineLayout: GPUPipelineLayout;
  /** `ARRAYSIZE` = {@link BLEND_SMALL_SIZE}. */
  small: GPURenderPipeline;
  /** `ARRAYSIZE` = {@link BLEND_BIG_SIZE}. */
  big: GPURenderPipeline;
}

/** Compile both ARRAYSIZE variants and build their pipelines.
 *
 *  One bind group, one colour target and **no blending state**: the composite
 *  computes the pixel's final colour in the shader -- `mix` per fragment, back to
 *  front -- so hardware blending would blend the composite with itself. The pass
 *  it draws into has the surface as its only attachment and loads it, which is what
 *  makes a discarded pixel (no list at all) keep the opaque pass's work; that also
 *  fixes the target count at one, unlike the opaque pass's two.
 *
 *  No depth state either: 6 -- "the blend pass needs no depth attachment; `cap.a`
 *  carries the opaque depth", and both C++ backends run it with depth testing
 *  disabled (glrender.cc:1435-1460). */
export function createOITBlend(device: GPUDevice, opts: OITBlendOptions): WebGPUOITBlend {
  const module = (label: string, arraySize: number): GPUShaderModule =>
    device.createShaderModule({ label, code: buildBlendModuleText(arraySize) });

  const moduleSmall = module("asygl-oit-blend-small", BLEND_SMALL_SIZE);
  const moduleBig = module("asygl-oit-blend-big", BLEND_BIG_SIZE);

  const bindGroupLayout = createOITBlendBindGroupLayout(device);
  const pipelineLayout = device.createPipelineLayout({
    label: "asygl-oit-blend-pipeline-layout",
    bindGroupLayouts: [bindGroupLayout],
  });

  const variant = (label: string, shaderModule: GPUShaderModule): GPURenderPipeline =>
    device.createRenderPipeline({
      label,
      layout: pipelineLayout,
      vertex: { module: shaderModule, entryPoint: "vertex_blend" },
      fragment: {
        module: shaderModule,
        entryPoint: "fragment_blend",
        // No `blend`: see above. The write mask stays default -- every channel of a
        // composited pixel is the composite's answer.
        targets: [{ format: opts.surfaceFormat }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      multisample: { count: 1 },
    });

  return {
    moduleSmall,
    moduleBig,
    bindGroupLayout,
    pipelineLayout,
    small: variant("asygl-oit-blend-small", moduleSmall),
    big: variant("asygl-oit-blend-big", moduleBig),
  };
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
 *  A `GPURenderPipeline` freezes its primitive topology, and neither that nor
 *  anything else about it can be changed per draw -- so every (program, topology)
 *  combination a batch can legitimately ask for needs a pipeline of its own. All
 *  of them write depth and belong to the opaque pass: nothing is drawn inside the
 *  transparency window, so no variant has to suppress its writes. */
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
  | "transparent-line";

export interface WebGPUPipelines {
  vertexModule: GPUShaderModule;
  fragmentModule: GPUShaderModule;
  bindGroupLayout: GPUBindGroupLayout;
  pipelineLayout: GPUPipelineLayout;
  /** Every pipeline the draw path can select. `draw.ts` resolves a batch to a
   *  `DrawPipelineKey` and looks it up here; this is the only accessor it
   *  needs. */
  variants: Map<DrawPipelineKey, GPURenderPipeline>;
  // Named accessors, as aliases into `variants` so the programs stay reachable
  // by name. Each is the fill-mode pipeline for its program.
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
  /** Whether the frame's opaque pass carries the opaque base -- the second colour
   *  attachment `compositeDeferred` samples. A scene with nothing to composite has no
   *  use for it, and it is a canvas-sized `rgba32float`, so such a frame builds its
   *  pipelines without it instead of allocating one and ignoring it: see capture.wgsl's
   *  second section for the entry points that go with it. */
  capture: boolean;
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

/** `DEPTH_TEST` with writes enabled. Every pipeline here belongs to the opaque pass,
 *  which owns the frame's only depth attachment; nothing is drawn inside the
 *  transparency window any more, so no variant has to suppress its writes. */
function depthStencil(depthFormat: GPUTextureFormat): GPUDepthStencilState {
  return { format: depthFormat, depthWriteEnabled: true, depthCompare: "less" };
}

/**
 * Compile the two shader modules and build the render pipelines.
 *
 * One per program would not be enough, because a `GPURenderPipeline` freezes its
 * topology and neither it nor anything else about a pipeline can be varied per
 * draw:
 *
 *   * `mode == "wireframe"` is a line list, not a triangle list;
 *   * `DrawKind.points` rasterizes as camera-facing quads, which needs the
 *     instance-step vertex layouts.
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

  /** The second colour attachment of the opaque pass: the opaque-capture
   *  texture, which the opaque pass captures into so that a later pass has an
   *  opaque base to composite over.
   *
   *  Every pipeline in this pass declares it and writes it: they all name
   *  capture.wgsl's entry points, which output `@location(1)`. Nothing is drawn
   *  inside the transparency window any more, so no variant leaves this one masked
   *  off -- which is the shape it used to have to offer, since a pipeline that
   *  declared fewer targets than the pass has attachments is rejected outright.
   *
   *  No `blend`, deliberately: Vulkan requires
   *  `blendEnable = VK_FALSE` for an attachment without
   *  `COLOR_ATTACHMENT_BLEND_BIT`, which RGBA32F generally lacks, and leaving
   *  this undefined disables blending for the target.
   *
   *  The format is {@link CAPTURE_FORMAT} and not `rgba16float` because alpha
   *  carries the depth sentinel, so a quantised capture would mis-cull fragments
   *  within ~5e-4 of an opaque surface. */
  const captureWriteTarget: GPUColorTargetState = { format: CAPTURE_FORMAT };

  /** The entry points this frame's pipelines name. The `_capture` pair writes the
   *  opaque base as well as the surface; without the attachment there is nothing for
   *  them to write, so the same two shaders answer with location 0 alone. */
  const litEntry = opts.capture ? "fragment_lit_capture" : "fragment_lit";
  const pointsEntry = opts.capture ? "fragment_points_capture" : "fragment_points";

  /** Both colour targets, in attachment order -- the shape of the opaque pass's
   *  `colorAttachments` (see `WebGPUEngine.surfacePassDescriptor`). Every variant
   *  built here belongs to that pass, so a pass and its pipelines have to agree on
   *  how many attachments there are: a frame with nothing to composite carries one.
   *  The passes after it (count, compute, store, composite) build their own pipelines
   *  with their own target lists -- the count and store passes have no colour
   *  attachment at all -- so "two targets" is a property of this pass, not of the
   *  engine. */
  const opaqueTargets: GPUColorTargetState[] = opts.capture
    ? [target, captureWriteTarget]
    : [target];

  /** Pixel markers do not blend. GL and Vulkan draw them opaque -- transparency is
   *  implemented for materials there, and markers are not among them -- so blending
   *  here would make one scene look different depending on which engine rendered
   *  it. When markers become translucent everywhere, this goes away with the rest
   *  of the distinction. */
  const pixelTargets: GPUColorTargetState[] = opts.capture
    ? [{ format: opts.surfaceFormat }, captureWriteTarget]
    : [{ format: opts.surfaceFormat }];

  /** One pipeline's per-variant state.
   *
   *  An object rather than a positional list because two fields are optional and a
   *  bare `..., false` at a call site is a quiet way to build the wrong variant. */
  interface Variant {
    key: DrawPipelineKey;
    vertexEntryPoint: string;
    fragmentEntryPoint: string;
    /** Attribute groups the entry point reads, in buffer-slot order. */
    buffers: GPUVertexState["buffers"];
    topology?: GPUPrimitiveTopology;
    /** The colour targets, for the one variant that does not use the frame's
     *  usual pair. */
    targets?: GPUColorTargetState[];
  }

  const variants = new Map<DrawPipelineKey, GPURenderPipeline>();
  const make = (v: Variant): GPURenderPipeline => {
    const pipeline = device.createRenderPipeline({
      label: `asygl-${v.key}`,
      layout: pipelineLayout,
      vertex: {
        module: vertexModule,
        entryPoint: v.vertexEntryPoint,
        buffers: v.buffers,
      },
      fragment: {
        module: fragmentModule,
        entryPoint: v.fragmentEntryPoint,
        // As many as the pass has attachments -- one fewer when this frame has no
        // opaque base to capture into.
        targets: v.targets ?? opaqueTargets,
      },
      // No culling, so the fragment stage's own facing test is what flips normals
      // on back faces (see fragment.wgsl's header).
      primitive: {
        topology: v.topology ?? "triangle-list",
        cullMode: "none",
      },
      depthStencil: depthStencil(opts.depthFormat),
      multisample: { count: 1 },
    });
    variants.set(v.key, pipeline);
    return pipeline;
  };

  /** Build one variant of a lit program. Its fragment stage is the capture entry
   *  point when this frame has an opaque base to write, and the same shader without
   *  that output when it has none. */
  const program = (
    key: DrawPipelineKey,
    vertexEntryPoint: string,
    buffers: GPUVertexState["buffers"],
    options: { topology?: GPUPrimitiveTopology } = {}
  ): GPURenderPipeline =>
    make({
      key,
      vertexEntryPoint,
      fragmentEntryPoint: litEntry,
      buffers,
      ...options,
    });

  // Points: the GLSL `pixel` variant drew gl.POINTS with `gl_PointSize`.
  // WebGPU has no point sprites, so this rasterizes camera-facing quads:
  // `vertex_points` derives the corner from `@builtin(vertex_index)` and the
  // point buffers are instance-step, drawn as `pass.draw(6, nPoints)`. The
  // topology stays `triangle-list` -- a quad is two triangles.
  //
  // Points are opaque geometry as far as the capture is concerned:
  // they take no PSI path, but a pixel covered only by a point still has to record
  // what is behind it. Hence `fragment_points_capture`, not `fragment_points`.
  const pixel = make({
    key: "pixel",
    vertexEntryPoint: "vertex_points",
    fragmentEntryPoint: pointsEntry,
    buffers: [POSITION_WIDTH_INSTANCE_LAYOUT, MATERIAL_INDEX_INSTANCE_LAYOUT],
    targets: pixelTargets,
  });

  // The three lit programs. Each needs a fill (triangle list) and a wireframe
  // (line list) variant, and every one of them captures: all of these belong to the
  // frame's opaque pass.
  const materialBuffers: GPUVertexState["buffers"] = [
    POSITION_NORMAL_LAYOUT,
    MATERIAL_INDEX_LAYOUT,
  ];

  const material = program("material-fill", "vertex_material", materialBuffers);
  program("material-line", "vertex_material", materialBuffers, { topology: "line-list" });

  const color = program("color-fill", "vertex_color", VERTEX_COLOR_BUFFERS);
  program("color-line", "vertex_color", VERTEX_COLOR_BUFFERS, { topology: "line-list" });

  const transparent = program("transparent-fill", "vertex_transparent", VERTEX_COLOR_BUFFERS);
  program("transparent-line", "vertex_transparent", VERTEX_COLOR_BUFFERS, {
    topology: "line-list",
  });

  return {
    vertexModule,
    fragmentModule,
    bindGroupLayout,
    pipelineLayout,
    variants,
    // Aliases to the fill-mode pipeline of each program -- the
    // one per program, reachable by name.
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
 * overflows `maxMaterials` is flushed by core, and lights beyond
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
