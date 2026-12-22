// AsyGL -- WebGPU engine: per-batch GPU buffers and the draw path
//
// The WebGPU counterpart of `engine/webgl/draw.ts`. It is deliberately shaped
// like that file -- same sections, same dirty-flag semantics, same program
// selection -- so the two engines can be audited against each other.
//
// Three things differ, and each is a recorded deviation rather than an
// oversight:
//
//   * Material indices upload as `Int32Array`, not WebGL's `Int16Array`.
//     WebGPU requires a vertex buffer's `arrayStride` to be a multiple of 4,
//     so a 2-byte stride is not legal here (see the DEVIATION note in
//     shaders.ts). The values are identical; only the storage width differs.
//   * `DrawKind.points` rasterizes as camera-facing quads, drawn non-indexed
//     and instanced (`pass.draw(6, nPoints)`), because WebGPU has no point
//     sprites. The corner comes from `@builtin(vertex_index)` in vertex.wgsl;
//     the point buffers are instance-step so the attributes still advance once
//     per point.
//   * Wireframe renders unlit by forcing `nlights = 0`, which here means
//     rewriting the camera buffer's flag bytes -- there are no per-program
//     uniforms to set.
//
// ---------------------------------------------------------------------------
// Vertex buffer layout
// ---------------------------------------------------------------------------
//
// One buffer per attribute group, mirroring core's own arrays and the WebGL
// four-buffer map -- *not* one interleaved buffer. Interleaving is closer to
// what a WGSL vertex layout wants, but it would have meant re-deriving every
// offset and re-uploading a merged array per batch; the four-buffer map keeps
// the two engines line-for-line comparable.
//
//   slot 0  position+normal (stride 24), or position+width (stride 16) points
//   slot 1  material index   (stride 4, sint32)
//   slot 2  vertex color     (stride 16, color/transparent only)
//   --     index buffer      (uint32, non-points only)
//
// The layouts themselves live in shaders.ts and are bound by the pipelines
// built there; this module never restates a stride or a shader location.

import type { BatchData, DrawKind, DrawMode, LightData } from "../renderer";
import type { DrawPipelineKey, WebGPUPipelines } from "./shaders";
import { CAMERA_FLAGS_OFFSET, CAMERA_FLAGS_SIZE, MAX_LIGHTS, packScene } from "./shaders";

// ---------------------------------------------------------------------------
// Buffer bookkeeping
// ---------------------------------------------------------------------------

/** GPU-side buffers for one core batch (engine-internal; the CPU
 *  `vertexBuffer` in core/geometry.ts stays free of GPU handles).
 *
 *  `null` means "not created yet" -- the WebGPU analogue of WebGL's buffer ID
 *  0. Points never get an index buffer: the quad path is non-indexed. */
export interface BatchBuffers {
  vertices: GPUBuffer | null;
  /** The material *index* buffer (Int32, one per vertex) -- not the material
   *  payload. Named `materials` by the legacy WebGL code; kept for parity. */
  materials: GPUBuffer | null;
  colors: GPUBuffer | null;
  indices: GPUBuffer | null;
  /**
   * This batch's own scene buffer (material payload + lights).
   *
   * Per-batch, not shared. `queue.writeBuffer` is applied at `submit()` time,
   * after every draw in the frame has been recorded, so a single shared buffer
   * can only ever hold the *last* batch's materials -- every draw would then
   * read them. Each batch needs its own buffer so its materials are the ones
   * visible when its own draw runs.
   */
  scene: GPUBuffer | null;
}

export function newBatchBuffers(): BatchBuffers {
  return { vertices: null, materials: null, colors: null, indices: null, scene: null };
}

/** Map from a core batch object to its GPU-side bookkeeping, mirroring the
 *  WebGL `BatchBufferMap`. */
export type BatchBufferMap = Map<BatchData, BatchBuffers>;

// ---------------------------------------------------------------------------
// State the draw path needs
// ---------------------------------------------------------------------------

/** The slice of scene state `drawBatch` needs. The WebGL analogue is
 *  `DrawSceneState` in engine/webgl/draw.ts minus the matrices: those ride in
 *  the camera uniform buffer, written once per frame by `setCamera`, so no
 *  batch re-sends them. */
export interface DrawSceneState {
  /** Active light count as of the last `setScene`. */
  nlights: number;
  ibl: boolean;
  orthographic: boolean;
}

/** Everything `drawBatch` touches. Grouped into one object rather than passed
 *  positionally: the WebGPU draw path needs five GPU handles plus the pass,
 *  and a named bundle keeps both the signature and the call site readable. */
export interface DrawTarget {
  device: GPUDevice;
  pipelines: WebGPUPipelines;
  cameraBuffer: GPUBuffer;
  /** The scene lights, packed into every batch's scene buffer. Lights do not
   *  vary per batch; materials do, which is why the buffer is per-batch. */
  lights: LightData[];
  /** The compiled-in material cap the scene buffers are sized for. */
  maxMaterials: number;
  /** Per-batch GPU buffers, owned by the engine and reused across frames. */
  buffers: BatchBufferMap;
  scene: DrawSceneState;
}

/** One draw, remembered as GPU handles so it can be issued again after core has
 *  cleared the CPU arrays that produced it.
 *
 *  Deliberately not a `BatchData`: core empties each batch right after
 *  `drawBatch` (core/batch.ts), and both the pass that stores fragments and -- on
 *  a two-phase frame -- the opaque base run after that. */
export interface RecordedDraw {
  /** The program `kind`/`mode`/`type` resolved to, as a key for validation and
   *  diagnostics and as the object the surface pass draws it with. The OIT passes
   *  substitute their own. */
  key: DrawPipelineKey;
  pipeline: GPURenderPipeline;
  /** This batch's scene buffer, so group 0 can be rebuilt; groups are cached per
   *  buffer, so the replay path is a map lookup. */
  scene: GPUBuffer;
  vertices: GPUBuffer | null;
  materials: GPUBuffer | null;
  colors: GPUBuffer | null;
  /** Null for points, which rasterize non-indexed. */
  indices: GPUBuffer | null;
  /** Instances for points, index count otherwise -- exactly what `drawBatch`
   *  hands to `draw` or `drawIndexed`. */
  count: number;
  points: boolean;
}

/** One extra bind group, and which slot it goes in. */
export interface ExtraBindGroup {
  group: number;
  bindGroup: GPUBindGroup;
}

// ---------------------------------------------------------------------------
// Pipeline selection
// ---------------------------------------------------------------------------

/**
 * Resolve a batch to the pipeline variant that draws it. Pure, so the whole
 * mapping is unit-testable without a device.
 *
 * Program selection is by `kind`, exactly as in engine/webgl/draw.ts: points
 * -> pixel, lines/material -> material, colored -> color,
 * triangles/transparent -> transparent. Topology then picks the variant.
 *
 * `mode == "wireframe"` is a line list, and so is a batch whose own `type` is
 * `"lines"` -- core's BezierCurve batch, which WebGL also draws with
 * `gl.LINES` in fill mode (`GLPrimitive[batch.type]`). Points are the
 * exception: they always rasterize as quads, so they never take a line
 * variant.
 *
 * Nothing here depends on the transparency window: a draw inside it is counted
 * and stored by pipelines of their own rather than drawn, so the window changes
 * which pass a batch belongs to, not which program it uses.
 */
export function resolvePipelineKey(
  kind: DrawKind,
  mode: DrawMode,
  batchType: BatchData["type"]
): DrawPipelineKey {
  if (kind === "points") return "pixel";
  const wire = mode === "wireframe" || batchType === "lines";
  switch (kind) {
    case "lines":
    case "material":
      return wire ? "material-line" : "material-fill";
    case "colored":
      return wire ? "color-line" : "color-fill";
    default:
      // triangles / transparent
      return wire ? "transparent-line" : "transparent-fill";
  }
}

/** Do the color/transparent programs read the vertex color attribute?
 *  Mirrors WebGL's `shader == colorShader || shader == transparentShader`
 *  (note the triangles batch is drawn with the transparent program). */
function readsColor(key: DrawPipelineKey): boolean {
  return key.startsWith("color-") || key.startsWith("transparent-");
}

// ---------------------------------------------------------------------------
// Per-batch uniform override
// ---------------------------------------------------------------------------

/**
 * Rewrite the camera buffer's three flag bytes for this batch.
 *
 * `setScene` writes them from the *scene*, but wireframe has to render unlit
 * per *batch* -- the WebGL layer does the same thing with
 * `gl.uniform1i(nlightsUniform, mode == "wireframe" ? 0 : scene.nlights)`.
 * There are no per-program uniforms here, so the override is a 12-byte write
 * into the camera uniform buffer instead.
 *
 * All three flags are rewritten rather than just `nlights`, which keeps the
 * write idempotent with what `setScene` put there and makes `drawBatch`
 * self-sufficient for a frame whose `setScene` has not run yet.
 */
function writeSceneFlags(target: DrawTarget, mode: DrawMode): void {
  const flags = new Uint32Array(CAMERA_FLAGS_SIZE / 4);
  flags[0] = (mode === "wireframe" ? 0 : target.scene.nlights) >>> 0;
  flags[1] = target.scene.ibl ? 1 : 0;
  flags[2] = target.scene.orthographic ? 1 : 0;
  target.device.queue.writeBuffer(
    target.cameraBuffer,
    CAMERA_FLAGS_OFFSET,
    flags.buffer,
    0,
    CAMERA_FLAGS_SIZE
  );
}

// ---------------------------------------------------------------------------
// Buffer upload
// ---------------------------------------------------------------------------

/**
 * Create-or-refresh one GPU buffer -- the WebGPU analogue of `registerBuffer`
 * in engine/webgl/draw.ts.
 *
 * `copy` is the dirty flag: a freshly created buffer always needs filling, an
 * existing one only when the CPU data may have changed. `COPY_DST` is added to
 * the usage on creation because `queue.writeBuffer` is the only way to fill a
 * buffer synchronously; a mapped buffer would need `mapAsync`, and
 * `Renderer.drawBatch` cannot await.
 */
function uploadBuffer(
  device: GPUDevice,
  label: string,
  usage: number,
  existing: GPUBuffer | null,
  data: ArrayBufferView,
  copy: boolean
): GPUBuffer | null {
  // An empty array means "nothing to upload" -- the same guard as WebGL's
  // `if (buffervector.length > 0)`, which keeps whatever is already bound.
  if (data.byteLength === 0) return existing;

  let buffer = existing;
  // A GPUBuffer's size is fixed at creation, so a batch that grew since its
  // last upload needs a new buffer rather than a write running off the end.
  // Core remeshes in place, so this is a real case, not a theoretical one.
  if (!buffer || buffer.size < data.byteLength) {
    buffer?.destroy();
    buffer = device.createBuffer({
      label,
      // Every payload here is a Float32Array/Int32Array/Uint32Array, so
      // byteLength is already a multiple of the 4 WebGPU requires.
      size: data.byteLength,
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    copy = true;
  }
  if (copy) device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

/** Build the index typed array for a batch.
 *
 * WebGPU index buffers are uint32 (`capabilities.indexType` is always
 * `"uint32"`), so unlike the WebGL layer there is no uint16 path to choose
 * between -- the `indexType` parameter is gone rather than ignored. */
export function buildIndexArray(indices: number[]): Uint32Array {
  return new Uint32Array(indices);
}

// ---------------------------------------------------------------------------
// drawBatch
// ---------------------------------------------------------------------------

/**
 * Upload one core batch and describe the draw it would issue: early return on an
 * empty batch, program selection, the per-batch uniform override, dirty-driven
 * upload -- everything in engine/webgl/draw.ts up to the draw call.
 *
 * It draws nothing. The returned {@link RecordedDraw} is issued later by
 * {@link replayDraw}, into whichever pass this frame's geometry belongs to: the
 * surface for an opaque frame, the count and store passes for a transparent one.
 * Deferring the draw is what lets a transparent frame be counted in one
 * submission and drawn in another, and core empties each batch right after this
 * returns, so nothing here may hold on to its CPU arrays.
 *
 * The index typed array is uint32 and the primitive comes from `kind`/`mode`
 * exactly as the WebGL one does; the two places they genuinely diverge are the
 * material index width and the points path, both documented at the top of this
 * file.
 */
export function uploadBatch(
  target: DrawTarget,
  batch: BatchData,
  kind: DrawKind,
  mode: DrawMode
): RecordedDraw | null {
  // Nothing to draw. Same guard, same position, as the WebGL drawBatch.
  if (batch.indices.length == 0) return null;

  const key = resolvePipelineKey(kind, mode, batch.type);
  const pipeline = target.pipelines.variants.get(key);
  // Every variant is built by createShaders, so this can only mean the two files
  // disagree about a key. Fail loudly: silently dropping geometry is
  // the "stale geometry, not an error" failure mode this warns about.
  if (!pipeline) throw new Error(`AsyGL: no pipeline for draw key '${key}'`);

  const points = kind === "points";
  const colored = readsColor(key);

  // Wireframe renders unlit; see writeSceneFlags.
  writeSceneFlags(target, mode);

  let b = target.buffers.get(batch);
  if (!b) target.buffers.set(batch, (b = newBatchBuffers()));

  // Dirty-driven upload (WebGL: `copy = data.partial || !data.rendered`; core
  // folds a remesh into `rendered` before drawing). Getting this wrong shows
  // up as stale geometry after a remesh, not as an error.
  const copy = batch.partial || !batch.rendered;

  // Slot 0: position+normal (stride 24), or position+width (stride 16) for
  // points. Core already stores whichever layout the batch's kind implies, so
  // this is a straight copy -- no repacking.
  b.vertices = uploadBuffer(
    target.device,
    "asygl-batch-vertices",
    GPUBufferUsage.VERTEX,
    b.vertices,
    new Float32Array(batch.vertices),
    copy
  );

  // Slot 1: material index. DEVIATION from WebGL's Int16Array -- see the
  // header. `arrayStride` must be a multiple of 4, so this is one sint32 per
  // vertex rather than one int16.
  b.materials = uploadBuffer(
    target.device,
    "asygl-batch-materials",
    GPUBufferUsage.VERTEX,
    b.materials,
    new Int32Array(batch.materialIndices),
    copy
  );

  // Slot 2: vertex colors, only for the programs that read them -- the same
  // condition as WebGL's color/transparent shader check.
  if (colored) {
    b.colors = uploadBuffer(
      target.device,
      "asygl-batch-colors",
      GPUBufferUsage.VERTEX,
      b.colors,
      new Float32Array(batch.colors),
      copy
    );
  }

  // The material payload, in this batch's *own* scene buffer.
  //
  // Always rewritten (not gated on `copy`): materials can change between frames
  // without the geometry being dirty, and a stale payload is exactly the bug
  // this replaces. The buffer is small (maxMaterials*64 + MAX_LIGHTS*32 bytes)
  // and per-batch, so there is nothing to share.
  //
  // It must be per-batch. `queue.writeBuffer` is applied at `submit()` time,
  // after every draw in the frame has been recorded, so one shared buffer would
  // hold only the last batch's materials and every draw would read them.
  b.scene = uploadBuffer(
    target.device,
    "asygl-batch-scene",
    GPUBufferUsage.STORAGE,
    b.scene,
    new Float32Array(packScene(batch.materials, target.lights, target.maxMaterials, MAX_LIGHTS)),
    true
  );

  const count = batch.indices.length;
  if (!points) {
    b.indices = uploadBuffer(
      target.device,
      "asygl-batch-indices",
      GPUBufferUsage.INDEX,
      b.indices,
      buildIndexArray(batch.indices),
      copy
    );
  }
  // Points are the exception: core emits exactly one index per point
  // (`Pixel.process` pushes `vertex0(...)` and its index together), so
  // `count` *is* the point count -- the same number WebGL hands to
  // `drawElements(gl.POINTS, ...)` -- and no index buffer is created for them.

  // Only after a successful upload, exactly as in WebGL.
  batch.rendered = true;

  return {
    key,
    pipeline,
    scene: b.scene as GPUBuffer,
    vertices: b.vertices,
    materials: b.materials,
    colors: colored ? b.colors : null,
    indices: points ? null : b.indices,
    count,
    points,
  };
}

/**
 * Issue a recorded draw into `pass`, with the pipeline and bind groups the caller
 * wants rather than the ones it was uploaded for.
 *
 * The surface pass replays with each record's own pipeline and the batch's scene
 * group; the OIT passes substitute their own -- the count pass binds one group of
 * its own (camera, counters, params) instead of the scene's, and the store pass
 * keeps group 0 and adds group 1 for the PSI lists. Everything else, the buffers,
 * the vertex state and the draw call, is the record's, which is why a replay never
 * has to be re-derived from a core batch that core has since cleared.
 */
export function replayDraw(
  pass: GPURenderPassEncoder,
  draw: RecordedDraw,
  pipeline: GPURenderPipeline,
  group0: GPUBindGroup,
  extraBindGroups?: readonly ExtraBindGroup[]
): void {
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group0);
  // Passes with a wider layout set their remaining groups here.
  for (const extra of extraBindGroups ?? []) {
    pass.setBindGroup(extra.group, extra.bindGroup);
  }
  // Bound unconditionally, like WebGL's vertexAttribPointer calls: slots 0 and 1
  // always, slot 2 for the programs that read a vertex color. A null buffer is
  // legal WebGPU and unbinds the slot.
  pass.setVertexBuffer(0, draw.vertices);
  pass.setVertexBuffer(1, draw.materials);
  if (readsColor(draw.key)) pass.setVertexBuffer(2, draw.colors);
  if (draw.points) {
    pass.draw(6, draw.count);
    return;
  }
  // Non-points always carry an index buffer: `uploadBuffer` only returns null
  // for empty data, and the empty case returned before anything was recorded.
  pass.setIndexBuffer(draw.indices as GPUBuffer, "uint32");
  pass.drawIndexed(draw.count, 1);
}

/**
 * Destroy every GPU buffer this engine owns for the given batches.
 *
 * Called from `WebGPUEngine.dispose()`: the per-batch buffers outlive a frame
 * by design -- that is what makes the dirty flag meaningful -- so nothing else
 * releases them.
 */
export function releaseBatchBuffers(buffers: BatchBufferMap): void {
  for (const b of buffers.values()) {
    b.vertices?.destroy();
    b.materials?.destroy();
    b.colors?.destroy();
    b.indices?.destroy();
    b.scene?.destroy();
  }
  buffers.clear();
}
