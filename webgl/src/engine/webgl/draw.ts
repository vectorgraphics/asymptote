
// AsyGL -- WebGL engine: buffer/draw management
//
// Owns the attribute-location constants, the GPU buffer-ID bookkeeping
// (per-batch vertex/material/color/index buffers), the Material/Light uniform
// uploads, and the `drawBatch` implementation (program selection, uniforms,
// dirty-driven buffer uploads, index upload, drawElements).

import type { BatchData, DrawKind, DrawMode, LightData, MaterialData } from "../renderer";
import type { ProgramRecord } from "./shaders";

// Fixed attribute locations (bound in initShader; the legacy code used these
// constants for both binding and pointer setup).
export const positionAttribute = 0;
export const normalAttribute = 1;
export const materialAttribute = 2;
export const colorAttribute = 3;
export const widthAttribute = 4;

/** GPU-side buffer IDs for one core batch (engine-internal; the CPU
 *  vertexBuffer in core/geometry.ts no longer stores buffer numbers). */
export interface BatchBuffers {
  vertices: number;
  materials: number;
  colors: number;
  indices: number;
}

export function newBatchBuffers(): BatchBuffers {
  return { vertices: 0, materials: 0, colors: 0, indices: 0 };
}

/** Map from a core batch object to its GPU-side bookkeeping. */
export type BatchBufferMap = Map<BatchData, BatchBuffers>;

// ---------------------------------------------------------------------------
// Material / Light uniform upload (replaced the Material.setUniform /
// Light.setUniform methods that closed over the shared `gl`).
// ---------------------------------------------------------------------------
export function uploadMaterial(gl, program: any, i: number, m: MaterialData) {
  let getLoc = (param) => gl.getUniformLocation(program, "Materials[" + i + "]." + param);

  gl.uniform4fv(getLoc("diffuse"), new Float32Array(m.diffuse));
  gl.uniform4fv(getLoc("emissive"), new Float32Array(m.emissive));
  gl.uniform4fv(getLoc("specular"), new Float32Array(m.specular));

  gl.uniform4f(getLoc("parameters"), m.shininess, m.metallic, m.fresnel0, m.lightOn);
}

export function uploadLight(gl, program: any, i: number, l: LightData) {
  const getLoc = (param) => gl.getUniformLocation(program, "Lights[" + i + "]." + param);

  gl.uniform3fv(getLoc("direction"), new Float32Array(l.direction));
  gl.uniform3fv(getLoc("color"), new Float32Array(l.color));
}

// ---------------------------------------------------------------------------
// Buffer upload
// ---------------------------------------------------------------------------
function registerBuffer(
  gl,
  buffervector,
  bufferIndex: number,
  copy: boolean,
  type = gl.ARRAY_BUFFER
): number {
  if (buffervector.length > 0) {
    if (bufferIndex == 0) {
      bufferIndex = gl.createBuffer();
      copy = true;
    }
    gl.bindBuffer(type, bufferIndex);
    if (copy) gl.bufferData(type, buffervector, gl.STATIC_DRAW);
  }
  return bufferIndex;
}

// ---------------------------------------------------------------------------
// Index typed-array builder
// ---------------------------------------------------------------------------
/** Build the index typed array for a batch from the engine's `indexType`
 *  capability (was the inline `indexExt ? Uint32 : Uint16`). Kept as a pure
 *  function so the capability-driven choice is unit-testable. */
export function buildIndexArray(
  indices: number[],
  indexType: "uint16" | "uint32"
): Uint16Array | Uint32Array {
  return indexType === "uint32" ? new Uint32Array(indices) : new Uint16Array(indices);
}

// ---------------------------------------------------------------------------
// drawBatch
// ---------------------------------------------------------------------------
export interface DrawSceneState {
  lights: LightData[];
  nlights: number; // Lights.length at setScene time
  ibl: boolean;
  orthographic: boolean;
  projViewMat: any;
  viewMat: any;
  normMat: any;
}

const GLPrimitive = { points: 0, lines: 1, triangles: 4 }; // gl.POINTS/LINES/TRIANGLES

/**
 * Draw one core batch with the engine's program for `kind`:
 *   points -> pixel, lines/material -> material, colored -> color,
 *   triangles/transparent -> transparent.
 * The index typed array type comes from `indexType` (was `indexExt ? Uint32 :
 * Uint16`), and the GL primitive comes from `kind`/`mode` (was
 * `wireframe ? gl.LINES : data.type`, with points always gl.POINTS).
 */
export function drawBatch(
  gl,
  shaders: Record<"pixel" | "material" | "color" | "transparent", ProgramRecord>,
  buffers: BatchBufferMap,
  batch: BatchData,
  kind: DrawKind,
  mode: DrawMode,
  indexType: "uint16" | "uint32",
  scene: DrawSceneState,
  ibl: { refl: any; diffuse: any; brdf: any } | null
) {
  if (batch.indices.length == 0) return;

  let normal = kind != "points";
  let shader: ProgramRecord;
  switch (kind) {
    case "points":
      shader = shaders.pixel;
      break;
    case "lines":
    case "material":
      shader = shaders.material;
      break;
    case "colored":
      shader = shaders.color;
      break;
    case "triangles":
    case "transparent":
      shader = shaders.transparent;
      break;
  }

  setBatchUniforms(gl, shader, batch, kind, mode, normal, scene);

  if (ibl != null) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, ibl.brdf);
    gl.uniform1i(shader.reflBRDFSamplerUniform, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, ibl.diffuse);
    gl.uniform1i(shader.diffuseSamplerUniform, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, ibl.refl);
    gl.uniform1i(shader.reflImgSamplerUniform, 2);
  }

  let b = buffers.get(batch);
  if (!b) buffers.set(batch, (b = newBatchBuffers()));

  // Dirty-driven upload (was `copy = remesh || data.partial || !data.rendered`;
  // core folds remesh into `rendered` before drawing).
  let copy = batch.partial || !batch.rendered;

  b.vertices = registerBuffer(gl, new Float32Array(batch.vertices), b.vertices, copy);
  gl.vertexAttribPointer(positionAttribute, 3, gl.FLOAT, false, normal ? 24 : 16, 0);
  if (normal) {
    if (scene.lights.length > 0) gl.vertexAttribPointer(normalAttribute, 3, gl.FLOAT, false, 24, 12);
  } else gl.vertexAttribPointer(widthAttribute, 1, gl.FLOAT, false, 16, 12);

  b.materials = registerBuffer(
    gl,
    new Int16Array(batch.materialIndices),
    b.materials,
    copy
  );
  gl.vertexAttribPointer(materialAttribute, 1, gl.SHORT, false, 2, 0);

  // Vertex colors are read whenever the color-aware programs run (the legacy
  // condition was `shader == colorShader || shader == transparentShader`;
  // note the triangles batch is drawn with the transparent program).
  if (shader === shaders.color || shader === shaders.transparent) {
    b.colors = registerBuffer(gl, new Float32Array(batch.colors), b.colors, copy);
    gl.vertexAttribPointer(colorAttribute, 4, gl.FLOAT, true, 0, 0);
  }

  b.indices = registerBuffer(gl, buildIndexArray(batch.indices, indexType), b.indices, copy, gl.ELEMENT_ARRAY_BUFFER);
  batch.rendered = true;

  let primitive;
  if (!normal) primitive = gl.POINTS;
  else if (mode == "wireframe") primitive = gl.LINES;
  else primitive = GLPrimitive[batch.type];

  gl.drawElements(
    primitive,
    batch.indices.length,
    indexType == "uint32" ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
    0
  );
}

/** The per-batch uniform upload (camera + lights + this batch's material
 *  subset + nlights + ibl + orthographic), i.e. the legacy `setUniforms`. */
function setBatchUniforms(
  gl,
  shader: ProgramRecord,
  batch: BatchData,
  kind: DrawKind,
  mode: DrawMode,
  normal: boolean,
  scene: DrawSceneState
) {
  gl.useProgram(shader.program);

  gl.enableVertexAttribArray(positionAttribute);

  if (kind == "points") gl.enableVertexAttribArray(widthAttribute);

  let normals = normal && scene.lights.length > 0;
  if (normals) gl.enableVertexAttribArray(normalAttribute);

  gl.enableVertexAttribArray(materialAttribute);

  if (kind == "colored" || kind == "triangles" || kind == "transparent")
    gl.enableVertexAttribArray(colorAttribute);

  if (normals) {
    for (let i = 0; i < scene.lights.length; ++i) uploadLight(gl, shader.program, i, scene.lights[i]);
  }

  for (let i = 0; i < batch.materials.length; ++i)
    uploadMaterial(gl, shader.program, i, batch.materials[i]);

  gl.uniformMatrix4fv(shader.projViewMatUniform, false, scene.projViewMat);
  gl.uniformMatrix4fv(shader.viewMatUniform, false, scene.viewMat);
  gl.uniformMatrix3fv(shader.normMatUniform, false, scene.normMat);
  gl.uniform1i(shader.orthographicUniform, scene.orthographic);

  gl.uniform1i(shader.nlightsUniform, mode == "wireframe" ? 0 : scene.nlights);
  gl.uniform1i(shader.iblUniform, scene.ibl);
}
