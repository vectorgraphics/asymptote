
// AsyGL -- WebGL engine: IBL GPU textures
//
// Consumes the raw decoded float pixels produced by dom/ibl-fetch.ts and
// builds the engine's GPU textures (createTexture + the mipmap reflection
// chain). The legacy `initIBLOnceEXRLoaderReady` is split: fetch/decode stays
// in dom/ibl-fetch.ts (network + the page's tinyexr Module), GPU texture
// construction happens here and lands in the engine via setIBLMaps.

import type { TexData } from "../renderer";
import { W } from "../../core/types";
import { getReq, decodeEXR } from "../../dom/ibl-fetch";

// Number of reflection-mip levels in the IBL environment (also baked into
// the shaders as ROUGHNESS_STEP_COUNT).
export const roughnessStepCount = 8;

/**
 * Whether the IBL bootstrap may run for `renderer`.
 *
 * `initIBLOnceEXRLoaderReady` fetches and decodes the EXR maps and hands them to
 * the renderer's `setIBLMaps`. Both engines can now serve that -- WebGPU since
 * phase 6, WebGL2 since the beginning -- but a renderer is still not obliged to:
 * `WebGLEngine` decides `supportsIBL = isWebGL2` at init(), so it reads `false`
 * before init and on a WebGL1 context, and an uninitialised `WebGPUEngine` has
 * not committed to a device path yet. Consulting the capability rather than
 * merely `W.ibl` is what keeps the loader away from a renderer that cannot use
 * the maps.
 *
 * Extracted as a pure predicate so the gate is unit-testable without a DOM,
 * a GL context or a device.
 */
export function shouldBootstrapIBL(
  iblEnabled: boolean,
  renderer: { capabilities: { supportsIBL: boolean } }
): boolean {
  return iblEnabled && renderer.capabilities.supportsIBL;
}


/** Create a single IBL texture (RGB16F, LINEAR) at the given texture unit. */
function createTexture(gl, tex: TexData, textureNumber: number, fmt = gl.RGB16F) {
  let texID = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + textureNumber);
  gl.bindTexture(gl.TEXTURE_2D, texID);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, fmt, tex.width, tex.height, 0, gl.RGB, gl.FLOAT, tex.data);
  return texID;
}

/**
 * Build the three IBL GPU textures: the BRDF map (unit 0), the diffuse
 * irradiance map (unit 1) and the mipmap reflection chain (unit 2,
 * levels 0..roughnessStepCount). Mirrors the legacy texture setup exactly.
 */
export function buildIBLTextures(gl, refl: TexData[], diffuse: TexData, brdf: TexData, roughnessStepCount: number) {
  let brdfMap = createTexture(gl, brdf, 0);
  let diffuseMap = createTexture(gl, diffuse, 1);

  let tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + 2);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, refl.length - 1);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MIN_LOD, 0.0);
  gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MAX_LOD, roughnessStepCount);
  for (let j = 0; j < refl.length; ++j) {
    let img = refl[j];
    gl.texImage2D(
      gl.TEXTURE_2D,
      j,
      gl.RGB16F,
      img.width,
      img.height,
      0,
      gl.RGB,
      gl.FLOAT,
      img.data
    );
  }

  return { refl: tex, diffuse: diffuseMap, brdf: brdfMap };
}

/**
 * Fetch + decode all IBL images for the configured environment, then build
 * the GPU textures and hand them to the engine (was
 * initIBLOnceEXRLoaderReady).
 */
export async function initIBLOnceEXRLoaderReady(
  engine: { setIBLMaps(refl: TexData[], diffuse: TexData, brdf: TexData): void }
) {
  const imagePath = W.imageURL + W.image + "/";
  const brdf_promise = getReq(W.imageURL + "refl.exr").then((obj) => decodeEXR(obj));
  const diffuse_promise = getReq(imagePath + "diffuse.exr").then((obj) => decodeEXR(obj));

  const refl_promise = [getReq(imagePath + "refl0.exr")];
  for (let i = 1; i <= roughnessStepCount; ++i) {
    refl_promise.push(getReq(imagePath + "refl" + i + "w.exr"));
  }

  const finished_promise = Promise.all(refl_promise).then((reflMaps) =>
    reflMaps.map((obj) => decodeEXR(obj))
  );

  const [brdf, diffuse, refl] = await Promise.all([brdf_promise, diffuse_promise, finished_promise]);
  engine.setIBLMaps(refl, diffuse, brdf);
}
