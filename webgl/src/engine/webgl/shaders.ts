
// AsyGL -- WebGL engine: shader compilation
//
// Owns the GLSL sources and the option-macro construction. The four program
// variants (pixel/material/color/transparent) and their option sets
// (WIDTH, NORMAL, COLOR, GENERAL) plus the `#define Nmaterials/Nlights/
// ROUGHNESS_STEP_COUNT` + WEBGL2 logic are unchanged from the legacy code.

import vertex from "./vertex.glsl";
import fragment from "./fragment.glsl";

import {
  positionAttribute,
  normalAttribute,
  materialAttribute,
  colorAttribute,
  widthAttribute,
} from "./draw";

export type ProgramKey = "pixel" | "material" | "color" | "transparent";

/** Per-program record: the linked program + its cached uniform locations. */
export interface ProgramRecord {
  program: any;
  projViewMatUniform: any;
  viewMatUniform: any;
  normMatUniform: any;
  orthographicUniform: any;
  nlightsUniform: any;
  iblUniform: any;
  reflBRDFSamplerUniform: any;
  diffuseSamplerUniform: any;
  reflImgSamplerUniform: any;
}

export type ShaderPrograms = Record<ProgramKey, ProgramRecord>;

/** Compile-time options (baked into the GLSL preprocessor defines). */
export interface ShaderCompileOptions {
  webgl2: boolean;
  /** The compiled-in per-batch material cap (defines `Nmaterials`). */
  nmaterials: number;
  /** The compiled-in light cap (defines `Nlights`; pass `max(Lights.length, 1)`). */
  nlights: number;
  roughnessStepCount: number;
}

function getShader(gl, shaderScript, type, options: string[], opts: ShaderCompileOptions) {
  let version = opts.webgl2 ? "300 es" : "100";
  let defines = Array(...options);
  let macros = [
    ["Nmaterials", opts.nmaterials],
    ["Nlights", opts.nlights],
  ];

  let consts: string[][] = [];

  let addenum = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
precision mediump int;
  `;

  let extensions = [];

  if (opts.webgl2) defines.push("WEBGL2");

  macros.push(["ROUGHNESS_STEP_COUNT", opts.roughnessStepCount.toFixed(2)]);

  const macros_str = macros.map((macro) => `#define ${macro[0]} ${macro[1]}`).join("\n");
  const define_str = defines.map((define) => `#define ${define}`).join("\n");
  const const_str = consts
    .map((const_val) => `const ${const_val[0]} ${const_val[1]}=${const_val[2]};`)
    .join("\n");
  const ext_str = extensions.map((ext) => `#extension ${ext}: enable`).join("\n");

  const shaderSrc = `#version ${version}
${ext_str}
${define_str}
${const_str}
${macros_str}

${addenum}
${shaderScript}
  `;

  let shader = gl.createShader(type);
  gl.shaderSource(shader, shaderSrc);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    alert(gl.getShaderInfoLog(shader));
    return null;
  }
  return shader;
}

function initShader(gl, options: string[], opts: ShaderCompileOptions): ProgramRecord {
  let vertexShader = getShader(gl, vertex, gl.VERTEX_SHADER, options, opts);
  let fragmentShader = getShader(gl, fragment, gl.FRAGMENT_SHADER, options, opts);
  let program = gl.createProgram();

  gl.attachShader(program, vertexShader);
  gl.attachShader(program, fragmentShader);
  gl.bindAttribLocation(program, positionAttribute, "position");
  gl.bindAttribLocation(program, normalAttribute, "normal");
  gl.bindAttribLocation(program, materialAttribute, "materialIndex");
  gl.bindAttribLocation(program, colorAttribute, "color");
  gl.bindAttribLocation(program, widthAttribute, "width");
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    alert("Could not initialize shaders:\n" + gl.getProgramInfoLog(program));

  // Cache the uniform locations the legacy code stored on the program object.
  return {
    program: program,
    projViewMatUniform: gl.getUniformLocation(program, "projViewMat"),
    viewMatUniform: gl.getUniformLocation(program, "viewMat"),
    normMatUniform: gl.getUniformLocation(program, "normMat"),
    orthographicUniform: gl.getUniformLocation(program, "orthographic"),
    nlightsUniform: gl.getUniformLocation(program, "nlights"),
    iblUniform: gl.getUniformLocation(program, "ibl"),
    reflBRDFSamplerUniform: gl.getUniformLocation(program, "reflBRDFSampler"),
    diffuseSamplerUniform: gl.getUniformLocation(program, "diffuseSampler"),
    reflImgSamplerUniform: gl.getUniformLocation(program, "reflImgSampler"),
  };
}

/** Build the four program variants (pixel/material/color/transparent). */
export function initShaders(gl, opts: ShaderCompileOptions): ShaderPrograms {
  const pixelOpt = ["WIDTH"];
  const materialOpt = ["NORMAL"];
  const colorOpt = ["NORMAL", "COLOR"];
  const transparentOpt = ["NORMAL", "COLOR", "GENERAL"];

  return {
    pixel: initShader(gl, pixelOpt, opts),
    material: initShader(gl, materialOpt, opts),
    color: initShader(gl, colorOpt, opts),
    transparent: initShader(gl, transparentOpt, opts),
  };
}

export function deleteShaders(gl, shaders: ShaderPrograms) {
  gl.deleteProgram(shaders.transparent.program);
  gl.deleteProgram(shaders.color.program);
  gl.deleteProgram(shaders.material.program);
  gl.deleteProgram(shaders.pixel.program);
}
