
// AsyGL library core -- WebGL engine + orchestrator
// TODO(plan-2): This file still contains all gl.* / GLSL touch points.
// Plan 2 will introduce the Renderer interface and route engine calls through it.

import { mat4 } from "gl-matrix";
import fragment from "./shaders/fragment.glsl";
import vertex from "./shaders/vertex.glsl";

// ---------------------------------------------------------------------------
// Core / DOM imports
// ---------------------------------------------------------------------------
import { W } from "./core/types";
import {
  Zoom,
  setProjection,
  setsize,
  resize,
  initProjection,
  home,
  updateSceneBounds,
  rotMat,
  viewMat,
  viewMat3,
  normMat,
  projViewMat,
  wireframe,
  setRemesh,
  remesh,
  getAsyWebApplication,
  updateViewMatrix,
  size2,
} from "./core/camera";
import {
  P,
  Lights,
  Materials,
  Positions,
  Normals,
  Colors,
  Indices,
  light,
  material,
  patch,
  curve,
  pixel,
  triangles,
  sphere,
  disk,
  cylinder,
  tube,
} from "./core/scene";
import {
  vertexBuffer,
  material0Data,
  material1Data,
  materialData,
  colorData,
  transparentData,
  triangleData,
  setTRIANGLES,
  setMaterial0Data,
  setMaterial1Data,
  setMaterialData,
  setColorData,
  setTransparentData,
  setTriangleData,
} from "./core/geometry";
import {
  drawMaterial0,
  drawMaterial1,
  drawMaterial,
  drawColor,
  drawTriangle,
  drawTransparentCore,
  transformVertices,
  sortTransparentIndices,
} from "./core/batch";
import {
  animate,
  initTransform,
  beginTransform,
  endTransform,
  maxDuration,
  setNow,
} from "./core/animate";
import { interp } from "./core/math";
import {
  handleMouseDown,
  handleMouseMove,
  handleMouseWheel,
  handleTouchStart,
  handleTouchMove,
  handleMouseUpOrTouchEnd,
  handleKey,
  enableZoom,
  disableZoom,
  stopAnimation,
} from "./dom/input";
import {
  setCanvas,
  setOffscreen,
  setContext,
  compositeEmbedding,
  getOffscreen,
} from "./dom/canvas";
import { getReq, rgb } from "./dom/ibl-fetch";

declare var Module: any;

// ---------------------------------------------------------------------------
// WebGL state
// ---------------------------------------------------------------------------
export let gl; // WebGL rendering context
let alpha; // Is background opaque?

let offscreen; // Offscreen rendering canvas for embedded images
let context; // 2D context for copying embedded offscreen images

let nlights = 0; // Number of lights compiled in shader
export let Nmaterials = 2; // Maximum number of materials compiled in shader

let materials = []; // Subset of Materials passed as uniforms
let maxMaterials; // Limit on number of materials allowed in shader

let indexExt;

let TRIANGLES;

export let pixelShader, materialShader, colorShader, transparentShader;

let positionAttribute = 0;
let normalAttribute = 1;
let materialAttribute = 2;
let colorAttribute = 3;
let widthAttribute = 4;

let IBLReflMap = null;
let IBLDiffuseMap = null;
let IBLbdrfMap = null;

let roughnessStepCount = 8;

// ---------------------------------------------------------------------------
// Material and Light classes
// ---------------------------------------------------------------------------
export class Material {
  constructor(
    public diffuse,
    public emissive,
    public specular,
    public shininess,
    public metallic,
    public fresnel0,
    public lightOn = true
  ) {}

  setUniform(program, index) {
    let getLoc = (param) => gl.getUniformLocation(program, "Materials[" + index + "]." + param);

    gl.uniform4fv(getLoc("diffuse"), new Float32Array(this.diffuse));
    gl.uniform4fv(getLoc("emissive"), new Float32Array(this.emissive));
    gl.uniform4fv(getLoc("specular"), new Float32Array(this.specular));

    gl.uniform4f(getLoc("parameters"), this.shininess, this.metallic, this.fresnel0, this.lightOn);
  }
}

let enumPointLight = 1;
let enumDirectionalLight = 2;

export class Light {
  constructor(private direction, private color) {}

  setUniform(program, index) {
    const getLoc = (param) => gl.getUniformLocation(program, "Lights[" + index + "]." + param);

    gl.uniform3fv(getLoc("direction"), new Float32Array(this.direction));
    gl.uniform3fv(getLoc("color"), new Float32Array(this.color));
  }
}

// ---------------------------------------------------------------------------
// Shader init / management
// ---------------------------------------------------------------------------
function initShaders() {
  const maxUniforms = gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS);
  maxMaterials = Math.floor((maxUniforms - 14) / 4);
  Nmaterials = Math.min(Math.max(Nmaterials, Materials.length), maxMaterials);

  const pixelOpt = ["WIDTH"];
  const materialOpt = ["NORMAL"];
  const colorOpt = ["NORMAL", "COLOR"];
  const transparentOpt = ["NORMAL", "COLOR", "GENERAL"];

  pixelShader = initShader(pixelOpt);
  materialShader = initShader(materialOpt);
  colorShader = initShader(colorOpt);
  transparentShader = initShader(transparentOpt);
}

function deleteShaders() {
  gl.deleteProgram(transparentShader);
  gl.deleteProgram(colorShader);
  gl.deleteProgram(materialShader);
  gl.deleteProgram(pixelShader);
}

function saveAttributes() {
  const doc = window.top.document as any;
  const a = W.webgl2 ? doc.asygl2[alpha] : doc.asygl[alpha];

  const attributes = {
    gl: gl,
    nlights: Lights.length,
    Nmaterials: Nmaterials,
    maxMaterials: maxMaterials,
    pixelShader: pixelShader,
    materialShader: materialShader,
    colorShader: colorShader,
    transparentShader: transparentShader,
  };
  Object.assign(a, attributes);
}

function restoreAttributes() {
  const doc = window.top.document as any;
  let a = W.webgl2 ? doc.asygl2[alpha] : doc.asygl[alpha];

  gl = a.gl;
  nlights = a.nlights;
  Nmaterials = a.Nmaterials;
  maxMaterials = a.maxMaterials;

  pixelShader = a.pixelShader;
  materialShader = a.materialShader;
  colorShader = a.colorShader;
  transparentShader = a.transparentShader;
}

// ---------------------------------------------------------------------------
// WebGL context
// ---------------------------------------------------------------------------
function webGL(canvas, alpha) {
  let gl;
  if (W.webgl2) {
    gl = canvas.getContext("webgl2", { alpha: alpha });
    if (W.embedded && !gl) {
      W.webgl2 = false;
      W.ibl = false;
      initGL(false);
      return null;
    }
  }
  if (!gl) {
    W.webgl2 = false;
    W.ibl = false;
    gl = canvas.getContext("webgl", { alpha: alpha });
  }
  if (!gl) alert("Could not initialize WebGL");
  return gl;
}

function findGL() {
  let p = window.top.document as any;
  const asygl = W.webgl2 ? p.asygl2 : p.asygl;
  if (!asygl[alpha] || !asygl[alpha].gl) {
    const rc = webGL(offscreen, alpha);
    if (rc) gl = rc;
    else return;
    initShaders();
    if (W.webgl2) p.asygl2[alpha] = {};
    else p.asygl[alpha] = {};
    saveAttributes();
  } else {
    restoreAttributes();
    if (
      Lights.length > nlights ||
      Math.min(Materials.length, maxMaterials) > Nmaterials
    ) {
      initShaders();
      saveAttributes();
    }
  }
}

export function initGL(outer = true) {
  if (W.ibl) W.webgl2 = true;

  alpha = W.background[3] < 1;

  if (W.embedded) {
    const p = window.top.document as any;

    if (outer) context = W.canvas.getContext("2d");
    offscreen = W.webgl2 ? p.offscreen2 : p.offscreen;
    if (!offscreen) {
      offscreen = p.createElement("canvas");
      if (W.webgl2) p.offscreen2 = offscreen;
      else p.offscreen = offscreen;
    }
    setOffscreen(offscreen);
    setContext(context);

    if (W.webgl2) {
      if (!p.asygl2) p.asygl2 = Array(2);
    } else {
      if (!p.asygl) p.asygl = Array(2);
    }

    findGL();
  } else {
    gl = webGL(W.canvas, alpha);
    initShaders();
  }

  indexExt = gl.getExtension("OES_element_index_uint");

  TRIANGLES = gl.TRIANGLES;
  setTRIANGLES(TRIANGLES);
  setMaterial0Data(new vertexBuffer(gl.POINTS));
  setMaterial1Data(new vertexBuffer(gl.LINES));
  setMaterialData(new vertexBuffer());
  setColorData(new vertexBuffer());
  setTransparentData(new vertexBuffer());
  setTriangleData(new vertexBuffer());
}

// ---------------------------------------------------------------------------
// Shader compilation
// ---------------------------------------------------------------------------
function getShader(gl, shaderScript, type, options = []) {
  let version = W.webgl2 ? "300 es" : "100";
  let defines = Array(...options);
  let macros = [
    ["Nmaterials", Nmaterials],
    ["Nlights", Math.max(Lights.length, 1)],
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

  if (W.webgl2) defines.push("WEBGL2");

  macros.push(["ROUGHNESS_STEP_COUNT", roughnessStepCount.toFixed(2)]);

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

function initShader(options = []) {
  let vertexShader = getShader(gl, vertex, gl.VERTEX_SHADER, options);
  let fragmentShader = getShader(gl, fragment, gl.FRAGMENT_SHADER, options);
  let shader = gl.createProgram();

  gl.attachShader(shader, vertexShader);
  gl.attachShader(shader, fragmentShader);
  gl.bindAttribLocation(shader, positionAttribute, "position");
  gl.bindAttribLocation(shader, normalAttribute, "normal");
  gl.bindAttribLocation(shader, materialAttribute, "materialIndex");
  gl.bindAttribLocation(shader, colorAttribute, "color");
  gl.bindAttribLocation(shader, widthAttribute, "width");
  gl.linkProgram(shader);
  if (!gl.getProgramParameter(shader, gl.LINK_STATUS))
    alert("Could not initialize shaders:\n" + gl.getProgramInfoLog(shader));

  return shader;
}

// ---------------------------------------------------------------------------
// Buffer / draw
// ---------------------------------------------------------------------------
function registerBuffer(buffervector, bufferIndex, copy, type = gl.ARRAY_BUFFER) {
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

export function drawBuffer(data, shader, indices = data.indices) {
  if (data.indices.length == 0) return;

  let normal = shader != pixelShader;

  setUniforms(data, shader);
  if (IBLDiffuseMap != null) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, IBLbdrfMap);
    gl.uniform1i(gl.getUniformLocation(shader, "reflBRDFSampler"), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, IBLDiffuseMap);
    gl.uniform1i(gl.getUniformLocation(shader, "diffuseSampler"), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, IBLReflMap);
    gl.uniform1i(gl.getUniformLocation(shader, "reflImgSampler"), 2);
  }

  let copy = remesh || data.partial || !data.rendered;
  data.verticesBuffer = registerBuffer(new Float32Array(data.vertices), data.verticesBuffer, copy);
  gl.vertexAttribPointer(positionAttribute, 3, gl.FLOAT, false, normal ? 24 : 16, 0);
  if (normal) {
    if (Lights.length > 0) gl.vertexAttribPointer(normalAttribute, 3, gl.FLOAT, false, 24, 12);
  } else gl.vertexAttribPointer(widthAttribute, 1, gl.FLOAT, false, 16, 12);

  data.materialsBuffer = registerBuffer(
    new Int16Array(data.materialIndices),
    data.materialsBuffer,
    copy
  );
  gl.vertexAttribPointer(materialAttribute, 1, gl.SHORT, false, 2, 0);

  if (shader == colorShader || shader == transparentShader) {
    data.colorsBuffer = registerBuffer(new Float32Array(data.colors), data.colorsBuffer, copy);
    gl.vertexAttribPointer(colorAttribute, 4, gl.FLOAT, true, 0, 0);
  }

  data.indicesBuffer = registerBuffer(
    indexExt ? new Uint32Array(indices) : new Uint16Array(indices),
    data.indicesBuffer,
    copy,
    gl.ELEMENT_ARRAY_BUFFER
  );
  data.rendered = true;

  gl.drawElements(
    normal ? (wireframe ? gl.LINES : data.type) : gl.POINTS,
    indices.length,
    indexExt ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
    0
  );
}

// ---------------------------------------------------------------------------
// Uniform setup
// ---------------------------------------------------------------------------
export function setUniforms(data, shader) {
  let pixel = shader == pixelShader;

  gl.useProgram(shader);

  gl.enableVertexAttribArray(positionAttribute);

  if (pixel) gl.enableVertexAttribArray(widthAttribute);

  let normals = !pixel && Lights.length > 0;
  if (normals) gl.enableVertexAttribArray(normalAttribute);

  gl.enableVertexAttribArray(materialAttribute);

  shader.projViewMatUniform = gl.getUniformLocation(shader, "projViewMat");
  shader.viewMatUniform = gl.getUniformLocation(shader, "viewMat");
  shader.normMatUniform = gl.getUniformLocation(shader, "normMat");
  shader.orthographicUniform = gl.getUniformLocation(shader, "orthographic");
  shader.nlightsUniform = gl.getUniformLocation(shader, "nlights");
  shader.iblUniform = gl.getUniformLocation(shader, "ibl");

  if (shader == colorShader || shader == transparentShader)
    gl.enableVertexAttribArray(colorAttribute);

  if (normals) {
    for (let i = 0; i < Lights.length; ++i) Lights[i].setUniform(shader, i);
  }

  for (let i = 0; i < data.materials.length; ++i) data.materials[i].setUniform(shader, i);

  gl.uniformMatrix4fv(shader.projViewMatUniform, false, projViewMat);
  gl.uniformMatrix4fv(shader.viewMatUniform, false, viewMat);
  gl.uniformMatrix3fv(shader.normMatUniform, false, normMat);
  gl.uniform1i(shader.orthographicUniform, W.orthographic);

  gl.uniform1i(shader.nlightsUniform, wireframe == 0 ? Lights.length : 0);
  gl.uniform1i(shader.iblUniform, W.ibl);
}

// ---------------------------------------------------------------------------
// IBL textures
// ---------------------------------------------------------------------------
function createTexture(image, textureNumber, fmt = gl.RGB16F) {
  let width = image.width();
  let height = image.height();
  let tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + textureNumber);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, fmt, width, height, 0, gl.RGB, gl.FLOAT, rgb(image));
  return tex;
}

async function initIBLOnceEXRLoaderReady() {
  const imagePath = W.imageURL + W.image + "/";
  const promises = [
    getReq(W.imageURL + "refl.exr").then((obj) => {
      let img = new Module.EXRLoader(obj);
      IBLbdrfMap = createTexture(img, 0);
    }),
    getReq(imagePath + "diffuse.exr").then((obj) => {
      let img = new Module.EXRLoader(obj);
      IBLDiffuseMap = createTexture(img, 1);
    }),
  ];

  const refl_promise = [getReq(imagePath + "refl0.exr")];
  for (let i = 1; i <= roughnessStepCount; ++i) {
    refl_promise.push(getReq(imagePath + "refl" + i + "w.exr"));
  }

  const finished_promise = Promise.all(refl_promise).then((reflMaps) => {
    let tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + 2);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, reflMaps.length - 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MIN_LOD, 0.0);
    gl.texParameterf(gl.TEXTURE_2D, gl.TEXTURE_MAX_LOD, roughnessStepCount);
    for (let j = 0; j < reflMaps.length; ++j) {
      let img = new Module.EXRLoader(reflMaps[j]);
      gl.texImage2D(
        gl.TEXTURE_2D,
        j,
        gl.RGB16F,
        img.width(),
        img.height(),
        0,
        gl.RGB,
        gl.FLOAT,
        rgb(img)
      );
    }
    IBLReflMap = tex;
  });

  promises.push(finished_promise);
  await Promise.all(promises);
}

function IBLReady() {
  return IBLReflMap !== null && IBLDiffuseMap !== null && IBLbdrfMap !== null;
}

// ---------------------------------------------------------------------------
// Viewport
// ---------------------------------------------------------------------------
// TODO(plan-2): move to engine
export function setViewport() {
  gl.viewportWidth = W.canvasWidth;
  gl.viewportHeight = W.canvasHeight;
  gl.viewport(
    0.5 * (W.canvas.width - W.canvasWidth),
    0.5 * (W.canvas.height - W.canvasHeight),
    W.canvasWidth,
    W.canvasHeight
  );
  gl.scissor(0, 0, W.canvas.width, W.canvas.height);
}

// ---------------------------------------------------------------------------
// Draw orchestration
// ---------------------------------------------------------------------------
export function drawBuffers() {
  drawMaterial0();
  drawMaterial1();
  drawMaterial();
  drawColor();
  drawTriangle();
  drawTransparent();
  requestAnimationFrame(drawBuffers);
}

// drawTransparent wraps the pure sort + draw with gl.depthMask toggles
export function drawTransparent() {
  let indices = transparentData.indices;
  if (wireframe > 0) {
    drawBuffer(transparentData, transparentShader, indices);
    transparentData.clear();
    return;
  }
  if (indices.length > 0) {
    gl.depthMask(false);
    drawTransparentCore();
    gl.depthMask(true);
  } else {
    transparentData.clear();
  }
}

export function drawScene() {
  if (W.embedded) {
    offscreen.width = W.canvasWidth;
    offscreen.height = W.canvasHeight;
    setViewport();
  }

  gl.clearColor(W.background[0], W.background[1], W.background[2], W.background[3]);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  setNow(performance.now());

  for (const p of P) p.render();

  drawBuffers();

  compositeEmbedding();

  if (wireframe == 0) setRemesh(false);
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
export function webGLStart() {
  W.canvas = document.getElementById("Asymptote") as HTMLCanvasElement;
  W.embedded = window.top.document != document;

  initGL();

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.SCISSOR_TEST);

  W.canvas.onmousedown = handleMouseDown;
  document.onmouseup = handleMouseUpOrTouchEnd;
  document.onmousemove = handleMouseMove;
  W.canvas.onkeydown = handleKey;

  if (!W.embedded) enableZoom();
  W.canvas.addEventListener("touchstart", handleTouchStart, false);
  W.canvas.addEventListener("touchend", handleMouseUpOrTouchEnd, false);
  W.canvas.addEventListener("touchcancel", handleMouseUpOrTouchEnd, false);
  W.canvas.addEventListener("touchleave", handleMouseUpOrTouchEnd, false);
  W.canvas.addEventListener("touchmove", handleTouchMove, false);
  document.addEventListener("keydown", handleKey, false);
  document.addEventListener("keyup", stopAnimation, false);

  W.canvasWidth0 = W.canvasWidth;
  W.canvasHeight0 = W.canvasHeight;

  updateSceneBounds();

  mat4.identity(rotMat);

  if (window.innerWidth != 0 && window.innerHeight != 0) resize();

  window.addEventListener("resize", resize, false);

  if (W.ibl)
    (Module as any).onRuntimeInitialized = async () => {
      await initIBLOnceEXRLoaderReady();
      redrawScene();
    };
  if (W.ibl && (Module as any).EXRLoader) {
    initIBLOnceEXRLoaderReady().then(() => {
      redrawScene();
    });
  }

  home();
  requestAnimationFrame(animate);
}

function redrawScene() {
  initProjection();
  setProjection();
  setRemesh(true);
  drawScene();
}

function updateScene() {
  setRemesh(true);
  drawScene();
}

// ---------------------------------------------------------------------------
// Window assignments
// ---------------------------------------------------------------------------
if (typeof window !== "undefined") {
globalThis.window.webGLStart = webGLStart;
globalThis.window.light = light;
globalThis.window.material = material;
globalThis.window.patch = patch;
globalThis.window.curve = curve;
globalThis.window.pixel = pixel;
globalThis.window.triangles = triangles;
globalThis.window.sphere = sphere;
globalThis.window.disk = disk;
globalThis.window.cylinder = cylinder;
globalThis.window.tube = tube;
globalThis.window.Positions = Positions;
globalThis.window.Normals = Normals;
globalThis.window.Colors = Colors;
globalThis.window.Indices = Indices;
globalThis.window.initTransform = initTransform;
globalThis.window.beginTransform = beginTransform;
globalThis.window.endTransform = endTransform;
globalThis.window.interp = interp;
globalThis.window.updateScene = updateScene;
}

