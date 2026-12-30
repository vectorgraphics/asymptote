
// AsyGL -- WebGL engine: context, lifecycle, Renderer implementation
//
// Owns the WebGL/WebGL2 context and everything GL-side: context selection
// (webGL/findGL), cross-iframe attribute save/restore, the recompile-only-
// when-a-baked-in-max-must-grow logic, fixed GL state, viewport, clear, the
// per-batch GPU buffer map, and the IBL texture storage. Core/DOM talk only
// to the Renderer interface; none of this is visible to them.

import type {
  Renderer,
  EngineCapabilities,
  BatchData,
  DrawKind,
  DrawMode,
  LightData,
  MaterialData,
  TexData,
} from "../renderer";
import { W } from "../../core/types";
import { Lights, Materials } from "../../core/scene";
import { initShaders, deleteShaders, ShaderPrograms } from "./shaders";
import { drawBatch, BatchBufferMap, DrawSceneState } from "./draw";
import { buildIBLTextures, roughnessStepCount } from "./ibl";

/** The document a page shares state through.
 *
 *  Frames of one page share a GL context and its compiled programs via the top
 *  document, but reading `.document` off a cross-origin `window.top` throws, and
 *  an unguarded read takes the whole page down with it. Falling back to this
 *  frame's own document shares nothing -- every frame keeps a context of its
 *  own, which is what each page did before there was one to share. */
function sharedDocument(): any {
  try {
    return window.top.document;
  } catch {
    return document;
  }
}

export class WebGLEngine implements Renderer {
  private gl: any; // WebGL rendering context
  /** The engine surface (offscreen when embedded); exposed for dom/canvas
   *  compositing per the Renderer contract. */
  canvas: HTMLCanvasElement;
  // `any` (not boolean) on purpose: the legacy code indexed the shared
  // asygl/asygl2 slot arrays with the boolean directly (boolean -> "true"/
  // "false" key), and TS forbids boolean index types.
  private alpha: any; // is the background opaque?

  private programs: ShaderPrograms;
  private buffers: BatchBufferMap = new Map();

  private nlights = 0; // number of lights compiled into the shader
  private nmaterials = 2; // maximum number of materials compiled into the shader
  private maxMaterials = 0; // limit on materials allowed by the uniform budget

  private ibl: { refl: any; diffuse: any; brdf: any } | null = null;

  private scene: DrawSceneState = {
    lights: [],
    nlights: 0,
    ibl: false,
    orthographic: false,
    projViewMat: null,
    viewMat: null,
    normMat: null,
  };

  readonly capabilities: EngineCapabilities = {
    supportsPointSprites: true,
    supportsIBL: false,
    maxMaterials: 2,
    indexType: "uint16",
    // Alpha blending is the only compositing here, so core's centroid sort is
    // what makes transparency readable. Never skipped.
    exactTransparency: false,
  };

  // Realm-safe WebGL2 detection: in embedded mode the context comes from the
  // top document's canvas, so `instanceof` against this frame's
  // WebGL2RenderingContext (a different realm) would fail.
  private get isWebGL2() {
    return (
      !!this.gl &&
      (this.gl instanceof WebGL2RenderingContext ||
        this.gl.constructor?.name === "WebGL2RenderingContext")
    );
  }

  init(canvas: HTMLCanvasElement, alpha: boolean): void {
    // What a scene gets is decided here rather than by the page: `document.asy.webgl2`
    // selects nothing, and IBL is the one thing that needs WebGL2, because its maps are
    // textures. The fallback below clears this again when the platform has no such
    // context, which is also where `ibl` goes with it.
    W.webgl2 = W.ibl;

    this.alpha = alpha;
    this.canvas = canvas;

    if (W.embedded) {
      // Cross-iframe shared context + programs, keyed by alpha channel.
      // (offscreen canvas selection/fallback stays engine-internal; the
      // visible 2D compositing context is owned by dom/canvas.ts.)
      this.initGL();
    } else {
      this.gl = this.webGL(canvas, alpha);
      this.initEngineShaders();
    }

    // OES_element_index_uint is a WebGL1 extension; 32-bit indices are core in
    // WebGL2, so getExtension correctly returns null there. Reporting uint16
    // for a WebGL2 context would silently truncate every index to Uint16
    // (new Uint16Array([70000]) wraps to 4464), capping scenes at 65536
    // vertices -- so ask the context, not the extension.
    let indexExt = this.gl.getExtension("OES_element_index_uint");
    this.capabilities.indexType = this.isWebGL2 || indexExt ? "uint32" : "uint16";

    // IBL needs the WebGL2 texture formats (the legacy W.ibl forced webgl2).
    this.capabilities.supportsIBL = this.isWebGL2;

    // Fixed state (was in webGLStart).
    this.gl.enable(this.gl.BLEND);
    this.gl.blendFunc(this.gl.SRC_ALPHA, this.gl.ONE_MINUS_SRC_ALPHA);
    this.gl.enable(this.gl.DEPTH_TEST);
    this.gl.enable(this.gl.SCISSOR_TEST);
  }

  // -------------------------------------------------------------------
  // Context selection / init (was webGL / findGL / initGL)
  // -------------------------------------------------------------------
  private webGL(canvas: HTMLCanvasElement, alpha: boolean): any {
    let gl;
    if (W.webgl2) {
      gl = canvas.getContext("webgl2", { alpha: alpha });
      if (W.embedded && !gl) {
        W.webgl2 = false;
        W.ibl = false;
        // Legacy behavior: re-run the embedded init on the WebGL1 surface
        // (the 2D context is already set up by the orchestrator, so no flag
        // is needed anymore).
        this.initGL();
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

  private initGL() {
    const p = sharedDocument();

    // (The 2D compositing context for the visible canvas is obtained by the
    // orchestrator on the dom/canvas side, as in the legacy code's
    // `context = W.canvas.getContext("2d")`.)

    let offscreen = W.webgl2 ? p.offscreen2 : p.offscreen;
    if (!offscreen) {
      offscreen = p.createElement("canvas");
      if (W.webgl2) p.offscreen2 = offscreen;
      else p.offscreen = offscreen;
    }
    this.canvas = offscreen;

    if (W.webgl2) {
      if (!p.asygl2) p.asygl2 = Array(2);
    } else {
      if (!p.asygl) p.asygl = Array(2);
    }

    const asygl = W.webgl2 ? p.asygl2 : p.asygl;
    if (!asygl[this.alpha] || !asygl[this.alpha].gl) {
      const rc = this.webGL(offscreen, this.alpha);
      if (rc) this.gl = rc;
      else return;
      this.initEngineShaders();
      if (W.webgl2) p.asygl2[this.alpha] = {};
      else p.asygl[this.alpha] = {};
      this.saveAttributes();
    } else {
      this.restoreAttributes();
      // Recompile only when a baked-in max must grow. This is engine-
      // internal: core never sees it, only capabilities.maxMaterials.
      if (
        Lights.length > this.nlights ||
        Math.min(Materials.length, this.maxMaterials) > this.nmaterials
      ) {
        this.initEngineShaders();
        this.saveAttributes();
      }
    }
  }

  private saveAttributes() {
    const doc = sharedDocument();
    const a = W.webgl2 ? doc.asygl2[this.alpha] : doc.asygl[this.alpha];

    const attributes = {
      gl: this.gl,
      nlights: Lights.length,
      Nmaterials: this.nmaterials,
      maxMaterials: this.maxMaterials,
      pixelShader: this.programs.pixel.program,
      materialShader: this.programs.material.program,
      colorShader: this.programs.color.program,
      transparentShader: this.programs.transparent.program,
    };
    Object.assign(a, attributes);
  }

  private restoreAttributes() {
    const doc = sharedDocument();
    let a = W.webgl2 ? doc.asygl2[this.alpha] : doc.asygl[this.alpha];

    this.gl = a.gl;
    this.nlights = a.nlights;
    this.nmaterials = a.Nmaterials;
    this.maxMaterials = a.maxMaterials;

    this.programs = {
      pixel: this.makeRecord(a.pixelShader),
      material: this.makeRecord(a.materialShader),
      color: this.makeRecord(a.colorShader),
      transparent: this.makeRecord(a.transparentShader),
    };
  }

  private makeRecord(program: any) {
    return {
      program,
      projViewMatUniform: this.gl.getUniformLocation(program, "projViewMat"),
      viewMatUniform: this.gl.getUniformLocation(program, "viewMat"),
      normMatUniform: this.gl.getUniformLocation(program, "normMat"),
      orthographicUniform: this.gl.getUniformLocation(program, "orthographic"),
      nlightsUniform: this.gl.getUniformLocation(program, "nlights"),
      iblUniform: this.gl.getUniformLocation(program, "ibl"),
      reflBRDFSamplerUniform: this.gl.getUniformLocation(program, "reflBRDFSampler"),
      diffuseSamplerUniform: this.gl.getUniformLocation(program, "diffuseSampler"),
      reflImgSamplerUniform: this.gl.getUniformLocation(program, "reflImgSampler"),
    };
  }

  /** Compile the four program variants and derive the material cap from
   *  the vertex-uniform budget (was initShaders). */
  private initEngineShaders() {
    const maxUniforms = this.gl.getParameter(this.gl.MAX_VERTEX_UNIFORM_VECTORS);
    this.maxMaterials = Math.floor((maxUniforms - 14) / 4);
    this.nmaterials = Math.min(Math.max(this.nmaterials, Materials.length), this.maxMaterials);
    this.capabilities.maxMaterials = this.nmaterials;

    this.programs = initShaders(this.gl, {
      webgl2: this.isWebGL2,
      nmaterials: this.nmaterials,
      nlights: Math.max(Lights.length, 1),
      roughnessStepCount: roughnessStepCount,
    });
  }

  // -------------------------------------------------------------------
  // Renderer
  // -------------------------------------------------------------------
  setViewport(): void {
    this.gl.viewportWidth = W.canvasWidth;
    this.gl.viewportHeight = W.canvasHeight;
    this.gl.viewport(
      0.5 * (W.canvas.width - W.canvasWidth),
      0.5 * (W.canvas.height - W.canvasHeight),
      W.canvasWidth,
      W.canvasHeight
    );
    this.gl.scissor(0, 0, W.canvas.width, W.canvas.height);
  }

  beginFrame(): void {
    this.gl.clearColor(W.background[0], W.background[1], W.background[2], W.background[3]);
    this.gl.clear(this.gl.COLOR_BUFFER_BIT | this.gl.DEPTH_BUFFER_BIT);
  }

  setCamera(projView, view, norm): void {
    this.scene.projViewMat = projView;
    this.scene.viewMat = view;
    this.scene.normMat = norm;
  }

  setScene(
    lights: LightData[],
    materials: MaterialData[],
    nlightsActive: number,
    ibl: boolean,
    orthographic: boolean
  ): void {
    this.scene.lights = lights;
    this.scene.nlights = nlightsActive;
    this.scene.ibl = ibl;
    this.scene.orthographic = orthographic;
  }

  setIBLMaps(refl: TexData[], diffuse: TexData, brdf: TexData): void {
    const old = this.ibl;
    this.ibl = buildIBLTextures(this.gl, refl, diffuse, brdf, roughnessStepCount);
    if (old) {
      this.gl.deleteTexture(old.refl);
      this.gl.deleteTexture(old.diffuse);
      this.gl.deleteTexture(old.brdf);
    }
  }

  beginTransparentSort(): void {
    this.gl.depthMask(false);
  }

  endTransparentSort(): void {
    this.gl.depthMask(true);
  }

  drawBatch(batch: BatchData, kind: DrawKind, mode: DrawMode): void {
    // Pixel markers are drawn opaque. Transparency is implemented for materials in
    // the Vulkan and OpenGL backends and markers are not among them, and the
    // WebGPU engine builds its marker pipeline without a blend state for the same
    // reason -- so blending here would make one scene look different depending on
    // which renderer drew it. `init` enables BLEND once and nothing else changes
    // it, so re-enabling after the draw restores the state every other batch is
    // drawn in.
    const markers = kind === "points";
    if (markers) this.gl.disable(this.gl.BLEND);
    drawBatch(
      this.gl,
      this.programs,
      this.buffers,
      batch,
      kind,
      mode,
      this.capabilities.indexType,
      this.scene,
      this.ibl
    );
    if (markers) this.gl.enable(this.gl.BLEND);
  }

  present(): void {
    // No explicit submission needed: the browser presents the canvas.
  }

  /** This frame's buffers and IBL maps. The programs are deliberately not touched:
   *  they belong to the page, saved by `saveAttributes()` for every frame on it to
   *  reuse, and deleting them would leave the next frame holding dead handles. */
  releaseFrameResources(): void {
    if (!this.gl) return;
    // Deleting a buffer unbinds it from every vertex attribute array still enabled, and
    // this context belongs to the page rather than to this frame: an array left enabled
    // with nothing bound gets the next frame's drawElements refused, which is how a
    // gallery's second image came to fail. Clear them here, where no other frame can be
    // drawing, and every frame re-enables what its own draws need.
    const attribs = this.gl.getParameter(this.gl.MAX_VERTEX_ATTRIBS) || 0;
    for (let i = 0; i < attribs; i++) this.gl.disableVertexAttribArray(i);
    for (const b of this.buffers.values()) {
      if (b.vertices) this.gl.deleteBuffer(b.vertices);
      if (b.materials) this.gl.deleteBuffer(b.materials);
      if (b.colors) this.gl.deleteBuffer(b.colors);
      if (b.indices) this.gl.deleteBuffer(b.indices);
    }
    this.buffers = new Map();
    if (this.ibl) {
      this.gl.deleteTexture(this.ibl.refl);
      this.gl.deleteTexture(this.ibl.diffuse);
      this.gl.deleteTexture(this.ibl.brdf);
      this.ibl = null;
    }
  }

  dispose(): void {
    if (!this.gl) return;
    deleteShaders(this.gl, this.programs);
    this.releaseFrameResources();
  }
}
