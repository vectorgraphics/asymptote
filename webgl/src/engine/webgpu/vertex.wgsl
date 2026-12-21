// AsyGL -- WebGPU vertex stage
//
// Port of `engine/webgl/vertex.glsl`. The GLSL builds four programs from one
// source by preprocessor option set; WGSL has no preprocessor, so the four
// variants are four entry points in one module.
//
//   GLSL variant    options                 entry point here     used for
//   --------------  ----------------------  ------------------    ---------------------
//   pixel           WIDTH                   vertex_points         points
//   material        NORMAL                  vertex_material       lines, material
//   color           NORMAL, COLOR           vertex_color          colored
//   transparent     NORMAL, COLOR, GENERAL  vertex_transparent    triangles,
//                                                                  transparent
//
// `COLOR` and `GENERAL` change only the *vertex* stage, so the three lit
// variants share one fragment shading path (`shadeLit`, see fragment.wgsl).
//
// ---------------------------------------------------------------------------
// Front-facing normals
// ---------------------------------------------------------------------------
// `fragment.glsl` flips the normal on back faces using `gl_FrontFacing`. WGSL
// has **no** `@builtin(front_face)`, so instead: `cullMode: "none"` on every
// pipeline plus a flip derived from the
// sign of `dot(normal, viewDirection)` in the fragment stage. That needs no
// per-batch "is this double-sided" knowledge, which core does not carry.
// The flip therefore lives in fragment.wgsl, not here.
//
// ---------------------------------------------------------------------------
// Baked constants
// ---------------------------------------------------------------------------
// `NMATERIALS`, `NLIGHTS` and `ROUGHNESS_STEP_COUNT` are *not* declared here.
// WGSL array lengths must be const-expressible and `override` declarations are
// variables, so they cannot size an array. `shaders.ts` therefore prepends
// them as `const` to this source, exactly as `getShader()` prepends the GLSL
// `#define` block. `shaders.ts` owns the prelude; keep the names in sync.
//
// The *active* counts are runtime `u32` uniforms (`camera.nlights`), matching
// the WebGL fragment shader, which receives `nlights` as a uniform while the
// array bound stays compiled in.

struct Camera {
  // Offset 0   -- projection * view, column-major (gl-matrix mat4 layout).
  projView: mat4x4<f32>,
  // Offset 64  -- view only; orthographic mode bypasses it.
  view: mat4x4<f32>,
  // Offset 128 -- normal matrix. A WGSL mat3x3 has a 16-byte column stride,
  //               so this occupies 48 bytes, not 36.
  norm: mat3x3<f32>,
  // Offset 176 -- runtime light count (the loop bound).
  nlights: u32,
  // Offset 180 -- IBL selected at runtime; when false the IBL path is skipped.
  ibl: u32,
  // Offset 184 -- orthographic projection flag.
  orthographic: u32,
  // Offset 192 -- viewport size in framebuffer pixels, written by
  //               `WebGPUEngine.setViewport`. Read only by
  //               `vertex_point_quad`, which must convert a point's `width`
  //               (gl_PointSize semantics: pixels) into a clip-space offset.
  //               Bytes 188..191 are struct padding, so the vec2 lands on its
  //               required 8-byte boundary.
  //
  // fragment.wgsl declares its own `Camera` copy that stops at `orthographic`
  // on purpose: the fragment stage never reads the viewport, and a uniform
  // binding only has to be large enough for each module's own struct, so the
  // two copies need not agree on size.
  viewport: vec2<f32>,
  // Total size 208 bytes (16-byte alignment pads 200 up).
}

/// One material slot. Four `vec4<f32>` = 64 bytes, matching
/// `MATERIAL_STRIDE_BYTES` in webgpu.ts, which `materialsFromLimits()`
/// divides by. `parameters` mirrors `uploadMaterial` in
/// engine/webgl/draw.ts: x=shininess, y=metallic, z=fresnel0, w=lightOn.
struct Material {
  diffuse: vec4<f32>,
  emissive: vec4<f32>,
  specular: vec4<f32>,
  parameters: vec4<f32>,
}

/// One light. Two `vec4<f32>` = 32 bytes; `vec4` rather than two `vec3` so
/// the stride has no padding ambiguity. `.w` is unused.
struct Light {
  direction: vec4<f32>,
  color: vec4<f32>,
}

/// The scene payload: materials first, then lights, in ONE storage buffer.
/// Materials sit at offset 0 and lights at `NMATERIALS * 64`.
struct SceneBuffer {
  materials: array<Material, NMATERIALS>,
  lights: array<Light, NLIGHTS>,
}

// Bindings are shared by all four pipelines and by fragment.wgsl; the
// layout lives in shaders.ts (`createBindGroupLayout`). Keeping the numbers
// here and there in sync is the one thing that must not break.
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> scene: SceneBuffer;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Eye-space position of a vertex. Orthographic mode pins it to a fixed
/// direction, exactly as the GLSL ternary does -- there is no eye offset to
/// derive a view direction from when the projection has no perspective.
fn cameraViewPosition(v: vec4<f32>) -> vec3<f32> {
  return select(vec3<f32>(0.0, 0.0, -1.0), (camera.view * v).xyz, camera.orthographic == 0u);
}

/// GLSL writes `normalize(normal*normMat)`. For a row vector times a matrix
/// that means `transpose(normMat) * normal`, and WGSL has no vector-times-
/// matrix form, so the transpose is spelled out here. `normMat` is
/// `inverse(viewMat3)` from core/camera.ts, stored column-major by gl-matrix
/// -- the same layout a WGSL `mat3x3<f32>` expects.
fn transformedNormal(n: vec3<f32>) -> vec3<f32> {
  return normalize(transpose(camera.norm) * n);
}

/// Remap clip-space depth from the WebGL convention to WebGPU's.
///
/// WebGL inherits OpenGL's NDC depth range of `[-1, 1]`; WebGPU (like Vulkan,
/// Metal and D3D) uses `[0, 1]`. Core builds `projViewMat` with gl-matrix for
/// the WebGL convention, so feeding it straight to a WebGPU pipeline puts
/// every fragment outside the platform's depth range and the rasterizer
/// discards the whole draw -- the geometry is submitted, the pipeline is
/// valid, and nothing appears.
///
/// Solving `z_ndc = (z_gl + 1) / 2` for clip space (before the perspective
/// divide) gives `z' = 0.5*z + 0.5*w`, which is what this applies.
fn remapDepth(clip: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(clip.x, clip.y, 0.5 * clip.z + 0.5 * clip.w, clip.w);
}

/// Bounds-checked material lookup. The GLSL indexes `Materials[]` directly and
/// would read whatever is there for a negative index; WebGPU's robust access
/// would return zeros instead. Clamping keeps both well-defined, and the
/// negative-index case is only meaningful in the GENERAL variant, which
/// resolves its own index before calling this.
fn materialAt(index: i32) -> Material {
  let count = i32(NMATERIALS);
  var i = index;
  if (i < 0) {
    i = 0;
  }
  if (i >= count) {
    i = count - 1;
  }
  return scene.materials[u32(i)];
}

/// Vertex output for the three lit variants (NORMAL / COLOR / GENERAL).
///
/// `materialIndex` is an `i32` carrying `@interpolate(flat)`: WGSL never
/// interpolates integers, and the current spec requires that to be stated
/// explicitly (the GLSL got it free from `flat out int MaterialIndex`). Either
/// way it reaches the fragment stage exactly.
struct LitOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) @interpolate(flat) materialIndex: i32,
  @location(1) diffuse: vec4<f32>,
  @location(2) specular: vec3<f32>,
  @location(3) roughness: f32,
  @location(4) metallic: f32,
  @location(5) fresnel0: f32,
  @location(6) emissive: vec4<f32>,
  @location(7) viewPosition: vec3<f32>,
  @location(8) normal: vec3<f32>,
}

/// Vertex output for the points variant. Only the material index crosses the
/// stage boundary: the GLSL WEBGL2 fragment re-reads
/// `Materials[MaterialIndex].emissive` rather than trusting the interpolated
/// `emissive` varying, so this port does the same in `shadePoints`.
struct PointOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) @interpolate(flat) materialIndex: i32,
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// `pixel` variant: WIDTH only. No normals, no lighting.
///
/// WebGPU has no point sprites, so `gl_PointSize` has no direct equivalent:
/// this entry point rasterizes each point as a camera-facing quad instead, with
/// the expansion done in the vertex shader and no CPU work. Two pieces make that
/// possible:
///
///   * **Instancing.** The point buffers are bound with `stepMode:
///     "instance"` (see `POSITION_WIDTH_INSTANCE_LAYOUT` in shaders.ts), so
///     `position`/`materialIndex`/`width` are fetched per *point* via
///     `@builtin(instance_index)` implicitly, while `@builtin(vertex_index)`
///     runs 0..5 and selects the quad corner. The engine draws
///     `pass.draw(6, nPoints)`.
///   * **A pixel-to-clip conversion.** `width` carries `gl_PointSize`
///     semantics -- framebuffer pixels -- so it cannot be added to a clip
///     coordinate directly. `camera.viewport` supplies the framebuffer size
///     needed to turn pixels into an NDC extent, and the result is scaled by
///     `clip.w` so the quad stays a constant size on screen under a
///     perspective projection (and is unchanged when `clip.w == 1`, i.e.
///     orthographic).
///
/// Core keeps emitting a `points` batch either way; only this stage changed.
@vertex
fn vertex_points(
  @builtin(vertex_index) corner: u32,
  @location(0) position: vec3<f32>,
  @location(2) materialIndex: i32,
  @location(4) width: f32,
) -> PointOut {
  var out: PointOut;
  var clip = camera.projView * vec4<f32>(position, 1.0);

  // Six invocations per point, two triangles tiling [-1,1]^2 without overlapping:
  //
  //   corner  0      1      2   |  3      4      5
  //   x      -1      1     -1   |  1      1     -1
  //   y      -1     -1      1   | -1      1      1
  //
  // Triangles (0,1,2) and (3,4,5) are the two halves -- area 2 each of the
  // square's 4 -- and together they are the quad. The table is the contract: a
  // select that disagrees with it loses part of every pixel, and nothing running
  // headlessly can see that. Derived with selects rather than an array lookup:
  // a `const` array indexed by a runtime value is not reliably accepted, and
  // this is two instructions either way.
  let cx = select(-1.0, 1.0, corner == 1u || corner == 3u || corner == 4u);
  let cy = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);

  // Half-extent in NDC. `width` is the full size, so halve it; the 2.0 converts
  // pixels to NDC, which spans 2 units over the viewport. Clamping the viewport
  // to >= 1 keeps a zero-sized surface from producing an infinite offset --
  // `setViewport` already floors at 1, this is the belt to its braces.
  let viewport = max(camera.viewport, vec2<f32>(1.0));
  let halfExtentNdc = (width * 0.5) * (2.0 / viewport);

  // Offset in clip space, not NDC: clip.xy == ndc.xy * clip.w, so scaling by
  // clip.w is what makes the quad screen-constant in size.
  //
  // Spelled as a whole-vector add rather than `clip.xy = ...`: naga -- the
  // validator this port gates WGSL on -- rejects a swizzle as an assignment
  // target ("invalid left-hand side of assignment"). The added vector has zero
  // z and w, so those components are unchanged and the result is the same one
  // a swizzle store would have produced.
  clip = clip + vec4<f32>(vec2<f32>(cx, cy) * halfExtentNdc * clip.w, 0.0, 0.0);

  out.clip = remapDepth(clip);
  out.materialIndex = materialIndex;
  return out;
}

/// `material` variant: NORMAL only. Every vertex uses its material's own
/// diffuse; the vertex color attribute is not read.
@vertex
fn vertex_material(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) materialIndex: i32,
) -> LitOut {
  var out: LitOut;
  let v = vec4<f32>(position, 1.0);
  out.clip = remapDepth(camera.projView * v);
  out.viewPosition = cameraViewPosition(v);
  out.normal = transformedNormal(normal);
  out.materialIndex = materialIndex;

  let m = materialAt(materialIndex);
  out.diffuse = m.diffuse;
  out.emissive = m.emissive;
  out.specular = m.specular.xyz;
  out.roughness = 1.0 - m.parameters.x;
  out.metallic = m.parameters.y;
  out.fresnel0 = m.parameters.z;
  return out;
}

/// `color` variant: NORMAL + COLOR. A material with `lightOn != 0` takes the
/// vertex color as its diffuse; otherwise the color is added to emissive and
/// the material's diffuse is kept.
///
/// The `nlights == 0` special case is preserved verbatim: with no active
/// lights the fragment stage's BRDF loop runs zero times, so the color can
/// only reach the output by going through emissive.
@vertex
fn vertex_color(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) materialIndex: i32,
  @location(3) color: vec4<f32>,
) -> LitOut {
  var out: LitOut;
  let v = vec4<f32>(position, 1.0);
  out.clip = remapDepth(camera.projView * v);
  out.viewPosition = cameraViewPosition(v);
  out.normal = transformedNormal(normal);
  out.materialIndex = materialIndex;

  let m = materialAt(materialIndex);
  out.emissive = m.emissive;
  if (m.parameters.w != 0.0) {
    out.diffuse = color;
    if (camera.nlights == 0u) {
      out.emissive = out.emissive + color;
    }
  } else {
    out.emissive = out.emissive + color;
    out.diffuse = m.diffuse;
  }
  out.specular = m.specular.xyz;
  out.roughness = 1.0 - m.parameters.x;
  out.metallic = m.parameters.y;
  out.fresnel0 = m.parameters.z;
  return out;
}

/// `transparent` variant: NORMAL + COLOR + GENERAL.
///
/// GENERAL changes the *index* convention: a non-negative index selects
/// `Materials[index - 1]` and uses the material's own diffuse, while a
/// negative index selects `Materials[-index - 1]` and may take the vertex
/// color instead (the same lightOn test as `vertex_color`).
@vertex
fn vertex_transparent(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) materialIndex: i32,
  @location(3) color: vec4<f32>,
) -> LitOut {
  var out: LitOut;
  let v = vec4<f32>(position, 1.0);
  out.clip = remapDepth(camera.projView * v);
  out.viewPosition = cameraViewPosition(v);
  out.normal = transformedNormal(normal);
  out.materialIndex = materialIndex;

  let m = materialAt(abs(materialIndex) - 1);
  out.emissive = m.emissive;
  if (materialIndex >= 0) {
    out.diffuse = m.diffuse;
  } else if (m.parameters.w != 0.0) {
    out.diffuse = color;
    if (camera.nlights == 0u) {
      out.emissive = out.emissive + color;
    }
  } else {
    out.emissive = out.emissive + color;
    out.diffuse = m.diffuse;
  }
  out.specular = m.specular.xyz;
  out.roughness = 1.0 - m.parameters.x;
  out.metallic = m.parameters.y;
  out.fresnel0 = m.parameters.z;
  return out;
}
