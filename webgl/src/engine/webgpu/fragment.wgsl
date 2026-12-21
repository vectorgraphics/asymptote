// AsyGL -- WebGPU fragment stage
//
// Port of `engine/webgl/fragment.glsl`. The GLSL `COLOR` and `GENERAL`
// preprocessor options appear only in the *vertex* source, so one shading path
// serves the material, color and transparent variants alike.
//
// This file holds the shading -- `shadePoints` and `shadeLit` -- and no entry
// points of its own: `capture.wgsl` composes on to add the opaque ones and
// `oit-fragment.wgsl` the store pass's. A WGSL module cannot call an entry point,
// which is why the shading is split out from them rather than copied into each.
//
// Both stages declare the same `Camera` / `Material` / `Light` / `SceneBuffer`
// structs and the same `@group(0)` binding numbers as vertex.wgsl: a
// `GPUShaderModule` is compiled on its own, so nothing is shared between the
// two files. `shaders.ts` builds one bind group layout that matches.
//
// ---------------------------------------------------------------------------
// Front-facing normals
// ---------------------------------------------------------------------------
// `fragment.glsl` does `normal = gl_FrontFacing ? normal : -normal`. WGSL has
// **no** `@builtin(front_face)`, so this port uses option (a): every pipeline
// sets `cullMode: "none"` and the flip is derived from the sign of
// `dot(normal, viewDirection)` in `shadeLit` below.
//
// That is exact whenever the surface is not edge-on: a front-facing normal
// points toward the eye, so the dot product is positive and the normal is
// kept; a back-facing one gives a negative dot and is flipped, matching
// `gl_FrontFacing`. The one unavoidable divergence is `dot == 0` exactly,
// where the GLSL would consult the primitive's winding and this port keeps
// the normal. It is a measure-zero case (a surface perfectly edge-on to the
// eye) and the alternative -- per-primitive cullMode -- would require the
// engine to know whether a batch is double-sided, which core does not carry.
//
// ---------------------------------------------------------------------------
// IBL -- a real mipmap chain, sampled at an explicit LOD
// ---------------------------------------------------------------------------
// WebGL uploads the 9 environment images (refl0.exr, refl1w.exr ... refl8w.exr)
// as *mip levels 0..8 of one texture_2D* and samples with
// `textureLod(reflImgSampler, coord, roughness*ROUGHNESS_STEP_COUNT)`.
//
// Those assets were measured rather than assumed, and they really are a
// mipmap pyramid: level `j` is `1024/2^j x 512/2^j`, so level 8 is 4x2 (the
// `w` files are the WebGL-variant set; the plain `reflN.exr` set is for the
// Vulkan/OpenGL path and is uniformly 1024x512). That makes them valid mip
// levels of a single `texture_2d`, which is what this shader binds -- the
// faithful analog of the GLSL path, LOD selection and all.
//
// The earlier plan was to use a `texture_2d_array` with one layer per roughness
// step. That is the right shape for the *desktop* assets (11 uniformly sized
// images, which is why the C++ renderer packs them into a 3D texture) but not
// for these: an array requires every layer to share a size, so each of the nine
// levels would have to be padded up to 1024x512 -- ~36 MiB where the pyramid
// needs 5.3. Sampling by layer index would also discard the inter-level
// blending `LINEAR_MIPMAP_LINEAR` + `textureLod` gives the GLSL path.


struct Camera {
  projView: mat4x4<f32>,
  view: mat4x4<f32>,
  norm: mat3x3<f32>,
  /// Offset 176: runtime light count. Mirrors the loop bound in vertex.wgsl.
  nlights: u32,
  /// Offset 180: IBL selected at runtime; when false this path is skipped.
  ibl: u32,
  /// Offset 184: orthographic projection flag.
  orthographic: u32,
}

struct Material {
  diffuse: vec4<f32>,
  emissive: vec4<f32>,
  specular: vec4<f32>,
  /// x=shininess, y=metallic, z=fresnel0, w=lightOn.
  parameters: vec4<f32>,
}

struct Light {
  direction: vec4<f32>,
  color: vec4<f32>,
}

struct SceneBuffer {
  materials: array<Material, NMATERIALS>,
  lights: array<Light, NLIGHTS>,
}

// Binding numbers must match vertex.wgsl and `createBindGroupLayout`.
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> scene: SceneBuffer;

// IBL bindings. Samplers first, then the textures they sample.
@group(0) @binding(2) var reflBRDFSampler: sampler;
@group(0) @binding(3) var diffuseSampler: sampler;
@group(0) @binding(4) var reflImgSampler: sampler;
/// The reflection environment: one mip level per roughness step, sampled at an
/// explicit LOD (see the header note above).
@group(0) @binding(5) var reflImg: texture_2d<f32>;
@group(0) @binding(6) var diffuseMap: texture_2d<f32>;
@group(0) @binding(7) var brdfMap: texture_2d<f32>;

const pi: f32 = 3.141592653589793;
const piInv: f32 = 1.0 / pi;
const twopi: f32 = 2.0 * pi;
const twopiInv: f32 = 1.0 / twopi;

// ---------------------------------------------------------------------------
// Stage inputs
// ---------------------------------------------------------------------------

/// Vertex output for the points variant (see `PointOut` in vertex.wgsl).
struct PointIn {
  @location(0) @interpolate(flat) materialIndex: i32,
}

/// Vertex output for the three lit variants (see `LitOut` in vertex.wgsl).
/// Locations must match `LitOut` field for field.
struct LitIn {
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

/// The per-fragment shading state the BRDF helpers need. The GLSL kept this in
/// mutable globals (`normal`, `Roughness2`, ...) assigned in `main`; WGSL
/// takes them as a parameter so the helpers stay pure.
struct Surface {
  normal: vec3<f32>,
  diffuse: vec4<f32>,
  specular: vec3<f32>,
  emissive: vec4<f32>,
  roughness: f32,
  /// `roughness*roughness`, the GLSL's `Roughness2` global.
  roughness2: f32,
  metallic: f32,
  fresnel0: f32,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// IBL (the maps are 1x1 placeholders until setIBLMaps() replaces them, which
// is why this path is gated on `camera.ibl`)
// ---------------------------------------------------------------------------

/// (x,y,z) -> (r, theta, phi).
/// theta -> [0,pi]: colatitude.  phi -> [-pi,pi]: longitude.
///
/// The y/z swap is deliberate and comes straight from the GLSL: the
/// environment images are stored with their axes permuted. Do not "fix" it.
fn cart2sphere(cart: vec3<f32>) -> vec3<f32> {
  let x = cart.x;
  let y = cart.z;
  let z = cart.y;

  let r = length(cart);
  let theta = select(0.0, acos(z / r), r > 0.0);
  let phi = atan2(y, x);

  return vec3<f32>(r, theta, phi);
}

fn normalizedAngle(cartVec: vec3<f32>) -> vec2<f32> {
  var sphericalVec = cart2sphere(cartVec);
  sphericalVec.y = sphericalVec.y * piInv;
  sphericalVec.z = 0.75 - sphericalVec.z * twopiInv;
  return sphericalVec.zy;
}

fn iblColor(s: Surface, viewDir: vec3<f32>) -> vec3<f32> {
  let normal = s.normal;
  let iblDiffuse =
      s.diffuse.rgb * textureSample(diffuseMap, diffuseSampler, normalizedAngle(normal)).rgb;

  let reflectVec = normalize(reflect(-viewDir, normal));
  let reflCoord = normalizedAngle(reflectVec);

  // The direct analog of the GLSL `textureLod(reflImgSampler, reflCoord,
  // roughness*ROUGHNESS_STEP_COUNT)`. `textureSampleLevel` takes a *float* LOD
  // and interpolates between the two mip levels straddling it, which is what
  // `LINEAR_MIPMAP_LINEAR` + `textureLod` did on the GL path -- that blending is
  // what keeps roughness transitions smooth, so it is worth preserving rather
  // than truncating to a discrete level.
  //
  // The clamp reproduces the `TEXTURE_MAX_LOD`/`TEXTURE_MIN_LOD` parameters the
  // GL texture carried (0 and ROUGHNESS_STEP_COUNT): WebGPU has no per-texture
  // LOD bounds, so the range has to be enforced at the sample site. Without it a
  // roughness above 1.0 would read past the last level.
  let lod = clamp(s.roughness * ROUGHNESS_STEP_COUNT, 0.0, f32(IBL_MIP_LEVELS - 1u));
  // Four arguments, not five: the `texture_2d_array` form this replaced took a
  // trailing `array_index`, and a `texture_2d` selects its level by the LOD
  // alone. Leaving the extra `0.0` behind is not a no-op -- naga resolves it
  // against the array overload and fails to coerce it to `i32`.
  let iblRefl = textureSampleLevel(reflImg, reflImgSampler, reflCoord, lod).rgb;

  let iblBrdf =
      textureSample(brdfMap, reflBRDFSampler, vec2<f32>(dot(normal, viewDir), s.roughness)).rg;
  let specularMultiplier = s.fresnel0 * iblBrdf.x + iblBrdf.y;
  let dielectric = iblDiffuse + specularMultiplier * iblRefl;
  let metal = s.diffuse.rgb * iblRefl;
  return mix(dielectric, metal, s.metallic);
}

// ---------------------------------------------------------------------------
// BRDF (physical based shading using the UE4 model, as in the GLSL)
// ---------------------------------------------------------------------------

fn ndfTrg(s: Surface, h: vec3<f32>) -> f32 {
  let ndoth = max(dot(s.normal, h), 0.0);
  let alpha2 = s.roughness2 * s.roughness2;
  let denom = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
  return select(0.0, alpha2 / (denom * denom), denom != 0.0);
}

fn ggxGeom(s: Surface, v: vec3<f32>) -> f32 {
  let ndotv = max(dot(v, s.normal), 0.0);
  let ap = 1.0 + s.roughness2;
  let k = 0.125 * ap * ap;
  return ndotv / ((ndotv * (1.0 - k)) + k);
}

fn geom(s: Surface, v: vec3<f32>, l: vec3<f32>) -> f32 {
  return ggxGeom(s, v) * ggxGeom(s, l);
}

fn fresnel(h: vec3<f32>, v: vec3<f32>, fresnel0: f32) -> f32 {
  let a = 1.0 - max(dot(h, v), 0.0);
  let b = a * a;
  return fresnel0 + (1.0 - fresnel0) * b * b * a;
}

fn brdf(s: Surface, viewDirection: vec3<f32>, lightDirection: vec3<f32>) -> vec3<f32> {
  let lambertian = s.diffuse.rgb;
  let h = normalize(lightDirection + viewDirection);

  let omegain = max(dot(viewDirection, s.normal), 0.0);
  let omegaln = max(dot(lightDirection, s.normal), 0.0);

  let D = ndfTrg(s, h);
  let G = geom(s, viewDirection, lightDirection);
  let F = fresnel(h, viewDirection, s.fresnel0);

  let denom = 4.0 * omegain * omegaln;
  let rawReflectance = select(0.0, (D * G) / denom, denom > 0.0);

  let dielectric = mix(lambertian, rawReflectance * s.specular, F);
  let metal = rawReflectance * s.diffuse.rgb;

  return mix(dielectric, metal, s.metallic);
}

// ---------------------------------------------------------------------------
// Shading, split from the entry points that output it
// ---------------------------------------------------------------------------
//
// `shadePoints`/`shadeLit` compute a fragment's colour; the entry points below
// only decide what to do with it. The split exists because two other sources are
// composed onto this one by `shaders.ts` -- `capture.wgsl`, whose entry points
// write the shaded colour *and* the window depth into the opaque-capture
// attachment, and `oit-fragment.wgsl`, whose entry point stores the colour in a
// PSI list -- and a WGSL module cannot call an entry point. Copying the BRDF
// into either of them is what this rules out.

/// Unlit points: the material's emissive, straight from the storage buffer.
///
/// The GLSL WEBGL2 fragment re-read `Materials[MaterialIndex].emissive` rather
/// than using the interpolated `emissive` varying, so this does too -- which
/// is why `PointIn` carries only the (flat) material index.
fn shadePoints(in: PointIn) -> vec4<f32> {
  return materialAt(in.materialIndex).emissive;
}

/// The lit path shared by the material, color and transparent pipelines.
fn shadeLit(in: LitIn) -> vec4<f32> {
  // `nlights` is a runtime uniform, so switching to unlit rendering (e.g.
  // outline mode) needs no shader recompilation -- same as the GLSL.
  if (camera.nlights == 0u) {
    return in.emissive;
  }

  var normal = normalize(in.normal);
  // See the header: `gl_FrontFacing` has no WGSL builtin.
  let viewDir = -normalize(in.viewPosition);
  normal = select(-normal, normal, dot(normal, viewDir) >= 0.0);

  let s = Surface(
    normal,
    in.diffuse,
    in.specular,
    in.emissive,
    in.roughness,
    in.roughness * in.roughness,
    in.metallic,
    in.fresnel0,
  );

  var color: vec3<f32>;
  if (camera.ibl != 0u) {
    color = iblColor(s, viewDir);
  } else {
    color = in.emissive.rgb;
    // The GLSL looped to the compiled-in bound and broke at the runtime count.
    // Clamping to NLIGHTS reproduces that exactly: a runtime count above the
    // array bound can never read past the end.
    let count = min(camera.nlights, NLIGHTS);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
      let li = scene.lights[i];
      let L = li.direction.xyz;
      let cosTheta = max(dot(normal, L), 0.0);
      let radiance = cosTheta * li.color.xyz;
      color = color + brdf(s, viewDir, L) * radiance;
    }
  }
  return vec4<f32>(color, in.diffuse.a);
}
