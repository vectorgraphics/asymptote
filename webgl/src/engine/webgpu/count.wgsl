// AsyGL -- WebGPU OIT fragment counting
//
// Port of `base/shaders/count.glsl`: rasterize the transparent geometry and let
// each fragment atomically increment its pixel's counter, so that `sum.wgsl`
// has per-pixel list extents to prefix-sum. It writes no colour and no depth:
// the pass's one colour target is masked off on both pipeline and pass, and it
// carries no depth attachment -- so a frame that only gets this far is
// pixel-identical to one that skips it.
//
// Three things the port has to get right:
//
//   * **Transparent geometry only.** Opaque fragments never enter these lists;
//     they are captured into an attachment instead (`base/shaders/fragment.glsl`'s
//     OPAQUECAPTURE branch), and counting them would reserve region space that is
//     never filled and inflate every pixel's list extent -- the reason the five
//     opaque count draws are gone from `AsyVkRender::refreshBuffers`. The engine
//     reaches this shader only from inside the `beginTransparentSort()` window.
//   * **The same fragment set as the pass that stores fragment colours.** Count
//     and store passes must agree exactly, or `offset[]` is decremented a
//     different number of times than it was allocated -- and over-counting does
//     not crash, it silently produces wrong pixels. So this pass carries no depth
//     attachment at all: with nothing to test against, every fragment the
//     rasterizer produces is counted, which makes the two passes agree by
//     construction rather than by matching two sets of depth state. Occlusion
//     culling belongs in the blend pass, which skips a fragment once its captured
//     depth says an opaque surface is in front (`base/shaders/blend.glsl`).
//   * **`@builtin(position)`, not `@builtin(frag_coord)`.** There is no
//     `frag_coord` builtin in WGSL and naga rejects the name. The fragment-stage
//     framebuffer coordinate is `@builtin(position)` read as an *input* -- the
//     same spelling the vertex stage uses for its output.
//
// ---------------------------------------------------------------------------
// Vertex stage
// ---------------------------------------------------------------------------
//
// A separate module cannot import vertex.wgsl's transform, so the one line that
// decides coverage is repeated here: `camera.projView * vec4(position, 1)`.
// Everything else `vertex_transparent` computes -- material lookup, normals, the
// emissive/diffuse split -- is shading, and counting does not shade.

struct Camera {
  // Offset 0 -- projection * view, column-major. The camera buffer holds more
  // (two more matrices, the scene flags, the viewport); this declares only the
  // prefix that decides coverage, so nothing here can drift from `setCamera`.
  projView: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;

/// One counter per pixel. Vulkan packs a leading `maxDepth` u32 ahead of the
/// counts in one buffer (`base/shaders/count.glsl`'s `index[]`); here it is a
/// buffer of its own, so this array begins at offset 0 with nothing ahead of it
/// whose layout has to match a struct.
@group(0) @binding(1) var<storage, read_write> count: array<atomic<u32>>;

/// `OITParams` comes from the prelude `shaders.ts` generates -- one source fixes
/// its offsets for both OIT modules, so the counting pass cannot misread the
/// buffer the reduction writes. Only `stride` is used here; see below for what
/// it is.
@group(0) @binding(2) var<uniform> params: OITParams;

struct CountOut {
  @builtin(position) clip: vec4<f32>,
}

/// Clip-space depth remap; see vertex.wgsl's `remapDepth` for why the WebGL
/// convention has to be undone before WebGPU sees it.
fn remapDepth(clip: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(clip.x, clip.y, 0.5 * clip.z + 0.5 * clip.w, clip.w);
}

@vertex
fn vertex_count(@location(0) position: vec3<f32>) -> CountOut {
  var out: CountOut;
  out.clip = remapDepth(camera.projView * vec4<f32>(position, 1.0));
  return out;
}

// ---------------------------------------------------------------------------
// Fragment stage
// ---------------------------------------------------------------------------
//
// `params.stride` is `width + 1`, not `width`. The buffers are sized from
// `(width+1)*(height+1)` pixels, exactly as `AsyVkRender::createDependentBuffers`
// computes `pixels`, so a stride of `width+1` makes every one of those slots
// addressable and the sizing formula mean what it says. The C++ shaders index
// with `width` instead, leaving that extra row unreachable; what has to agree is
// *this* engine's users of the buffer -- here, `oit.ts`'s sizing and the blend
// pass -- not the C++'s.
//
// One consequence worth recording: WebGPU's fragment coordinate counts pixels from
// the **top left**, where GL's `gl_FragCoord` starts at the bottom left. That is
// not a problem here, because both ends of this engine's pipeline are ours and
// WebGPU's `textureLoad` -- which the blend pass uses to read the opaque capture
// -- is top-left origin too. The two agree with no flip, which is one less
// reconciliation than `blend.glsl` has to do.

/// `count.glsl`'s whole body, minus its `discard`: this pass has no colour
/// attachment for a fragment to be discarded from, so the statement would do
/// here nothing that it does in GL, where the default framebuffer always exists.
@fragment
fn fragment_count(@builtin(position) fragCoord: vec4<f32>) {
  // Truncation toward zero, matching `uint(gl_FragCoord.x)`. A fragment centre
  // never lands on x == width or y == height, so the index stays inside the
  // stride's real columns.
  let x = u32(fragCoord.x);
  let y = u32(fragCoord.y);
  atomicAdd(&count[y * params.stride + x], 1u);
}
