// AsyGL -- WebGPU PSI store
//
// Port of the TRANSPARENT branch of `base/shaders/fragment.glsl`, which is five
// lines:
//
//     uint pixel     = uint(gl_FragCoord.y)*push.constants[1] + uint(gl_FragCoord.x);
//     uint element   = INDEX(pixel);
//     uint listIndex = atomicAdd(offset[element], -1u) - 1u;
//     fragment[listIndex] = linearColor;  depth[listIndex] = gl_FragCoord.z;
//     discard;
//
// Like capture.wgsl this is a *tail*, composed onto fragment.wgsl by
// `shaders.ts` rather than compiled as a module of its own, for the same reason:
// a WGSL module cannot import, and a second copy of `shadeLit` is what this
// rules out. It also needs `OITParams`, which `shaders.ts` prepends as
// `oitParamsStruct()` -- the same struct `count.wgsl` and `sum.wgsl` get.
//
// ---------------------------------------------------------------------------
// Bindings: group 1, so the scene's group is untouched
// ---------------------------------------------------------------------------
//
// The store pass draws with the same vertex stage and the same per-batch scene
// bind group as the surface draw it replays -- group 0 is `createBindGroupLayout`
// verbatim -- so the PSI buffers go in a second bind group rather than widening
// the first. Every opaque batch would otherwise have to bind four buffers it
// never reads, and rebuild them all when a resize recreates them.
//
// `params` is the *same* uniform buffer `count.wgsl` reads its stride from, which
// is what makes the two passes agree on indexing by construction rather than by
// two constants matching: `stride` is `width + 1` here and there.
//
// ---------------------------------------------------------------------------
// No pixel written, and therefore no discard
// ---------------------------------------------------------------------------
//
// The GLSL's `discard` exists because a fragment that reaches the lists must not
// also reach the default framebuffer, which always exists. This pass's one colour
// attachment is masked off on both the pipeline and the pass, so there is nothing
// to discard from and the statement would do nothing -- same reasoning as
// count.wgsl's header.
//
// No depth attachment either, deliberately. A fragment shader that writes a
// storage buffer cannot use early-Z, because those writes are not discardable, so
// a depth test here would mask nothing while making this pass's fragment set
// depend on depth state the count pass does not have. With no depth attachment
// there is nothing to test against, and the two passes see exactly the same
// fragments by construction -- and that agreement is the highest-risk thing in
// this port: over-counting does not crash, it silently produces wrong pixels.
// Occlusion culling belongs in the composite, which skips a fragment once the
// captured depth says an opaque surface is in front.
//
// ---------------------------------------------------------------------------
// What is stored
// ---------------------------------------------------------------------------
//
// The colour is `shadeLit`'s output -- the linear value the surface would have
// shown, which is what `fragment[listIndex] = linearColor` stores in GLSL. The
// depth is `fragCoord.z`, the same window-space value capture.wgsl writes into
// the capture attachment's alpha, so blend's skip test compares like with like.

// Declared as atomics because the decrement is one: WGSL has no `atomicAdd` on a
// plain `u32` field, and the byte layout is unchanged either way -- still one u32
// per pixel, which is why `sum.wgsl` can bind the same buffer as a plain
// `array<u32>` in its own module.
@group(1) @binding(0) var<storage, read_write> offset: array<atomic<u32>>;
/// PSI fragment colours, one `vec4` per fragment.
///
/// Read-write rather than write-only: naga rejects a `var<storage, write>` field
/// outright, so the access mode says nothing about intent here. The layout entry
/// is the same either way.
@group(1) @binding(1) var<storage, read_write> fragmentColor: array<vec4<f32>>;
/// PSI fragment depths, one `f32` each.
@group(1) @binding(2) var<storage, read_write> fragmentDepth: array<f32>;
/// The reduce-params uniform: only `stride` is read here.
@group(1) @binding(3) var<uniform> params: OITParams;

/// The transparent path: shade, take a slot in this pixel's list, store.
///
/// No return value -- the pass has no colour attachment for one to go to.
@fragment
fn fragment_oit_store(
  in: LitIn,
  @builtin(position) fragCoord: vec4<f32>,
) {
  let shaded = shadeLit(in);

  // Truncation toward zero, as in count.wgsl: a fragment centre never lands on
  // x == width or y == height, so the index stays inside the stride's columns.
  let x = u32(fragCoord.x);
  let y = u32(fragCoord.y);
  let element = y * params.stride + x;

  // `offset[element]` is the inclusive prefix sum, so it points one past this
  // pixel's last slot; decrementing and taking the pre-decrement value walks the
  // region backwards. The subtraction cannot underflow while this pass sees the
  // fragment set the count pass counted -- every counted fragment decrements
  // exactly once, so the counter is still >= 1 for each of them -- and if that
  // ever stops holding, u32 wrap-around writes near the end of the buffer rather
  // than reporting anything. That silence is why the two passes carry no depth
  // attachment above.
  let slot = atomicAdd(&offset[element], 0xffffffffu) - 1u;

  fragmentColor[slot] = shaded;
  fragmentDepth[slot] = fragCoord.z;
}
