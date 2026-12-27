// AsyGL -- WebGPU OIT composite
//
// Port of `base/shaders/blend.glsl`: the last pass of the sequence and the only
// one that writes a pixel. It samples the captured opaque base, sorts each
// pixel's fragment list by descending depth, and composites back to front --
// which is what makes transparency order-independent instead of core's centroid
// sort.
//
// Unlike capture.wgsl and oit-fragment.wgsl this needs no shading, so it composes
// onto nothing but `OITParams`, which `shaders.ts` prepends. It also takes a
// generated `ARRAYSIZE`: WGSL cannot size an array from a runtime value, so the
// reference's two pre-compiled variants (`renderBase.h`: blendSmallSize 16,
// blendBigSize 128) become two modules differing in one `const`, and the engine
// picks between them from the previous frame's feedback.

/// One entry of the small-list sort stack: which fragment of the pixel's list it
/// is, and its depth. The reference keeps the same pair in a private struct.
struct BlendElement {
  index: u32,
  depth: f32,
}

@group(0) @binding(0) var opaqueCapture: texture_2d<f32>;

/// The offsets as the *store pass left them*. `sum3` writes an inclusive prefix
/// and every fragment of a pixel then decrements its entry once, so on arrival
/// here `offset[e]` is the first slot of e's region and `offset[e+1]` the first
/// slot of the next -- which is what `blend.glsl` reads (`listIndex =
/// offset[element]`, `size = offset[element+1] - listIndex`). Hence this pass
/// comes after the store: with the counters untouched, `offset[e+1]` would still
/// be the *end* of e's region and every list would be read from the wrong place.
@group(0) @binding(1) var<storage, read> offset: array<u32>;
/// PSI fragment colours (`fragmentBuffer`, 7). Read-write because the deep-stack
/// branch sorts in place, exactly as `blend.glsl`'s does.
@group(0) @binding(2) var<storage, read_write> fragmentColor: array<vec4<f32>>;
/// PSI fragment depths (`depthBuffer`). Read-write with the colours above.
@group(0) @binding(3) var<storage, read_write> fragmentDepth: array<f32>;
/// Only `stride` is read here -- the same uniform `count.wgsl` and the store pass
/// take it from, so three modules cannot index these buffers two ways.
@group(0) @binding(4) var<uniform> params: OITParams;
/// `W.background`, what a pixel with no opaque geometry composites onto. A uniform
/// of its own rather than a field of `OITParams`: that struct is a function of the
/// layout alone and is written once, while the background can change per frame.
@group(0) @binding(5) var<uniform> background: vec4<f32>;

// ---------------------------------------------------------------------------
// Vertex stage
// ---------------------------------------------------------------------------
//
// `base/shaders/screen.glsl`'s triangle -- (-1,-1), (3,-1), (-1,3) in clip space
// covers the whole [-1,1]^2 viewport with one primitive and no geometry stage. No
// vertex inputs, so the pipeline's vertex state declares no buffers.

struct BlendOut {
  @builtin(position) clip: vec4<f32>,
}

@vertex
fn vertex_blend(@builtin(vertex_index) corner: u32) -> BlendOut {
  var out: BlendOut;
  // Corner 0 is (-1,-1), 1 is (3,-1), 2 is (-1,3): one coordinate flips per
  // corner. `select` rather than an array lookup, for the reason vertex.wgsl's
  // points path gives -- a const array indexed at runtime.
  let x = select(-1.0, 3.0, corner == 1u);
  let y = select(-1.0, 3.0, corner == 2u);
  out.clip = vec4<f32>(x, y, 0.0, 1.0);
  return out;
}

// ---------------------------------------------------------------------------
// Fragment stage
// ---------------------------------------------------------------------------

/// `blend.glsl`'s `mix(outColor, color, color.a)` -- over, not under: the list is
/// walked back to front, so each fragment lands on top of what is already there.
fn blendOver(base: vec4<f32>, color: vec4<f32>) -> vec4<f32> {
  return mix(base, color, color.a);
}

@fragment
fn fragment_blend(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
  // Truncation toward zero with the same stride (`width + 1`) as count.wgsl and
  // oit-fragment.wgsl, so this indexes the lists by the arithmetic those two passes
  // produced rather than by a constant of its own.
  let x = u32(fragCoord.x);
  let y = u32(fragCoord.y);
  let element = y * params.stride + x;

  // Read once at the top, as `blend.glsl` does: there `subpassLoad` had to run in
  // uniform control flow, here nothing forces it, but one load beats three and
  // keeping the reference's shape makes the two ports comparable.
  //
  // `textureLoad`, not `textureSample`: an integer coordinate is a whole pixel by
  // construction, so no filtering is wanted -- and that is what keeps
  // `float32-filterable` irrelevant, since only sampling would need it. Both
  // ends are top-left origin: the opaque pass wrote this attachment with WebGPU's
  // `@builtin(position)`, whose y runs down, so no flip is needed.
  //
  // The third argument is the mip level, spelled out although the spec defaults it:
  // naga -- the validator this repo gates WGSL on -- wants all three here. Level 0 is
  // also the only level there is, the attachment being render-target sized.

  let cap = textureLoad(opaqueCapture, vec2<i32>(i32(x), i32(y)), 0);

  // `cap.a == 0` means nothing opaque under this pixel, and the base
  // is then the clear colour rather than black. The captured alpha is depth, never
  // the fragment's own alpha -- opaque geometry always has `linearColor.a == 1` --
  // so the base is rebuilt with a = 1.
  let opaqueDepth = cap.a;
  let opaqueBase = vec4<f32>(cap.rgb, 1.0);

  let listIndex = offset[element];
  let size = offset[element + 1u] - listIndex;
  if (size == 0u) {
    // No transparent fragment here, so the surface already holds this pixel's
    // answer. Discarding is what lets a pixel the lists do not cover keep what the
    // opaque pass drew.
    discard;
  }

  var outColor = select(background, opaqueBase, opaqueDepth != 0.0);

  // Occlusion culling happens *here*, not in the store pass: fragments behind
  // opaque geometry are counted and stored, because a fragment shader writing a
  // storage buffer cannot use early-Z. This loop is load-bearing -- without it every
  // hidden fragment would composite over the surface hiding it.
  var k = 0u;
  if (opaqueDepth != 0.0) {
    while (k < size && fragmentDepth[listIndex + k] >= opaqueDepth) {
      k += 1u;
    }
  }

  let n = size - k;
  // `n == 0` is still a write, not a discard: the pixel's answer is the opaque base
  // alone, which is what `blend.glsl` outputs. A discard would leave the surface's
  // own blend of the hidden fragments standing.
  if (n > 0u) {
    if (n <= ARRAYSIZE) {
      // ---- shallow stack: sort into a private array ------------------------
      //
      // `blend.glsl` special-cases n == 1; this does not, because the path below
      // degenerates to a single blend when one fragment survives and a second branch
      // could only disagree with it.
      var stack: array<BlendElement, ARRAYSIZE>;
      var count = 0u;

      // The first survivor seeds the stack; `n > 0` above is what makes this in
      // bounds, since some fragment survived the skip loop.
      stack[0] = BlendElement(k, fragmentDepth[listIndex + k]);
      count = 1u;
      k += 1u;

      while (k < size) {
        let d = fragmentDepth[listIndex + k];
        if (opaqueDepth != 0.0 && d >= opaqueDepth) {
          // Interleaved occlusion: the list is not depth-sorted, so a fragment behind
          // an opaque surface can appear anywhere in it.
          k += 1u;
        } else {
          // Insertion sort by descending depth. `count <= n <= ARRAYSIZE`, so the shift
          // never writes past the array: the last insertion runs with count == n-1 and
          // moves at most into slot ARRAYSIZE-1.
          var j = count;
          while (j > 0u && d > stack[j - 1u].depth) {
            stack[j] = stack[j - 1u];
            j -= 1u;
          }
          stack[j] = BlendElement(k, d);
          count += 1u;
          k += 1u;
        }
      }

      // Back to front: the stack holds descending depth, so index 0 is furthest.
      for (var i = 0u; i < count; i += 1u) {
        outColor = blendOver(outColor, fragmentColor[listIndex + stack[i].index]);
      }
    } else {
      // ---- deep stack: sort the list in place ------------------------------
      //
      // Beyond ARRAYSIZE the reference stops using private memory, insertion sorts the
      // pixel's own region and then composites while testing depth again. Ported as
      // written, including the `j > 0` bound that lets an element move anywhere in the
      // region: the culled fragments at [0,k) are never composited, and a survivor is
      // placed relative to every fragment before it.
      var i = k + 1u;
      while (i < size) {
        let temp = fragmentColor[listIndex + i];
        let d = fragmentDepth[listIndex + i];
        var j = i;
        while (j > 0u && d > fragmentDepth[listIndex + j - 1u]) {
          fragmentColor[listIndex + j] = fragmentColor[listIndex + j - 1u];
          fragmentDepth[listIndex + j] = fragmentDepth[listIndex + j - 1u];
          j -= 1u;
        }
        fragmentColor[listIndex + j] = temp;
        fragmentDepth[listIndex + j] = d;
        i += 1u;
      }

      var c = k;
      while (c < size) {
        if (opaqueDepth == 0.0 || fragmentDepth[listIndex + c] < opaqueDepth) {
          outColor = blendOver(outColor, fragmentColor[listIndex + c]);
        }
        c += 1u;
      }
    }
  }

  // Two things `blend.glsl` does at the end are deliberately not ported:
  //
  //   * `COUNT(pixel) = 0u`. It resets the counter so a frame that skips the zero
  //     shader cannot accumulate; this engine clears `count[]` every frame through
  //     `OITBuffers.resetForFrame`, which makes the store redundant -- and it would
  //     bind `count` read-write for one write nobody reads.
  //   * the perceptual (sRGB) conversion, gated on its sRGB and FXAA flags. Nothing
  //     else here applies a transfer function: fragment.wgsl works in linear space and
  //     the surface format is chosen non-srgb for that reason (see
  //     FALLBACK_SURFACE_FORMAT in webgpu.ts), so encoding would make blend's output
  //     the one gamma-shifted place in the pipeline.

  // `mix` carries a fragment's own alpha into the result, so a pixel the lists cover
  // would be presented as partly transparent and show whatever sits behind the canvas
  // through it -- the page's own background, or in an embedder a preview image laid
  // under the frame. Raising the alpha to the background's makes an opaque background
  // opaque, which is what the frame was cleared to, and leaves a translucent one be.
  outColor.a = max(outColor.a, background.a);

  return outColor;
}
