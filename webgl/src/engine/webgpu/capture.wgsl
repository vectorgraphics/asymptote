// AsyGL -- WebGPU opaque capture
//
// Port of `base/shaders/fragment.glsl`'s OPAQUECAPTURE branch, whose whole body
// is one line:
//
//     captureOut = vec4(linearColor.rgb, gl_FragCoord.z);
//
// ---------------------------------------------------------------------------
// This is a tail, not a module
// ---------------------------------------------------------------------------
//
// `shaders.ts` composes it onto the end of fragment.wgsl to build one module
// instead of creating a `GPUShaderModule` of its own: a WGSL module is
// self-contained, there is no import, so a separate one would have to carry its
// own copy of `shadeLit`. Duplicating the BRDF is what this rules out. What
// this file adds is entry points, which is all the GLSL ifdef ever changed here.
//
// ---------------------------------------------------------------------------
// Two entry points, because only opaque geometry may be captured
// ---------------------------------------------------------------------------
//
// The capture attachment is the *opaque base*: alpha carries the window depth of
// the winner, and `alpha == 0` means "nothing opaque under this pixel". A
// transparent fragment writing into it would record a depth for
// geometry that is not opaque, and blend's skip test (`depth >= cap.a`) would
// then cull transparent fragments against -- at best -- each other.
//
// So `fragment_lit_capture` and `fragment_points_capture` are the only entry
// points the surface pipelines name: every variant built for the frame's opaque
// pass writes both attachments, and nothing is drawn inside the transparency
// window any more. That is the WGSL form of the GLSL ifdef -- the pipeline
// descriptor picks the entry point.
//
// Both variants exist because points must be captured too. Points take no PSI path at all
// but still have to be captured: putting the capture inside the point guard is
// what produced the occlusion bug 883dda66d fixed, and a pixel covered only by a
// point would otherwise composite over the background instead of over the point.
// WebGPU rasterizes points as quads through `vertex_points`, so this is one shader
// path rather than two -- but the reason the rule exists still holds.
//
// ---------------------------------------------------------------------------
// What goes in each channel
// ---------------------------------------------------------------------------
//
// Location 0 is the surface: the same value an opaque fragment would have written
// there itself, which is what makes a second attachment worth its cost -- the
// surface is always right and the composite overwrites the pixels that have a
// transparent list.
//
// Location 1 is `vec4(rgb, depth)` into `rgba32float`. Full precision is not a
// preference: alpha is both the sentinel and blend's skip test, so a quantised
// capture would mis-cull fragments within about 5e-4 of an opaque surface. No
// blending on this target either -- see `captureTarget` in shaders.ts.
//
// `@builtin(position)` read as a fragment input is the framebuffer coordinate;
// there is no `frag_coord` builtin and naga rejects that name. Its `.z` is
// window-space normalized depth in [0,1] -- what `gl_FragCoord.z` was in GLSL --
// and its y runs down from the top left rather than up. Neither matters here:
// both ends of this pipeline are ours, and blend reads the capture with
// `textureLoad`, which is top-left origin too.

/// The opaque pass's two colour outputs, in attachment order.
struct CaptureOut {
  @location(0) color: vec4<f32>,
  @location(1) capture: vec4<f32>,
}

/// The lit opaque path: material, color and triangles batches.
@fragment
fn fragment_lit_capture(
  in: LitIn,
  @builtin(position) fragCoord: vec4<f32>,
) -> CaptureOut {
  let shaded = shadeLit(in);
  return CaptureOut(shaded, vec4<f32>(shaded.rgb, fragCoord.z));
}

/// The points opaque path. Points never enter the PSI lists, so there is no
/// store-pass counterpart to this one -- only the capture.
@fragment
fn fragment_points_capture(
  in: PointIn,
  @builtin(position) fragCoord: vec4<f32>,
) -> CaptureOut {
  let shaded = shadePoints(in);
  return CaptureOut(shaded, vec4<f32>(shaded.rgb, fragCoord.z));
}

// ---------------------------------------------------------------------------
// The same two paths with the second attachment left out
// ---------------------------------------------------------------------------
//
// A scene Asymptote says has nothing to composite needs no opaque base, and the
// attachment that base would live in is a canvas-sized `rgba32float`. These are
// the same two shaders minus location 1 -- the same `shadeLit` and `shadePoints`,
// so a picture cannot come out different between the two spellings. Which one a
// frame draws with is the pipeline's choice, as it always was here.

/// The lit path of a frame that will never be composited.
@fragment
fn fragment_lit(in: LitIn) -> @location(0) vec4<f32> {
  return shadeLit(in);
}

/// The points path of a frame that will never be composited.
@fragment
fn fragment_points(in: PointIn) -> @location(0) vec4<f32> {
  return shadePoints(in);
}
