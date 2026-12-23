// AsyGL -- WebGPU engine: opaque-capture format probe
//
// One question has to be settled before any transparency code can use the
// capture attachment, and it is settled by measurement rather than by reading a
// spec: **can this device render into an `rgba32float` attachment?**
//
// Why that format and no other. The opaque-capture design packs the visible
// colour into rgb and the fragment's depth into alpha, because alpha is doing
// double duty -- it is both the payload and the "no opaque geometry here"
// sentinel (`capture.a == 0.0`), and the blend pass culls with `depth >=
// cap.a`. A quantised sentinel would silently mis-cull fragments within ~5e-4
// of an opaque surface, so 8-bit is off the table and half float is not a
// fallback -- there is no degraded path here, only a loud failure. `rgba32float`
// is what Vulkan uses for the same attachment (`eR32G32Sfloat` family,
// vkrender.cc:4108).
//
// It needs no device feature either, and that is the part worth being precise
// about, because two real features have similar names:
//
//   * `float32-filterable` gates *sampling* a float texture with linear
//     filtering. The blend pass reads the capture at integer pixel coordinates
//     through `textureLoad`, which is unfiltered -- so this feature is not
//     needed and must NOT be requested. Requesting it would exclude devices
//     that lack it for no benefit (it is a real enum name, so the request
//     would not even throw).
//   * `float32-blendable` gates blending *into* a float attachment. Blending is
//     already off for the capture entry and must stay off: Vulkan records that
//     VUID-VkGraphicsPipelineCreateInfo-renderPass-06041 requires
//     `blendEnable = VK_FALSE` for attachments lacking
//     `COLOR_ATTACHMENT_BLEND_BIT`, which RGBA32F generally does not have.
//
// So the format is core WebGPU, and the only honest way to confirm that is to
// ask the device. This module asks it.
//
// ---------------------------------------------------------------------------
// Why an error scope, and why this is not a vacuous check
// ---------------------------------------------------------------------------
//
// Neither failure mode throws. `createTexture()` and `beginRenderPass()` accept
// a descriptor and report the problem *asynchronously* through the device's
// validation error scope -- measured on Dawn/SwiftShader, where all three of
// these returned normally from JavaScript:
//
//   rgba32float  + RENDER_ATTACHMENT   -> no error (supported)
//   rg11b10ufloat + RENDER_ATTACHMENT  -> "incompatible with the non-renderable
//                                          format" (a color format that needs
//                                          "rg11b10ufloat-renderable")
//   depth24plus  + RENDER_ATTACHMENT   -> "not color renderable", raised while
//                                          validating colorAttachments[0]
//
// The first two are caught by `createTexture()`'s validation and the third by
// the render pass, which is why the probe does *both*: a format can be a legal
// texture and still not be a legal attachment. Without an error scope neither
// message is observable and every device would report as supported -- a probe
// that cannot fail is not a probe.
//
// The probe therefore runs inside `pushErrorScope("validation")` /
// `popErrorScope()`, which is the only channel these messages arrive on.
//
// One caution about "does not throw": that is true of the *verdict*. An
// operational failure of the probe itself can throw -- measured on
// Dawn/SwiftShader during device acquisition while the IBL bootstrap was in
// flight, where `popErrorScope()` rejected with an `OperationError`
// ("Instance dropped in popErrorScope") instead of returning an answer. Such a
// throw says nothing about `rgba32float`; `probeCaptureFormat` classifies it as
// `verified: false`, and only an error object *returned* by `popErrorScope()`
// is ever reported as a rejection.

/** The capture attachment format, and why it cannot be cheaper.
 *
 *  Exported as a constant rather than spelled out at each use so no two of them
 *  drift into `rgba16float` in one place and `rgba32float` in another -- the two
 *  are not interchangeable, because alpha carries the depth sentinel. */
export const CAPTURE_FORMAT: GPUTextureFormat = "rgba32float";

/** What the probe concluded about one device. */
export interface CaptureProbe {
  /** The format that was probed. Always {@link CAPTURE_FORMAT} today; a field
   *  rather than a constant so a future ladder has somewhere to report to. */
  format: GPUTextureFormat;
  /** True when the device accepted a render pass into `format`.
   *
   *  Read this together with {@link CaptureProbe.verified}: when the probe
   *  could not run, this is the spec's answer, not a measurement -- and it is
   *  never `false` in that case. "The device rejected the format" requires a
   *  rejection the device actually returned through `popErrorScope()`; a throw
   *  out of the probe is an operational failure, not a verdict. */
  supported: boolean;
  /** False when the probe could not be run at all: the device exposes no
   *  validation error scope (a hand-rolled test double in practice -- error
   *  scopes are core WebGPU), or an operational failure interrupted it before a
   *  verdict was read (measured on Dawn/SwiftShader: `popErrorScope()` throwing
   *  "Instance dropped in popErrorScope" during acquisition).
   *
   *  It exists so that "we did not ask" can never be mistaken for "the device
   *  said yes" -- or, worse, for "the device said no". */
  verified: boolean;
  /** The device's validation message when it rejected the format, or what
   *  interrupted the probe when {@link CaptureProbe.verified} is false. */
  reason?: string;
}

/** Probe whether `device` can render into {@link CAPTURE_FORMAT}.
 *
 *  Runs a 1x1 clear-only render pass into an attachment of that format. No
 *  shader and no draw are needed: the two failure modes above are raised while
 *  validating the texture descriptor and the attachment list, both of which
 *  happen before any pipeline is involved. Keeping the probe shader-free also
 *  keeps it independent of `shaders.ts`, so changing the render pipelines
 *  cannot silently change what this reports.
 *
 *  Never throws. A probe that breaks device acquisition would be worse than no
 *  probe: the engine renders perfectly well without exact transparency, and
 *  taking WebGPU down to WebGL over an unused attachment format would be a
 *  large, silent regression. Failures are reported through the result.
 *
 *  **Nothing else may touch the device between this function's push and pop.** An
 *  error scope has no idea whose error it is holding: whatever is pushed while one
 *  is open comes back from `popErrorScope()` as this probe's verdict, and a verdict
 *  is only ever reported as "the device rejected the format". Measured on a real
 *  device: a frame that drew inside the window built the OIT count pipeline there,
 *  and its validation error came back as a rejection of `rgba32float` -- a format
 *  that had nothing to do with it. So the caller has to serialise (see
 *  `acquireDevice`, which awaits this before the engine becomes ready), because a
 *  contaminated verdict is worse than no verdict: a false rejection makes
 *  `createCaptureView()` throw. */
export async function probeCaptureFormat(device: GPUDevice): Promise<CaptureProbe> {
  const format = CAPTURE_FORMAT;
  const unsupported = (reason: string): CaptureProbe => ({
    format,
    supported: false,
    verified: true,
    reason,
  });

  // Without an error scope there is no channel for the two messages that make
  // this probe meaningful, so say so rather than reporting a measurement that
  // was never taken.
  if (typeof device.pushErrorScope !== "function" || typeof device.popErrorScope !== "function") {
    return { format, supported: true, verified: false };
  }

  let texture: GPUTexture | null = null;
  // Whether the scope push actually landed. A throw can arrive before it, in
  // which case nothing was opened, or after it. Only in the second case may this
  // probe call `popErrorScope()` again: popping a scope it never pushed would
  // unbalance the device's stack and hand a later, unrelated probe this one's
  // error.
  let scopeOpen = false;
  try {
    await device.pushErrorScope("validation");
    scopeOpen = true;

    texture = device.createTexture({
      label: "asygl-capture-probe",
      size: [1, 1],
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const encoder = device.createCommandEncoder({ label: "asygl-capture-probe" });
    // A clear-only pass: `loadOp: "clear"` still validates the attachment's
    // format against the render pass, which is the part under test.
    encoder
      .beginRenderPass({
        colorAttachments: [
          {
            view: texture.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      })
      .end();

    // Encode only -- deliberately *not* submitted. Measured on Dawn/SwiftShader,
    // both rejections above surface from `finish()` alone, so submitting buys no
    // extra detection; and this runs during acquisition, when the same queue may
    // already be carrying the IBL bootstrap's `writeTexture` calls, so there is
    // no reason to put an unrelated command buffer into that stream.
    encoder.finish();

    const error = await device.popErrorScope();
    // The only channel a rejection can arrive on: a truthy value here is the one
    // outcome this function may report as `supported: false`.
    return error ? unsupported(error.message) : { format, supported: true, verified: true };
  } catch (error) {
    if (scopeOpen) await drainErrorScope(device);
    // A throw -- out of the scope calls or out of any call in between -- is an
    // operational failure of the probe, not a verdict about the format. The
    // measured case on Dawn/SwiftShader: `popErrorScope()` rejecting with an
    // `OperationError` during acquisition while the IBL bootstrap was in flight.
    // It is reported as "could not verify", never as "the device rejected the
    // format": a rejection the probe did not observe must not be reported.
    const message = error instanceof Error ? error.message : String(error);
    return { format, supported: true, verified: false, reason: message };
  } finally {
    texture?.destroy();
  }
}

/** Pop the error scope this probe pushed but could not pop on its own, so a
 *  failed probe leaves the device's scope stack as balanced as it can be.
 *
 *  Call only when the push actually succeeded -- see `scopeOpen` in
 *  `probeCaptureFormat`. Best-effort by construction: if the device is in a
 *  state where this throws too, there is nothing useful left to do and
 *  swallowing it is the correct behaviour -- the caller already has an outcome
 *  to report. */
async function drainErrorScope(device: GPUDevice): Promise<string | null> {
  try {
    const error = await device.popErrorScope();
    return error ? error.message : null;
  } catch {
    return null;
  }
}

/** One-line summary for the console, in the spirit of the GL backend's report
 *  of the format and driver it selected (glrender.cc:395-400).
 *
 *  Includes the adapter when one is available, because an unexplained
 *  capability difference is otherwise impossible to diagnose from a user's
 *  log -- and software rasterisers are exactly the case worth seeing. */
export function describeCaptureProbe(probe: CaptureProbe, adapterInfo?: string): string {
  const where = adapterInfo ? ` on ${adapterInfo}` : "";
  if (!probe.verified) {
    // Must not read as a rejection: an unverified probe never says "unsupported",
    // and neither may this line. Support is assumed per the spec, and a verdict
    // the device actually returned is enforced by `createCaptureView()`.
    const why = probe.reason ? ` (${probe.reason})` : "";
    return `AsyGL: opaque capture format ${probe.format} could not be probed${where}${why}; ` +
      `assuming support per the spec.`;
  }
  return probe.supported
    ? `AsyGL: opaque capture format ${probe.format} is renderable${where}.`
    : `AsyGL: opaque capture format ${probe.format} was rejected${where}: ${probe.reason ?? "?"}`;
}
