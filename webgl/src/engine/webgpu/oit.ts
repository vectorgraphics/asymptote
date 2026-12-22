// AsyGL -- WebGPU engine: order-independent transparency buffers
//
// The PSI buffer set: allocation, growth, per-frame reset and feedback
// readback, mirroring `AsyVkRender::createDependentBuffers` and
// `resizeFragmentBuffer`, with unit tests on sizing and growth against a stubbed
// device.
//
// `webgpu.ts` owns it: `runOITCountPass()` resets it, counts into it and reduces
// it, and `compositeDeferred()` grows it from the feedback and reads that back.
// The API is shaped by what those two need -- dispatch counts, buffer handles for
// bind groups, a reset that can be encoded at the head of a transparent sequence
// -- and each piece cites the reference it comes from.
//
// ---------------------------------------------------------------------------
// What is ported, and what is not
// ---------------------------------------------------------------------------
//
// The layout is Vulkan's (`vkrender.cc:2864-2877`, mirrored by GL at
// `glrender.cc:1046-1076`). Porting from GL rather than Vulkan does not apply
// here: this is the part of the design where the two agree line for line, so
// Vulkan is quoted directly.
//
// Two things Vulkan carries are **not** ported, both deliberately:
//
//   * `opaqueColor[]` and `opaqueDepth[]`: the capture attachment replaces both
//     at 16 B/px, the same footprint as the old 16 B + 4 B pair, at full
//     precision, and it already exists.
//   * the `indexBuffer` behind `GPUcompress`. Off by default
//     (`settings.cc:1845-1847`), and it would add a
//     whole second indexing path for a feature this port does not carry.
//
// ---------------------------------------------------------------------------
// Two WebGPU facts that shape the code, both verified rather than assumed
// ---------------------------------------------------------------------------
//
// **`clearBuffer()` is a command, not a queue operation.** It lives on
// `GPUCommandEncoder`, alongside `copyBufferToBuffer`, and it needs
// `GPUBufferUsage.COPY_DST` with `offset`/`size` multiples of 4. That is
// better than Vulkan's arrangement, where `zeroTransparencyBuffers()`
// (`vkrender.cc:672-679`) opens a command buffer of its own and so has to be
// kept clear of the frame's in-flight work by construction. Here the reset is
// encoded into the frame's own stream, which orders it before the count
// dispatch for free.
//
// **A storage buffer cannot be mapped for reading.** 5.1.2 of the spec is
// explicit that `MAP_READ` "may only be combined with `COPY_DST`", so the
// feedback buffer -- written by `sum3` through a storage binding -- cannot also
// be `MAP_READ`. The readback therefore goes through a staging buffer:
// `copyBufferToBuffer` into one created `COPY_DST | MAP_READ`, then `mapAsync`
// on that. See `encodeFeedbackCopy`/`readFeedback`.

// ---------------------------------------------------------------------------
// Compute geometry
// ---------------------------------------------------------------------------

/** `GPUlocalSize`, default 256 (`settings.cc:1848-1849`).
 *
 *  A *default*, not a constant to copy. `sum2` dispatches a **single**
 *  workgroup of `localSize` threads that loops `blockSize` times
 *  (`base/shaders/sum2.glsl`), so `localSize` is bounded by what the device
 *  will actually run in one workgroup -- see {@link resolveWorkgroupSizes}. */
export const DEFAULT_LOCAL_SIZE = 256;

/** `GPUblockSize`, default 8 (`settings.cc:1850-1851`).
 *
 *  Not derived from any limit: nothing in `GPULimits` speaks to it, and
 *  `sum3.glsl`'s bank-conflict stride is `LOCALSIZE/BLOCKSIZE`, which only has
 *  to divide. Both are validated powers of two by `checkpow2` in the C++
 *  settings; 8 divides every power of two >= 8, so no constraint binds. */
export const DEFAULT_BLOCK_SIZE = 8;

/** Smallest workgroup size a conformant device need support.
 *
 *  The compatibility-mode default of both `maxComputeWorkgroupSizeX` and
 *  `maxComputeInvocationsPerWorkgroup` (the spec's limits table gives 256/128
 *  for the two columns). Two uses:
 *
 *   - it is why {@link DEFAULT_LOCAL_SIZE} cannot be copied blindly: the
 *     compatibility feature level guarantees only that
 *     `maxComputeWorkgroupSizeX` is >= 128, so a hardcoded 256 would dispatch
 *     more threads per workgroup than such a device accepts;
 *   - it is the fallback for a limit a device does not report at all, so an
 *     unreported limit can never be read as "unbounded". */
const MIN_REPORTED_WORKGROUP_LIMIT = 128;

/** Floor for the derived `localSize`, below which this module gives up.
 *
 *  Purely defensive: 32 is far under anything a conformant device reports, so
 *  reaching it means the device is reporting less than its own guaranteed
 *  minimum. A floor rules out a silently useless workgroup size, and keeps
 *  `sum3.glsl`'s `LOCALSIZE/BLOCKSIZE` stride meaningful, since BLOCK_SIZE (8)
 *  must divide LOCALSIZE. */
const MIN_LOCAL_SIZE = 32;

/** The slice of `GPULimits` this module reads. A real `GPUDevice.limits`
 *  satisfies it structurally; a unit test can build one without faking every
 *  member `GPULimits` requires. Same shape as `MaterialLimits` in
 *  `webgpu.ts`, for the same reason. */
export interface OITLimits {
  maxComputeWorkgroupSizeX?: number;
  maxComputeInvocationsPerWorkgroup?: number;
  maxStorageBufferBindingSize?: number;
  maxBufferSize?: number;
}

/** The compute geometry every buffer size below is derived from. */
export interface OITWorkgroupSizes {
  /** Threads per workgroup; `sum1`/`sum3` stride by it, `sum2`'s single
   *  workgroup is exactly this wide. */
  localSize: number;
  /** Counts each thread accumulates per workgroup (`sum1`'s inner loop). */
  blockSize: number;
  /** `localSize * blockSize`: the span of `count[]` one workgroup covers, and
   *  the unit the pixel count is rounded up to. */
  groupSize: number;
}

/** The spec's default storage ceiling, used when a device reports no limit.
 *
 *  Keeping the ceiling finite matters: an "unbounded" capacity would let a
 *  large scene ask for an allocation the device cannot bind, and
 *  `createBuffer` returns an invalid object rather than throwing -- the exact
 *  silent-failure mode `materialsFromLimits()` in `webgpu.ts` was written to
 *  avoid. */
export const DEFAULT_STORAGE_BUFFER_BINDING_SIZE = 134217728; // 128 MiB
export const DEFAULT_MAX_BUFFER_SIZE = 268435456; // 256 MiB

/** Largest power of two <= `n`.
 *
 *  Both workgroup dimensions must be powers of two: `sum1`/`sum2`/`sum3` all
 *  reduce with a Hillis-Steele loop that doubles a shift each iteration, which
 *  is only correct for a power-of-two thread count. The C++ settings reject
 *  non-powers-of-two outright (`checkpow2`); rounding down is the WebGPU
 *  equivalent of clamping to what the device allows. */
function pow2Floor(n: number): number {
  let value = 1;
  while (value * 2 <= n) value *= 2;
  return value;
}

/** A limit that is present and positive, or the fallback. Treats 0, NaN and
 *  negative as absent rather than as a real bound: a device reporting them is
 *  broken, and clamping to zero would produce a zero-sized workgroup. */
function reportedLimit(value: number | undefined, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : fallback;
}

/**
 * Derive the compute geometry from the device's limits.
 *
 * Two limits bind `localSize`, and neither is the one the C++ code checks:
 *
 *   - `maxComputeWorkgroupSizeX` bounds the X dimension of a workgroup;
 *   - `maxComputeInvocationsPerWorkgroup` bounds the *product* of the three
 *     dimensions, so it bounds a 1-D dispatch just as tightly and can be the
 *     smaller of the two. The adapter guarantees only relate the two to each
 *     other (`maxComputeWorkgroupSizeX <=
 *     maxComputeInvocationsPerWorkgroup`), not to any absolute value.
 *
 * `blockSize` is left alone: no limit speaks to it, and shrinking it would
 * only change how many workgroups the dispatch needs.
 *
 * Not consulted: `maxComputeWorkgroupStorageSize`. `sum2` declares
 * `localSum[groupSize]` and `sum3` a shuffle array of the same order, roughly
 * `(groupSize + 3*localSize)` u32 in total -- about 11 KiB at the defaults,
 * inside the 16 KiB that limit has by default, and clamping `localSize` down
 * only shrinks it. Every adapter must support the defaults or better, so this
 * cannot bind on a conformant device, and `sum.wgsl`'s workgroup arrays are well
 * inside what it costs.
 */
export function resolveWorkgroupSizes(
  limits: OITLimits | null | undefined
): OITWorkgroupSizes {
  const workgroupX = reportedLimit(limits?.maxComputeWorkgroupSizeX, MIN_REPORTED_WORKGROUP_LIMIT);
  const invocations = reportedLimit(
    limits?.maxComputeInvocationsPerWorkgroup,
    MIN_REPORTED_WORKGROUP_LIMIT
  );
  const localSize = pow2Floor(Math.min(DEFAULT_LOCAL_SIZE, workgroupX, invocations));
  if (localSize < MIN_LOCAL_SIZE) {
    // Not a fallback: a device below its own guaranteed minimum is
    // broken, and continuing would dispatch a workgroup the shader's
    // reductions do not fit.
    throw new Error(
      `AsyGL: device reports maxComputeWorkgroupSizeX=` +
        `${limits?.maxComputeWorkgroupSizeX} and ` +
        `maxComputeInvocationsPerWorkgroup=` +
        `${limits?.maxComputeInvocationsPerWorkgroup}, too small to run a ` +
        `${MIN_LOCAL_SIZE}-thread OIT workgroup.`
    );
  }
  return { localSize, blockSize: DEFAULT_BLOCK_SIZE, groupSize: localSize * DEFAULT_BLOCK_SIZE };
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/** Bytes per entry of the PSI fragment buffer: a `vec4<f32>` colour
 *  (`base/shaders/fragment.glsl:318`, `fragment[listIndex]=linearColor`). */
export const FRAGMENT_STRIDE_BYTES = 16;

/** Bytes per entry of the PSI depth buffer: one `f32`
 *  (`depth[listIndex]=gl_FragCoord.z`). */
export const DEPTH_STRIDE_BYTES = 4;

/** Bytes in the feedback buffer: `size` and `fragments`, two u32
 *  (`base/shaders/sum3.glsl`, binding 3). See {@link OITFeedback}. */
export const FEEDBACK_SIZE_BYTES = 8;

/** Bytes in the reduce-params uniform: four u32, the last of them padding.
 *
 *  WGSL has no push constants, so the two values `sum2.glsl`/`sum3.glsl` take as
 *  push constants ride in a uniform buffer instead -- see
 *  {@link OITBuffers.reduceParamsBuffer}. Padded to 16 bytes because that is the
 *  alignment a uniform variable wants. */
export const OIT_PARAMS_BYTES = 16;

/** Byte offset of `stride` within the reduce-params uniform. */
export const OIT_PARAMS_STRIDE_OFFSET = 0;

/** Byte offset of `blockSize` within the reduce-params uniform. */
export const OIT_PARAMS_BLOCK_SIZE_OFFSET = 4;

/** Byte offset of `finalIndex` within the reduce-params uniform. */
export const OIT_PARAMS_FINAL_INDEX_OFFSET = 8;

/**
 * Row stride of `count[]`, in pixels: `width + 1`.
 *
 * The buffers are sized from `(width+1)*(height+1)` pixels, exactly as
 * `AsyVkRender::createDependentBuffers` computes `pixels`, so a stride of
 * `width+1` makes every one of those slots addressable and the sizing formula
 * mean what it says. `count.wgsl` indexes with this value, and the blend pass
 * that reads these lists has to too.
 *
 * The C++ shaders index with `width`, leaving that extra row unreachable slack.
 * Diverging is deliberate and local: what has to agree is this engine's three
 * users of the buffer -- the sizing below and the two shaders -- not the C++'s.
 */
export function countStride(width: number): number {
  return Math.max(0, Math.floor(width)) + 1;
}

/** Byte offset of `size` within the feedback buffer. */
export const FEEDBACK_SIZE_OFFSET = 0;

/** Byte offset of `fragments` within the feedback buffer. */
export const FEEDBACK_FRAGMENTS_OFFSET = 4;

/** Bytes in Vulkan's leading `maxDepth` entry, which this module splits into a
 *  buffer of its own for WebGPU. */
export const MAX_DEPTH_BYTES = 4;

/** Growth factor: `floor(11/10 * fragments)` (`vkrender.cc:4516`, mirrored at
 *  `glrender.cc:1027`). Headroom so that a scene which grows slowly does not
 *  reallocate -- and rebind -- on every frame. */
const GROWTH_NUMERATOR = 11;
const GROWTH_DENOMINATOR = 10;

/**
 * The pixel count the buffers are sized for: `(width+1)*(height+1)`.
 *
 * **Not `width*height`**, and it is the one number in the
 * module that is easy to "simplify" into a bug. Vulkan computes it exactly
 * this way (`vkrender.cc:2864`, `pixels=(backbufferExtent.width+1)*
 * (backbufferExtent.height+1)`), and GL does the same (`glrender.cc:1046`).
 *
 * The extra row and column are slack for the round-up below, not for a pixel
 * that exists: no fragment rasterizes at x == width or y == height, since
 * `count.glsl` indexes with `floor(gl_FragCoord.xy)` and a fragment centre
 * stays inside its own pixel. What needs the slack is `sum1`/`sum3`, which
 * walk `count[]` in whole workgroups of `groupSize` and so read past the last
 * real pixel by up to `groupSize-1`; sizing for `width*height` would leave
 * those reads outside the allocation.
 */
export function oitPixelCount(width: number, height: number): number {
  const w = Math.max(0, Math.floor(width));
  const h = Math.max(0, Math.floor(height));
  return (w + 1) * (h + 1);
}

/** Everything the buffer set needs for one canvas size, derived. */
export interface OITLayout {
  width: number;
  height: number;
  /** `(width+1)*(height+1)` -- see {@link oitPixelCount}. */
  pixels: number;
  localSize: number;
  blockSize: number;
  groupSize: number;
  /** `G = ceil(pixels/groupSize)`: how many workgroups `sum1` and `sum3`
   *  dispatch, and therefore how many entries of `globalSum[]` are written. */
  workgroups: number;
  /** `Pixels = groupSize*G`: the pixel count rounded up to whole workgroups.
   *  Every fixed-size buffer below is sized from this, not from `pixels`. */
  paddedPixels: number;
  /** `count[]`, one u32 per padded pixel. */
  countBytes: number;
  /** Inclusive prefix sums, `Pixels+2` u32. The two spare entries are Vulkan's:
   *  `offset[0]` seeds the first block and `sum3` writes a sentinel at
   *  `offset[final+1]` (`sum3.glsl`: `fragments=offset[push.final+1u]=
   *  offset[push.final]`). */
  offsetBytes: number;
  /** One entry per `sum1` workgroup, padded up to a whole number of
   *  `localSize`-thread blocks -- Vulkan's allocation
   *  (`globalSize=localSize*ceilquotient(G,localSize)*4`, vkrender.cc:2868).
   *
   *  The padding is not decorative: `sum2` runs as a single workgroup whose
   *  threads between them cover `localSize*blockSize` entries with
   *  `blockSize = ceil(G/localSize)`, so it reads and rewrites the tail too.
   *  Those tail entries are never read back by `sum3` (which indexes
   *  `globalSum[workgroupId]` for `workgroupId < G`), but leaving a previous,
   *  larger canvas's prefix sums there would make the buffer's contents depend
   *  on resize history -- which is why `resetForFrame` clears it as well. */
  globalSumEntries: number;
  globalSumBytes: number;
}

/** Compute {@link OITLayout} for one canvas size. Pure and GPU-free, so the
 *  sizing rules can be tested without a device. */
export function oitLayout(
  width: number,
  height: number,
  sizes: OITWorkgroupSizes
): OITLayout {
  const pixels = oitPixelCount(width, height);
  const workgroups = Math.ceil(pixels / sizes.groupSize);
  const paddedPixels = sizes.groupSize * workgroups;
  // sum2's single workgroup covers localSize*ceil(G/localSize) entries, so the
  // allocation is rounded up to a multiple of localSize rather than to G.
  const globalSumEntries = sizes.localSize * Math.ceil(workgroups / sizes.localSize);
  return {
    width: Math.max(0, Math.floor(width)),
    height: Math.max(0, Math.floor(height)),
    pixels,
    localSize: sizes.localSize,
    blockSize: sizes.blockSize,
    groupSize: sizes.groupSize,
    workgroups,
    paddedPixels,
    countBytes: paddedPixels * 4,
    offsetBytes: (paddedPixels + 2) * 4,
    globalSumEntries,
    globalSumBytes: globalSumEntries * 4,
  };
}

/** The two values the reduction kernels read from the params uniform.
 *
 *  Vulkan passes both as one `ComputePushConstants{blockSize, final}` block
 *  (`vkrender.cc:4414-4417`); WGSL has no push constants, so they live in
 *  {@link OITBuffers.reduceParamsBuffer} instead. `finalIndex` is the reference's
 *  `final`, renamed because `final` is a reserved WGSL keyword. */
export interface OITReduceParams {
  /** `ceil(workgroups/localSize)`: how many `globalSum[]` entries each of
   *  sum2's single workgroup's threads walks. */
  blockSize: number;
  /** `paddedPixels - 1`: the index sum3 reports the frame total through, and
   *  writes the sentinel copy after. */
  finalIndex: number;
}

/** Derive the reduction parameters from a layout. Pure, so the CPU reference in
 *  the tests can be driven by exactly the numbers the dispatches use. */
export function oitReduceParams(layout: OITLayout): OITReduceParams {
  return {
    blockSize: Math.ceil(layout.workgroups / layout.localSize),
    finalIndex: layout.paddedPixels - 1,
  };
}

// ---------------------------------------------------------------------------
// Growth
// ---------------------------------------------------------------------------

/**
 * The most fragments this device can hold in one PSI buffer.
 *
 * Two ceilings apply and the tighter one wins: `maxBufferSize` bounds the
 * allocation, `maxStorageBufferBindingSize` bounds binding it as storage --
 * and 4.2.1 of the spec only guarantees the latter is <= the former, so both
 * have to be consulted. Divided by the fragment stride, the larger of the two
 * entry sizes, because the depth buffer (4 B) is then never the constraint.
 */
export function maxFragmentCount(limits: OITLimits | null | undefined): number {
  const storage = reportedLimit(
    limits?.maxStorageBufferBindingSize,
    DEFAULT_STORAGE_BUFFER_BINDING_SIZE
  );
  const allocation = reportedLimit(limits?.maxBufferSize, DEFAULT_MAX_BUFFER_SIZE);
  return Math.floor(Math.min(storage, allocation) / FRAGMENT_STRIDE_BYTES);
}

/**
 * The fragment capacity a scene of `fragments` fragments needs.
 *
 * The 11/10 rule of `vkrender.cc:4515-4517`, with Vulkan's
 * `std::min(11*fragments/10, UINT32_MAX)` clamp replaced by the byte ceiling
 * above. That substitution is deliberate rather than an omission: the byte cap
 * is reached long before 2^32 fragments (128 MiB of `vec4` is 8.4 M), so a u32
 * clamp would be unreachable code, and the capacity that *is* reachable has to
 * respect a limit the device actually enforces.
 *
 * Throws when the scene does not fit. There is no demote path here -- a scene
 * that will not fit is reported rather than rendered differently -- and
 * under-allocating is not a smaller error either. A short PSI buffer means the
 * fragment shader writes past the end of it, which per 2.1.4 of the spec is
 * discarded or redirected rather than reported; the result is silently wrong
 * pixels, which neither the driver nor this code will mention. Saying so loudly,
 * with the numbers, is the only honest option.
 */
export function fragmentCapacityFor(
  fragments: number,
  limits: OITLimits | null | undefined
): number {
  const wanted = Math.ceil((fragments * GROWTH_NUMERATOR) / GROWTH_DENOMINATOR);
  const ceiling = maxFragmentCount(limits);
  if (wanted > ceiling) {
    throw new Error(
      `AsyGL: transparent scene needs ${fragments} fragments, so ` +
        `${wanted} slots of PSI storage (${wanted * FRAGMENT_STRIDE_BYTES} B), ` +
        `above this device's ${ceiling}-fragment ` +
        `(${Math.min(
          reportedLimit(limits?.maxStorageBufferBindingSize, DEFAULT_STORAGE_BUFFER_BINDING_SIZE),
          reportedLimit(limits?.maxBufferSize, DEFAULT_MAX_BUFFER_SIZE)
        )} B) storage ceiling; exact transparency cannot be allocated for it.`
    );
  }
  return wanted;
}

// ---------------------------------------------------------------------------
// Blend pipeline selection
// ---------------------------------------------------------------------------
//
// `blend.wgsl` sizes its sort stack by a `const ARRAYSIZE`, because WGSL cannot
// size an array from a runtime value. The reference compiles the same shader
// twice and switches between the two at runtime (`renderBase.h:394-406`, applied
// by `switchBlendPipeline()`), so these are those four numbers -- ported rather
// than re-derived, since the hysteresis deadband only means anything as a pair.

/** `blendSmallSize`: fragments per pixel sorted in private memory. */
export const BLEND_SMALL_SIZE = 16;

/** `blendBigSize`: beyond this the shader sorts the pixel's list in place. */
export const BLEND_BIG_SIZE = 128;

/** Switch to the big stack above this many fragments in one pixel. */
export const BLEND_SWITCH_UP = BLEND_SMALL_SIZE;

/** Switch back to the small stack at or below this many. Below `BLEND_SMALL_SIZE`
 *  so a scene sitting on the boundary cannot flip pipelines every frame; the
 *  reference static-asserts the ordering (`renderBase.h:405`). */
export const BLEND_SWITCH_DOWN = 12;

/**
 * Apply one frame's max per-pixel fragment count to the small/big choice.
 *
 * Pure and stateful-in-its-arguments, mirroring `AsyRender::switchBlendPipeline`
 * (`renderBase.cc:118-126`): hysteresis, so switching is a matter of crossing a
 * threshold in one direction or the other rather than hovering near it.
 *
 * Fed by `OITFeedback.size`, which counts fragments blend may still discard behind
 * opaque geometry -- so it overestimates blended depth slightly. That is the
 * conservative direction: picking the big stack costs a slower sort, while picking
 * the small one for a deeper pixel would silently drop fragments from the composite.
 */
export function switchBlendPipeline(big: boolean, maxDepth: number): boolean {
  if (big) return maxDepth > BLEND_SWITCH_DOWN;
  return maxDepth > BLEND_SWITCH_UP;
}

// ---------------------------------------------------------------------------
// The buffer set
// ---------------------------------------------------------------------------

/** What `sum3` reports back after the compute dispatch.
 *
 *  Both fields are written by the workgroup that owns the final index
 *  (`sum3.glsl`: `size=atomicExchange(maxDepth,0u);
 *  fragments=offset[push.final+1u]=offset[push.final]`). */
export interface OITFeedback {
  /** Largest per-pixel transparent fragment count in the frame. Counts
   *  fragments blend may later discard behind opaque geometry, so it slightly
   *  overestimates blended depth -- conservative for the small/big blend
   *  pipeline switch it feeds (`vkrender.cc:4505-4513`). */
  size: number;
  /** Total transparent fragments in the frame: the last prefix sum. This is
   *  what growth is measured against. */
  fragments: number;
}

/** The OIT buffer set for one canvas.
 *
 *  Constructed with a device and a canvas size; `resize` re-derives the
 *  canvas-sized buffers, `resetForFrame` zeroes the counters at the head of a
 *  frame, and `readFeedback`/`grow` run after the compute dispatch exactly as
 *  `glrender.cc:1520-1527` sequences them (`refreshBuffers()` then
 *  `resizeFragmentBuffer()`, both before the transparent fragment draws).
 *
 *  Every buffer here is public but owned: `resize` and `grow` are the only
 *  writers, and each replaces a whole object rather than editing one in place.
 *  A bind group freezes the buffers it was given, so anything holding one has
 *  to be rebuilt after either runs. */
export class OITBuffers {
  private readonly device: GPUDevice;
  private layoutValue: OITLayout;

  /** Per-pixel transparent fragment counters, one u32 per padded pixel.
   *
   *  Vulkan packs a leading `maxDepth` u32 ahead of `count[]` in one buffer;
   *  this module splits them instead, which costs one binding and 4 bytes and
   *  removes a question from the WGSL: `count.wgsl` binds an array of atomics
   *  with nothing ahead of it whose layout has to match a struct.
   *
   *  `COPY_DST` because {@link OITBuffers.resetForFrame} clears it, and that
   *  is the only reason it is there. */
  countBuffer: GPUBuffer;

  /** Vulkan's leading `maxDepth`, split out on its own -- see {@link
   *  OITBuffers.countBuffer}.
   *
   *  No `COPY_DST` and not cleared per frame: `sum3` resets it itself with
   *  `atomicExchange(maxDepth, 0u)`. Clearing it here as well would discard
   *  late `atomicMax` results from workgroups still in flight, which the
   *  reference tolerates precisely because the value only feeds a heuristic
   *  (`vkrender.cc:4505-4511`: "the switch logic tolerates one stale frame"). */
  readonly maxDepthBuffer: GPUBuffer;

  /** Per-`sum1`-workgroup partial sums, then their in-place prefix by `sum2`.
   *
   *  `COPY_DST` for the same reason as `countBuffer`. Cleared per frame along
   *  with it, mirroring `zeroTransparencyBuffers()` (vkrender.cc:672-679),
   *  which zeroes `globalSumBf` and `countBf` together. */
  globalSumBuffer: GPUBuffer;

  /** Inclusive prefix sums of `count[]`, written by `sum3`.
   *
   *  Storage only, no `COPY_DST`: every entry in `[0, Pixels]` is written each
   *  frame, so there is nothing stale to clear -- unlike `count[]`, which the
   *  count pass accumulates into. */
  offsetBuffer: GPUBuffer;

  /** `sum3`'s two u32 report. `COPY_SRC` so it can be copied out; storage is
   *  what `sum3` writes it through.
   *
   *  Deliberately **not** `MAP_READ`: 5.1.2 allows `MAP_READ` only alongside
   *  `COPY_DST`, so a buffer written through a storage binding cannot be mapped
   *  for reading at all. Hence {@link OITBuffers.feedbackStagingBuffer}. */
  readonly feedbackBuffer: GPUBuffer;

  /** The readback staging buffer: `COPY_DST | MAP_READ`, the one combination
   *  5.1.2 permits for a mapped-for-read buffer. 8 bytes, so it is created
   *  with the rest rather than on first use. */
  readonly feedbackStagingBuffer: GPUBuffer;

  /** The reduction kernels' three scalars, in place of Vulkan's push-constant
   *  block. `stride` for `count.wgsl`, `blockSize` and `finalIndex` for the two
   *  reduction entry points that need them.
   *
   *  Written at construction and on layout change only -- see
   *  {@link OITBuffers.writeReduceParams} for why it is not per frame. */
  readonly reduceParamsBuffer: GPUBuffer;

  /** PSI fragment colours, `vec4` per fragment -- or `null` until the scene
   *  has asked for one.
   *
   *  Lazy by design, and not a shortcut. Both backends start at
   *  `maxFragments = 0` (`vkrender.cc:342`, `glrender.h:173`) and grow from
   *  feedback *before* the first transparent fragment draws, so a zero-capacity
   *  buffer is legitimate there -- but in WebGPU it would be a buffer that
   *  exists, binds, and must never be written to, for as long as the scene has
   *  no transparency. Not creating it until it is needed keeps "no
   *  transparency" from costing an allocation at all, and sidesteps a
   *  zero-length buffer entirely. */
  fragmentBuffer: GPUBuffer | null = null;

  /** PSI fragment depths, `f32` per fragment. Grown with
   *  {@link OITBuffers.fragmentBuffer}; see there for why it starts null. */
  depthBuffer: GPUBuffer | null = null;

  /** Current fragment capacity -- Vulkan's `maxFragments`. Zero until the
   *  first growth. */
  private capacity = 0;

  constructor(device: GPUDevice, width: number, height: number) {
    this.device = device;
    this.layoutValue = oitLayout(width, height, resolveWorkgroupSizes(device.limits));
    const usage = GPUBufferUsage;

    this.countBuffer = device.createBuffer({
      label: "asygl-oit-count",
      size: this.layout.countBytes,
      usage: usage.STORAGE | usage.COPY_DST,
    });
    this.maxDepthBuffer = device.createBuffer({
      label: "asygl-oit-max-depth",
      size: MAX_DEPTH_BYTES,
      usage: usage.STORAGE,
    });
    this.globalSumBuffer = device.createBuffer({
      label: "asygl-oit-global-sum",
      size: this.layout.globalSumBytes,
      usage: usage.STORAGE | usage.COPY_DST,
    });
    this.offsetBuffer = device.createBuffer({
      label: "asygl-oit-offset",
      size: this.layout.offsetBytes,
      usage: usage.STORAGE,
    });
    this.feedbackBuffer = device.createBuffer({
      label: "asygl-oit-feedback",
      size: FEEDBACK_SIZE_BYTES,
      usage: usage.STORAGE | usage.COPY_SRC,
    });
    this.feedbackStagingBuffer = device.createBuffer({
      label: "asygl-oit-feedback-staging",
      size: FEEDBACK_SIZE_BYTES,
      // MAP_READ with nothing but COPY_DST: 5.1.2 rejects any other
      // combination at creation time.
      usage: usage.COPY_DST | usage.MAP_READ,
    });
    this.reduceParamsBuffer = device.createBuffer({
      label: "asygl-oit-reduce-params",
      size: OIT_PARAMS_BYTES,
      // COPY_DST because `queue.writeBuffer` is the only way to fill it
      // synchronously; UNIFORM because that is what both kernels bind it as.
      usage: usage.UNIFORM | usage.COPY_DST,
    });
    this.writeReduceParams();
  }

  /**
   * Write the three values the OIT kernels read from their params uniform.
   *
   * Called from the constructor and after every layout change, and **not** per
   * frame: all three derive from the canvas size and the device limits alone, so
   * there is nothing to update between frames. That is worth more than tidiness,
   * because `queue.writeBuffer` is applied at submit time -- a per-frame rewrite
   * could land while an earlier frame's dispatches were still in flight, and
   * values that never change cannot race with anything.
   */
  private writeReduceParams(): void {
    const layout = this.layoutValue;
    const params = oitReduceParams(layout);
    const values = new Uint32Array(OIT_PARAMS_BYTES / 4);
    values[OIT_PARAMS_STRIDE_OFFSET / 4] = countStride(layout.width) >>> 0;
    values[OIT_PARAMS_BLOCK_SIZE_OFFSET / 4] = params.blockSize >>> 0;
    values[OIT_PARAMS_FINAL_INDEX_OFFSET / 4] = params.finalIndex >>> 0;
    this.device.queue.writeBuffer(this.reduceParamsBuffer, 0, values);
  }

  /** The layout the current buffers were sized for. */
  get layout(): OITLayout {
    return this.layoutValue;
  }

  /** Fragment capacity -- Vulkan's `maxFragments`. */
  get fragmentCapacity(): number {
    return this.capacity;
  }

  /**
   * Re-derive the canvas-sized buffers for a new canvas size.
   *
   * A no-op when nothing changed: a GPUBuffer's size is fixed at creation, so
   * re-allocating identical buffers would destroy and recreate three objects
   * -- and invalidate every bind group holding them -- for no reason.
   *
   * `fragmentBuffer`/`depthBuffer` are **not** touched. Their capacity counts
   * fragments, not pixels, so a resize neither needs nor should invalidate an
   * allocation that may be hundreds of megabytes; Vulkan recreates them here
   * only because it rebuilds its descriptor sets wholesale
   * (`updateSceneDependentBuffers`, vkrender.cc:2649).
   *
   * A bind group freezes the buffer objects it was given, so
   * after this runs the compute pipeline's bind group has to be rebuilt around
   * the new `countBuffer`/`offsetBuffer`/`globalSumBuffer`.
   */
  resize(width: number, height: number): void {
    const next = oitLayout(width, height, resolveWorkgroupSizes(this.device.limits));
    const current = this.layoutValue;
    if (
      next.width === current.width &&
      next.height === current.height &&
      next.localSize === current.localSize
    ) {
      return;
    }
    this.layoutValue = next;
    this.replaceCanvasSizedBuffers();
  }

  /** Destroy and recreate the three buffers whose size depends on the canvas.
   *
   *  The new ones are zero without an explicit clear: 2.1.3 of the spec has
   *  WebGPU "conceptually initialize all the resources to zero", and 5.1.3
   *  makes it normative for buffers ("create a device allocation for b where
   *  each byte is zero"). {@link OITBuffers.resetForFrame} clears them again
   *  at the head of the next frame regardless, so nothing here depends on the
   *  guarantee -- but it is why a resize cannot leave the previous frame's
   *  counts behind. */
  private replaceCanvasSizedBuffers(): void {
    const usage = GPUBufferUsage;
    this.countBuffer.destroy();
    this.globalSumBuffer.destroy();
    this.offsetBuffer.destroy();
    this.countBuffer = this.device.createBuffer({
      label: "asygl-oit-count",
      size: this.layout.countBytes,
      usage: usage.STORAGE | usage.COPY_DST,
    });
    this.globalSumBuffer = this.device.createBuffer({
      label: "asygl-oit-global-sum",
      size: this.layout.globalSumBytes,
      usage: usage.STORAGE | usage.COPY_DST,
    });
    this.offsetBuffer = this.device.createBuffer({
      label: "asygl-oit-offset",
      size: this.layout.offsetBytes,
      usage: usage.STORAGE,
    });
    // The stride and both reduction scalars are functions of the layout, so the
    // buffer's *contents* change with it even though its object does not.
    this.writeReduceParams();
  }

  /**
   * Zero the counters at the head of a frame.
   *
   * `count[]` has to be: the count pass accumulates into it with `atomicAdd`,
   * so last frame's counts would be added to rather than replaced. It is worth
   * being precise about what the reference does *not* do here -- see below.
   *
   * `globalSum[]` goes with it, as Vulkan's `zeroTransparencyBuffers()` zeroes
   * both together. The tail past `workgroups` is read by `sum2`'s single
   * workgroup and never read back by `sum3`, so stale values there cannot
   * corrupt output -- but they would make the buffer depend on resize history,
   * and clearing it costs a few kilobytes.
   *
   * **Not** cleared: the capture texture's alpha. The opaque pass already does
   * that, as `clearValue: {r:0,g:0,b:0,a:0}` on its second colour attachment;
   * duplicating it here would be a second full-screen write for nothing. Nor
   * `maxDepth`, which `sum3` resets itself -- see
   * {@link OITBuffers.maxDepthBuffer}.
   *
   * **A deviation from the reference, deliberately.** Neither C++ backend
   * clears `count[]` per frame in the GPU-indexing path: GL gates it on
   * `initSSBO` (`glrender.cc:1048-1098`), which is set by reshape
   * (`glrender.cc:1875`), mode change (`:905`) and the tail of an export
   * (`:880`) -- not by a frame; Vulkan's `zeroTransparencyBuffers()` is only
   * reachable from `createDependentBuffers()`, i.e. on resize and on growth.
   * The per-frame zero shader, `clearCount()` over `base/shaders/GL/zero.glsl`,
   * runs only in the CPU-indexing path (`glrender.cc:1200`). So a repeated
   * frame without a resize would accumulate counts there; AsyGL is normally a
   * one-frame batch renderer, which is why it has not shown. This port clears
   * every frame because it is asked for and because the cost is a few kilobytes
   * against a silent-corruption failure mode.
   *
   * Encoded rather than issued immediately: `clearBuffer` is a command
   * (see the module header), so calling this at the head of the frame's
   * encoder orders it before the count dispatch by construction. Vulkan needs
   * a separate command buffer for the same operation and has to keep it clear
   * of in-flight work.
   */
  resetForFrame(encoder: GPUCommandEncoder): void {
    const layout = this.layout;
    // Both offsets are 0 and both sizes are whole multiples of 4 by
    // construction, which is what `clearBuffer` requires.
    encoder.clearBuffer(this.countBuffer, 0, layout.countBytes);
    encoder.clearBuffer(this.globalSumBuffer, 0, layout.globalSumBytes);
  }

  /**
   * Encode the feedback copy out of the storage buffer.
   *
   * Must run after `sum3`'s dispatch and inside the same command buffer as it:
   * commands in one buffer execute in order, which is what makes
   * {@link OITBuffers.readFeedback} able to treat a resolved mapping as "the
   * compute has finished".
   *
   * A copy rather than a map for the reason in the module header --
   * `sum3` writes `feedbackBuffer` through a storage binding, and 5.1.2 does
   * not allow a storage buffer to be `MAP_READ`.
   */
  encodeFeedbackCopy(encoder: GPUCommandEncoder): void {
    encoder.copyBufferToBuffer(
      this.feedbackBuffer,
      FEEDBACK_SIZE_OFFSET,
      this.feedbackStagingBuffer,
      0,
      FEEDBACK_SIZE_BYTES
    );
  }

  /**
   * Read back what `sum3` reported.
   *
   * Awaits the mapping, which resolves once the operations using the staging
   * buffer have completed (5.2) -- those being the copy encoded by
   * {@link OITBuffers.encodeFeedbackCopy}, and therefore, being in the same
   * command buffer, after `sum3` itself. So when this returns, the frame's
   * reads of `count[]` are finished and {@link OITBuffers.resetForFrame} would
   * be safe to run; the caller does not have to wait for anything else.
   *
   * Both fields are read as unsigned 32-bit little-endian, matching the u32
   * the shader wrote.
   */
  async readFeedback(): Promise<OITFeedback> {
    const staging = this.feedbackStagingBuffer;
    await staging.mapAsync(GPUMapMode.READ);
    try {
      // Offset 0 and the whole 8-byte range: `mapAsync` wants a multiple-of-8
      // offset and a multiple-of-4 size, and this buffer is exactly that range.
      const view = new DataView(staging.getMappedRange(0, FEEDBACK_SIZE_BYTES));
      return {
        size: view.getUint32(FEEDBACK_SIZE_OFFSET, true),
        fragments: view.getUint32(FEEDBACK_FRAGMENTS_OFFSET, true),
      };
    } finally {
      // Always unmap: a mapped buffer cannot be used by the GPU, so leaking
      // the mapping would stall every later submission that touches it.
      staging.unmap();
    }
  }

  /**
   * Grow the PSI buffers to hold `fragments` fragments; true if they grew.
   *
   * The 11/10 rule and its ordering, per `resizeFragmentBuffer` in both
   * backends (`vkrender.cc:4493-4520`, `glrender.cc:1009-1040`): called after
   * the compute dispatch has been read back and **before** the transparent
   * fragment pass, so a frame never writes into a buffer sized for last
   * frame's scene. Monotonic -- a frame with fewer fragments leaves the
   * allocation alone, which is the point of the headroom.
   *
   * Vulkan calls `device->waitIdle()` before recreating. Not needed here: this
   * runs after {@link OITBuffers.readFeedback}, which has already ordered the
   * frame's work, and `GPUBuffer.destroy()` releases once pending operations
   * complete rather than invalidating them.
   *
   * As with `resize`, a bind group holding the old buffers must be rebuilt
   * afterwards.
   */
  grow(fragments: number): boolean {
    if (fragments <= this.capacity) return false;
    const capacity = fragmentCapacityFor(fragments, this.device.limits);
    const usage = GPUBufferUsage.STORAGE;
    this.fragmentBuffer?.destroy();
    this.depthBuffer?.destroy();
    this.fragmentBuffer = this.device.createBuffer({
      label: "asygl-oit-fragment",
      size: capacity * FRAGMENT_STRIDE_BYTES,
      usage,
    });
    this.depthBuffer = this.device.createBuffer({
      label: "asygl-oit-depth",
      size: capacity * DEPTH_STRIDE_BYTES,
      usage,
    });
    this.capacity = capacity;
    return true;
  }

  /** Release every buffer. The instance must not be used afterwards: the
   *  handles stay reachable but point at destroyed objects, which WebGPU
   *  reports rather than silently accepting. */
  destroy(): void {
    this.countBuffer.destroy();
    this.maxDepthBuffer.destroy();
    this.globalSumBuffer.destroy();
    this.offsetBuffer.destroy();
    this.feedbackBuffer.destroy();
    this.feedbackStagingBuffer.destroy();
    this.reduceParamsBuffer.destroy();
    this.fragmentBuffer?.destroy();
    this.depthBuffer?.destroy();
    this.fragmentBuffer = null;
    this.depthBuffer = null;
    this.capacity = 0;
  }
}
