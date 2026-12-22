// AsyGL -- WebGPU OIT prefix-sum reduction
//
// Port of `base/shaders/sum1.glsl`, `sum2.glsl` and `sum3.glsl`: three entry
// points in one module, dispatched in that order by the engine, turning the
// per-pixel fragment counts written by `count.wgsl` into:
//
//   globalSum[w]  the fragment count of workgroup w          (sum1)
//   globalSum[]   those counts, prefix-summed in place        (sum2)
//   offset[i]     the inclusive prefix sum of count[0..i]    (sum3)
//   maxDepth      the largest per-pixel count this frame      (sum3, heuristic)
//   feedback      {size, fragments} for the CPU               (sum3)
//
// `offset[]` is what `base/shaders/fragment.glsl` walks -- each transparent
// fragment takes `atomicAdd(&offset[pixel], -1u) - 1u`, descending through its
// pixel's slot region -- so the inclusive prefix sum is exactly the contract
// `tests/engine/webgpu-oit-count.test.ts` checks against a CPU reference.
//
// Three entry points in one module rather than three modules, because they share
// the compute geometry the prelude supplies and are always dispatched together.
//
// ---------------------------------------------------------------------------
// Compute geometry
// ---------------------------------------------------------------------------
//
// LOCAL_SIZE, BLOCK_SIZE and GROUP_SIZE are *not* declared here: they come from
// the prelude `shaders.ts` generates, derived from `device.limits` by
// `resolveWorkgroupSizes`. That is deliberate: `maxComputeWorkgroupSizeX` is
// guaranteed only >= 128 by the adapter rules, while `GPUlocalSize` defaults to
// 256 (`settings.cc`), so a workgroup size copied into the shader would dispatch
// more threads per workgroup than some devices accept. Generating them from the
// same numbers the dispatches use is what keeps the two from disagreeing.
//
// Workgroup memory, so the reductions can cross threads -- `blockSums[id]` is
// read by an invocation other than the one that wrote it. Checked against
// `maxComputeWorkgroupStorageSize` (16384 B guaranteed), and counted per entry
// point: each instantiates only what it accesses, so the binding figure is
// sum3's 11268 B (shuffle plus two LOCAL_SIZE+1 arrays) and sum1/sum2 are 1024 B
// each. Clamping LOCAL_SIZE down only shrinks all of them.

/// sum1's reduction scratch: one partial sum per thread.
var<workgroup> blockSums: array<u32, LOCAL_SIZE>;

/// sum2's chunk totals, scanned in place.
var<workgroup> chunkTotals: array<u32, LOCAL_SIZE>;

/// sum3's bank-conflict-avoiding shuffle array, plus the per-thread block sums
/// and the matching prefix maxima that ride through the same reduction.
var<workgroup> shuffle: array<u32, GROUP_SIZE + LOCAL_SIZE - 1u>;
var<workgroup> groupSumB: array<u32, LOCAL_SIZE + 1u>;
var<workgroup> maxSum: array<u32, LOCAL_SIZE + 1u>;

@group(0) @binding(0) var<storage, read> count: array<u32>;
@group(0) @binding(1) var<storage, read_write> globalSum: array<u32>;
@group(0) @binding(2) var<storage, read_write> offset: array<u32>;

/// Vulkan's leading `maxDepth` entry, split into a buffer of its own so that
/// `count.wgsl` can bind an array of atomics at offset 0. It is atomic because
/// sum3 reduces into it from every workgroup and then reads it back with
/// `atomicExchange`; nothing else touches it, which is also why the engine never
/// clears it per frame.
@group(0) @binding(3) var<storage, read_write> maxDepth: atomic<u32>;

/// `sum3`'s two-u32 report. `size` overestimates blended depth by counting
/// fragments blend will later discard behind opaque geometry, which is the
/// conservative direction for the small/big blend pipeline switch it feeds;
/// `fragments` is what growth is measured against.
struct Feedback {
  size: u32,
  fragments: u32,
}

@group(0) @binding(4) var<storage, read_write> feedback: Feedback;

/// `OITParams` comes from the prelude `shaders.ts` generates, shared with
/// `count.wgsl`, which reads only its `stride`. sum2 reads `blockSize`, sum3
/// reads `finalIndex`; neither uses the other's field. (`final` itself is a
/// reserved WGSL keyword, so the field cannot keep the GLSL's name.)
@group(0) @binding(5) var<uniform> params: OITParams;

// ---------------------------------------------------------------------------
// sum1 -- per-workgroup partial sums
// ---------------------------------------------------------------------------
//
// Dispatched as `workgroups` workgroups of LOCAL_SIZE threads. Each reduces one
// contiguous GROUP_SIZE span of count[] with a Hillis-Steele tree in private
// memory, which is why LOCAL_SIZE must be a power of two.

@compute @workgroup_size(LOCAL_SIZE)
fn sum1(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let id = lid.x;
  let dataOffset = wg.x * GROUP_SIZE + id;

  // Stride by LOCAL_SIZE rather than reading contiguously, so a wave's threads
  // hit consecutive addresses. The largest index reached is GROUP_SIZE-1 short
  // of the next workgroup's start, i.e. inside [0, paddedPixels).
  var sum = 0u;
  var i = dataOffset;
  loop {
    if (i >= dataOffset + GROUP_SIZE) {
      break;
    }
    sum += count[i];
    i += LOCAL_SIZE;
  }

  blockSums[id] = sum;
  workgroupBarrier();

  var s = LOCAL_SIZE / 2u;
  loop {
    if (s == 0u) {
      break;
    }
    if (id < s) {
      blockSums[id] += blockSums[id + s];
    }
    workgroupBarrier();
    s = s >> 1u;
  }

  if (id == 0u) {
    globalSum[wg.x] = blockSums[0];
  }
}

// ---------------------------------------------------------------------------
// sum2 -- prefix-sum the partial sums, in place
// ---------------------------------------------------------------------------
//
// Dispatched as a **single** workgroup, so LOCAL_SIZE threads between them cover
// all `workgroups` entries with BLOCK_SIZE = ceil(workgroups/LOCAL_SIZE) each
// (`params.blockSize`). It cannot be split across workgroups, because the whole
// point is one shared scan -- which is why LOCAL_SIZE is bounded by what a device
// will actually run in a single workgroup.

@compute @workgroup_size(LOCAL_SIZE)
fn sum2(@builtin(local_invocation_id) lid: vec3<u32>) {
  let id = lid.x;
  let blockSize = params.blockSize;
  let dataOffset = blockSize * id;

  // Each thread's chunk total.
  var sum = 0u;
  for (var i = 0u; i < blockSize; i++) {
    sum += globalSum[dataOffset + i];
  }
  chunkTotals[id] = sum;
  workgroupBarrier();

  // Hillis-Steele inclusive scan over the chunk totals. The barriers sit outside
  // the conditional writes because a workgroup barrier must be reached by every
  // invocation, and only some of them write.
  var shift = 1u;
  loop {
    if (shift >= LOCAL_SIZE) {
      break;
    }
    var read = 0u;
    if (shift <= id) {
      read = chunkTotals[id] + chunkTotals[id - shift];
    }
    workgroupBarrier();
    if (shift <= id) {
      chunkTotals[id] = read;
    }
    workgroupBarrier();
    shift = shift * 2u;
  }

  // **A deviation from `sum2.glsl`, and the only one in this file.** The GLSL
  // keeps each thread's running prefix in a private array
  // (`uint localSum[groupSize]`) so it can add the cross-chunk shift afterwards.
  // WGSL cannot size an array by a runtime value, and declaring the GLSL's fixed
  // `groupSize` would reserve GROUP_SIZE u32 of private memory per thread to use
  // BLOCK_SIZE of it -- against a shader-creation limit of 8192 B for *all*
  // private variables a shader statically accesses combined.
  //
  // So the second walk re-reads its own chunk from globalSum and rebuilds
  // `localSum[i]` on the fly. That is equivalent and no racy: no other invocation
  // writes this thread's range, the barriers above order the scan, and each
  // element is read before it is written, all within one invocation.
  //
  // The store must be `within + chunkShift`, exactly as the GLSL stores
  // `localSum[i] + shift` -- *not* the element plus the running total. That
  // distinction is the whole content of this kernel: `localSum[i]` excludes the
  // element at i, so sum2 leaves globalSum[] holding the prefix over everything
  // strictly before it, which is what makes sum3's `groupOffset` the base of
  // workgroup w rather than an extra count of its own. Getting it wrong shifts
  // every offset by one and writes fragments into the neighbouring pixel's
  // block -- silently: the first reader is `base/shaders/fragment.glsl`'s store,
  // which decrements offset[] to place each fragment, and nothing between here and
  // there would notice. The CPU reference in
  // tests/engine/webgpu-oit-count.test.ts pins it.
  //
  // Named `chunkShift` rather than the GLSL's `shift` because the scan above
  // already has a `shift`, and WGSL forbids two declarations of one name.
  var chunkShift = 0u;
  if (id > 0u) {
    chunkShift = chunkTotals[id - 1u];
  }
  var within = 0u;
  for (var i = 0u; i < blockSize; i++) {
    let v = globalSum[dataOffset + i];
    globalSum[dataOffset + i] = within + chunkShift;
    within += v;
  }
}

// ---------------------------------------------------------------------------
// sum3 -- scatter the per-pixel prefix sums, and report
// ---------------------------------------------------------------------------
//
// Dispatched as `workgroups` workgroups, one per GROUP_SIZE span of count[],
// with `params.finalIndex = paddedPixels - 1`. `blockSize` is not used here: the
// GLSL declares it in the same push-constant block sum2 reads, but its body only
// ever refers to BLOCKSIZE.

@compute @workgroup_size(LOCAL_SIZE)
fn sum3(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let id = lid.x;
  // Avoid bank conflicts and coalesce global memory accesses.
  let dataOffset = wg.x * GROUP_SIZE + id;
  let shuffleOffset = id / BLOCK_SIZE + id;
  let stride = LOCAL_SIZE / BLOCK_SIZE + LOCAL_SIZE;

  var localMax = 0u;
  for (var i = 0u; i < BLOCK_SIZE; i++) {
    let c = count[dataOffset + i * LOCAL_SIZE];
    shuffle[shuffleOffset + i * stride] = c;
    if (c > localMax) {
      localMax = c;
    }
  }

  workgroupBarrier();

  // In-place inclusive prefix over each thread's BLOCK_SIZE contiguous slots of
  // the shuffle array: the per-pixel counts become running sums within a thread.
  let slotOffset = id * BLOCK_SIZE + id;
  var sum = 0u;
  for (var i = slotOffset; i < slotOffset + BLOCK_SIZE; i++) {
    sum += shuffle[i];
    shuffle[i] = sum;
  }

  // groupSumB carries the per-thread block sums; maxSum carries the matching
  // per-thread block maxima through the same reduction (a prefix max), so the
  // workgroup maximum of the per-pixel counts adds no extra barriers. It feeds
  // the CPU's small/big blend-pipeline switch.
  if (id == 0u) {
    groupSumB[0] = 0u;
    maxSum[0] = 0u;
  }
  groupSumB[id + 1u] = sum;
  maxSum[id + 1u] = localMax;
  workgroupBarrier();

  // Hillis-Steele over all the block sums in this workgroup.
  var shift = 1u;
  loop {
    if (shift >= LOCAL_SIZE) {
      break;
    }
    var read = 0u;
    var readMax = 0u;
    if (shift <= id) {
      read = groupSumB[id] + groupSumB[id - shift];
      readMax = max(maxSum[id], maxSum[id - shift]);
    }
    workgroupBarrier();
    if (shift <= id) {
      groupSumB[id] = read;
      maxSum[id] = readMax;
    }
    workgroupBarrier();
    shift = shift * 2u;
  }

  // maxSum[LOCAL_SIZE-1] holds the workgroup maximum. Other workgroups' atomicMax
  // calls may still be in flight when the exchange below lands; any that arrive
  // after it carry into the next frame's snapshot, which the switch logic
  // tolerates ("one stale frame", sum3.glsl).
  if (id == 0u) {
    atomicMax(&maxDepth, maxSum[LOCAL_SIZE - 1u]);
  }

  let groupOffset = globalSum[wg.x];
  for (var i = 0u; i < BLOCK_SIZE; i++) {
    offset[dataOffset + i * LOCAL_SIZE] =
      shuffle[shuffleOffset + i * stride] +
      groupSumB[(i * LOCAL_SIZE + id) / BLOCK_SIZE] +
      groupOffset;
  }

  // Exactly one thread reports. Within the last workgroup
  // `final - dataOffset = GROUP_SIZE - 1 - id`, which is a non-negative multiple
  // of LOCAL_SIZE only for id == LOCAL_SIZE-1 -- and that is also the thread that
  // just wrote offset[final] itself, at its i == BLOCK_SIZE-1 iteration. So this
  // read needs no barrier: the reference's missing barrier is arithmetic, not a
  // race.
  let diff = params.finalIndex - dataOffset;
  if (diff < GROUP_SIZE && diff % LOCAL_SIZE == 0u) {
    feedback.size = atomicExchange(&maxDepth, 0u);
    let total = offset[params.finalIndex];
    offset[params.finalIndex + 1u] = total;
    feedback.fragments = total;
  }
}
