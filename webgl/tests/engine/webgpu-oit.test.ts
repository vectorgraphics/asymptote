// AsyGL -- unit tests for the OIT buffer set
//
// `oit.ts` is allocation, growth, per-frame reset and feedback readback, and what
// has to be tested is sizing and growth against a stubbed device. Two things make
// that the right gate rather than a weak one:
//
//   * the sizes are the part of the port that is easy to get subtly wrong and
//     impossible to see. 7 bolds that `pixels` is `(width+1)*(height+1)`, not
//     `width*height`; a buffer sized from the wrong one still creates, binds and
//     dispatches, and only reads out of bounds once `sum1` walks past the last
//     real pixel. Nothing downstream would notice until pixels were wrong.
//   * 11 measured that "no uncaptured errors" is a weak assertion on this
//     device (Dawn/SwiftShader reports nothing without an error scope). So these
//     tests assert the descriptors and call sequences the engine asks for --
//     sizes, usage bits, which buffer each command names -- instead of trusting
//     the absence of a complaint.
//
// The fakes follow `tests/engine/webgpu-passes.test.ts`: node has none of the
// WebGPU globals, so `GPUBufferUsage` and `GPUMapMode` are stubbed by hand and
// the device records what was asked of it. Two additions that test needs and the
// The fake this replaces lacked: per-buffer backing stores (so a feedback copy can be
// simulated rather than asserted as a shape alone), and `mapAsync` /
// `getMappedRange` / `unmap` for the readback path.

import { describe, it, expect, beforeEach, afterEach } from "vitest";
import {
  OITBuffers,
  oitLayout,
  oitPixelCount,
  resolveWorkgroupSizes,
  maxFragmentCount,
  fragmentCapacityFor,
  FRAGMENT_STRIDE_BYTES,
  DEPTH_STRIDE_BYTES,
  FEEDBACK_SIZE_BYTES,
  FEEDBACK_FRAGMENTS_OFFSET,
  MAX_DEPTH_BYTES,
  DEFAULT_BLOCK_SIZE,
} from "../../src/engine/webgpu/oit";

// --- fakes -----------------------------------------------------------------

/** Real spec values, so an assertion on a combined usage flag is meaningful. */
const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  STORAGE: 0x0080,
};
const GPU_MAP_MODE = { READ: 0x0001, WRITE: 0x0002 };

/** The limits a typical Chrome/Dawn device reports: the spec's defaults. */
const DEFAULT_LIMITS = {
  maxComputeWorkgroupSizeX: 256,
  maxComputeInvocationsPerWorkgroup: 256,
  maxStorageBufferBindingSize: 1 << 27, // 128 MiB
  maxBufferSize: 1 << 28, // 256 MiB
};

interface FakeBuffer {
  descriptor: any;
  size: number;
  usage: number;
  /** Zero-filled, mirroring 5.1.3's "create a device allocation for b where
   *  each byte is zero" -- which is also what lets a test tell "the shader
   *  wrote this" from "nothing has touched it". */
  bytes: Uint8Array;
  destroyCount: number;
  mapModes: number[];
  unmapCount: number;
  mapped: boolean;
}

function fakeBuffer(descriptor: any): FakeBuffer {
  const bytes = new Uint8Array(descriptor.size);
  const buffer: any = {
    descriptor,
    size: descriptor.size,
    usage: descriptor.usage,
    bytes,
    destroyCount: 0,
    mapModes: [] as number[],
    unmapCount: 0,
    mapped: false,
    destroy() {
      buffer.destroyCount++;
    },
    async mapAsync(mode: number) {
      if (buffer.mapped) throw new Error("mapAsync on an already-mapped buffer");
      buffer.mapModes.push(mode);
      buffer.mapped = true;
    },
    getMappedRange(offset = 0, size?: number) {
      // Real WebGPU throws here unless the buffer is mapped, which is what makes
      // the "unmap even if the read throws" case below testable.
      if (!buffer.mapped) throw new Error("getMappedRange on an unmapped buffer");
      const end = offset + (size ?? bytes.length - offset);
      return bytes.buffer.slice(offset, end);
    },
    unmap() {
      buffer.unmapCount++;
      buffer.mapped = false;
    },
  };
  return buffer;
}

function fakeDevice(limits: any = DEFAULT_LIMITS) {
  const buffers: FakeBuffer[] = [];
  /** Every `queue.writeBuffer` the module makes, in order. The reduce-params
   *  uniform is written through it, so recording it is how a test can assert the
   *  values the kernels will read rather than trusting that something wrote. */
  const writes: Array<{ buffer: FakeBuffer; dataOffset: number; values: Uint32Array }> = [];
  const device: any = {
    limits,
    createBuffer: (descriptor: any) => {
      const buffer = fakeBuffer(descriptor);
      buffers.push(buffer);
      return buffer;
    },
    queue: {
      writeBuffer: (buffer: FakeBuffer, dataOffset: number, values: Uint32Array) => {
        writes.push({ buffer, dataOffset, values });
      },
    },
  };
  return { device, buffers, writes };
}


/** A command encoder that records the two commands this module encodes.
 *  `copyBufferToBuffer` really moves bytes, so the readback test exercises the
 *  offsets rather than only their shape. */
function fakeEncoder() {
  const clears: Array<{ buffer: FakeBuffer; offset?: number; size?: number }> = [];
  const copies: Array<any> = [];
  const encoder: any = {
    clearBuffer(buffer: FakeBuffer, offset?: number, size?: number) {
      clears.push({ buffer, offset, size });
    },
    copyBufferToBuffer(
      source: FakeBuffer,
      sourceOffset: number,
      destination: FakeBuffer,
      destinationOffset: number,
      size: number
    ) {
      copies.push({ source, sourceOffset, destination, destinationOffset, size });
      new Uint8Array(destination.bytes.buffer).set(
        new Uint8Array(source.bytes.buffer, sourceOffset, size),
        destinationOffset
      );
    },
  };
  return { encoder, clears, copies };
}

/** Write the two u32 `sum3` reports into a buffer's backing store. */
function writeFeedback(buffer: FakeBuffer, size: number, fragments: number): void {
  const view = new DataView(buffer.bytes.buffer);
  view.setUint32(0, size, true);
  view.setUint32(FEEDBACK_FRAGMENTS_OFFSET, fragments, true);
}

const byLabel = (buffers: FakeBuffer[], label: string) =>
  buffers.filter((b) => b.descriptor.label === label);

// --- global stubbing -------------------------------------------------------

const realGlobals = new Map<string, PropertyDescriptor | undefined>();

/** Install the two WebGPU namespaces `oit.ts` names symbolically. Node has
 *  neither; a real device would. */
function stubWebGPU() {
  const values: Record<string, any> = {
    GPUBufferUsage: GPU_BUFFER_USAGE,
    GPUMapMode: GPU_MAP_MODE,
  };
  for (const name of Object.keys(values)) {
    if (!realGlobals.has(name)) {
      realGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
  }
  for (const [name, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
}

function restoreGlobals() {
  for (const [name, descriptor] of realGlobals) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  realGlobals.clear();
}

beforeEach(stubWebGPU);
afterEach(restoreGlobals);

// ---------------------------------------------------------------------------
// 1. compute geometry: derived from the device, never copied (4)
// ---------------------------------------------------------------------------

describe("resolveWorkgroupSizes", () => {
  it("uses the C++ defaults when the device allows them", () => {
    // settings.cc:1848-1851 -- GPUlocalSize 256, GPUblockSize 8.
    expect(resolveWorkgroupSizes(DEFAULT_LIMITS)).toEqual({
      localSize: 256,
      blockSize: DEFAULT_BLOCK_SIZE,
      groupSize: 2048,
    });
  });

  it("does not dispatch 256 threads at a device that only offers 128", () => {
    // The reason the constants cannot be copied. `sum2` runs as a *single*
    // workgroup of localSize threads (base/shaders/sum2.glsl), so localSize is
    // bounded by maxComputeWorkgroupSizeX -- whose compatibility-mode default
    // is 128, half the C++ default.
    const sizes = resolveWorkgroupSizes({
      maxComputeWorkgroupSizeX: 128,
      maxComputeInvocationsPerWorkgroup: 128,
    });
    expect(sizes.localSize).toBe(128);
    expect(sizes.groupSize).toBe(128 * DEFAULT_BLOCK_SIZE);
  });

  it("lets the invocations limit bind when it is the tighter of the two", () => {
    // maxComputeInvocationsPerWorkgroup bounds the *product* of the three
    // workgroup dimensions, so for a 1-D dispatch it can be smaller than X.
    const sizes = resolveWorkgroupSizes({
      maxComputeWorkgroupSizeX: 256,
      maxComputeInvocationsPerWorkgroup: 64,
    });
    expect(sizes.localSize).toBe(64);
  });

  it("rounds a non-power-of-two limit down", () => {
    // sum1/sum2/sum3 all reduce with a doubling shift, which is only correct
    // for a power-of-two thread count; the C++ settings reject such values
    // outright (checkpow2), and rounding down is the WebGPU equivalent.
    expect(
      resolveWorkgroupSizes({
        maxComputeWorkgroupSizeX: 200,
        maxComputeInvocationsPerWorkgroup: 200,
      }).localSize
    ).toBe(128);
  });

  it("falls back to the conservative limit when a device reports none", () => {
    // An unreported limit must not be read as "unbounded" -- that is how 256
    // would come back through the back door on a device that never agreed to
    // it. 128 is the smallest value a conformant device need offer.
    expect(resolveWorkgroupSizes(null).localSize).toBe(128);
    expect(resolveWorkgroupSizes({}).localSize).toBe(128);
  });

  it("fails loudly rather than building a workgroup the reductions do not fit", () => {
    // Below anything conformant, so the device is broken; continuing would
    // dispatch a workgroup sum3's stride (LOCALSIZE/BLOCKSIZE) cannot serve.
    expect(() =>
      resolveWorkgroupSizes({
        maxComputeWorkgroupSizeX: 16,
        maxComputeInvocationsPerWorkgroup: 16,
      })
    ).toThrow(/too small/);
  });
});

// ---------------------------------------------------------------------------
// 2. layout: 7's table, and the +1 that 7 bolds
// ---------------------------------------------------------------------------

describe("oitPixelCount", () => {
  it("is (width+1)*(height+1), not width*height", () => {
    // 7 bolds this, and vkrender.cc:2864 computes it exactly so. The extra row
    // and column are slack for sum1/sum3 walking count[] in whole workgroups:
    // no fragment rasterizes at x == width, but the round-up reads past it.
    expect(oitPixelCount(100, 50)).toBe(101 * 51);
    expect(oitPixelCount(100, 50)).not.toBe(100 * 50);
  });

  it("stays positive for the smallest canvas", () => {
    expect(oitPixelCount(1, 1)).toBe(4);
  });
});

describe("oitLayout", () => {
  const sizes = resolveWorkgroupSizes(DEFAULT_LIMITS);

  it("matches 7's table by hand for a small canvas", () => {
    // 100x50 -> pixels 5151, G = ceil(5151/2048) = 3, Pixels = 6144.
    const layout = oitLayout(100, 50, sizes);
    expect(layout.pixels).toBe(5151);
    expect(layout.workgroups).toBe(3);
    expect(layout.paddedPixels).toBe(6144);
    expect(layout.countBytes).toBe(6144 * 4);
    // Pixels+2: offset[0] seeds the first block and sum3 writes a sentinel at
    // offset[final+1] (sum3.glsl).
    expect(layout.offsetBytes).toBe((6144 + 2) * 4);
  });

  it("sizes count[] from the rounded-up pixel count, not the real one", () => {
    const layout = oitLayout(100, 50, sizes);
    expect(layout.countBytes).toBeGreaterThan(layout.pixels * 4);
    expect(layout.countBytes % 4).toBe(0);
  });

  it("pads globalSum[] to whole localSize blocks when G exceeds localSize", () => {
    // 1024x512 -> pixels 525825, G = ceil(525825/2048) = 257. sum2's single
    // workgroup covers localSize*ceil(G/localSize) entries, so the allocation
    // is 512 -- two whole blocks for 257 partial sums.
    const layout = oitLayout(1024, 512, sizes);
    expect(layout.pixels).toBe(525825);
    expect(layout.workgroups).toBe(257);
    expect(layout.globalSumEntries).toBe(512);
    expect(layout.globalSumBytes).toBe(512 * 4);
  });

  it("keeps every byte count a multiple of 4, as clearBuffer requires", () => {
    for (const [w, h] of [
      [1, 1],
      [7, 3],
      [100, 50],
      [1024, 512],
    ] as Array<[number, number]>) {
      const layout = oitLayout(w, h, sizes);
      for (const bytes of [layout.countBytes, layout.offsetBytes, layout.globalSumBytes]) {
        expect(bytes % 4, `${w}x${h}`).toBe(0);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// 3. allocation: what the device is asked for
// ---------------------------------------------------------------------------

describe("OITBuffers: allocation", () => {
  it("creates the six fixed buffers at 7's sizes", () => {
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);

    expect(byLabel(buffers, "asygl-oit-count")[0].size).toBe(oit.layout.countBytes);
    expect(byLabel(buffers, "asygl-oit-max-depth")[0].size).toBe(MAX_DEPTH_BYTES);
    expect(byLabel(buffers, "asygl-oit-global-sum")[0].size).toBe(
      oit.layout.globalSumBytes
    );
    expect(byLabel(buffers, "asygl-oit-offset")[0].size).toBe(oit.layout.offsetBytes);
    expect(byLabel(buffers, "asygl-oit-feedback")[0].size).toBe(FEEDBACK_SIZE_BYTES);
    expect(byLabel(buffers, "asygl-oit-feedback-staging")[0].size).toBe(
      FEEDBACK_SIZE_BYTES
    );
  });

  it("gives the counters COPY_DST, because resetForFrame clears them", () => {
    // clearBuffer is a copy-class command and requires COPY_DST; without the
    // bit the reset would be a validation error at encode time.
    const { device, buffers } = fakeDevice();
    new OITBuffers(device, 100, 50);
    for (const label of ["asygl-oit-count", "asygl-oit-global-sum"]) {
      const usage = byLabel(buffers, label)[0].usage;
      expect(usage & GPU_BUFFER_USAGE.COPY_DST, label).toBeTruthy();
      expect(usage & GPU_BUFFER_USAGE.STORAGE, label).toBeTruthy();
    }
  });

  it("does not give maxDepth COPY_DST -- nothing clears it", () => {
    // sum3 resets it itself with atomicExchange(maxDepth, 0u), so a clear here
    // would only discard late atomicMax results the reference tolerates.
    const { device, buffers } = fakeDevice();
    new OITBuffers(device, 100, 50);
    const usage = byLabel(buffers, "asygl-oit-max-depth")[0].usage;
    expect(usage & GPU_BUFFER_USAGE.STORAGE).toBeTruthy();
    expect(usage & GPU_BUFFER_USAGE.COPY_DST).toBeFalsy();
  });

  it("keeps MAP_READ off the feedback buffer and onto a staging copy", () => {
    // 5.1.2: MAP_READ "may only be combined with COPY_DST", so a buffer that
    // sum3 writes through a storage binding cannot be mapped for reading at
    // all. This is the whole reason the staging buffer exists.
    const { device, buffers } = fakeDevice();
    new OITBuffers(device, 100, 50);

    const feedback = byLabel(buffers, "asygl-oit-feedback")[0].usage;
    expect(feedback & GPU_BUFFER_USAGE.STORAGE).toBeTruthy();
    expect(feedback & GPU_BUFFER_USAGE.COPY_SRC).toBeTruthy();
    expect(feedback & GPU_BUFFER_USAGE.MAP_READ).toBeFalsy();

    const staging = byLabel(buffers, "asygl-oit-feedback-staging")[0].usage;
    expect(staging & GPU_BUFFER_USAGE.MAP_READ).toBeTruthy();
    expect(staging & GPU_BUFFER_USAGE.COPY_DST).toBeTruthy();
    // The one combination 5.1.2 permits, and nothing else.
    expect(staging).toBe(GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST);
    expect(staging & GPU_BUFFER_USAGE.STORAGE).toBeFalsy();
  });

  it("allocates no PSI storage until a scene asks for any", () => {
    // Both backends start at maxFragments = 0 (vkrender.cc:342) and grow from
    // feedback before the first transparent fragment draws. Creating nothing
    // keeps an opaque-only frame from paying an allocation it can never use.
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    expect(oit.fragmentBuffer).toBeNull();
    expect(oit.depthBuffer).toBeNull();
    expect(oit.fragmentCapacity).toBe(0);
    expect(byLabel(buffers, "asygl-oit-fragment")).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 4. per-frame reset
// ---------------------------------------------------------------------------

describe("OITBuffers: resetForFrame", () => {
  it("clears count[] and globalSum[], and nothing else", () => {
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder, clears } = fakeEncoder();

    oit.resetForFrame(encoder);

    expect(clears).toHaveLength(2);
    expect(clears.map((c) => c.buffer.descriptor.label)).toEqual([
      "asygl-oit-count",
      "asygl-oit-global-sum",
    ]);
    // The feedback pair must not be touched: clearing feedback would destroy
    // the report readFeedback is about to read.
    expect(clears.some((c) => c.buffer === oit.feedbackBuffer)).toBe(false);
    // Seven fixed buffers: the six counter/offset lists, plus the reduce-params uniform
    // added in place of Vulkan's push-constant block.
    expect(buffers).toHaveLength(7);
  });

  it("clears whole buffers at offsets that satisfy clearBuffer", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder, clears } = fakeEncoder();

    oit.resetForFrame(encoder);

    for (const { buffer, offset, size } of clears) {
      // Both are hard requirements of GPUCommandEncoder.clearBuffer.
      expect((offset ?? 0) % 4).toBe(0);
      expect((size ?? buffer.size) % 4).toBe(0);
      expect(size).toBe(buffer.size);
    }
  });

  it("leaves maxDepth to sum3's atomicExchange", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder, clears } = fakeEncoder();

    oit.resetForFrame(encoder);

    expect(clears.some((c) => c.buffer === oit.maxDepthBuffer)).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// 5. growth: the 11/10 rule and its cap
// ---------------------------------------------------------------------------

describe("fragmentCapacityFor", () => {
  it("applies floor(11/10 * fragments), as both backends do", () => {
    // vkrender.cc:4516, glrender.cc:1027.
    expect(fragmentCapacityFor(100, DEFAULT_LIMITS)).toBe(110);
    expect(fragmentCapacityFor(1000, DEFAULT_LIMITS)).toBe(1100);
    // Rounded up, so the headroom is never short of what was asked for.
    expect(fragmentCapacityFor(11, DEFAULT_LIMITS)).toBe(13);
  });

  it("takes the tighter of the two ceilings", () => {
    // maxBufferSize bounds the allocation and maxStorageBufferBindingSize the
    // binding; 4.2.1 only guarantees one is <= the other.
    const stride = FRAGMENT_STRIDE_BYTES;
    expect(maxFragmentCount({ maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 20 })).toBe(
      (1 << 20) / stride
    );
    expect(maxFragmentCount({ maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 20 })).toBe(
      (1 << 20) / stride
    );
    expect(maxFragmentCount({ maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 27 })).toBe(
      (1 << 20) / stride
    );
  });

  it("refuses a scene that will not fit, instead of allocating short", () => {
    // There is no demote path here, and a short PSI buffer means the fragment
    // shader writes past the end -- discarded or redirected per 2.1.4 of the
    // spec, which produces silently wrong pixels rather than an error.
    const limits = { ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 16 * 1000 };
    expect(() => fragmentCapacityFor(1000, limits)).toThrow(/1100 slots/);
    expect(() => fragmentCapacityFor(1000, limits)).toThrow(/17600 B/);
  });

  it("reports the paper's manySpheres against a default-limits device", () => {
    // 20.7 M fragments is 7's stated reason for wanting a cap at all: at 16 B
    // a fragment that is 331 MB, past the 128 MiB default binding limit.
    // Recording the arithmetic here so the consequence is not a surprise.
    const manySpheres = 20_700_000;
    expect(manySpheres * FRAGMENT_STRIDE_BYTES).toBeGreaterThan(
      DEFAULT_LIMITS.maxStorageBufferBindingSize
    );
    expect(() => fragmentCapacityFor(manySpheres, DEFAULT_LIMITS)).toThrow(/20700000/);
  });
});

describe("OITBuffers: grow", () => {
  it("allocates vec4 colours and f32 depths per fragment", () => {
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);

    expect(oit.grow(1000)).toBe(true);

    expect(oit.fragmentCapacity).toBe(1100);
    expect(oit.fragmentBuffer!.size).toBe(1100 * FRAGMENT_STRIDE_BYTES);
    expect(oit.depthBuffer!.size).toBe(1100 * DEPTH_STRIDE_BYTES);
    for (const label of ["asygl-oit-fragment", "asygl-oit-depth"]) {
      const usage = byLabel(buffers, label)[0].usage;
      expect(usage & GPU_BUFFER_USAGE.STORAGE, label).toBeTruthy();
    }
  });

  it("never shrinks: a lighter frame keeps the allocation", () => {
    // The headroom is the point of the 11/10 rule -- reallocating (and
    // rebinding) on every frame would cost more than it saves.
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    oit.grow(1000);
    const fragment = oit.fragmentBuffer;

    expect(oit.grow(500)).toBe(false);
    expect(oit.grow(1000)).toBe(false);
    expect(oit.fragmentBuffer).toBe(fragment);
    expect(byLabel(buffers, "asygl-oit-fragment")).toHaveLength(1);
  });

  it("releases the old pair when the scene outgrows it", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    oit.grow(1000);
    const oldFragment = oit.fragmentBuffer;
    const oldDepth = oit.depthBuffer;

    expect(oit.grow(2000)).toBe(true);

    expect(oldFragment.destroyCount).toBe(1);
    expect(oldDepth.destroyCount).toBe(1);
    expect(oit.fragmentBuffer).not.toBe(oldFragment);
    expect(oit.fragmentCapacity).toBe(2200);
  });

  it("throws rather than allocating a buffer the device cannot bind", () => {
    const limits = { ...DEFAULT_LIMITS, maxStorageBufferBindingSize: 16 * 1000 };
    const { device } = fakeDevice(limits);
    const oit = new OITBuffers(device, 100, 50);

    expect(() => oit.grow(1000)).toThrow(/storage ceiling/);
    // Failed growth must leave the previous state intact, not half-grown.
    expect(oit.fragmentBuffer).toBeNull();
    expect(oit.fragmentCapacity).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// 6. feedback readback through the staging copy
// ---------------------------------------------------------------------------

describe("OITBuffers: feedback", () => {
  it("copies the eight bytes out of the storage buffer", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder, copies } = fakeEncoder();

    oit.encodeFeedbackCopy(encoder);

    expect(copies).toHaveLength(1);
    const copy = copies[0];
    // Identity, not shape: the copy really names sum3's buffer and the one
    // buffer 5.1.2 lets us map.
    expect(copy.source).toBe(oit.feedbackBuffer);
    expect(copy.destination).toBe(oit.feedbackStagingBuffer);
    expect(copy.sourceOffset).toBe(0);
    expect(copy.destinationOffset).toBe(0);
    expect(copy.size).toBe(FEEDBACK_SIZE_BYTES);
  });

  it("decodes size and fragments as little-endian u32", async () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder } = fakeEncoder();
    // Both above 2^16, so a byte-order or offset mistake cannot pass by luck.
    writeFeedback(oit.feedbackBuffer, 0x0001_0203, 0x1234_5678);

    oit.encodeFeedbackCopy(encoder);
    const feedback = await oit.readFeedback();

    expect(feedback.size).toBe(0x0001_0203);
    expect(feedback.fragments).toBe(0x1234_5678);
  });

  it("maps the staging buffer, not sum3's", async () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder } = fakeEncoder();

    oit.encodeFeedbackCopy(encoder);
    await oit.readFeedback();

    expect(oit.feedbackStagingBuffer.mapModes).toEqual([GPU_MAP_MODE.READ]);
    expect(oit.feedbackStagingBuffer.unmapCount).toBe(1);
    // The storage buffer was never mapped: 5.1.2 forbids it, and the fake
    // would have thrown if anything had tried.
    expect((oit.feedbackBuffer as any).mapped).toBe(false);
  });

  it("unmaps even when the read throws, so the GPU is not left waiting", async () => {
    // A mapped buffer cannot be used by the GPU; leaking the mapping would
    // stall every later submission that touches it.
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const staging = oit.feedbackStagingBuffer as any;
    staging.mapAsync = async () => {
      staging.mapped = true;
    };
    staging.getMappedRange = () => {
      throw new Error("read failed");
    };

    await expect(oit.readFeedback()).rejects.toThrow("read failed");
    expect(staging.unmapCount).toBe(1);
    expect(staging.mapped).toBe(false);
  });

  it("reads what the compute wrote, end to end", async () => {
    // The whole path: sum3's values land in the storage buffer, the copy moves
    // them, and readFeedback decodes them back out.
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const { encoder } = fakeEncoder();
    writeFeedback(oit.feedbackBuffer, 7, 1234);

    oit.encodeFeedbackCopy(encoder);
    expect(await oit.readFeedback()).toEqual({ size: 7, fragments: 1234 });
  });
});

// ---------------------------------------------------------------------------
// 7. lifecycle
// ---------------------------------------------------------------------------

describe("OITBuffers: resize and destroy", () => {
  it("does nothing when the canvas has not changed", () => {
    // A GPUBuffer's size is fixed at creation, so recreating identical buffers
    // would destroy three objects and invalidate their bind groups for nothing.
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);

    oit.resize(100, 50);

    expect(buffers).toHaveLength(7);
    expect(buffers.every((b) => b.destroyCount === 0)).toBe(true);
  });

  it("rebuilds the canvas-sized buffers and leaves the PSI pair alone", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    oit.grow(1000);
    const fragment = oit.fragmentBuffer;
    const count = oit.countBuffer;

    oit.resize(240, 120);

    expect(oit.layout.width).toBe(240);
    expect(oit.countBuffer).not.toBe(count);
    expect(count.destroyCount).toBe(1);
    expect(oit.countBuffer.size).toBe(
      oitLayout(240, 120, resolveWorkgroupSizes(DEFAULT_LIMITS)).countBytes
    );
    // Capacity counts fragments, not pixels: a resize must not throw away an
    // allocation that may be hundreds of megabytes.
    expect(oit.fragmentBuffer).toBe(fragment);
    expect(fragment.destroyCount).toBe(0);
  });

  it("re-derives the compute geometry from the device on resize", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    expect(oit.layout.localSize).toBe(256);

    // A device that only offers 128 must not keep a 256-thread layout.
    device.limits = {
      maxComputeWorkgroupSizeX: 128,
      maxComputeInvocationsPerWorkgroup: 128,
    };
    oit.resize(200, 100);
    expect(oit.layout.localSize).toBe(128);
  });

  it("releases everything, including a PSI pair that never grew", () => {
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);

    oit.destroy();

    for (const buffer of buffers) expect(buffer.destroyCount).toBe(1);
    expect(oit.fragmentBuffer).toBeNull();
    expect(oit.depthBuffer).toBeNull();
    expect(oit.fragmentCapacity).toBe(0);
  });

  it("releases the grown pair too", () => {
    const { device, buffers } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    oit.grow(1000);
    const fragment = oit.fragmentBuffer;
    const depth = oit.depthBuffer;

    oit.destroy();

    expect(fragment.destroyCount).toBe(1);
    expect(depth.destroyCount).toBe(1);
    // Eight in all: seven fixed plus the grown pair.
    expect(buffers).toHaveLength(9);
  });
});
