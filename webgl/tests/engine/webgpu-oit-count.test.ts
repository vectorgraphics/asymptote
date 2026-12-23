// AsyGL -- unit tests for the OIT count, reduction and store kernels
//
// `count.wgsl`, `sum.wgsl` and `oit-fragment.wgsl` are wired
// to `beginTransparentSort`, and what has to hold is that counters, offsets and
// the fragment/depth lists match a CPU reference on a synthetic scene.
//
// That gate is the *only* automated correctness check available for these three
// kernels, and 10 says so: headless Chromium cannot capture WebGPU pixels, and
// `test:webgpu` can assert structure but not arithmetic. So this file checks the
// arithmetic against a CPU model and ties the numbers the engine writes into its
// params uniform to that model; WGSL validation lives in
// `webgpu-shaders.test.ts`, which already owns the naga harness.
//
// The two halves compose: the reduction decides *where* each fragment goes and the
// store pass puts it there, so the store tests are driven by the offsets these same
// scenes reduce to rather than by a second, independent set of numbers.
//
// What this does NOT prove: that the WGSL implements the model. The model is
// written from what the kernels compute, and the correspondence between the two
// is a reading -- each kernel's comments point at the GLSL block it came from, and
// the negative controls below are what keep a vacuous predicate from passing.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import * as naga from "naga-wasm";
import {
  oitPrelude,
  buildCountModuleText,
  buildSumModuleText,
  buildOITStoreModuleText,
  buildBlendModuleText,
  MAX_LIGHTS,
} from "../../src/engine/webgpu/shaders";

import {
  OITBuffers,
  BLEND_BIG_SIZE,
  BLEND_SMALL_SIZE,
  countStride,

  oitLayout,
  oitPixelCount,
  oitReduceParams,
  resolveWorkgroupSizes,
  OIT_PARAMS_BYTES,
  OIT_PARAMS_STRIDE_OFFSET,
  OIT_PARAMS_BLOCK_SIZE_OFFSET,
  OIT_PARAMS_FINAL_INDEX_OFFSET,
} from "../../src/engine/webgpu/oit";
import type { OITLayout } from "../../src/engine/webgpu/oit";

// --- fakes -----------------------------------------------------------------

/** Real spec values, so an assertion on a combined usage flag is meaningful. */
const GPU_BUFFER_USAGE = { UNIFORM: 0x0040, COPY_DST: 0x0008 };
const GPU_MAP_MODE = { READ: 0x0001, WRITE: 0x0002 };

// Node has neither of these; a real device would. Only the last describe below
// constructs an OITBuffers, which names them symbolically.
const realGlobals = new Map<string, PropertyDescriptor | undefined>();

beforeAll(() => {
  for (const [name, value] of Object.entries({
    GPUBufferUsage: GPU_BUFFER_USAGE,
    GPUMapMode: GPU_MAP_MODE,
  })) {
    if (!realGlobals.has(name)) {
      realGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
});

afterAll(() => {
  for (const [name, descriptor] of realGlobals) {
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  realGlobals.clear();
});

/** The limits a typical Chrome/Dawn device reports: the spec's defaults. */
const DEFAULT_LIMITS = {
  maxComputeWorkgroupSizeX: 256,
  maxComputeInvocationsPerWorkgroup: 256,
  maxStorageBufferBindingSize: 1 << 27,
  maxBufferSize: 1 << 28,
};

// ---------------------------------------------------------------------------
// The CPU reference
// ---------------------------------------------------------------------------
//
// A model of the three kernels, written from what they compute rather than from
// their index arithmetic: sum3's shuffle network is a fast way to produce
// per-pixel prefix sums and nothing else, so transcribing its bank-conflict
// strides would test the transcription against itself.

/** `sum1`: one entry per workgroup -- the total of that workgroup's span.
 *  Entries past `workgroups` stay zero, which is what `resetForFrame` guarantees
 *  and what makes sum2's padded tail harmless. */
function cpuSum1(count: Uint32Array, layout: OITLayout): Uint32Array {
  const globalSum = new Uint32Array(layout.globalSumEntries);
  for (let w = 0; w < layout.workgroups; ++w) {
    let sum = 0;
    const base = w * layout.groupSize;
    for (let k = 0; k < layout.groupSize; ++k) sum += count[base + k];
    globalSum[w] = sum;
  }
  return globalSum;
}

/** `sum2`: turn those into a prefix sum, in place. Each of the workgroup's
 *  `localSize` threads walks `blockSize` contiguous entries.
 *
 *  Transcribed from `base/shaders/GL/sum2.glsl`, including the part that is easy
 *  to get backwards: the store is `localSum[i] + shift`, where `localSum[i]` is
 *  the running total *before* element i and `shift` covers the earlier chunks. So
 *  the array comes out holding, at every index, the sum of everything strictly
 *  before it -- an exclusive prefix -- which is what makes sum3's `groupOffset`
 *  the base of workgroup w. An inclusive scan here would shift every offset by
 *  one and put each pixel's fragments in its neighbour's block. */
function cpuSum2(globalSum: Uint32Array, layout: OITLayout, blockSize: number): void {
  const totals = new Uint32Array(layout.localSize);
  // First walk: each chunk total, and `localSum` kept per thread as the GLSL
  // keeps it in a private array.
  const localSums: Uint32Array[] = [];
  for (let id = 0; id < layout.localSize; ++id) {
    const base = blockSize * id;
    const localSum = new Uint32Array(blockSize);
    let sum = 0;
    for (let i = 0; i < blockSize; ++i) {
      localSum[i] = sum;
      sum += globalSum[base + i];
    }
    localSums.push(localSum);
    totals[id] = sum;
  }
  // Inclusive scan over the chunk totals.
  let running = 0;
  const scanned = new Uint32Array(layout.localSize);
  for (let id = 0; id < layout.localSize; ++id) {
    running += totals[id];
    scanned[id] = running;
  }
  // Store: the element's own exclusive prefix within its chunk, plus everything
  // in the chunks before it.
  for (let id = 0; id < layout.localSize; ++id) {
    const chunkShift = id > 0 ? scanned[id - 1] : 0;
    const base = blockSize * id;
    for (let i = 0; i < blockSize; ++i) {
      globalSum[base + i] = localSums[id][i] + chunkShift;
    }
  }
}

/** `sum3`: scatter the per-pixel prefix sums, and report the frame total. */
function cpuSum3(
  count: Uint32Array,
  globalSum: Uint32Array,
  offset: Uint32Array,
  layout: OITLayout
): { size: number; fragments: number } {
  let size = 0;
  for (let i = 0; i < layout.paddedPixels; ++i) {
    if (count[i] > size) size = count[i];
  }
  for (let w = 0; w < layout.workgroups; ++w) {
    // globalSum[w] is the prefix over earlier workgroups once sum2 has run.
    let running = globalSum[w];
    const base = w * layout.groupSize;
    for (let k = 0; k < layout.groupSize; ++k) {
      running += count[base + k];
      offset[base + k] = running;
    }
  }
  const finalIndex = oitReduceParams(layout).finalIndex;
  const fragments = offset[finalIndex];
  // The sentinel sum3 writes after the total.
  offset[finalIndex + 1] = fragments;
  return { size, fragments };
}

/** The expectation, computed without reference to any of the above: an inclusive
 *  running total. */
function naivePrefix(count: Uint32Array, n: number): Uint32Array {
  const out = new Uint32Array(n);
  let running = 0;
  for (let i = 0; i < n; ++i) {
    running += count[i];
    out[i] = running;
  }
  return out;
}

/** The largest per-pixel count -- `maxDepth`, which blend's small/big switch is
 *  sized from. A loop rather than `Math.max(...count)`: the canvases here reach
 *  two million entries, and spreading that into a call is both slow and past the
 *  argument limit. */
function maxCount(count: Uint32Array): number {
  let max = 0;
  for (let i = 0; i < count.length; ++i) if (count[i] > max) max = count[i];
  return max;
}

/** Compare two arrays element by element and report the first difference.
 *
 *  Not `toEqual`: at two million entries a mismatch would print millions of lines
 *  and bury the one that matters, and boxing the whole array to compare it is
 *  slower than walking it. */
function expectSame(actual: Uint32Array, expected: Uint32Array, what: string): void {
  const n = Math.min(actual.length, expected.length);
  for (let i = 0; i < n; ++i) {
    if (actual[i] !== expected[i]) {
      throw new Error(
        `${what}: first difference at index ${i}: got ${actual[i]}, ` +
          `expected ${expected[i]} (lengths ${actual.length} vs ${expected.length})`
      );
    }
  }
  expect(actual.length, `${what}: length`).toBe(expected.length);
}

/** Run the whole reduction and return every buffer it produced. */
function reduce(count: Uint32Array, layout: OITLayout) {
  const params = oitReduceParams(layout);
  const globalSum = cpuSum1(count, layout);
  cpuSum2(globalSum, layout, params.blockSize);
  const offset = new Uint32Array(layout.paddedPixels + 2);
  const feedback = cpuSum3(count, globalSum, offset, layout);
  return { params, globalSum, offset, feedback };
}

// ---------------------------------------------------------------------------
// Synthetic scenes
// ---------------------------------------------------------------------------

/** Where a rasterizer would have put each transparent fragment. */
function scene(
  width: number,
  height: number,
  fragments: Array<[number, number]>
): { count: Uint32Array; layout: OITLayout } {
  const sizes = resolveWorkgroupSizes(DEFAULT_LIMITS);
  const layout = oitLayout(width, height, sizes);
  const count = new Uint32Array(layout.paddedPixels);
  const stride = countStride(width);
  for (const [x, y] of fragments) {
    const index = y * stride + x;
    expect(index, `fragment at (${x},${y}) is inside the buffer`).toBeLessThan(
      layout.paddedPixels
    );
    count[index] += 1;
  }
  return { count, layout };
}

/** A spread of fragments covering many pixels, some of them twice. */
function spread(width: number, height: number): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  for (let y = 0; y < height; y += 3) {
    for (let x = 0; x < width; x += 5) {
      out.push([x, y]);
      if ((x + y) % 2 === 0) out.push([x, y]);
    }
  }
  return out;
}

/** Every scene the arithmetic is checked on. `workgroups` and `blockSize` are
 *  the two numbers the dispatches depend on, so the list moves both: one
 *  workgroup, a partial block, and enough workgroups that sum2's threads each
 *  walk more than one entry. */
const SCENES: Array<{
  name: string;
  width: number;
  height: number;
  fragments: () => Array<[number, number]>;
}> = [
  { name: "1x1 canvas", width: 1, height: 1, fragments: () => [[0, 0]] },
  { name: "empty scene", width: 64, height: 32, fragments: () => [] },
  { name: "one fragment", width: 100, height: 50, fragments: () => [[37, 11]] },
  {
    name: "everything in one pixel",
    width: 100,
    height: 50,
    fragments: () => new Array(500).fill([9, 9] as [number, number]),
  },
  {
    name: "spread over a small canvas",
    width: 100,
    height: 50,
    fragments: () => spread(100, 50),
  },
  {
    // 1024x512 is 257 workgroups at the defaults -- one more than localSize, so
    // sum2's threads each walk two entries and the allocation pads to 512.
    name: "workgroups just past localSize",
    width: 1024,
    height: 512,
    fragments: () => spread(1024, 512).filter((_, i) => i % 7 === 0),
  },
  {
    name: "several entries per thread",
    width: 2048,
    height: 1024,
    fragments: () => spread(2048, 1024).filter((_, i) => i % 31 === 0),
  },
];

// ---------------------------------------------------------------------------
// The gate: counters and offsets match the CPU reference
// ---------------------------------------------------------------------------

describe("count and offset buffers vs a CPU reference", () => {
  for (const testCase of SCENES) {
    it(`${testCase.name}: offset[] is the inclusive prefix sum of count[]`, () => {
      const { count, layout } = scene(testCase.width, testCase.height, testCase.fragments());
      const { offset, feedback } = reduce(count, layout);

      expectSame(
        offset.subarray(0, layout.paddedPixels),
        naivePrefix(count, layout.paddedPixels),
        `${testCase.name}: offset[]`
      );

      // The frame total is the last prefix sum, and the sentinel after it copies
      // it. Neither is read back here, but the growth check depends on both.
      const total = count.reduce((a, b) => a + b, 0);
      expect(feedback.fragments).toBe(total);
      expect(offset[oitReduceParams(layout).finalIndex + 1]).toBe(total);

      // `size` is the largest per-pixel count: what blend's small/big switch will
      // be sized from, so it must not under-report any pixel.
      expect(feedback.size).toBe(maxCount(count));
    });
  }

  it("counts through the stride count.wgsl indexes with", () => {
    // The stride is part of the contract: a fragment at (x,y) lands at
    // y*(width+1)+x, so the spare column must stay untouched.
    const { count, layout } = scene(8, 4, [
      [0, 0],
      [7, 3],
      [0, 3],
    ]);
    expect(countStride(8)).toBe(9);
    expect(count[0 * 9 + 0]).toBe(1);
    expect(count[3 * 9 + 7]).toBe(1);
    expect(count[3 * 9 + 0]).toBe(1);
    expect(count.reduce((a, b) => a + b, 0)).toBe(3);
    expect(oitPixelCount(8, 4)).toBe(9 * 5);
    expect(layout.paddedPixels).toBeGreaterThanOrEqual(9 * 5);
  });

  it("sum2 leaves an exclusive prefix over the workgroup sums", () => {
    // The contract sum3 depends on, pinned on its own so a mistake here cannot
    // hide inside a matching pair of wrong answers: after sum2, entry w holds the
    // total of every workgroup *before* w. oit.tex puts the same fact in the
    // fragment pass -- an offset "indexes the location after the last entry of
    // the block" -- and sum3 turns it into an inclusive prefix from there.
    for (const testCase of SCENES) {
      const { count, layout } = scene(testCase.width, testCase.height, testCase.fragments());
      const before = cpuSum1(count, layout);
      cpuSum2(before, layout, oitReduceParams(layout).blockSize);

      let expected = 0;
      for (let w = 0; w < layout.workgroups; ++w) {
        expect(before[w], `${testCase.name}: globalSum[${w}]`).toBe(expected);
        let total = 0;
        const base = w * layout.groupSize;
        for (let k = 0; k < layout.groupSize; ++k) total += count[base + k];
        expected += total;
      }
    }
  });

  it("sum2's single workgroup fits the globalSum allocation it walks", () => {
    // sum2 covers localSize*blockSize entries from one workgroup. If that ever
    // exceeded the allocation, the shader would read past the end and produce
    // wrong prefix sums rather than an error -- so pin the invariant directly.
    for (const testCase of SCENES) {
      const { layout } = scene(testCase.width, testCase.height, []);
      const { blockSize } = oitReduceParams(layout);
      expect(
        layout.localSize * blockSize,
        `${testCase.name}: localSize*blockSize`
      ).toBeLessThanOrEqual(layout.globalSumEntries);
    }
  });

  it("the reference is a function of its inputs, so the checks above are not passing by accident", () => {
    const { count, layout } = scene(200, 100, spread(200, 100));
    const first = reduce(count, layout);
    const second = reduce(count, layout);
    expectSame(first.offset, second.offset, "offset[]");
    expect(first.feedback).toEqual(second.feedback);
  });
});

// ---------------------------------------------------------------------------
// Phase 4: the store pass -- fragment[] and depth[] contents
// ---------------------------------------------------------------------------
//
// The count and reduction passes decide *where* each fragment goes; the store pass
// is what puts it there. Its whole contract is four lines of
// `base/shaders/fragment.glsl`:
//
//     uint listIndex = atomicAdd(offset[element], -1u) - 1u;
//     fragment[listIndex] = linearColor;
//     depth[listIndex]    = gl_FragCoord.z;
//
// so what has to hold is that every fragment lands inside its own pixel's region,
// that no two fragments take the same slot, and that what lands there is the
// fragment's own colour and depth. Those are properties of the offsets above plus
// the decrement, and all three are checkable without a GPU.

/** One transparent fragment, as the rasterizer would deliver it. */
interface StoredFragment {
  x: number;
  y: number;
  /** The shaded colour, `fragment[listIndex] = linearColor`. */
  color: number[];
  /** The window depth, `depth[listIndex] = gl_FragCoord.z`. */
  depth: number;
}

/** What the store pass wrote, keyed by slot. */
interface StoreResult {
  written: Map<number, StoredFragment>;
  /** Per-pixel offset[] after every decrement. */
  cursors: Map<number, number>;
}

/**
 * Model `fragment_oit_store`.
 *
 * The atomics make the *order* nondeterministic -- two fragments in one pixel may
 * take their slots in either direction -- so this walks the scene in order and
 * checks the properties that survive any interleaving: the slot each fragment
 * could have taken, uniqueness, and where each pixel's counter ends up.
 */
function cpuStore(offset: Uint32Array, fragments: StoredFragment[], layout: OITLayout): StoreResult {
  const stride = countStride(layout.width);
  // A copy: the decrement is destructive, and the reduction above is asserted
  // against the original in the tests before this one.
  const cursors = new Map<number, number>();
  const written = new Map<number, StoredFragment>();
  for (const f of fragments) {
    const element = f.y * stride + f.x;
    if (!cursors.has(element)) cursors.set(element, offset[element]);
    // `atomicAdd(&offset[element], -1u) - 1u`: take the pre-decrement value.
    const next = cursors.get(element)! - 1;
    cursors.set(element, next);
    const slot = next;

    expect(written.has(slot), `slot ${slot} is taken twice`).toBe(false);
    written.set(slot, f);
  }
  return { written, cursors };
}

/** Fragments for a scene, each with a distinguishable colour and depth so that a
 *  fragment stored in the wrong slot is visible rather than merely wrong. */
function sceneFragments(
  width: number,
  height: number,
  pixels: Array<[number, number]>
): StoredFragment[] {
  return pixels.map(([x, y], i) => ({
    x,
    y,
    color: [(i % 7) / 7, ((i + 3) % 5) / 5, ((i + 1) % 11) / 11, 0.3],
    depth: (i + 1) / (pixels.length + 1),
  }));
}

describe("the store pass fills fragment[] and depth[] from the reduced offsets", () => {
  /** Reduce a scene and model the store pass over it. */
  function stored(testCase: { width: number; height: number; fragments: () => Array<[number, number]> }) {
    const pixels = testCase.fragments();
    const { count, layout } = scene(testCase.width, testCase.height, pixels);
    const { offset } = reduce(count, layout);
    const fragments = sceneFragments(testCase.width, testCase.height, pixels);
    return { layout, offset, fragments, result: cpuStore(offset, fragments, layout), count };
  }

  for (const testCase of SCENES) {
    it(`${testCase.name}: every fragment lands in its own pixel's region`, () => {
      const { layout, offset, fragments, result, count } = stored(testCase);
      const stride = countStride(layout.width);

      // The region a pixel owns is [inclusive - count, inclusive): sum3's prefix
      // points one past its last slot, which is what makes the decrement walk it.
      for (const f of fragments) {
        const element = f.y * stride + f.x;
        const top = offset[element];
        const bottom = top - count[element];
        expect(result.cursors.get(element), `offset[${element}] is left decremented`).toBe(bottom);
      }

      // And every slot written belongs to the fragment that wrote it.
      expect(result.written.size).toBe(fragments.length);
      for (const [slot, f] of result.written) {
        const element = f.y * stride + f.x;
        const top = offset[element];
        const bottom = top - count[element];
        expect(slot, `slot ${slot} for a fragment at (${f.x},${f.y})`).toBeGreaterThanOrEqual(bottom);
        expect(slot).toBeLessThan(top);
      }
    });
  }

  it("stores each fragment's own colour and depth at the slot it took", () => {
    const { fragments, result } = stored({
      name: "spread",
      width: 64,
      height: 32,
      fragments: () => spread(64, 32),
    });
    // Every colour/depth pair in the scene is present exactly once, at a distinct
    // slot -- so nothing was overwritten, doubled up, or written from a stale one.
    const seen = new Set<string>();
    for (const [slot, f] of result.written) {
      const key = `${slot}:${f.color.join(",")}:${f.depth}`;
      expect(seen.has(key)).toBe(false);
      seen.add(key);
      expect(f.color.length).toBe(4);
    }
    expect(seen.size).toBe(fragments.length);
  });

  it("descending slots within a pixel, so blend's list is already depth-ordered-ish", () => {
    // Not a claim about depth order -- the composite sorts each pixel's list by
    // captured depth itself. What is checked is the direction:
    // each successive fragment of a pixel takes a lower slot, which is what
    // `atomicAdd(..., -1) - 1` means and what keeps the region from being walked
    // upwards into the next pixel's block.
    const { layout, offset, fragments, result } = stored({
      name: "one pixel",
      width: 8,
      height: 8,
      fragments: () => new Array(6).fill([3, 4] as [number, number]),
    });
    const element = 4 * countStride(layout.width) + 3;
    const slots = fragments.map((f) => slotOf(result, f));
    expect(new Set(slots).size).toBe(6);
    expect(slots[0]).toBe(offset[element] - 1);
    for (let i = 1; i < slots.length; ++i) {
      expect(slots[i], `slot ${i}`).toBe(slots[i - 1] - 1);
    }
  });

  it("the region check is not vacuous: a one-low offset puts fragments outside", () => {
    // The negative control. sum2 leaves an *exclusive* prefix and sum3 turns it
    // into an inclusive one; using the former directly -- or any off-by-one --
    // shifts every region down by one slot. If the predicate in the loop above
    // could not see that, it would hold for almost any offsets at all.
    const pixels = spread(32, 16);
    const { count, layout } = scene(32, 16, pixels);
    const good = reduce(count, layout).offset;
    const shifted = Uint32Array.from(good, (v) => (v > 0 ? v - 1 : v));
    const fragments = sceneFragments(32, 16, pixels);

    const escapes = (offsets: Uint32Array): number => {
      const stride = countStride(layout.width);
      let n = 0;
      for (const [slot, f] of cpuStore(offsets, fragments, layout).written) {
        const element = f.y * stride + f.x;
        // Judged against the inclusive prefix sum, whatever was used to place it.
        if (slot >= good[element] || slot < good[element] - count[element]) ++n;
      }
      return n;
    };

    expect(escapes(good)).toBe(0);
    expect(escapes(shifted)).toBeGreaterThan(0);
  });
});

/** The slot {@link cpuStore} gave a fragment. */
function slotOf(result: StoreResult, f: StoredFragment): number {
  for (const [slot, stored] of result.written) if (stored === f) return slot;
  throw new Error("fragment was never stored");
}


// ---------------------------------------------------------------------------
// The generated WGSL validates (real naga, offline)
// ---------------------------------------------------------------------------

/** Parse + validate a generated module with the real naga validator. */
function expectValid(source: string, label: string) {
  let module;
  expect(() => {
    module = naga.parseWgsl(source);
  }, `${label}: naga parse failed`).not.toThrow();
  expect(() => {
    naga.validate(module);
  }, `${label}: naga validation failed`).not.toThrow();
}

describe("count.wgsl, sum.wgsl, oit-fragment.wgsl and blend.wgsl validate", () => {
  const sizes = resolveWorkgroupSizes(DEFAULT_LIMITS);

  it("at the default compute geometry", () => {
    expectValid(buildCountModuleText(sizes), "count");
    expectValid(buildSumModuleText(sizes), "sum");
    // The store module composes the scene prelude, the params struct, all of
    // fragment.wgsl's shading and the store entry point -- four sources in one
    // module, so it is the one most likely to collide with itself.
    expectValid(buildOITStoreModuleText({ nmaterials: 8, nlights: MAX_LIGHTS }), "store");
  });

  it("at both ARRAYSIZE variants", () => {
    // Phase 5's composite declares `array<BlendElement, ARRAYSIZE>`, so the array length
    // is the one thing that differs between the two modules -- and a sort stack that
    // naga rejects would take the whole transparency path down at pipeline creation.
    expectValid(buildBlendModuleText(BLEND_SMALL_SIZE), "blend small");
    expectValid(buildBlendModuleText(BLEND_BIG_SIZE), "blend big");
  });

  it("at every workgroup size a conformant device may offer", () => {
    // resolveWorkgroupSizes clamps to what the device reports, so the module has
    // to be valid at all of them -- a `const` that only worked at 256 would break
    // on the compatibility feature level, whose guaranteed minimum is 128.
    for (const localSize of [32, 64, 128, 256]) {
      const candidate = {
        localSize,
        blockSize: 8,
        groupSize: localSize * 8,
      };
      expectValid(buildCountModuleText(candidate), `count localSize=${localSize}`);
      expectValid(buildSumModuleText(candidate), `sum localSize=${localSize}`);
    }
  });

  it("the validator actually rejects bad WGSL (negative control)", () => {
    let threw = false;
    try {
      naga.validate(naga.parseWgsl("@compute @workgroup_size(1) fn m() { let x: u32 = nope; }"));
    } catch {
      threw = true;
    }
    expect(threw).toBe(true);
  });

  it("catches the two spellings this port actually reached for", () => {
    // Both are plausible and both are wrong, so they are worth a regression test
    // rather than a comment. `final` is the GLSL push-constant's name and a
    // reserved WGSL keyword; `frag_coord` looks like the obvious spelling of
    // gl_FragCoord and does not exist -- the fragment stage reads it as
    // `@builtin(position)`.
    const cases: Array<[string, string]> = [
      ["reserved keyword", "struct P { final: u32 }\n@compute @workgroup_size(1) fn m() {}"],
      [
        "no frag_coord builtin",
        "@fragment fn f(@builtin(frag_coord) p: vec4<f32>) { let x = u32(p.x); }",
      ],
    ];
    for (const [label, source] of cases) {
      let threw = false;
      try {
        naga.validate(naga.parseWgsl(source));
      } catch {
        threw = true;
      }
      expect(threw, label).toBe(true);
    }
  });
});

describe("oitPrelude: the compute geometry baked into both modules", () => {
  const sizes = resolveWorkgroupSizes(DEFAULT_LIMITS);

  it("bakes in the same numbers the dispatches use", () => {
    // This is the whole reason the prelude is generated rather than written: a
    // shader whose @workgroup_size disagrees with resolveWorkgroupSizes would
    // dispatch more threads per workgroup than the device accepts.
    const text = oitPrelude(sizes);
    expect(text).toContain(`const LOCAL_SIZE: u32 = ${sizes.localSize}u;`);
    expect(text).toContain(`const BLOCK_SIZE: u32 = ${sizes.blockSize}u;`);
    expect(text).toContain(`const GROUP_SIZE: u32 = ${sizes.groupSize}u;`);
  });

  it("follows a device that offers fewer threads", () => {
    const clamped = resolveWorkgroupSizes({
      maxComputeWorkgroupSizeX: 128,
      maxComputeInvocationsPerWorkgroup: 128,
    });
    expect(oitPrelude(clamped)).toContain("const LOCAL_SIZE: u32 = 128u;");
    expect(buildSumModuleText(clamped)).toContain("const GROUP_SIZE: u32 = 1024u;");
  });

  it("declares OITParams once, for both modules", () => {
    // One source fixes the offsets, so count.wgsl cannot misread the buffer the
    // reduction writes.
    const text = oitPrelude(sizes);
    expect(text).toContain("struct OITParams {");
    for (const field of ["stride", "blockSize", "finalIndex", "pad"]) {
      expect(text).toContain(`  ${field}: u32,`);
    }
    expect(buildCountModuleText(sizes)).toContain("struct OITParams {");
    expect(buildSumModuleText(sizes)).toContain("struct OITParams {");
  });
});

// ---------------------------------------------------------------------------
// The params the engine writes are the params verified above
// ---------------------------------------------------------------------------

describe("the reduce-params uniform", () => {
  /** The slice of GPUDevice OITBuffers needs for this: allocate, and write. */
  function fakeDevice(limits: any = DEFAULT_LIMITS) {
    const writes: Array<{ buffer: any; offset: number; values: Uint32Array }> = [];
    const device: any = {
      limits,
      createBuffer: (descriptor: any) => ({
        descriptor,
        size: descriptor.size,
        usage: descriptor.usage,
        destroy: () => {},
      }),
      queue: {
        writeBuffer: (buffer: any, offset: number, values: Uint32Array) =>
          writes.push({ buffer, offset, values }),
      },
    };
    return { device, writes };
  }

  it("carries stride, blockSize and finalIndex at their declared offsets", () => {
    const { device, writes } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const layout = oit.layout;
    const params = oitReduceParams(layout);

    const write = writes.find((w) => w.buffer === oit.reduceParamsBuffer);
    expect(write, "the params uniform was never written").toBeDefined();
    expect(write!.offset).toBe(0);

    const view = new DataView(write!.values.buffer);
    expect(view.getUint32(OIT_PARAMS_STRIDE_OFFSET, true)).toBe(countStride(layout.width));
    expect(view.getUint32(OIT_PARAMS_BLOCK_SIZE_OFFSET, true)).toBe(params.blockSize);
    expect(view.getUint32(OIT_PARAMS_FINAL_INDEX_OFFSET, true)).toBe(params.finalIndex);

    // And those are exactly the numbers the CPU reference was driven with.
    const { count } = scene(100, 50, spread(100, 50));
    expect(params).toEqual(reduce(count, layout).params);
    expect(OIT_PARAMS_BYTES).toBe(16);
  });

  it("is rewritten when a resize changes the geometry, and not otherwise", () => {
    const { device, writes } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    const afterConstruction = writes.length;

    oit.resize(100, 50);
    expect(writes).toHaveLength(afterConstruction);

    oit.resize(240, 120);
    expect(writes).toHaveLength(afterConstruction + 1);
    const layout = oit.layout;
    const view = new DataView(writes[writes.length - 1].values.buffer);
    expect(view.getUint32(OIT_PARAMS_STRIDE_OFFSET, true)).toBe(countStride(240));
    expect(view.getUint32(OIT_PARAMS_FINAL_INDEX_OFFSET, true)).toBe(
      oitReduceParams(layout).finalIndex
    );
  });

  it("is a uniform the kernels can bind, and is never cleared per frame", () => {
    const { device } = fakeDevice();
    const oit = new OITBuffers(device, 100, 50);
    expect(oit.reduceParamsBuffer.usage & GPU_BUFFER_USAGE.UNIFORM).toBeTruthy();
    expect(oit.reduceParamsBuffer.usage & GPU_BUFFER_USAGE.COPY_DST).toBeTruthy();

    // Its contents are a function of the layout alone, so there is nothing to
    // re-establish each frame -- and clearing it would destroy the values the
    // next dispatch reads.
    const cleared: any[] = [];
    oit.resetForFrame({
      clearBuffer: (buffer: any) => cleared.push(buffer),
      copyBufferToBuffer: () => {},
    } as any);
    expect(cleared).not.toContain(oit.reduceParamsBuffer);
  });
});
