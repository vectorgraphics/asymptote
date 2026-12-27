// AsyGL -- unit tests for the OIT composite
//
// `blend.wgsl` is the pass that makes transparency order-independent, and it is the one
// part of this port whose correctness is a *picture*: headless Chromium does not
// composite WebGPU output (see playwright.webgpu.config.ts), so nothing here can look at
// a rendered pixel. What can be checked without a GPU is the arithmetic the shader
// performs, against a CPU model written from `base/shaders/blend.glsl`.
//
// The claim under test is order independence, and it is checkable directly: composite a
// pixel's fragment list in every input order and the result must not move. That is what
// core's centroid sort cannot promise, so it is the property that justifies the pass
// existing -- and unlike "it ran without an error" it fails if the sort is dropped,
// reversed, or fed the wrong end of a list.
//
// The model mirrors the shader branch for branch, including both `ARRAYSIZE` paths: they
// must agree with each other, because which one runs is a runtime choice from the previous
// frame's feedback and must not be able to change an image.

import { describe, it, expect } from "vitest";
import {
  BLEND_BIG_SIZE,
  BLEND_SMALL_SIZE,
  BLEND_SWITCH_DOWN,
  BLEND_SWITCH_UP,
  switchBlendPipeline,
} from "../../src/engine/webgpu/oit";
import { buildBlendModuleText, blendPrelude } from "../../src/engine/webgpu/shaders";

// ---------------------------------------------------------------------------
// The CPU reference
// ---------------------------------------------------------------------------

/** One fragment of a pixel's PSI list: the colour the store pass wrote and the window
 *  depth it wrote beside it. */
interface ListFragment {
  color: number[];
  depth: number;
}

/** What `fragment_blend` outputs for one pixel. `discarded` is the shader's `discard`:
 *  no list at all, so the surface keeps the opaque pass's answer. */
type BlendResult = { discarded: true } | { color: number[] };

interface BlendInput {
  /** `cap.a`: the captured opaque depth, or 0 for "nothing opaque here". */
  captureDepth: number;
  /** `cap.rgb`. */
  captureColor: number[];
  /** `W.background`, the base where nothing opaque was captured. */
  background: number[];
  /** The pixel's list, in the order the store pass left it. */
  fragments: ListFragment[];
  /** The module's compiled-in `ARRAYSIZE`. */
  arraySize: number;
  /** Negative controls only -- never what ships. `cull: false` drops blend's skip loop
   *  and `reverse: true` composites front to back. */
  cull?: boolean;
  reverse?: boolean;
}

/** `mix(outColor, color, color.a)`: one alpha, from the fragment being laid down, and
 *  applied to all four components as in GLSL. */
function blendOver(base: number[], color: number[]): number[] {
  const a = color[3];
  return base.map((v, i) => v * (1 - a) + color[i] * a);
}

/** `outColor.a = max(outColor.a, background.a)`. `blendOver` carries a fragment's own
 *  alpha into the result, which would present a composited pixel as partly transparent;
 *  an opaque background has nothing behind it to show through, so the alpha is raised to
 *  that, and a translucent one is left alone. Mirrors the last line of `blend.wgsl`. */
function clampAlpha(color: number[], background: number[]): number[] {
  return [color[0], color[1], color[2], Math.max(color[3], background[3])];
}

/** Model `fragment_blend` for one pixel. */
function cpuBlend(input: BlendInput): BlendResult {
  const size = input.fragments.length;
  if (size === 0) return { discarded: true };

  const cull = input.cull !== false;
  // The capture's alpha is depth, so the base is rebuilt with a = 1;
  // where nothing opaque was captured it is the clear colour instead. Note the base
  // follows `captureDepth` even with culling off -- that flag stands in for removing one
  // loop, and changing two things at once would test neither.
  let outColor =
    input.captureDepth !== 0
      ? [input.captureColor[0], input.captureColor[1], input.captureColor[2], 1]
      : [...input.background];

  const opaque = cull ? input.captureDepth : 0;
  const occluded = (depth: number): boolean => opaque !== 0 && depth >= opaque;

  // The load-bearing skip loop (6): hidden fragments are counted and stored, so this is
  // the only thing keeping them out of the composite.
  let k = 0;
  while (k < size && occluded(input.fragments[k].depth)) ++k;
  const n = size - k;
  if (n === 0) return { color: clampAlpha(outColor, input.background) };


  // What gets composited, in what order -- the one place the two branches differ.
  let order: ListFragment[];
  if (n <= input.arraySize) {
    // Shallow stack: insertion sort into private memory, culling as we go, because the
    // list is not depth-sorted and a hidden fragment can appear anywhere in it.
    const stack: ListFragment[] = [input.fragments[k]];
    ++k;
    while (k < size) {
      const f = input.fragments[k];
      if (occluded(f.depth)) {
        ++k;
        continue;
      }
      let j = stack.length;
      while (j > 0 && f.depth > stack[j - 1].depth) {
        stack[j] = stack[j - 1];
        --j;
      }
      stack[j] = f;
      ++k;
    }
    order = stack;
  } else {
    // Deep stack: sort the list in place from k+1 with the reference's `j > 0` bound,
    // then composite the surviving tail of it.
    const arr = input.fragments.map((f) => ({ ...f }));
    for (let i = k + 1; i < size; ++i) {
      const temp = arr[i];
      let j = i;
      while (j > 0 && temp.depth > arr[j - 1].depth) {
        arr[j] = arr[j - 1];
        --j;
      }
      arr[j] = temp;
    }
    order = arr.slice(k).filter((f) => !occluded(f.depth));
  }

  if (input.reverse) order = [...order].reverse();
  for (const f of order) outColor = blendOver(outColor, f.color);
  return { color: clampAlpha(outColor, input.background) };
}

/** A fragment set with distinct depths. Ties have no defined composite order in either
 *  path -- the sort keeps them in list order -- so a permutation test over tied depths
 *  would be testing the input rather than the shader. */
function fragments(count: number, baseDepth: number): ListFragment[] {
  return Array.from({ length: count }, (_, i) => ({
    color: [0.1 * (i + 1), 0.05 * (i + 1), 0.02 * (i + 1), i % 3 === 0 ? 1 : 0.4],
    depth: baseDepth + 0.01 * (count - i),
  }));
}

/** Every permutation of `list`, for the small counts a permutation test can carry. */
function permutations<T>(list: T[]): T[][] {
  if (list.length <= 1) return [list];
  const out: T[][] = [];
  for (let i = 0; i < list.length; ++i) {
    const rest = [...list.slice(0, i), ...list.slice(i + 1)];
    for (const tail of permutations(rest)) out.push([list[i], ...tail]);
  }
  return out;
}

const BACKGROUND = [0.25, 0.5, 0.75, 1];
const CAPTURE_COLOR = [0.8, 0.2, 0.1];

// ---------------------------------------------------------------------------
// The gate: order independence
// ---------------------------------------------------------------------------

describe("the composite is order-independent", () => {
  it("gives one answer for every input order, on the small stack", () => {
    // Five fragments and both variants: 120 permutations is exhaustive rather than
    // sampled, which is the difference between checking a property and hoping.
    for (const arraySize of [BLEND_SMALL_SIZE, BLEND_BIG_SIZE]) {
      const list = fragments(5, 0.2);
      const input: BlendInput = {
        captureDepth: 0.9,
        captureColor: CAPTURE_COLOR,
        background: BACKGROUND,
        fragments: list,
        arraySize,
      };
      const expected = cpuBlend(input);
      for (const permutation of permutations(list)) {
        expect(cpuBlend({ ...input, fragments: permutation })).toEqual(expected);
      }
    }
  });

  it("and on the deep stack, past ARRAYSIZE", () => {
    // Rotations rather than permutations: 20! is not a test, and insertion sort's result
    // depends only on the multiset of depths.
    const list = fragments(20, 0.3);
    const input: BlendInput = {
      captureDepth: 0.95,
      captureColor: CAPTURE_COLOR,
      background: BACKGROUND,
      fragments: list,
      arraySize: BLEND_SMALL_SIZE,
    };
    const expected = cpuBlend(input);
    for (let shift = 1; shift < list.length; ++shift) {
      const rotated = [...list.slice(shift), ...list.slice(0, shift)];
      expect(cpuBlend({ ...input, fragments: rotated })).toEqual(expected);
    }
  });

  it("does not depend on which ARRAYSIZE variant ran", () => {
    // The switch is a runtime choice, so if the two paths disagreed the pipeline choice
    // would change the image. Checked across the boundary in both directions, with half
    // each list occluded and once with nothing opaque at all.
    for (const n of [1, 2, BLEND_SMALL_SIZE - 1, BLEND_SMALL_SIZE, BLEND_SMALL_SIZE + 1, 20, 300]) {
      const list = fragments(n, 0);
      for (const captureDepth of [0, n * 0.005]) {
        const input: BlendInput = {
          captureDepth,
          captureColor: CAPTURE_COLOR,
          background: BACKGROUND,
          fragments: list,
          arraySize: BLEND_SMALL_SIZE,
        };
        const expected = cpuBlend(input);
        expect(cpuBlend({ ...input, arraySize: BLEND_BIG_SIZE })).toEqual(expected);
        // Exactly ARRAYSIZE deep is the small path's boundary case.
        expect(cpuBlend({ ...input, arraySize: n })).toEqual(expected);
      }
    }
  });

  it("the check is not vacuous: compositing front to back changes the pixel", () => {
    // A zero diff only means something if it could have been nonzero. Reversing the walk
    // must move every multi-fragment pixel -- that difference is exactly what separates
    // exact transparency from the centroid sort this replaces.
    const input: BlendInput = {
      captureDepth: 0.9,
      captureColor: CAPTURE_COLOR,
      background: BACKGROUND,
      fragments: fragments(4, 0.2),
      arraySize: BLEND_SMALL_SIZE,
    };
    expect(cpuBlend({ ...input, reverse: true })).not.toEqual(cpuBlend(input));

    // And on the deep stack too, where the sort happens in place instead.
    const deep = { ...input, fragments: fragments(24, 0.2) };
    expect(cpuBlend({ ...deep, reverse: true })).not.toEqual(cpuBlend(deep));
  });
});

// ---------------------------------------------------------------------------
// Occlusion, the sentinel, and the two cases that write nothing new
// ---------------------------------------------------------------------------

describe("the composite's base and its culling", () => {
  it("drops every fragment at or behind the captured depth", () => {
    // Depths straddling an opaque surface at 0.5, in an order that hides two of them. The
    // survivor is only half opaque so the hidden fragments still show through: with an
    // opaque one they would overwrite the base and culling would be invisible either way,
    // which is exactly how a vacuous control passes.
    const list: ListFragment[] = [
      { color: [1, 0, 0, 1], depth: 0.8 },
      { color: [0, 1, 0, 0.5], depth: 0.1 },
      { color: [0, 0, 1, 1], depth: 0.6 },
    ];
    const input: BlendInput = {
      captureDepth: 0.5,
      captureColor: CAPTURE_COLOR,
      background: BACKGROUND,
      fragments: list,
      arraySize: BLEND_SMALL_SIZE,
    };
    // `clampAlpha` is the shader's last step, so the reference has it too: these
    // fragments are half transparent by design, and only their RGB discriminates.
    expect(cpuBlend(input)).toEqual({
      color: clampAlpha(blendOver([...CAPTURE_COLOR, 1], list[1].color), BACKGROUND),
    });

    // Without the skip loop both hidden fragments would composite over the surface
    // hiding them -- which is why 6 calls this loop load-bearing rather than defensive.
    expect(cpuBlend({ ...input, cull: false })).not.toEqual(cpuBlend(input));
  });

  it("writes the opaque base alone when every fragment is hidden", () => {
    // Still a write, not a discard: `blend.glsl` outputs the base here, and discarding
    // would leave the surface's own blend of the hidden fragments standing.
    expect(
      cpuBlend({
        captureDepth: 0.2,
        captureColor: CAPTURE_COLOR,
        background: BACKGROUND,
        fragments: [
          { color: [1, 1, 1, 1], depth: 0.9 },
          { color: [0, 0, 0, 1], depth: 0.8 },
        ],
        arraySize: BLEND_SMALL_SIZE,
      })
    ).toEqual({ color: [...CAPTURE_COLOR, 1] });
  });

  it("composites onto the background where nothing opaque was captured", () => {
    // `cap.a == 0` is the "nothing here" sentinel, and with it there is no
    // depth to cull against either.
    //
    // Every fragment is half transparent on purpose: one opaque fragment would replace the
    // base outright and make the two bases indistinguishable, so the assertion below could
    // not tell a captured base from a cleared one.
    const list: ListFragment[] = [
      { color: [1, 0, 0, 0.5], depth: 0.03 },
      { color: [0, 1, 0, 0.5], depth: 0.02 },
      { color: [0, 0, 1, 0.5], depth: 0.01 },
    ];
    const input: BlendInput = {
      captureDepth: 0,
      captureColor: CAPTURE_COLOR,
      background: BACKGROUND,
      fragments: list,
      arraySize: BLEND_SMALL_SIZE,
    };
    let expected = [...BACKGROUND];
    for (const f of [...list].sort((a, b) => b.depth - a.depth)) {
      expected = blendOver(expected, f.color);
    }
    expect(cpuBlend(input)).toEqual({ color: clampAlpha(expected, BACKGROUND) });

    // The same list under an opaque surface is a different pixel: its base is the captured
    // colour rather than the clear one. So this is not passing on the input alone.
    expect(cpuBlend({ ...input, captureDepth: 0.99 })).not.toEqual(cpuBlend(input));
  });

  it("discards a pixel with no list at all", () => {
    // The reason the blend pass loads its attachment instead of clearing it: without this,
    // every opaque pixel would be rewritten from the capture.
    expect(
      cpuBlend({
        captureDepth: 0.5,
        captureColor: CAPTURE_COLOR,
        background: BACKGROUND,
        fragments: [],
        arraySize: BLEND_SMALL_SIZE,
      })
    ).toEqual({ discarded: true });
  });

  it("blends with each fragment's own alpha", () => {
    // `mix(base, color, color.a)`: a fully transparent fragment leaves the base untouched
    // and an opaque one replaces it.
    const input: BlendInput = {
      captureDepth: 0,
      captureColor: CAPTURE_COLOR,
      background: BACKGROUND,
      fragments: [],
      arraySize: BLEND_SMALL_SIZE,
    };
    expect(cpuBlend({ ...input, fragments: [{ color: [1, 1, 1, 0], depth: 0.5 }] })).toEqual({
      color: BACKGROUND,
    });
    expect(cpuBlend({ ...input, fragments: [{ color: [1, 1, 1, 1], depth: 0.5 }] })).toEqual({
      color: [1, 1, 1, 1],
    });
  });

  it("presents a composited pixel as opaque when the background is", () => {
    const input: BlendInput = {
      captureDepth: 0,
      captureColor: CAPTURE_COLOR,
      background: BACKGROUND,
      fragments: [{ color: [1, 0, 0, 0.3], depth: 0.5 }],
      arraySize: BLEND_SMALL_SIZE,
    };
    // Unclamped, `mix` leaves this pixel partly transparent...
    expect(blendOver([...BACKGROUND], input.fragments[0].color)[3]).toBeLessThan(1);
    // ...which is how whatever sits behind the canvas came to show through it.
    expect(cpuBlend(input).color[3]).toBe(1);

    // A translucent background keeps the alpha it composites to, raised only to its own.
    const half: BlendInput = { ...input, background: [0, 0, 0, 0.5] };
    expect(cpuBlend(half).color[3]).toBe(0.5);
  });
});

// ---------------------------------------------------------------------------
// The ARRAYSIZE switch
// ---------------------------------------------------------------------------

describe("switchBlendPipeline", () => {
  it("keeps the reference's constants and their ordering", () => {
    // `renderBase.h` static-asserts the deadband does not invert; here that is a test,
    // because an inverted pair would flip pipelines on alternate frames.
    expect(BLEND_SMALL_SIZE).toBe(16);
    expect(BLEND_BIG_SIZE).toBe(128);
    expect(BLEND_SWITCH_UP).toBe(BLEND_SMALL_SIZE);
    expect(BLEND_SWITCH_DOWN).toBeLessThan(BLEND_SWITCH_UP);
  });

  it("switches up past the threshold and down at or below the deadband", () => {
    expect(switchBlendPipeline(false, BLEND_SWITCH_UP)).toBe(false); // not past it yet
    expect(switchBlendPipeline(false, BLEND_SWITCH_UP + 1)).toBe(true);
    expect(switchBlendPipeline(true, BLEND_SMALL_SIZE)).toBe(true);
    expect(switchBlendPipeline(true, BLEND_SWITCH_DOWN + 1)).toBe(true);
    expect(switchBlendPipeline(true, BLEND_SWITCH_DOWN)).toBe(false);
  });

  it("does not flap on a scene sitting between the two thresholds", () => {
    // The point of the deadband: a count in (SWITCH_DOWN, SWITCH_UP] leaves the choice
    // alone whichever way it arrived.
    for (const depth of [BLEND_SWITCH_DOWN + 1, BLEND_SWITCH_DOWN + 4, BLEND_SWITCH_UP]) {
      expect(switchBlendPipeline(true, depth)).toBe(true);
      expect(switchBlendPipeline(false, depth)).toBe(false);
    }
  });

  it("is fed a count that over-estimates, which is the safe direction", () => {
    // `OITFeedback.size` includes fragments blend may still discard behind opaque
    // geometry. Over-estimating picks the big stack -- a slower sort -- while under- one
    // would silently drop fragments from the composite.
    expect(switchBlendPipeline(false, BLEND_BIG_SIZE)).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// The generated modules
// ---------------------------------------------------------------------------

describe("buildBlendModuleText", () => {
  it("differs between the two variants only in ARRAYSIZE", () => {
    const small = buildBlendModuleText(BLEND_SMALL_SIZE);
    const big = buildBlendModuleText(BLEND_BIG_SIZE);
    expect(small.replace(`${BLEND_SMALL_SIZE}u`, "N")).toBe(big.replace(`${BLEND_BIG_SIZE}u`, "N"));
    expect(small).toContain(`const ARRAYSIZE: u32 = ${BLEND_SMALL_SIZE}u;`);
    expect(big).toContain(`const ARRAYSIZE: u32 = ${BLEND_BIG_SIZE}u;`);
  });

  it("carries OITParams, so stride comes from the uniform every other pass reads", () => {
    // 13: three modules indexing these buffers with two different constants is how the
    // count/store agreement would come apart, and blend indexes them the same way.
    const text = buildBlendModuleText(BLEND_SMALL_SIZE);
    expect(text).toContain("struct OITParams {");
    expect(text).toContain("params.stride");
    expect(blendPrelude(4)).toContain("const ARRAYSIZE: u32 = 4u;");
  });

  it("names both entry points and reads the capture unfiltered", () => {
    const text = buildBlendModuleText(BLEND_SMALL_SIZE);
    for (const entry of ["fn vertex_blend", "fn fragment_blend"]) {
      expect(text).toContain(entry);
    }
    // `textureLoad` at an integer coordinate is what keeps `float32-filterable`
    // irrelevant (5); sampling here would need it. Matched as a call, not a word: the
    // module's own comments name the alternative to explain why it is not used.
    expect(text).toContain("textureLoad(opaqueCapture");
    expect(text).not.toContain("textureSample(");
  });

  it("never emits a zero or negative array length", () => {
    expect(blendPrelude(0)).toContain("const ARRAYSIZE: u32 = 1u;");
    expect(blendPrelude(-8)).toContain("const ARRAYSIZE: u32 = 1u;");
  });
});
