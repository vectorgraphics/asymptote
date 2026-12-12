// AsyGL -- unit tests for the WebGPU IBL pixel conversion (phase 6)
//
// `WebGPUEngine.setIBLMaps` cannot hand `TexData` straight to
// `queue.writeTexture`: the decoder produces three float32 channels per texel
// and `rgba16float` wants four binary16 ones. These tests pin the conversion in
// isolation, because a silent error here produces a *lit but wrong* image -- the
// kind of failure no validation error will ever report.
//
// The half-float cases are chosen to cover each branch of `floatToHalfBits`
// (normal, subnormal, underflow, overflow, Inf/NaN) plus the two rounding
// boundaries, which is where a hand-rolled conversion is most likely to be wrong.

import { describe, it, expect } from "vitest";
import {
  floatToHalfBits,
  texDataToRGBA16F,
  mipSize,
  RGBA16F_BYTES_PER_TEXEL,
} from "../../src/engine/webgpu/ibl";

/** Interpret a bit pattern as the float it encodes (for round-trip checks). */
function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const man = bits & 0x3ff;
  if (exp === 0) return sign * man * 2 ** -24;
  if (exp === 0x1f) return man ? NaN : sign * Infinity;
  return sign * (1 + man / 1024) * 2 ** (exp - 15);
}

describe("floatToHalfBits", () => {
  it("encodes the exact representable values", () => {
    // Every one of these is exactly representable in binary16, so the rounding
    // path must not perturb them.
    expect(floatToHalfBits(0)).toBe(0x0000);
    expect(floatToHalfBits(1)).toBe(0x3c00);
    expect(floatToHalfBits(-1)).toBe(0xbc00);
    expect(floatToHalfBits(0.5)).toBe(0x3800);
    expect(floatToHalfBits(2)).toBe(0x4000);
    expect(floatToHalfBits(-2)).toBe(0xc000);
    expect(floatToHalfBits(1.5)).toBe(0x3e00);
    // binary16's exponent range endpoints.
    expect(floatToHalfBits(2 ** -14)).toBe(0x0400); // smallest normal
    expect(floatToHalfBits(65504)).toBe(0x7bff); // largest normal
    expect(floatToHalfBits(2 ** -24)).toBe(0x0001); // smallest subnormal
  });

  it("preserves the sign of zero", () => {
    expect(floatToHalfBits(-0)).toBe(0x8000);
  });

  it("maps infinity and NaN to the binary16 forms", () => {
    expect(floatToHalfBits(Infinity)).toBe(0x7c00);
    expect(floatToHalfBits(-Infinity)).toBe(0xfc00);
    // A quiet NaN stays quiet: the payload is truncated, not dropped.
    const nan = floatToHalfBits(NaN);
    expect((nan >> 10) & 0x1f).toBe(0x1f);
    expect(nan & 0x3ff).not.toBe(0);
  });

  it("overflows to infinity past the largest normal", () => {
    expect(floatToHalfBits(70000)).toBe(0x7c00);
    expect(floatToHalfBits(-70000)).toBe(0xfc00);
    // 65520 sits exactly halfway between 65504 (0x7bff, odd) and infinity
    // (0x7c00, even), so ties-to-even picks infinity.
    expect(floatToHalfBits(65520)).toBe(0x7c00);
  });

  it("underflows to zero below the smallest subnormal", () => {
    // 2^-25 is exactly halfway between 0 and 2^-24; ties-to-even picks 0.
    expect(floatToHalfBits(2 ** -25)).toBe(0x0000);
    expect(floatToHalfBits(-(2 ** -25))).toBe(0x8000);
    // 1.5 * 2^-24 is halfway between 0x0001 (odd) and 0x0002 (even) -> 0x0002.
    expect(floatToHalfBits(1.5 * 2 ** -24)).toBe(0x0002);
  });

  it("rounds ties to even, not half up", () => {
    // man & 0x1fff == 0x1000 exactly, with an even kept mantissa: stays put.
    expect(floatToHalfBits(1 + 2 ** -11)).toBe(0x3c00);
    // Same remainder but past halfway: rounds up.
    expect(floatToHalfBits(1 + 2 ** -10)).toBe(0x3c01);
  });

  it("round-trips values that binary16 can represent exactly", () => {
    // Powers of two across the whole binary16 exponent range, plus the
    // midpoints of a few mantissas: all exact, so a round trip must be lossless.
    for (let e = -14; e <= 15; ++e) {
      const v = 2 ** e;
      expect(halfToFloat(floatToHalfBits(v))).toBe(v);
    }
    for (const v of [1.5, 0.75, 3.25, 1023.5, -0.875]) {
      expect(halfToFloat(floatToHalfBits(v))).toBe(v);
    }
  });

  it("keeps the round-trip error inside half an ulp for arbitrary values", () => {
    // The property that matters for an environment map: no texel drifts far
    // enough to be visible. Deterministic LCG so the test is reproducible.
    let seed = 12345;
    const rand = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
    for (let i = 0; i < 20000; ++i) {
      const v = rand() * 8 - 4; // the range an EXR environment map lives in
      const back = halfToFloat(floatToHalfBits(v));
      const ulp = Math.max(2 ** -24, Math.abs(v) * 2 ** -10);
      expect(Math.abs(back - v)).toBeLessThanOrEqual(ulp);
    }
  });
});

describe("texDataToRGBA16F", () => {
  it("expands 3-channel float32 to 4-channel binary16", () => {
    const tex = {
      width: 2,
      height: 1,
      // Two RGB texels: (1,0,-1) and (0.5,2,-0.25).
      data: new Float32Array([1, 0, -1, 0.5, 2, -0.25]),
    };
    const out = texDataToRGBA16F(tex);
    expect(out.length).toBe(2 * 4);
    expect(out[0]).toBe(0x3c00); // 1
    expect(out[1]).toBe(0x0000); // 0
    expect(out[2]).toBe(0xbc00); // -1
    expect(out[3]).toBe(0x3c00); // alpha 1
    expect(out[4]).toBe(0x3800); // 0.5
    expect(out[5]).toBe(0x4000); // 2
    expect(out[6]).toBe(0xb400); // -0.25
    expect(out[7]).toBe(0x3c00); // alpha 1
  });

  it("fills alpha with 1.0 for every texel", () => {
    const tex = { width: 3, height: 2, data: new Float32Array(18).fill(0.25) };
    const out = texDataToRGBA16F(tex);
    for (let i = 0; i < 6; ++i) expect(out[i * 4 + 3]).toBe(0x3c00);
  });

  it("tolerates a 4-channel source instead of silently mis-striding", () => {
    // `TexData` documents 3 channels, but the stride is read from the buffer
    // length so a decoder that keeps alpha cannot produce garbage.
    const tex = { width: 1, height: 1, data: new Float32Array([1, 2, 3, 4]) };
    const out = texDataToRGBA16F(tex);
    expect(out[0]).toBe(0x3c00);
    expect(out[1]).toBe(0x4000);
    expect(out[2]).toBe(0x4200);
    expect(out[3]).toBe(0x3c00); // alpha is still the constant 1.0
  });

  it("zero-fills a truncated buffer rather than writing NaN", () => {
    // Two texels but only one texel's worth of floats: the second must come out
    // as zeros, not as `undefined` coerced into a NaN pattern.
    const tex = { width: 2, height: 1, data: new Float32Array([1, 2, 3]) };
    const out = texDataToRGBA16F(tex);
    expect(out[0]).toBe(0x3c00); // 1
    expect(out[1]).toBe(0x4000); // 2
    expect(out[2]).toBe(0x4200); // 3
    expect(out[3]).toBe(0x3c00); // first texel's alpha
    expect(out[4]).toBe(0x0000); // second texel: zero-filled
    expect(out[7]).toBe(0x3c00); // and its alpha is still 1.0
  });

  it("agrees with the format's texel size", () => {
    expect(RGBA16F_BYTES_PER_TEXEL).toBe(8);
    const out = texDataToRGBA16F({ width: 4, height: 4, data: new Float32Array(48) });
    // 16 texels x 4 binary16 components x 2 bytes.
    expect(out.length * 2).toBe(16 * RGBA16F_BYTES_PER_TEXEL);
  });
});

describe("mipSize", () => {
  it("halves each dimension down to the level the assets actually have", () => {
    // The measured reflection pyramid: 1024x512 at level 0 to 4x2 at level 8.
    expect(mipSize(1024, 512, 0)).toEqual([1024, 512]);
    expect(mipSize(1024, 512, 1)).toEqual([512, 256]);
    expect(mipSize(1024, 512, 8)).toEqual([4, 2]);
  });

  it("never returns a zero dimension", () => {
    expect(mipSize(4, 2, 20)).toEqual([1, 1]);
  });
});
