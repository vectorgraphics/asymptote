// AsyGL -- WebGPU engine: IBL pixel conversion (TexData -> rgba16float)
//
// Phase 6. `dom/ibl-fetch.ts` hands the engine raw decoded EXR pixels; two gaps
// stand between that and a `queue.writeTexture` call, and this module closes
// both, because the queue copies the buffer verbatim in the format's own bit
// layout and offers no conversion of any kind.
//
//   1. **Channel count.** `TexData.data` holds *three* floats per texel --
//      `decodeEXR` drops the alpha byte at decode time (see `rgb()` in
//      dom/ibl-fetch.ts) -- while the engine's `IBL_FORMAT` is `rgba16float`,
//      four channels. The WebGL path gets away with `gl.RGB` because its
//      internal format matches its upload format; WebGPU has no such split.
//   2. **Numeric width.** The samples are `Float32Array`; `rgba16float` wants
//      IEEE 754 binary16, two bytes per component. JavaScript has no built-in
//      for that, so it is done here.
//
// binary16 rather than `rgba32float` because the latter needs the
// `float32-filterable` device feature, and the whole reason `rgba16float` was
// picked for these maps is that it is filterable with no feature at all -- which
// is exactly what a texture the fragment stage samples needs.

import type { TexData } from "../renderer";

/** `rgba16float` is four binary16 components: 8 bytes per texel. */
export const RGBA16F_BYTES_PER_TEXEL = 8;

/** binary16 bit pattern for 1.0, the alpha every IBL map is uploaded with. */
const HALF_ONE = 0x3c00;

// One shared view pair rather than an allocation per texel: the conversion runs
// over ~700k floats for a full environment (level 0 alone is 1024x512).
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/**
 * One float32 -> its IEEE 754 binary16 bit pattern, round-to-nearest-even.
 *
 * The three ranges of the answer, in the order they are tested:
 *
 *  - **Inf/NaN in, Inf/NaN out.** The NaN payload is truncated to the single
 *    bit binary16 has for it; a quiet NaN in stays quiet.
 *  - **Overflow to infinity** once the rebased exponent leaves the 5-bit field.
 *  - **Subnormal or zero** below the smallest normal. Here the implicit leading
 *    1 joins the mantissa and the whole 24-bit significand shifts right by
 *    however far the value sits under the subnormal range: with
 *    `significand = 2^23 + man`, the subnormal mantissa is
 *    `significand >> (126 - exp)`. That shift is what makes the two branches
 *    meet exactly at `exp == 113`, where the subnormal path's 14-bit shift
 *    reduces to the normal path's `man >> 13`.
 *
 * Rounding is ties-to-even, matching what a GPU's own conversion would do; a
 * half-up rule would bias every map's average by a fraction of an ulp.
 */
export function floatToHalfBits(value: number): number {
  f32[0] = value;
  const bits = u32[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const man = bits & 0x7fffff;

  if (exp === 0xff) return sign | 0x7c00 | (man !== 0 ? 0x0200 : 0);

  // Rebase the biased exponent from float32's 127 to binary16's 15. binary16's
  // exponent field is 5 bits, so the normals occupy 1..30 and 31 is reserved for
  // infinity/NaN -- anything at or past 31 overflows rather than encoding.
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00; // overflow -> infinity

  if (e > 0) {
    // Normal binary16: keep the top 10 of the 23 mantissa bits.
    let half = sign | (e << 10) | (man >>> 13);
    const rem = man & 0x1fff;
    if (rem > 0x1000 || (rem === 0x1000 && (half & 1) !== 0)) half = half + 1;
    // A carry out of the mantissa field is *wanted*: it increments the exponent,
    // which is how a value rounding up to the next power of two is encoded.
    return half;
  }

  // Zero, subnormal, or underflow.
  const shift = 126 - exp;
  if (shift >= 25) return sign; // underflows the smallest subnormal -> zero
  const significand = man | 0x800000;
  const quot = significand >>> shift;
  const rem = significand & ((1 << shift) - 1);
  const halfway = 1 << (shift - 1);
  let mant = quot;
  if (rem > halfway || (rem === halfway && (quot & 1) !== 0)) mant = quot + 1;
  // Deliberately NOT masked to 10 bits: a mantissa that rounds up to 1024 has to
  // carry into the exponent field and become the smallest normal (0x0400), which
  // is exactly what bit 10 of `mant` does.
  return sign | mant;
}

/**
 * Dimensions of mip level `level` of a texture whose base size is `w0` x `h0`.
 *
 * Mirrors the rule WebGPU itself applies when it derives a texture's mip chain:
 * halve each dimension, never below 1. Used to check that a decoded image is the
 * size the level it is about to be written to actually is.
 */
export function mipSize(w0: number, h0: number, level: number): [number, number] {
  return [Math.max(1, w0 >> level), Math.max(1, h0 >> level)];
}

/**
 * Convert one decoded image to `rgba16float` texels: RGB -> RGBA, float32 ->
 * binary16.
 *
 * The stride is taken from the buffer length rather than assumed, so a decoder
 * that ever stops discarding alpha (4 floats per texel) uploads correctly
 * instead of producing garbage: `TexData` documents 3, and that is what
 * `decodeEXR` produces today.
 *
 * Alpha is a constant 1.0. Nothing reads it -- the IBL maps are sampled for
 * colour only, and `fragment_lit` takes alpha from the material's diffuse -- but
 * the format has the channel, so it is filled rather than left undefined.
 */
export function texDataToRGBA16F(tex: TexData): Uint16Array {
  const pixels = tex.width * tex.height;
  const out = new Uint16Array(pixels * 4);
  const src = tex.data;
  const stride = src.length === pixels * 4 ? 4 : 3;

  for (let i = 0; i < pixels; ++i) {
    const s = i * stride;
    const d = i * 4;
    // `?? 0` covers a short buffer (a truncated decode) without throwing.
    out[d] = floatToHalfBits(src[s] ?? 0);
    out[d + 1] = floatToHalfBits(src[s + 1] ?? 0);
    out[d + 2] = floatToHalfBits(src[s + 2] ?? 0);
    out[d + 3] = HALF_ONE;
  }
  return out;
}
