
// AsyGL -- pure math and Bezier machinery (no gl, no DOM, no module state)

import type { ReadonlyVec3 } from "gl-matrix";

export let min = Math.min;
export let max = Math.max;

export const third = 1 / 3;
export const pi = Math.acos(-1.0);
export const maxDepth = Math.ceil(1 - Math.log2(Number.EPSILON));

// pixels per bp
export function pixelsPerBp() {
  return 96.0 / 72.0;
}

export function unit(v: ReadonlyVec3): ReadonlyVec3 {
  const norm = 1 / (Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) || 1);
  return [v[0] * norm, v[1] * norm, v[2] * norm];
}

export function abs2(v) {
  return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
}

export function dot(u, v) {
  return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

export function cross(u: ReadonlyVec3, v: ReadonlyVec3): ReadonlyVec3 {
  return [
    u[1] * v[2] - u[2] * v[1],
    u[2] * v[0] - u[0] * v[2],
    u[0] * v[1] - u[1] * v[0],
  ];
}

// Evaluate the Bezier curve defined by a,b,c,d at t.
export function bezier(a, b, c, d, t): number {
  let onemt = 1 - t;
  let onemt2 = onemt * onemt;
  return onemt2 * onemt * a + t * (3.0 * (onemt2 * b + t * onemt * c) + t * t * d);
}

// Return one-third of the first derivative of the Bezier curve defined
// by a,b,c,d at t=0.
export function bezierP(a, b): ReadonlyVec3 {
  return [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
}

// Return one-half of the second derivative of the Bezier curve defined
// by a,b,c,d at t=0.
export function bezierPP(a, b, c): ReadonlyVec3 {
  return [
    3 * (a[0] + c[0]) - 6 * b[0],
    3 * (a[1] + c[1]) - 6 * b[1],
    3 * (a[2] + c[2]) - 6 * b[2],
  ];
}

// Return one-sixth of the third derivative of the Bezier curve defined by
// a,b,c,d at t=0.
export function bezierPPP(a, b, c, d): ReadonlyVec3 {
  return [
    d[0] - a[0] + 3 * (b[0] - c[0]),
    d[1] - a[1] + 3 * (b[1] - c[1]),
    d[2] - a[2] + 3 * (b[2] - c[2]),
  ];
}

// Return four-thirds of the first derivative of the Bezier curve defined by
// a,b,c,d at t=1/2.
export function bezierPh(a, b, c, d): ReadonlyVec3 {
  return [
    c[0] + d[0] - a[0] - b[0],
    c[1] + d[1] - a[1] - b[1],
    c[2] + d[2] - a[2] - b[2],
  ];
}

// Return two-thirds of the second derivative of the Bezier curve defined by
// a,b,c,d at t=1/2.
export function bezierPPh(a, b, c, d) {
  return [
    3 * a[0] - 5 * b[0] + c[0] + d[0],
    3 * a[1] - 5 * b[1] + c[1] + d[1],
    3 * a[2] - 5 * b[2] + c[2] + d[2],
  ];
}

/**
 * Return the maximum distance squared of points c0 and c1 from
 * the respective internal control points of z0--z1.
 */
export function Straightness(z0, c0, c1, z1) {
  let v = [
    third * (z1[0] - z0[0]),
    third * (z1[1] - z0[1]),
    third * (z1[2] - z0[2]),
  ];
  return max(
    abs2([c0[0] - v[0] - z0[0], c0[1] - v[1] - z0[1], c0[2] - v[2] - z0[2]]),
    abs2([z1[0] - v[0] - c1[0], z1[1] - v[1] - c1[1], z1[2] - v[2] - c1[2]])
  );
}

// Return one ninth of the relative flatness squared of a--b and c--d.
export function Flatness(a, b, c, d) {
  const u: ReadonlyVec3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v: ReadonlyVec3 = [d[0] - c[0], d[1] - c[1], d[2] - c[2]];
  return max(abs2(cross(u, unit(v))), abs2(cross(v, unit(u)))) / 9;
}

// Calculate the coefficients of a Bezier derivative divided by 3.
export function derivative(z0, c0, c1, z1) {
  let a = z1 - z0 + 3.0 * (c0 - c1);
  let b = 2.0 * (z0 + c1) - 4.0 * c0;
  let c = c0 - z0;
  return [a, b, c];
}

export function goodroot(t) {
  return 0.0 <= t && t <= 1.0;
}

// Accurate computation of sqrt(1+x)-1.
export function sqrt1pxm1(x) {
  return x / (Math.sqrt(1.0 + x) + 1.0);
}

// Solve for the real roots of the quadratic equation ax^2+bx+c=0.
export class quadraticroots {
  public readonly roots: number;
  public readonly t1: number;
  public readonly t2: number;

  constructor(a, b, c) {
    const Fuzz2 = 1000 * Number.EPSILON;
    const Fuzz4 = Fuzz2 * Fuzz2;

    // Remove roots at numerical infinity.
    if (Math.abs(a) <= Fuzz2 * Math.abs(b) + Fuzz4 * Math.abs(c)) {
      if (Math.abs(b) > Fuzz2 * Math.abs(c)) {
        this.roots = 1;
        this.t1 = -c / b;
      } else if (c == 0.0) {
        this.roots = 1;
        this.t1 = 0.0;
      } else {
        this.roots = 0;
      }
    } else {
      let factor = 0.5 * b / a;
      let denom = b * factor;
      if (Math.abs(denom) <= Fuzz2 * Math.abs(c)) {
        let x = -c / a;
        if (x >= 0.0) {
          this.roots = 2;
          this.t2 = Math.sqrt(x);
          this.t1 = -this.t2;
        } else this.roots = 0;
      } else {
        let x = -2.0 * c / denom;
        if (x > -1.0) {
          this.roots = 2;
          let r2 = factor * sqrt1pxm1(x);
          let r1 = -r2 - 2.0 * factor;
          if (r1 <= r2) {
            this.t1 = r1;
            this.t2 = r2;
          } else {
            this.t1 = r2;
            this.t2 = r1;
          }
        } else if (x == -1.0) {
          this.roots = 1;
          this.t1 = this.t2 = -factor;
        } else this.roots = 0;
      }
    }
  }
}

export class Split {
  public readonly m0: number;
  public readonly m2: number;
  public readonly m3: number;
  public readonly m4: number;
  public readonly m5: number;

  constructor(z0, c0, c1, z1) {
    this.m0 = 0.5 * (z0 + c0);
    const m1 = 0.5 * (c0 + c1);
    this.m2 = 0.5 * (c1 + z1);
    this.m3 = 0.5 * (this.m0 + m1);
    this.m4 = 0.5 * (m1 + this.m2);
    this.m5 = 0.5 * (this.m3 + this.m4);
  }
}

export class Split3 {
  public readonly m0: number[];
  public readonly m2: number[];
  public readonly m3: number[];
  public readonly m4: number[];
  public readonly m5: number[];

  constructor(z0, c0, c1, z1) {
    this.m0 = [0.5 * (z0[0] + c0[0]), 0.5 * (z0[1] + c0[1]), 0.5 * (z0[2] + c0[2])];
    const m1_0 = 0.5 * (c0[0] + c1[0]);
    const m1_1 = 0.5 * (c0[1] + c1[1]);
    const m1_2 = 0.5 * (c0[2] + c1[2]);
    this.m2 = [0.5 * (c1[0] + z1[0]), 0.5 * (c1[1] + z1[1]), 0.5 * (c1[2] + z1[2])];
    this.m3 = [
      0.5 * (this.m0[0] + m1_0),
      0.5 * (this.m0[1] + m1_1),
      0.5 * (this.m0[2] + m1_2),
    ];
    this.m4 = [
      0.5 * (m1_0 + this.m2[0]),
      0.5 * (m1_1 + this.m2[1]),
      0.5 * (m1_2 + this.m2[2]),
    ];
    this.m5 = [
      0.5 * (this.m3[0] + this.m4[0]),
      0.5 * (this.m3[1] + this.m4[1]),
      0.5 * (this.m3[2] + this.m4[2]),
    ];
  }
}

export class Splittri {
  public readonly l003: number;
  public readonly r300: number;
  public readonly u030: number;
  public readonly u021: number;
  public readonly u120: number;
  public readonly l012: number;
  public readonly r210: number;
  public readonly l102: number;
  public readonly r201: number;
  public readonly u012: number;
  public readonly u210: number;
  public readonly l021: number;
  public readonly r120: number;
  public readonly l201: number;
  public readonly r102: number;
  public readonly l210: number;
  public readonly r012: number;
  public readonly l300: number;
  public readonly r021: number;
  public readonly u201: number;
  public readonly r030: number;
  public readonly u102: number;
  public readonly l120: number;
  public readonly l030: number;
  public readonly l111: number;
  public readonly r111: number;
  public readonly u111: number;
  public readonly c111: number;

  constructor(p) {
    this.l003 = p[0];
    const p102 = p[1];
    const p012 = p[2];
    const p201 = p[3];
    const p111 = p[4];
    const p021 = p[5];
    this.r300 = p[6];
    const p210 = p[7];
    const p120 = p[8];
    this.u030 = p[9];

    this.u021 = 0.5 * (this.u030 + p021);
    this.u120 = 0.5 * (this.u030 + p120);

    const p033 = 0.5 * (p021 + p012);
    const p231 = 0.5 * (p120 + p111);
    const p330 = 0.5 * (p120 + p210);

    const p123 = 0.5 * (p012 + p111);

    this.l012 = 0.5 * (p012 + this.l003);
    const p312 = 0.5 * (p111 + p201);
    this.r210 = 0.5 * (p210 + this.r300);

    this.l102 = 0.5 * (this.l003 + p102);
    const p303 = 0.5 * (p102 + p201);
    this.r201 = 0.5 * (p201 + this.r300);

    this.u012 = 0.5 * (this.u021 + p033);
    this.u210 = 0.5 * (this.u120 + p330);
    this.l021 = 0.5 * (p033 + this.l012);
    const p4xx = 0.5 * p231 + 0.25 * (p111 + p102);
    this.r120 = 0.5 * (p330 + this.r210);
    const px4x = 0.5 * p123 + 0.25 * (p111 + p210);
    const pxx4 = 0.25 * (p021 + p111) + 0.5 * p312;
    this.l201 = 0.5 * (this.l102 + p303);
    this.r102 = 0.5 * (p303 + this.r201);

    this.l210 = 0.5 * (px4x + this.l201); // = m120
    this.r012 = 0.5 * (px4x + this.r102); // = m021
    this.l300 = 0.5 * (this.l201 + this.r102); // = r003 = m030

    this.r021 = 0.5 * (pxx4 + this.r120); // = m012
    this.u201 = 0.5 * (this.u210 + pxx4); // = m102
    this.r030 = 0.5 * (this.u210 + this.r120); // = u300 = m003

    this.u102 = 0.5 * (this.u012 + p4xx); // = m201
    this.l120 = 0.5 * (this.l021 + p4xx); // = m210
    this.l030 = 0.5 * (this.u012 + this.l021); // = u003 = m300

    this.l111 = 0.5 * (p123 + this.l102);
    this.r111 = 0.5 * (p312 + this.r210);
    this.u111 = 0.5 * (this.u021 + p231);
    this.c111 = 0.25 * (p033 + p330 + p303 + p111);
  }
}

export function boundPoints(p, m) {
  let b = p[0];
  let n = p.length;
  for (let i = 1; i < n; ++i) b = m(b, p[i]);
  return b;
}

export function L2norm2(p) {
  let p0 = p[0];
  let norm2 = 0;
  let n = p.length;
  for (let i = 1; i < n; ++i)
    norm2 = max(norm2, abs2([p[i][0] - p0[0], p[i][1] - p0[1], p[i][2] - p0[2]]));
  return norm2;
}

// Return the vertices of the box containing 3d points m and M.
export function corners(m, M) {
  return [
    m,
    [m[0], m[1], M[2]],
    [m[0], M[1], m[2]],
    [m[0], M[1], M[2]],
    [M[0], m[1], m[2]],
    [M[0], m[1], M[2]],
    [M[0], M[1], m[2]],
    M,
  ];
}

export function minbound(v) {
  return [
    min(v[0][0], v[1][0], v[2][0], v[3][0], v[4][0], v[5][0], v[6][0], v[7][0]),
    min(v[0][1], v[1][1], v[2][1], v[3][1], v[4][1], v[5][1], v[6][1], v[7][1]),
    min(v[0][2], v[1][2], v[2][2], v[3][2], v[4][2], v[5][2], v[6][2], v[7][2]),
  ];
}

export function maxbound(v) {
  return [
    max(v[0][0], v[1][0], v[2][0], v[3][0], v[4][0], v[5][0], v[6][0], v[7][0]),
    max(v[0][1], v[1][1], v[2][1], v[3][1], v[4][1], v[5][1], v[6][1], v[7][1]),
    max(v[0][2], v[1][2], v[2][2], v[3][2], v[4][2], v[5][2], v[6][2], v[7][2]),
  ];
}

export function interp(a, b, t) {
  return [
    a[0] * (1 - t) + b[0] * t,
    a[1] * (1 - t) + b[1] * t,
    a[2] * (1 - t) + b[2] * t,
    a[3] * (1 - t) + b[3] * t,
  ];
}

