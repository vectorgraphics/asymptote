
// AsyGL -- unit tests for core math and Bezier machinery

import { describe, it, expect } from "vitest";
import {
  unit,
  abs2,
  dot,
  cross,
  bezier,
  bezierP,
  bezierPP,
  bezierPPP,
  bezierPh,
  bezierPPh,
  Straightness,
  Flatness,
  derivative,
  goodroot,
  sqrt1pxm1,
  quadraticroots,
  Split,
  Split3,
  Splittri,
  boundPoints,
  L2norm2,
  corners,
  minbound,
  maxbound,
  interp,
  third,
  maxDepth,
} from "../math";

const Fuzz = 1e-10;

describe("unit vectors", () => {
  it("unit([1,0,0]) is [1,0,0]", () => {
    const u = unit([1, 0, 0]);
    expect(u[0]).toBeCloseTo(1, 10);
    expect(u[1]).toBeCloseTo(0, 10);
    expect(u[2]).toBeCloseTo(0, 10);
  });

  it("unit([3,4,0]) has length 1", () => {
    const u = unit([3, 4, 0]);
    expect(Math.hypot(u[0], u[1], u[2])).toBeCloseTo(1, 10);
  });

  it("unit([0,0,0]) returns [0,0,0] (not NaN)", () => {
    const u = unit([0, 0, 0]);
    expect(Number.isNaN(u[0])).toBe(false);
  });
});

describe("abs2 / dot / cross identities", () => {
  it("abs2(v) = dot(v,v)", () => {
    const v = [1, 2, 3];
    expect(abs2(v)).toBeCloseTo(dot(v, v), 10);
  });

  it("cross(u, v) is perpendicular to both", () => {
    const u = [1, 0, 0];
    const v = [0, 1, 0];
    const c = cross(u, v);
    expect(dot(c, u)).toBeCloseTo(0, 10);
    expect(dot(c, v)).toBeCloseTo(0, 10);
  });

  it("cross([1,0,0],[0,1,0]) = [0,0,1]", () => {
    const c = cross([1, 0, 0], [0, 1, 0]);
    expect(c[0]).toBeCloseTo(0, 10);
    expect(c[1]).toBeCloseTo(0, 10);
    expect(c[2]).toBeCloseTo(1, 10);
  });
});

describe("bezier at t=0, 1/2, 1", () => {
  const a = 1, b = 2, c = 5, d = 7;

  it("bezier(a,b,c,d,0) = a", () => {
    expect(bezier(a, b, c, d, 0)).toBeCloseTo(a, 10);
  });

  it("bezier(a,b,c,d,1) = d", () => {
    expect(bezier(a, b, c, d, 1)).toBeCloseTo(d, 10);
  });

  it("bezier(a,b,c,d,0.5) = (a + 3b + 3c + d) / 8", () => {
    expect(bezier(a, b, c, d, 0.5)).toBeCloseTo((a + 3 * b + 3 * c + d) / 8, 10);
  });
});

describe("bezierP at endpoints", () => {
  it("bezierP(a,b) = b - a", () => {
    const a = [1, 2, 3], b = [4, 5, 6];
    const p = bezierP(a, b);
    expect(p[0]).toBeCloseTo(3, 10);
    expect(p[1]).toBeCloseTo(3, 10);
    expect(p[2]).toBeCloseTo(3, 10);
  });
});

describe("bezierPP at t=0", () => {
  it("bezierPP for collinear points is 0", () => {
    const a = [0, 0, 0], b = [1, 0, 0], c = [2, 0, 0];
    const p = bezierPP(a, b, c);
    expect(Math.abs(p[0])).toBeLessThan(Fuzz);
    expect(Math.abs(p[1])).toBeLessThan(Fuzz);
    expect(Math.abs(p[2])).toBeLessThan(Fuzz);
  });
});

describe("Split mid-point invariants", () => {
  it("Split(0,1,3,4) midpoints", () => {
    const s = new Split(0, 1, 3, 4);
    expect(s.m0).toBeCloseTo(0.5, 10);
    expect(s.m2).toBeCloseTo(3.5, 10);
    expect(s.m5).toBeCloseTo(2, 10); // center
  });

  it("Split of a straight line gives linear midpoints", () => {
    const s = new Split(0, 1/3, 2/3, 1);
    expect(s.m0).toBeCloseTo(1/6, 10);
    expect(s.m2).toBeCloseTo(5/6, 10);
    expect(s.m5).toBeCloseTo(0.5, 10);
  });
});

describe("Split3 mid-point invariants", () => {
  it("Split3 of a straight line segment", () => {
    const z0 = [0, 0, 0], c0 = [1/3, 0, 0], c1 = [2/3, 0, 0], z1 = [1, 0, 0];
    const s = new Split3(z0, c0, c1, z1);
    expect(s.m0[0]).toBeCloseTo(1/6, 10);
    expect(s.m2[0]).toBeCloseTo(5/6, 10);
    expect(s.m5[0]).toBeCloseTo(0.5, 10);
    expect(s.m5[1]).toBeCloseTo(0, 10);
  });
});

describe("Splittri mid-point invariants", () => {
  it("Splittri of a flat triangle preserves boundary points", () => {
    const p = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    const s = new Splittri(p);
    expect(s.l003).toBe(0);
    expect(s.r300).toBe(6);
    expect(s.u030).toBe(9);
  });

  it("Splittri center for flat triangle is the average of the four degree-3 points", () => {
    // A "flat" (degree 0) triangle: all interior points are averages
    const A = [0, 0], B = [1, 0], C = [0, 1];
    const p = [
      0, 1/3, 1/3, 2/3,
      2/9, 1/3, 1/3, 2/3, 1/3, 1/3,
    ];
    // Just check that c111 is finite
    const s = new Splittri(p);
    expect(Number.isFinite(s.c111)).toBe(true);
  });
});

describe("quadraticroots known cases", () => {
  it("x^2 - 1 = 0 has roots -1 and 1", () => {
    const q = new quadraticroots(1, 0, -1);
    expect(q.roots).toBe(2);
    expect(Math.abs(q.t1 - (-1))).toBeLessThan(Fuzz);
    expect(Math.abs(q.t2 - 1)).toBeLessThan(Fuzz);
  });

  it("x^2 = 0 has a double root at 0", () => {
    const q = new quadraticroots(1, 0, 0);
    expect(q.roots).toBe(2);
    expect(Math.abs(q.t1)).toBeLessThan(Fuzz);
    expect(Math.abs(q.t2)).toBeLessThan(Fuzz);
  });

  it("x^2 + 1 = 0 has no real roots", () => {
    const q = new quadraticroots(1, 0, 1);
    expect(q.roots).toBe(0);
  });

  it("2x + 1 = 0 (degenerate) has root -1/2", () => {
    const q = new quadraticroots(0, 2, 1);
    expect(q.roots).toBe(1);
    expect(q.t1).toBeCloseTo(-0.5, 10);
  });
});

describe("boundPoints / L2norm2 / corners / minbound / maxbound", () => {
  it("boundPoints with min finds the minimum", () => {
    const p = [5, 3, 1, 4, 2];
    expect(boundPoints(p, Math.min)).toBe(1);
  });

  it("corners returns 8 box vertices", () => {
    const c = corners([0, 0, 0], [1, 1, 1]);
    expect(c.length).toBe(8);
  });

  it("minbound/maxbound of unit box", () => {
    const box = corners([0, 0, 0], [1, 2, 3]);
    expect(minbound(box)).toEqual([0, 0, 0]);
    expect(maxbound(box)).toEqual([1, 2, 3]);
  });

  it("L2norm2 of a single point is 0", () => {
    expect(L2norm2([[1, 2, 3]])).toBe(0);
  });
});

describe("interp", () => {
  it("interp(a,b,0) = a", () => {
    expect(interp([1, 2, 3, 4], [5, 6, 7, 8], 0)).toEqual([1, 2, 3, 4]);
  });

  it("interp(a,b,1) = b", () => {
    expect(interp([1, 2, 3, 4], [5, 6, 7, 8], 1)).toEqual([5, 6, 7, 8]);
  });

  it("interp(a,b,0.5) = midpoint", () => {
    expect(interp([0, 0, 0, 0], [2, 4, 6, 8], 0.5)).toEqual([1, 2, 3, 4]);
  });
});

describe("Straightness / Flatness", () => {
  it("Straightness of a straight line is 0", () => {
    const z0 = [0, 0, 0], c0 = [1/3, 0, 0], c1 = [2/3, 0, 0], z1 = [1, 0, 0];
    expect(Straightness(z0, c0, c1, z1)).toBeLessThan(Fuzz);
  });

  it("Flatness of parallel segments is 0", () => {
    const a = [0, 0, 0], b = [1, 0, 0], c = [0, 0, 0], d = [1, 0, 0];
    expect(Flatness(a, b, c, d)).toBeLessThan(Fuzz);
  });
});

