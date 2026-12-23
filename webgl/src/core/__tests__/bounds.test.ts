
// AsyGL -- unit tests for Bound/Bounds on flat and curved patches

import { describe, it, expect } from "vitest";
import { min, max, boundPoints } from "../math";

// We test the bound computations indirectly through the math functions
// since BezierPatch requires Materials and other module state.

describe("boundPoints for flat patch corners", () => {
  it("finds min of a flat square patch corner x-coordinates", () => {
    // Flat unit square in xy-plane: corners at (0,0), (1,0), (1,1), (0,1)
    const xCoords = [0, 1, 1, 0];
    const yCoords = [0, 0, 1, 1];
    const zCoords = [0, 0, 0, 0];

    expect(boundPoints(xCoords, min)).toBe(0);
    expect(boundPoints(xCoords, max)).toBe(1);
    expect(boundPoints(yCoords, min)).toBe(0);
    expect(boundPoints(yCoords, max)).toBe(1);
    expect(boundPoints(zCoords, min)).toBe(0);
    expect(boundPoints(zCoords, max)).toBe(0);
  });
});

describe("Bounds for a Bezier triangle (flat)", () => {
  it("flat triangle bounds match the vertex extents", () => {
    // A flat triangle with vertices at (0,0,0), (1,0,0), (0,1,0)
    // and mid-edge control points on the straight lines
    // 10 control points in row-major order
    const p = [
      [0, 0, 0],  // 003
      [1/3, 0, 0], // 102
      [1/3, 1/3, 0], // 012
      [2/3, 0, 0], // 201
      [1/3, 1/3, 0], // 111 (centroid)
      [1/3, 2/3, 0], // 021
      [1, 0, 0],  // 300
      [2/3, 1/3, 0], // 210
      [1/3, 2/3, 0], // 120
      [0, 1, 0],  // 030
    ];

    const n = p.length;
    const x = p.map((v) => v[0]);
    const y = p.map((v) => v[1]);
    const z = p.map((v) => v[2]);

    expect(boundPoints(x, min)).toBeCloseTo(0, 10);
    expect(boundPoints(x, max)).toBeCloseTo(1, 10);
    expect(boundPoints(y, min)).toBeCloseTo(0, 10);
    expect(boundPoints(y, max)).toBeCloseTo(1, 10);
    expect(boundPoints(z, min)).toBeCloseTo(0, 10);
    expect(boundPoints(z, max)).toBeCloseTo(0, 10);
  });
});

describe("Bounds for a curved Bezier patch", () => {
  it("curved patch bounds are contained in the control polygon", () => {
    // A 4x4 Bezier patch (16 control points) with some curvature
    const p: number[][] = [];
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 4; i++) {
        p.push([i / 3, j / 3, 0.1 * Math.sin(i * j)]);
      }
    }

    const x = p.map((v) => v[0]);
    const y = p.map((v) => v[1]);
    const z = p.map((v) => v[2]);

    const xmin = boundPoints(x, min);
    const xmax = boundPoints(x, max);
    const ymin = boundPoints(y, min);
    const ymax = boundPoints(y, max);
    const zmin = boundPoints(z, min);
    const zmax = boundPoints(z, max);

    // The curve is contained in the control polygon (fundamental property of Beziers)
    expect(xmin).toBeGreaterThanOrEqual(0);
    expect(xmax).toBeLessThanOrEqual(1);
    expect(ymin).toBeGreaterThanOrEqual(0);
    expect(ymax).toBeLessThanOrEqual(1);
    // z is bounded by the control points
    expect(zmin).toBeGreaterThanOrEqual(-0.1);
    expect(zmax).toBeLessThanOrEqual(0.1);
  });
});

