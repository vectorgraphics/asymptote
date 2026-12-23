
// AsyGL -- unit tests for sortTransparentIndices

import { describe, it, expect } from "vitest";
import { zbuffer, sortTransparentIndices, transformVertices } from "../batch";
import { viewMat } from "../camera";

// Set up a simple identity view matrix (z = original z)
// viewMat[2], viewMat[6], viewMat[10] are the z row
function setupViewMatZ(z0, z1, z2) {
  viewMat[2] = z0;
  viewMat[6] = z1;
  viewMat[10] = z2;
}

describe("transformVertices", () => {
  it("projects vertices to view-space z", () => {
    setupViewMatZ(1, 0, 0); // z = x
    const vertices = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    // 2 vertices: (1,2,3) and (4,5,6)
    transformVertices([1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0, 0]);
    expect(zbuffer[0]).toBeCloseTo(1, 10);
    expect(zbuffer[1]).toBeCloseTo(4, 10);
  });
});

describe("sortTransparentIndices", () => {
  it("orders triangles by ascending z sum (near first)", () => {
    // Triangle A: vertices 0,1,2 with z = 10, 10, 10 (sum=30)
    // Triangle B: vertices 3,4,5 with z = 1, 1, 1 (sum=3)
    zbuffer.length = 6;
    zbuffer[0] = 10; zbuffer[1] = 10; zbuffer[2] = 10;
    zbuffer[3] = 1; zbuffer[4] = 1; zbuffer[5] = 1;

    const indices = [0, 1, 2, 3, 4, 5];
    const sorted = sortTransparentIndices(indices);

    // Smaller z sum comes first
    expect(sorted[0]).toBe(3);
    expect(sorted[1]).toBe(4);
    expect(sorted[2]).toBe(5);
    expect(sorted[3]).toBe(0);
    expect(sorted[4]).toBe(1);
    expect(sorted[5]).toBe(2);
  });

  it("reorders when input order differs from z order", () => {
    zbuffer.length = 6;
    // Triangle 0 (indices 0,1,2): z = 10, 10, 10 (far, sum=30)
    // Triangle 1 (indices 3,4,5): z = 1, 1, 1 (near, sum=3)
    zbuffer[0] = 10; zbuffer[1] = 10; zbuffer[2] = 10;
    zbuffer[3] = 1; zbuffer[4] = 1; zbuffer[5] = 1;

    const indices = [0, 1, 2, 3, 4, 5];
    const sorted = sortTransparentIndices(indices);

    // Near triangle (smaller sum) should come first
    expect(sorted[0]).toBe(3);
    expect(sorted[1]).toBe(4);
    expect(sorted[2]).toBe(5);
    expect(sorted[3]).toBe(0);
    expect(sorted[4]).toBe(1);
    expect(sorted[5]).toBe(2);
  });
});

