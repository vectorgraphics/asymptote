
// AsyGL -- unit tests for camera / arcball / projection

import { describe, it, expect } from "vitest";
import { arcball, normMouse } from "../camera";
import { dot, unit, cross } from "../math";

describe("normMouse", () => {
  it("normalizes vectors with magnitude > 1", () => {
    const v = normMouse([2, 0]);
    expect(v[0]).toBeCloseTo(1, 10);
    expect(v[1]).toBeCloseTo(0, 10);
    expect(v[2]).toBeCloseTo(0, 10);
  });

  it("keeps vectors with magnitude <= 1 unchanged", () => {
    const v = normMouse([0.5, 0]);
    expect(v[0]).toBeCloseTo(0.5, 10);
    expect(v[1]).toBeCloseTo(0, 10);
    expect(v[2]).toBeCloseTo(Math.sqrt(1 - 0.25), 10);
  });
});

describe("arcball", () => {
  it("identical points give zero angle", () => {
    const { angle } = arcball([0.5, 0.5], [0.5, 0.5]);
    expect(angle).toBeCloseTo(0, 10);
  });

  it("small displacement gives small angle", () => {
    const { angle } = arcball([0.0, 0.0], [0.01, 0.0]);
    expect(angle).toBeGreaterThan(0);
    expect(angle).toBeLessThan(0.1);
  });

  it("result axis is orthonormal (unit length)", () => {
    const { axis } = arcball([0.3, 0.4], [0.6, 0.7]);
    const len = Math.hypot(axis[0], axis[1], axis[2]);
    expect(len).toBeCloseTo(1, 8);
  });

  it("axis is perpendicular to both input vectors", () => {
    const old = [0.3, 0.4];
    const neu = [0.6, 0.7];
    const { axis } = arcball(old, neu);
    const o = normMouse(old);
    const n = normMouse(neu);
    const c = cross(o, n);
    const d = dot(axis, c);
    expect(d).toBeCloseTo(Math.hypot(c[0], c[1], c[2]), 8);
  });
});

