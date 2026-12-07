
// AsyGL -- scene state and public constructors

import type { ReadonlyVec3 } from "gl-matrix";
import { dot, unit, cross } from "./math";
import {
  BezierPatch,
  BezierCurve,
  Pixel,
  Triangles,
} from "./geometry";
import { animatedGeometry, animatedColor } from "./animate";
import type { MaterialData, LightData } from "../engine/renderer";

// ---------------------------------------------------------------------------
// Scene state (plain MaterialData/LightData objects; the engine uploads
// them as uniforms, so no GL-aware classes live in core)
// ---------------------------------------------------------------------------
export let P: any[] = [];
export let Lights: LightData[] = [];
export let Materials: MaterialData[] = [];

// Indexed triangle data (set by C++ code, consumed by Triangles)
export let Positions: any[] = [];
export let Normals: any[] = [];
export let Colors: any[] = [];
export let Indices: any[] = [];

// ---------------------------------------------------------------------------
// Public constructors
// ---------------------------------------------------------------------------
export function light(direction, color) {
  Lights.push({ direction: direction, color: color });
}

export function material(diffuse, emissive, specular, shininess, metallic, fresnel0, lightOn = true) {
  Materials.push({
    diffuse: diffuse,
    emissive: emissive,
    specular: specular,
    shininess: shininess,
    metallic: metallic,
    fresnel0: fresnel0,
    lightOn: lightOn,
  });
}

export function patch(controlpoints, CenterIndex, MaterialIndex, color) {
  P.push(new BezierPatch(controlpoints, CenterIndex, MaterialIndex, color));
}

export function curve(controlpoints, CenterIndex, MaterialIndex) {
  P.push(new BezierCurve(controlpoints, CenterIndex, MaterialIndex));
}

export function pixel(controlpoint, width, MaterialIndex) {
  P.push(new Pixel(controlpoint, width, MaterialIndex));
}

export function triangles(CenterIndex, MaterialIndex) {
  P.push(new Triangles(CenterIndex, MaterialIndex));
  Positions.length = 0;
  Normals.length = 0;
  Colors.length = 0;
  Indices.length = 0;
}

// ---------------------------------------------------------------------------
// Align -- billboard / alignment transform
// ---------------------------------------------------------------------------
export class Align {
  private ct?: number;
  private st?: number;
  private cp?: number;
  private sp?: number;

  constructor(private center: number[], dir: number[] | null = null) {
    if (dir) {
      const theta = dir[0];
      const phi = dir[1];

      this.ct = Math.cos(theta);
      this.st = Math.sin(theta);
      this.cp = Math.cos(phi);
      this.sp = Math.sin(phi);
    }
  }

  T0(v) {
    return [v[0] + this.center[0], v[1] + this.center[1], v[2] + this.center[2]];
  }

  T(v) {
    let x = v[0];
    let Y = v[1];
    let z = v[2];
    let X = x * this.ct + z * this.st;
    return [
      X * this.cp - Y * this.sp + this.center[0],
      X * this.sp + Y * this.cp + this.center[1],
      -x * this.st + z * this.ct + this.center[2],
    ];
  }
}

// ---------------------------------------------------------------------------
// Precomputed sphere octant
// ---------------------------------------------------------------------------
export const sphereOctant = (function () {
  function gcMidPoint(P, Q) {
    const scale = 1 / (Math.sqrt(2) * Math.sqrt(1 + dot(P, Q)));
    return [(P[0] + Q[0]) * scale, (P[1] + Q[1]) * scale, (P[2] + Q[2]) * scale];
  }

  function bezierEdge(P, Q) {
    const x = dot(P, Q);
    const k = (4 / 3) * Math.sqrt(1 - x) / (Math.sqrt(2) + Math.sqrt(1 + x));
    const u = unit([Q[0] - x * P[0], Q[1] - x * P[1], Q[2] - x * P[2]]);
    const v = unit([P[0] - x * Q[0], P[1] - x * Q[1], P[2] - x * Q[2]]);
    return [
      [P[0] + k * u[0], P[1] + k * u[1], P[2] + k * u[2]],
      [Q[0] + k * v[0], Q[1] + k * v[1], Q[2] + k * v[2]],
    ];
  }

  function makeBezierTriangle(A, B, C) {
    const ab = bezierEdge(A, B);
    const bc = bezierEdge(B, C);
    const ca = bezierEdge(C, A);

    const S9 = [
      A[0] + B[0] + C[0] + 3 * (ab[0][0] + ab[1][0] + bc[0][0] + bc[1][0] + ca[0][0] + ca[1][0]),
      A[1] + B[1] + C[1] + 3 * (ab[0][1] + ab[1][1] + bc[0][1] + bc[1][1] + ca[0][1] + ca[1][1]),
      A[2] + B[2] + C[2] + 3 * (ab[0][2] + ab[1][2] + bc[0][2] + bc[1][2] + ca[0][2] + ca[1][2]),
    ];
    const dir = unit([A[0] + B[0] + C[0], A[1] + B[1] + C[1], A[2] + B[2] + C[2]]);
    const dotSD = dot(S9, dir);
    const disc = 144 * dotSD * dotSD - 144 * (dot(S9, S9) - 729);
    const R = (-12 * dotSD + Math.sqrt(Math.max(disc, 0))) / 72;
    const p9 = [R * dir[0], R * dir[1], R * dir[2]];

    return [A, ab[0], ca[1], ab[1], p9, ca[0], B, bc[0], bc[1], C];
  }

  function subdivideTriangle(A, B, C, depth) {
    if (depth == 0) return [makeBezierTriangle(A, B, C)];
    const midAB = gcMidPoint(A, B);
    const midBC = gcMidPoint(B, C);
    const midCA = gcMidPoint(C, A);
    let result = [];
    result = result.concat(subdivideTriangle(A, midAB, midCA, depth - 1));
    result = result.concat(subdivideTriangle(B, midBC, midAB, depth - 1));
    result = result.concat(subdivideTriangle(C, midCA, midBC, depth - 1));
    result = result.concat(subdivideTriangle(midAB, midBC, midCA, depth - 1));
    return result;
  }

  return subdivideTriangle([1, 0, 0], [0, 1, 0], [0, 0, 1], 2);
})();

// ---------------------------------------------------------------------------
// sphere, disk, cylinder, tube
// ---------------------------------------------------------------------------
let a = (4 / 3) * (Math.sqrt(2) - 1);

export function sphere(center, r, CenterIndex, MaterialIndex, dir) {
  let rx, ry, rz;
  let A = new Align(center, dir);
  let s, t;

  if (dir) {
    s = 1;
    t = A.T.bind(A);
  } else {
    s = -1;
    t = A.T0.bind(A);
  }

  function scaleAndTransform(triangle, sx, sy, sz) {
    let p = Array(10);
    for (let i = 0; i < 10; ++i) {
      let v = triangle[i];
      p[i] = t([sx * r * v[0], sy * r * v[1], sz * r * v[2]]);
    }
    return p;
  }

  for (let i = -1; i <= 1; i += 2) {
    rx = i;
    for (let j = -1; j <= 1; j += 2) {
      ry = j;
      for (let k = s; k <= 1; k += 2) {
        rz = k;
        for (let m = 0; m < sphereOctant.length; ++m) {
          P.push(new BezierPatch(scaleAndTransform(sphereOctant[m], rx, ry, rz), CenterIndex, MaterialIndex));
        }
      }
    }
  }
}

export function disk(center, r, CenterIndex, MaterialIndex, dir) {
  let b = 1 - (2 * a) / 3;

  let unitdisk = [
    [1, 0, 0], [1, -a, 0], [a, -1, 0], [0, -1, 0],
    [1, a, 0], [b, 0, 0], [0, -b, 0], [-a, -1, 0],
    [a, 1, 0], [0, b, 0], [-b, 0, 0], [-1, -a, 0],
    [0, 1, 0], [-a, 1, 0], [-1, a, 0], [-1, 0, 0],
  ];

  let A = new Align(center, dir);

  function T(V) {
    let p = Array(V.length);
    for (let i = 0; i < V.length; ++i) {
      let v = V[i];
      p[i] = A.T([r * v[0], r * v[1], 0]);
    }
    return p;
  }

  P.push(new BezierPatch(T(unitdisk), CenterIndex, MaterialIndex));
}

export function cylinder(center, r, h, CenterIndex, MaterialIndex, dir, core) {
  let unitcylinder = [
    [1, 0, 0], [1, 0, 1 / 3], [1, 0, 2 / 3], [1, 0, 1],
    [1, a, 0], [1, a, 1 / 3], [1, a, 2 / 3], [1, a, 1],
    [a, 1, 0], [a, 1, 1 / 3], [a, 1, 2 / 3], [a, 1, 1],
    [0, 1, 0], [0, 1, 1 / 3], [0, 1, 2 / 3], [0, 1, 1],
  ];

  let rx, ry, rz;
  let A = new Align(center, dir);

  function T(V) {
    let p = Array(V.length);
    for (let i = 0; i < V.length; ++i) {
      let v = V[i];
      p[i] = A.T([rx * v[0], ry * v[1], h * v[2]]);
    }
    return p;
  }

  for (let i = -1; i <= 1; i += 2) {
    rx = i * r;
    for (let j = -1; j <= 1; j += 2) {
      ry = j * r;
      P.push(new BezierPatch(T(unitcylinder), CenterIndex, MaterialIndex));
    }
  }

  if (core) {
    let Center = A.T([0, 0, h]);
    P.push(new BezierCurve([center, Center], CenterIndex, MaterialIndex));
  }
}

// rmf -- rotation/minimal frame
function rmf(z0, c0, c1, z1, t) {
  class Rmf {
    public readonly s: ReadonlyVec3;
    constructor(private p: number[], private r: ReadonlyVec3, private t: ReadonlyVec3) {
      this.s = cross(this.t, this.r);
    }
  }

  function perp(v): ReadonlyVec3 {
    let u = cross(v, [0, 1, 0]);
    let norm = Number.EPSILON * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] > norm) return unit(u);
    u = cross(v, [0, 0, 1]);
    return (u[0] * u[0] + u[1] * u[1] + u[2] * u[2] > norm) ? unit(u) : [1, 0, 0];
  }

  let norm = Number.EPSILON * Math.max(
    z0[0] * z0[0] + z0[1] * z0[1] + z0[2] * z0[2],
    c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2],
    c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2],
    z1[0] * z1[0] + z1[1] * z1[1] + z1[2] * z1[2]
  );

  function dir(t) {
    if (t == 1) {
      let dir: ReadonlyVec3 = [z1[0] - c1[0], z1[1] - c1[1], z1[2] - c1[2]];
      if (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] > norm) return unit(dir);
      dir = [2 * c1[0] - c0[0] - z1[0], 2 * c1[1] - c0[1] - z1[1], 2 * c1[2] - c0[2] - z1[2]];
      if (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] > norm) return unit(dir);
      return [
        z1[0] - z0[0] + 3 * (c0[0] - c1[0]),
        z1[1] - z0[1] + 3 * (c0[1] - c1[1]),
        z1[2] - z0[2] + 3 * (c0[2] - c1[2]),
      ];
    }
    let av: ReadonlyVec3 = [
      z1[0] - z0[0] + 3 * (c0[0] - c1[0]),
      z1[1] - z0[1] + 3 * (c0[1] - c1[1]),
      z1[2] - z0[2] + 3 * (c0[2] - c1[2]),
    ];
    let b = [2 * (z0[0] + c1[0]) - 4 * c0[0], 2 * (z0[1] + c1[1]) - 4 * c0[1], 2 * (z0[2] + c1[2]) - 4 * c0[2]];
    let cv = [c0[0] - z0[0], c0[1] - z0[1], c0[2] - z0[2]];
    let t2 = t * t;
    let dir: ReadonlyVec3 = [av[0] * t2 + b[0] * t + cv[0], av[1] * t2 + b[1] * t + cv[1], av[2] * t2 + b[2] * t + cv[2]];
    if (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] > norm) return unit(dir);
    t2 = 2 * t;
    dir = [av[0] * t2 + b[0], av[1] * t2 + b[1], av[2] * t2 + b[2]];
    if (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2] > norm) return unit(dir);
    return unit(av);
  }

  let R = Array(t.length);
  let Tv: ReadonlyVec3 = [c0[0] - z0[0], c0[1] - z0[1], c0[2] - z0[2]];
  if (Tv[0] * Tv[0] + Tv[1] * Tv[1] + Tv[2] * Tv[2] < norm) {
    Tv = [z0[0] - 2 * c0[0] + c1[0], z0[1] - 2 * c0[1] + c1[1], z0[2] - 2 * c0[2] + c1[2]];
    if (Tv[0] * Tv[0] + Tv[1] * Tv[1] + Tv[2] * Tv[2] < norm)
      Tv = [
        z1[0] - z0[0] + 3 * (c0[0] - c1[0]),
        z1[1] - z0[1] + 3 * (c0[1] - c1[1]),
        z1[2] - z0[2] + 3 * (c0[2] - c1[2]),
      ];
  }
  Tv = unit(Tv);
  let Tp = perp(Tv);
  R[0] = new Rmf(z0, Tp, Tv);
  for (let i = 1; i < t.length; ++i) {
    let Ri = R[i - 1];
    let s = t[i];
    let onemt = 1 - s;
    let onemt2 = onemt * onemt;
    let onemt3 = onemt2 * onemt;
    let s3 = 3 * s;
    onemt2 *= s3;
    onemt *= s3 * s;
    let t3 = s * s * s;
    let p = [
      onemt3 * z0[0] + onemt2 * c0[0] + onemt * c1[0] + t3 * z1[0],
      onemt3 * z0[1] + onemt2 * c0[1] + onemt * c1[1] + t3 * z1[1],
      onemt3 * z0[2] + onemt2 * c0[2] + onemt * c1[2] + t3 * z1[2],
    ];
    let v1: ReadonlyVec3 = [p[0] - Ri.p[0], p[1] - Ri.p[1], p[2] - Ri.p[2]];
    if (v1[0] != 0 || v1[1] != 0 || v1[2] != 0) {
      let r = Ri.r;
      let u1 = unit(v1);
      let ti = Ri.t;
      let dotu1ti = dot(u1, ti);
      let tp = [ti[0] - 2 * dotu1ti * u1[0], ti[1] - 2 * dotu1ti * u1[1], ti[2] - 2 * dotu1ti * u1[2]];
      ti = dir(s);
      let dotu1r2 = 2 * dot(u1, r);
      let rp: ReadonlyVec3 = [r[0] - dotu1r2 * u1[0], r[1] - dotu1r2 * u1[1], r[2] - dotu1r2 * u1[2]];
      let u2 = unit([ti[0] - tp[0], ti[1] - tp[1], ti[2] - tp[2]]);
      let dotu2rp2 = 2 * dot(u2, rp);
      rp = [rp[0] - dotu2rp2 * u2[0], rp[1] - dotu2rp2 * u2[1], rp[2] - dotu2rp2 * u2[2]];
      R[i] = new Rmf(p, unit(rp), unit(ti));
    } else R[i] = R[i - 1];
  }
  return R;
}

export function tube(v, w, CenterIndex, MaterialIndex, core) {
  let Rmf = rmf(v[0], v[1], v[2], v[3], [0, 1 / 3, 2 / 3, 1]);

  let aw = a * w;
  let arc = [[w, 0], [w, aw], [aw, w], [0, w]];

  function f(av, bv, cv, dv) {
    let s = Array(16);
    for (let i = 0; i < 4; ++i) {
      let R = Rmf[i];

      let R0 = R.r[0], R1 = R.s[0];
      let T0 = R0 * av + R1 * bv;
      let T1 = R0 * cv + R1 * dv;

      R0 = R.r[1]; R1 = R.s[1];
      let T4 = R0 * av + R1 * bv;
      let T5 = R0 * cv + R1 * dv;

      R0 = R.r[2]; R1 = R.s[2];
      let T8 = R0 * av + R1 * bv;
      let T9 = R0 * cv + R1 * dv;

      let w = v[i];
      let w0 = w[0];
      const w1 = w[1];
      const w2 = w[2];
      for (let j = 0; j < 4; ++j) {
        let u = arc[j];
        let x = u[0], y = u[1];
        s[4 * i + j] = [T0 * x + T1 * y + w0, T4 * x + T5 * y + w1, T8 * x + T9 * y + w2];
      }
    }
    P.push(new BezierPatch(s, CenterIndex, MaterialIndex));
  }

  f(1, 0, 0, 1);
  f(0, -1, 1, 0);
  f(-1, 0, 0, -1);
  f(0, 1, -1, 0);

  if (core) P.push(new BezierCurve(v, CenterIndex, MaterialIndex));
}

