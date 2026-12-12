// AsyGL -- engine factory capability selection (Task 1, re-specified in phase 5)
//
// Proves the factory contract:
//   - 'auto' (and an absent document.asy.engine) => WebGPUEngine. This is the
//     default flip of decision D1: a page that never sets `engine` now gets the
//     best engine available rather than WebGL specifically.
//   - 'webgl'  => WebGLEngine, and never touches navigator.gpu.
//   - 'webgpu' (alias: `renderer`) => WebGPUEngine, no factory-time warning.
//
// Construction-only, by design. The factory never calls `init()`, and the D0
// fallback happens *inside* `WebGPUEngine.init()`, so a freshly-constructed
// engine has not yet probed for an adapter and there is nothing to assert about
// delegation here. That behavior is covered in tests/engine/webgpu.test.ts
// ("delegates to WebGLEngine and warns once when no adapter exists" and its
// siblings); duplicating it would test the same seam twice and would require a
// fake device in a file whose only subject is the choice between engines.
//
// `WebGPUEngine.isDelegated` is asserted to be false after construction, which
// pins the boundary: the factory hands back a real WebGPU request, not a
// pre-decided WebGL engine dressed up as one.
//
// Runs in the node project: importing renderer.ts pulls in the concrete engines
// (allowed -- the factory is the designated seam), but only *constructs* them
// (no GL context, no device), so it is safe headlessly. The .glsl/.wgsl imports
// are loaded as text by the vitest shader-loader plugin.

import { describe, it, expect, vi, afterEach } from "vitest";
import { W } from "../../src/core/types";
import { createRenderer } from "../../src/engine/renderer";
import { WebGLEngine } from "../../src/engine/webgl/webgl";
import { WebGPUEngine } from "../../src/engine/webgpu/webgpu";

function setEngine(v: string | undefined) {
  if (v === undefined) {
    delete (globalThis as any).document;
    return;
  }
  const d = (globalThis as any).document ?? {};
  const asy = d.asy ?? {};
  if (v === "__absent__") delete asy.engine, delete asy.renderer;
  else {
    asy.engine = v;
    // also exercise the alias in a dedicated case below
  }
  d.asy = asy;
  (globalThis as any).document = d;
}

// `navigator` is a configurable accessor on Node's globalThis, so it can be
// replaced and put back. The getter records whether the factory read it at
// all, which is what makes "never touches navigator.gpu" an assertion rather
// than an assumption.
const realNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");

function stubGPU(gpu: any) {
  const state = { read: false, requestAdapter: vi.fn(async () => gpu?.requestAdapter?.() ?? null) };
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    get() {
      state.read = true;
      return { gpu };
    },
  });
  return state;
}

afterEach(() => {
  vi.restoreAllMocks();
  delete (globalThis as any).document;
  W.ibl = false; // the factory now reads it; keep it from leaking between tests
  if (realNavigator) Object.defineProperty(globalThis, "navigator", realNavigator);
});

describe("createRenderer() engine factory", () => {
  it("defaults to WebGPUEngine when document.asy is absent (the D1 flip)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    stubGPU(null);
    setEngine(undefined);
    const r = createRenderer();
    expect(r).toBeInstanceOf(WebGPUEngine);
    expect(r).not.toBeInstanceOf(WebGLEngine);
    // Not yet delegated: the fallback is decided in init(), not here.
    expect((r as WebGPUEngine).isDelegated).toBe(false);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'auto' resolves to WebGPUEngine", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    stubGPU(null);
    setEngine("auto");
    const r = createRenderer();
    // 'auto' no longer probes for an adapter -- that is the point of D0. It
    // returns the delegating engine unconditionally and the fallback, if any,
    // happens when webGLStart() calls init().
    expect(r).toBeInstanceOf(WebGPUEngine);
    expect((r as WebGPUEngine).isDelegated).toBe(false);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'webgl' returns WebGLEngine and never touches navigator.gpu", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const gpu = stubGPU({ requestAdapter: async () => null });
    setEngine("webgl");
    expect(createRenderer()).toBeInstanceOf(WebGLEngine);
    // An explicit 'webgl' must not pay for an async adapter probe, nor even
    // read the global: the whole value of the opt-in is determinism.
    expect(gpu.read).toBe(false);
    expect(gpu.requestAdapter).not.toHaveBeenCalled();
    expect(warn).not.toHaveBeenCalled();
  });

  it("'webgpu' returns WebGPUEngine (device acquisition happens in init, not here)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    stubGPU({ requestAdapter: async () => null });
    setEngine("webgpu");
    const r = createRenderer();
    // Construction is synchronous and never awaits an adapter; the engine
    // acquires its device in init() and self-delegates to WebGL on failure (D0),
    // which is why the factory can hand one back without probing.
    expect(r).toBeInstanceOf(WebGPUEngine);
    expect((r as WebGPUEngine).isDelegated).toBe(false);
    expect(warn).not.toHaveBeenCalled();
  });

  it("the document.asy.renderer alias selects WebGPUEngine for 'webgpu'", () => {
    stubGPU({ requestAdapter: async () => null });
    const d = (globalThis as any).document ?? {};
    d.asy = { renderer: "webgpu" }; // alias only, no `engine`
    (globalThis as any).document = d;
    expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
  });

  // IBL is out of scope for the WebGPU engine (`capabilities.supportsIBL` is
  // permanently false), and the orchestrator gates the EXR bootstrap on that
  // capability. Without this redirect an IBL scene would silently render with
  // 1x1 placeholder maps, so the factory sends it to WebGL and says so.
  describe("with IBL requested (W.ibl)", () => {
    it("'auto' yields WebGLEngine, not WebGPUEngine", () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("auto");
      expect(createRenderer()).toBeInstanceOf(WebGLEngine);
      expect(warn).toHaveBeenCalledTimes(1);
      expect(warn.mock.calls[0][0]).toMatch(/IBL/i);
    });

    it("an explicit 'webgpu' is overridden, with a warning", () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("webgpu");
      // Honoring 'webgpu' here would mean broken lighting, which is never what
      // the caller wanted, so the opt-in yields to the capability.
      expect(createRenderer()).toBeInstanceOf(WebGLEngine);
      expect(warn).toHaveBeenCalledTimes(1);
    });

    it("an explicit 'webgl' needs no warning", () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("webgl");
      expect(createRenderer()).toBeInstanceOf(WebGLEngine);
      expect(warn).not.toHaveBeenCalled();
    });

    it("an IBL scene never touches navigator.gpu", () => {
      const gpu = stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("auto");
      expect(createRenderer()).toBeInstanceOf(WebGLEngine);
      expect(gpu.read).toBe(false);
    });
  });
});
