
// AsyGL -- engine factory capability selection + fallback (Task 1)
//
// Proves the port-readiness contract for the factory:
//   - 'auto' (and an absent document.asy.engine) => WebGLEngine, no warning
//   - 'webgl'   => WebGLEngine, no warning
//   - 'webgpu'  (alias: renderer) => WebGPUEngine, no factory-time warning
// The default (WebGL) must be preserved so shipped HTML is unaffected: only the
// *explicit* 'webgpu' opt-in reaches WebGPU. Flipping 'auto' is phase 5.
//
// Runs in the node project: importing renderer.ts pulls in the concrete engines
// (allowed -- the factory is the designated seam), but only *constructs* them
// (no GL context, no device), so it is safe headlessly. The .glsl/.wgsl imports
// are loaded as text by the vitest shader-loader plugin.

import { describe, it, expect, vi, afterEach } from "vitest";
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

afterEach(() => {
  vi.restoreAllMocks();
  delete (globalThis as any).document;
});

describe("createRenderer() engine factory", () => {
  it("defaults to WebGLEngine when document.asy is absent (no warning)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine(undefined);
    const r = createRenderer();
    expect(r).toBeInstanceOf(WebGLEngine);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'auto' resolves to WebGLEngine (the default flip is phase 5; no warning)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine("auto");
    // Phase 4 must not move the shipped default: 'auto' stays WebGL even now
    // that a real WebGPUEngine exists, so shipped HTML is unaffected.
    const r = createRenderer();
    expect(r).toBeInstanceOf(WebGLEngine);
    expect(r).not.toBeInstanceOf(WebGPUEngine);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'webgl' returns WebGLEngine with no warning", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine("webgl");
    expect(createRenderer()).toBeInstanceOf(WebGLEngine);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'webgpu' returns WebGPUEngine (device acquisition happens in init, not here)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine("webgpu");
    const r = createRenderer();
    // Construction is synchronous and never touches navigator.gpu; the engine
    // acquires its device in init() and self-delegates to WebGL on failure (D0),
    // which is why the factory can hand one back without probing for an adapter.
    expect(r).toBeInstanceOf(WebGPUEngine);
    expect(warn).not.toHaveBeenCalled();
  });

  it("the document.asy.renderer alias selects WebGPUEngine for 'webgpu'", () => {
    const d = (globalThis as any).document ?? {};
    d.asy = { renderer: "webgpu" }; // alias only, no `engine`
    (globalThis as any).document = d;
    expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
  });
});

