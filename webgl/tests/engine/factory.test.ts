
// AsyGL -- engine factory capability selection + fallback (Task 1)
//
// Proves the port-readiness contract for the factory:
//   - 'auto' (and an absent document.asy.engine) => WebGLEngine, no warning
//   - 'webgl'   => WebGLEngine, no warning
//   - 'webgpu'  (alias: renderer) => WebGLEngine fallback + a console.warn
// These are the exact seams the later WebGPU workstream fills in; the default
// (WebGL) must be preserved so shipped HTML is unaffected.
//
// Runs in the node project: importing renderer.ts pulls in the concrete
// WebGLEngine (allowed -- the factory is the designated seam), but only
// *constructs* it (no GL context), so it is safe headlessly. The .glsl imports
// are loaded as text by the vitest glsl-loader plugin.

import { describe, it, expect, vi, afterEach } from "vitest";
import { createRenderer } from "../../src/engine/renderer";
import { WebGLEngine } from "../../src/engine/webgl/webgl";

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

  it("'auto' resolves to WebGLEngine (no WebGPU engine yet; no warning)", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine("auto");
    expect(createRenderer()).toBeInstanceOf(WebGLEngine);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'webgl' returns WebGLEngine with no warning", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine("webgl");
    expect(createRenderer()).toBeInstanceOf(WebGLEngine);
    expect(warn).not.toHaveBeenCalled();
  });

  it("'webgpu' falls back to WebGLEngine and logs a warning", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    setEngine("webgpu");
    const r = createRenderer();
    expect(r).toBeInstanceOf(WebGLEngine); // still a working Renderer (fallback)
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toMatch(/webgpu/);
  });

  it("the document.asy.renderer alias is honored for the 'webgpu' fallback", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const d = (globalThis as any).document ?? {};
    d.asy = { renderer: "webgpu" }; // alias only, no `engine`
    (globalThis as any).document = d;
    expect(createRenderer()).toBeInstanceOf(WebGLEngine);
    expect(warn).toHaveBeenCalledTimes(1);
  });
});

