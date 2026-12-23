// AsyGL -- engine factory capability selection
//
// Proves the factory contract:
//   - 'auto' (and an absent document.asy.engine) => WebGPUEngine. A page that
//     never sets `engine` gets the best engine available, not WebGL specifically.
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
  W.opaque = false;
  W.embedded = false;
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

  // A page of embedded pictures would otherwise ask for one device each, and a scene
  // with no transparency has nothing to gain from exact compositing. Asymptote says so in
  // the page; a page that does not say keeps whatever it had.
  // `W` is the page's `document.asy`, which is how Asymptote writes the flag.
  const opaqueEmbedded = (choice: string) => {
    setEngine(choice);
    W.embedded = true;
    W.opaque = true;
  };

  it("an embedded scene with no transparency gets WebGL without asking", () => {
    const gpu = stubGPU(null);
    opaqueEmbedded("auto");

    const r = createRenderer();

    expect(r).toBeInstanceOf(WebGLEngine);
    // Not merely a different engine: the platform is never consulted, which is the whole
    // point for a phone that has to enumerate adapters to say no.
    expect(gpu.read).toBe(false);
  });

  it("an embedded scene that does ask keeps WebGPU", () => {
    stubGPU(null);
    setEngine("auto");
    W.embedded = true;
    W.opaque = false;

    expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
  });

  it("a page on its own keeps WebGPU however opaque it is", () => {
    stubGPU(null);
    opaqueEmbedded("auto");
    W.embedded = false;

    expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
  });

  it("an embedded opaque ibl scene gets WebGL, which asks for WebGL2 there", () => {
    // Not a case the factory makes: the engine reads `ibl` when it chooses its context,
    // so an IBL scene arrives at WebGL2 by the same route as every other one.
    stubGPU(null);
    opaqueEmbedded("auto");
    W.ibl = true;

    const r = createRenderer();

    expect(r).toBeInstanceOf(WebGLEngine);
    expect(W.ibl).toBe(true); // what the engine will need to see, and does
  });

  it("an explicit 'webgpu' outranks the flag", () => {
    stubGPU(null);
    opaqueEmbedded("webgpu");

    // The flag changes a default, not an answer.
    expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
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

  // INVERTED IN PHASE 6, deliberately -- this whole block used to assert that an
  // IBL scene is redirected to WebGLEngine, with a warning, and that was correct
  // at the time: the WebGPU engine had no setIBLMaps, so an IBL scene routed to
  // it would have sampled 1x1 placeholders forever. Phase 6 gave WebGPUEngine a
  // real upload and flipped supportsIBL, so the redirect is gone and these tests
  // now pin its *absence* -- which is the regression worth guarding, since a
  // stale redirect would silently undo the whole phase while every other test
  // stayed green.
  describe("with IBL requested (W.ibl)", () => {
    it("'auto' yields WebGPUEngine: IBL no longer redirects", () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("auto");
      // Not a WebGLEngine, and no warning about IBL being unsupported.
      expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
      expect(warn).not.toHaveBeenCalled();
    });

    it("an explicit 'webgpu' is honored, as it is without IBL", () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("webgpu");
      expect(createRenderer()).toBeInstanceOf(WebGPUEngine);
      expect(warn).not.toHaveBeenCalled();
    });

    it("an explicit 'webgl' still yields WebGLEngine, silently", () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      stubGPU({ requestAdapter: async () => null });
      W.ibl = true;
      setEngine("webgl");
      expect(createRenderer()).toBeInstanceOf(WebGLEngine);
      expect(warn).not.toHaveBeenCalled();
    });

    it("IBL no longer changes the engine choice at all", () => {
      // The cleanest statement that the redirect is gone: with `auto`, the engine
      // handed back for an IBL scene is the same one handed back without it. The
      // factory still never probes navigator.gpu -- acquisition happens in
      // init() -- so what changed is only *which* engine, not when it is built.
      stubGPU({ requestAdapter: async () => null });
      setEngine("auto");
      W.ibl = false;
      const without = createRenderer();
      W.ibl = true;
      const withIbl = createRenderer();
      expect(withIbl).toBeInstanceOf(WebGPUEngine);
      expect(withIbl.constructor).toBe(without.constructor);
    });
  });
});
