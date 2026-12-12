// AsyGL -- IBL bootstrap gate (phase 4)
//
// The orchestrator has two bootstrap paths for the IBL maps, and both used to
// be gated only on `W.ibl`. The second one (`Module.EXRLoader`) never checked
// the engine capability, so a renderer reporting `supportsIBL: false` -- a
// WebGPUEngine, which ships without IBL -- would be handed to
// initIBLOnceEXRLoaderReady, whose texture construction is WebGL-only.
//
// shouldBootstrapIBL is the single predicate both paths now consult. Note what
// the capability actually means per engine: WebGPUEngine reports `false` and
// never changes it (IBL is out of scope for the port), while WebGLEngine
// decides at init() (`supportsIBL = isWebGL2`), so it reads `false` before
// init too. The gate is therefore what keeps the WebGL-only loader away from a
// WebGPU renderer -- not a toggle between two IBL-capable engines.

import { describe, it, expect } from "vitest";
import { shouldBootstrapIBL } from "../../src/engine/webgl/ibl";
import { WebGLEngine } from "../../src/engine/webgl/webgl";
import { WebGPUEngine } from "../../src/engine/webgpu/webgpu";

describe("shouldBootstrapIBL (IBL bootstrap gate)", () => {
  it("requires both the scene flag and the engine capability", () => {
    const capable = { capabilities: { supportsIBL: true } };
    const incapable = { capabilities: { supportsIBL: false } };

    expect(shouldBootstrapIBL(true, capable)).toBe(true);
    expect(shouldBootstrapIBL(false, capable)).toBe(false);
    expect(shouldBootstrapIBL(true, incapable)).toBe(false);
    expect(shouldBootstrapIBL(false, incapable)).toBe(false);
  });

  it("rejects a real WebGPUEngine even with IBL requested", () => {
    // The regression this gate exists for: WebGPU ships without IBL, so the
    // WebGL-only loader must never receive one.
    const engine = new WebGPUEngine();
    expect(engine.capabilities.supportsIBL).toBe(false);
    expect(shouldBootstrapIBL(true, engine)).toBe(false);
  });

  it("WebGPUEngine never enables IBL, so the gate is permanent for it", () => {
    // Unlike WebGLEngine, which flips supportsIBL at init(), the WebGPU engine
    // has no path that turns IBL on. Without the gate, every page with `ibl`
    // set would feed a WebGPUEngine to the WebGL loader.
    const engine = new WebGPUEngine();
    const before = engine.capabilities.supportsIBL;
    engine.beginTransparentSort();
    engine.setScene([], [], 0, true, false);
    expect(engine.capabilities.supportsIBL).toBe(before);
  });

  it("WebGLEngine reports false before init(), when the capability is unset", () => {
    // supportsIBL is decided in init() from isWebGL2, so a constructed-but-
    // uninitialised engine must not be treated as IBL-capable either.
    const engine = new WebGLEngine();
    expect(engine.capabilities.supportsIBL).toBe(false);
    expect(shouldBootstrapIBL(true, engine)).toBe(false);
  });
});
