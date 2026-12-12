// AsyGL -- IBL bootstrap gate (phase 4, revised in phase 6)
//
// The orchestrator has two bootstrap paths for the IBL maps, and both used to
// be gated only on `W.ibl`. The second one (`Module.EXRLoader`) never checked
// the engine capability, so a renderer reporting `supportsIBL: false` would be
// handed to initIBLOnceEXRLoaderReady, whose texture construction was
// WebGL-only.
//
// shouldBootstrapIBL is the single predicate both paths consult. Phase 6 removed
// the reason it existed -- the WebGPU engine now uploads real maps, so it reports
// `supportsIBL: true` and the gate opens for it -- but the predicate is still
// load-bearing, because the capability is not uniform across engines:
//
//   - WebGPUEngine reports `true` from construction. It can always serve the
//     maps, and a `setIBLMaps` that lands before its device resolves is queued
//     and uploaded when acquisition settles.
//   - WebGLEngine decides `supportsIBL = isWebGL2` at init(), so it reads
//     `false` before init and on a WebGL1 context.
//
// So the gate is what keeps the loader away from a renderer that cannot use the
// maps -- not, as it was in phase 4, a toggle that permanently excluded one of
// the two engines. The two WebGPU assertions below are inverted from phase 4 on
// purpose; each says why at the point of use.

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

  it("accepts a real WebGPUEngine now that it serves IBL", () => {
    // INVERTED IN PHASE 6, deliberately -- not deleted. This test used to assert
    // the opposite ("rejects a real WebGPUEngine even with IBL requested"), and
    // that was correct at the time: the WebGPU engine had no setIBLMaps and
    // reported supportsIBL false, so handing it the loader would have produced a
    // scene lit from 1x1 placeholders. Phase 6 gave it a real upload (the
    // decoded EXR pixels converted to rgba16float, the reflection environment as
    // a texture_2d mip chain), so the gate now *opens* for it -- and the reason
    // the predicate still exists is the other direction: a renderer that cannot
    // serve the maps must still be kept away from the loader.
    const engine = new WebGPUEngine();
    expect(engine.capabilities.supportsIBL).toBe(true);
    expect(shouldBootstrapIBL(true, engine)).toBe(true);
    // And the gate still rejects when the scene does not ask for IBL.
    expect(shouldBootstrapIBL(false, engine)).toBe(false);
  });

  it("WebGPUEngine reports IBL-capable from construction, unlike WebGLEngine", () => {
    // INVERTED IN PHASE 6, deliberately. This was "WebGPUEngine never enables
    // IBL, so the gate is permanent for it".
    //
    // The capability is now a construction-time constant rather than something
    // decided at init(): the WebGPU engine can always serve the maps, so there
    // is no window in which the gate would wrongly close. That is a real
    // difference from WebGLEngine, whose supportsIBL is `isWebGL2` and therefore
    // false until init() has run -- so the two engines are still *not*
    // interchangeable from the orchestrator's point of view, and the gate is
    // what absorbs that asymmetry.
    const engine = new WebGPUEngine();
    expect(engine.capabilities.supportsIBL).toBe(true);
    // Nothing about drawing changes it: it is a property of the engine, not of
    // the scene, so a frame with ibl on must not flip it either way.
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
