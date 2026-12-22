// AsyGL -- unit tests for the opaque-capture format probe
//
// Whether a device can render into `rgba32float` is decided by measurement rather
// than by reading a spec. The decision is only as good as the probe that produces
// it, and a probe has exactly one failure mode that matters: **reporting success
// without having asked.** These tests pin the three answers the probe can give and
// the one it must never give.
//
// They also pin the parts of the probe that are easy to get wrong and hard to
// see in a real browser:
//
//   * the error scope must be *popped* on every path, including the throwing
//     one -- an unbalanced push leaves the device's scope stack corrupted and
//     attributes later, unrelated validation errors to this probe;
//   * a throw out of the probe is "could not verify", never "rejected": only an
//     error object *returned* by `popErrorScope()` is a verdict about the
//     format; a thrown OperationError says the probe itself failed;
//   * the 1x1 probe texture must be destroyed, since `GPUTexture.destroy()` is
//     the only eager reclaim and a page can re-acquire devices;
//   * a device with no error scopes must report "not verified" rather than
//     "supported", because that is the difference between an answer and a guess.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  CAPTURE_FORMAT,
  describeCaptureProbe,
  probeCaptureFormat,
  type CaptureProbe,
} from "../../src/engine/webgpu/capture";
import { WebGPUEngine } from "../../src/engine/webgpu/webgpu";
import { WebGLEngine } from "../../src/engine/webgl/webgl";

// --- fakes -----------------------------------------------------------------

/** Real spec values, so an assertion on a usage flag is meaningful. */
const GPU_BUFFER_USAGE = {
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
const GPU_TEXTURE_USAGE = { COPY_DST: 0x02, TEXTURE_BINDING: 0x04, RENDER_ATTACHMENT: 0x10 };
const GPU_SHADER_STAGE = { NONE: 0, VERTEX: 0x10, FRAGMENT: 0x20, COMPUTE: 0x40 };

const STUBBED_GLOBALS = ["navigator", "GPUBufferUsage", "GPUTextureUsage", "GPUShaderStage"];
const realGlobals = new Map<string, PropertyDescriptor | undefined>();

function stubGlobals(gpu?: any) {
  for (const name of STUBBED_GLOBALS) {
    if (!realGlobals.has(name)) {
      realGlobals.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
    }
  }
  const values: Record<string, any> = {
    GPUBufferUsage: GPU_BUFFER_USAGE,
    GPUTextureUsage: GPU_TEXTURE_USAGE,
    GPUShaderStage: GPU_SHADER_STAGE,
  };
  // Only the engine tests supply a `navigator.gpu`; the pure-probe tests do not
  // need one and must not have one stubbed in behind them.
  if (gpu) values.navigator = { gpu };
  for (const [name, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  }
}

function restoreGlobals() {
  for (const name of STUBBED_GLOBALS) {
    const descriptor = realGlobals.get(name);
    if (descriptor) Object.defineProperty(globalThis, name, descriptor);
    else delete (globalThis as any)[name];
  }
  realGlobals.clear();
}

/** What a fake device was asked to do, so a test can assert on the probe's
 *  side effects rather than only on its return value. */
interface FakeDevice {
  device: any;
  textures: any[];
  submits: unknown[][];
  /** Error scopes pushed but never popped -- must stay empty. */
  unbalancedPushes: number;
}

/**
 * A `GPUDevice` stand-in whose validation error scope yields whatever the test
 * chooses.
 *
 * `queuedError` models the two real rejections measured against Dawn: a texture
 * whose format is not renderable (`rg11b10ufloat` without
 * "rg11b10ufloat-renderable"), and an attachment whose format is not a color
 * format (`depth24plus`). Neither throws from JavaScript -- both arrive through
 * `popErrorScope()`, which is the whole reason the probe uses one.
 */
function fakeDevice(options: { queuedError?: { message: string } | null } = {}): FakeDevice {
  const textures: any[] = [];
  const submits: unknown[][] = [];
  let openScopes = 0;
  let finishes = 0;
  const queued = options.queuedError === undefined ? null : options.queuedError;

  const device: any = {
    pushErrorScope: vi.fn(async (mode: string) => {
      expect(mode).toBe("validation");
      openScopes++;
    }),
    popErrorScope: vi.fn(async () => {
      openScopes--;
      return queued;
    }),
    createTexture: (descriptor: any) => {
      const texture = {
        descriptor,
        destroy: vi.fn(),
        createView: () => ({ marker: "textureView" }),
        marker: "texture",
      };
      textures.push(texture);
      return texture;
    },
    createCommandEncoder: () => ({
      beginRenderPass: () => ({ end: () => {} }),
      finish: () => {
        finishes++;
        return { marker: "commandBuffer" };
      },
    }),
    queue: { submit: (buffers: unknown[]) => submits.push(buffers) },
  };

  return {
    device,
    textures,
    submits,
    get finishes() {
      return finishes;
    },
    get unbalancedPushes() {
      return openScopes;
    },
  };
}

beforeEach(() => stubGlobals());
afterEach(restoreGlobals);

// ---------------------------------------------------------------------------
// the format under test
// ---------------------------------------------------------------------------

describe("CAPTURE_FORMAT", () => {
  it("is full-precision float, not half", () => {
    // Alpha carries the fragment's depth *and* doubles as the "no opaque
    // geometry here" sentinel, so a quantised format would silently mis-cull
    // fragments near an opaque surface. Half float is not an acceptable
    // fallback for this reason.
    expect(CAPTURE_FORMAT).toBe("rgba32float");
  });
});

// ---------------------------------------------------------------------------
// the three answers
// ---------------------------------------------------------------------------

describe("probeCaptureFormat: a device that accepts the format", () => {
  it("reports supported and verified", async () => {
    const fake = fakeDevice();
    const probe = await probeCaptureFormat(fake.device);

    expect(probe).toEqual({ format: "rgba32float", supported: true, verified: true });
  });

  it("asks the device rather than assuming -- texture and pass are both built", async () => {
    // The point of the probe is that the *device* answers. Asserting the calls
    // is what stops a future edit from short-circuiting to a constant.
    const fake = fakeDevice();
    await probeCaptureFormat(fake.device);

    expect(fake.device.pushErrorScope).toHaveBeenCalledTimes(1);
    expect(fake.device.popErrorScope).toHaveBeenCalledTimes(1);
    expect(fake.textures).toHaveLength(1);
  });

  it("finishes the command buffer but does not submit it", async () => {
    // Measured on Dawn/SwiftShader, both rejections surface from `finish()`
    // alone, so submitting buys no extra detection -- and during acquisition the
    // same queue may already be carrying the IBL bootstrap's `writeTexture`
    // calls, so there is no reason to put an unrelated command buffer into that
    // stream.
    const fake = fakeDevice();
    await probeCaptureFormat(fake.device);

    expect(fake.finishes).toBe(1);
    expect(fake.submits).toHaveLength(0);
  });

  it("uses RENDER_ATTACHMENT and a 1x1 extent", async () => {
    const fake = fakeDevice();
    await probeCaptureFormat(fake.device);

    const descriptor = fake.textures[0].descriptor;
    expect(descriptor.format).toBe("rgba32float");
    expect(descriptor.usage & GPU_TEXTURE_USAGE.RENDER_ATTACHMENT).toBeTruthy();
    expect(Array.from(descriptor.size)).toEqual([1, 1]);
  });

  it("destroys the probe texture", async () => {
    // `destroy()` is the only eager reclaim for GPU memory. The probe runs once
    // per device acquisition, but a page can re-acquire devices, and a leaked
    // 1x1 attachment per acquisition is still a leak.
    const fake = fakeDevice();
    await probeCaptureFormat(fake.device);

    expect(fake.textures[0].destroy).toHaveBeenCalled();
  });

  it("leaves no error scope open", async () => {
    const fake = fakeDevice();
    await probeCaptureFormat(fake.device);

    expect(fake.unbalancedPushes).toBe(0);
  });
});

describe("probeCaptureFormat: a device that rejects the format", () => {
  it("reports unsupported and carries the validation message", async () => {
    // The message is the diagnosis. Dawn's own text for a non-renderable color
    // format names both the format and the reason, which is far more useful than
    // a bare boolean in a user's log.
    const message =
      "The texture usage (TextureUsage::RenderAttachment) includes " +
      "TextureUsage::RenderAttachment, which is incompatible with the " +
      "non-renderable format (TextureFormat::RG11B10Ufloat).";
    const fake = fakeDevice({ queuedError: { message } });
    const probe = await probeCaptureFormat(fake.device);

    expect(probe.supported).toBe(false);
    // Verified *and* unsupported: the device answered, and said no.
    expect(probe.verified).toBe(true);
    expect(probe.reason).toBe(message);
  });

  it("still pops the scope and destroys the texture on rejection", async () => {
    const fake = fakeDevice({ queuedError: { message: "not color renderable" } });
    await probeCaptureFormat(fake.device);

    expect(fake.device.popErrorScope).toHaveBeenCalledTimes(1);
    expect(fake.unbalancedPushes).toBe(0);
    expect(fake.textures[0].destroy).toHaveBeenCalled();
  });
});

describe("probeCaptureFormat: a device that cannot be asked", () => {
  it("reports unverified rather than supported", async () => {
    // This is the distinction the whole probe exists to preserve. Error scopes
    // are core WebGPU, so in practice this branch is a hand-rolled test double;
    // reporting "supported" here would be a guess dressed as a measurement.
    const device: any = {
      createTexture: vi.fn(),
      createCommandEncoder: vi.fn(),
      queue: { submit: vi.fn() },
    };
    const probe = await probeCaptureFormat(device);

    expect(probe.supported).toBe(true);
    expect(probe.verified).toBe(false);
    // Nothing was probed, so nothing should have been allocated.
    expect(device.createTexture).not.toHaveBeenCalled();
  });

  it("treats a device with only one scope method as unprobeable", async () => {
    const device: any = { pushErrorScope: async () => {} };
    const probe = await probeCaptureFormat(device);

    expect(probe.verified).toBe(false);
  });
});

describe("probeCaptureFormat: a device that throws", () => {
  // A throw is an operational failure of the probe, never a verdict about the
  // format. Reporting one as "unsupported" is exactly how the probe once
  // misattributed Dawn's "Instance dropped in popErrorScope" to rgba32float on a
  // device that renders it fine -- the bug this gate exists for.
  it("reports a throw as unverified, not unsupported", async () => {
    // The scope was pushed before this one throws, so it must still be drained
    // -- otherwise the next, unrelated probe on this device inherits our error
    // and is blamed for it.
    let pops = 0;
    const device: any = {
      pushErrorScope: vi.fn(async () => {}),
      popErrorScope: vi.fn(async () => {
        pops++;
        return null;
      }),
      createTexture: () => {
        throw new Error("descriptor rejected");
      },
      createCommandEncoder: vi.fn(),
      queue: { submit: vi.fn() },
    };

    const probe = await probeCaptureFormat(device);

    expect(probe.supported).toBe(true); // the spec's answer, not a measurement
    expect(probe.verified).toBe(false);
    expect(probe.reason).toContain("descriptor rejected");
    // Pushed once, popped once (by the drain) -- balanced.
    expect(device.pushErrorScope).toHaveBeenCalledTimes(1);
    expect(pops).toBe(1);
  });

  it("classifies a throwing popErrorScope as unverified -- the measured Dawn case", async () => {
    // The pass encodes cleanly; then `popErrorScope()` rejects with an
    // OperationError instead of returning a verdict. Measured on Dawn/SwiftShader
    // under the IBL bootstrap. It must report "could not verify" carrying the
    // message, never "was rejected". The scope was opened, so the drain is
    // attempted too; on this dead device it throws as well and is swallowed.
    let pops = 0;
    const device: any = {
      pushErrorScope: vi.fn(async () => {}),
      popErrorScope: vi.fn(async () => {
        pops++;
        throw new DOMException("Instance dropped in popErrorScope", "OperationError");
      }),
      createTexture: (descriptor: any) => ({
        descriptor,
        destroy: vi.fn(),
        createView: () => ({ marker: "textureView" }),
      }),
      createCommandEncoder: () => ({
        beginRenderPass: () => ({ end: () => {} }),
        finish: () => ({ marker: "commandBuffer" }),
      }),
      queue: { submit: vi.fn() },
    };

    const probe = await probeCaptureFormat(device);

    expect(probe.supported).toBe(true);
    expect(probe.verified).toBe(false);
    expect(probe.reason).toContain("Instance dropped in popErrorScope");
    // One pop for the verdict, one for the drain -- both threw, neither escaped.
    expect(pops).toBe(2);
  });

  it("does not pop a scope whose push threw", async () => {
    // Draining is only for a scope this probe actually opened. Popping against an
    // empty stack would unbalance the device -- in real WebGPU it would report
    // *another* caller's scope as ours.
    const device: any = {
      pushErrorScope: vi.fn(async () => {
        throw new Error("scope unavailable");
      }),
      popErrorScope: vi.fn(async () => null),
      createTexture: vi.fn(),
      createCommandEncoder: vi.fn(),
      queue: { submit: vi.fn() },
    };

    const probe = await probeCaptureFormat(device);

    expect(probe).toMatchObject({ supported: true, verified: false });
    expect(probe.reason).toContain("scope unavailable");
    expect(device.popErrorScope).not.toHaveBeenCalled();
  });

  it("never throws, whatever the device does", async () => {
    // The probe runs during acquisition. A throw escaping it would take down a
    // renderer that does not need the answer in order to draw.
    const device: any = {
      pushErrorScope: vi.fn(async () => {
        throw new Error("scope unavailable");
      }),
      popErrorScope: vi.fn(async () => {
        throw new Error("also unavailable");
      }),
      createTexture: vi.fn(() => {
        throw new Error("no textures here");
      }),
      createCommandEncoder: vi.fn(),
      queue: { submit: vi.fn() },
    };

    await expect(probeCaptureFormat(device)).resolves.toMatchObject({
      supported: true,
      verified: false,
    });
  });
});

// ---------------------------------------------------------------------------
// the report
// ---------------------------------------------------------------------------

describe("describeCaptureProbe", () => {
  const supported: CaptureProbe = { format: "rgba32float", supported: true, verified: true };
  const rejected: CaptureProbe = {
    format: "rgba32float",
    supported: false,
    verified: true,
    reason: "not color renderable",
  };
  const unverified: CaptureProbe = { format: "rgba32float", supported: true, verified: false };
  const interrupted: CaptureProbe = {
    format: "rgba32float",
    supported: true,
    verified: false,
    reason: "Instance dropped in popErrorScope",
  };

  it("names the format when the device accepted it", () => {
    expect(describeCaptureProbe(supported)).toContain("rgba32float");
    expect(describeCaptureProbe(supported)).toMatch(/renderable/);
  });

  it("carries the device's reason when it rejected the format", () => {
    // The reason is the only actionable part of a failure report.
    const message = describeCaptureProbe(rejected);
    expect(message).toContain("not color renderable");
    expect(message).toContain("rgba32float");
  });

  it("says so plainly when the probe could not run", () => {
    // Must not read as a positive result: "supported" alone would be read as
    // "the device said yes", which is exactly what did not happen.
    const message = describeCaptureProbe(unverified);
    expect(message).toMatch(/could not be probed/i);
    expect(message).not.toMatch(/is renderable/);
  });

  it("reports an interrupted probe with its cause, without reading as a rejection", () => {
    // The operational-failure outcome must carry its cause for diagnosis, but
    // must never use the words a rejection uses: a user reading "was rejected"
    // would believe the format is unavailable on their device, which was not
    // observed -- the probe simply could not ask.
    const message = describeCaptureProbe(interrupted);
    expect(message).toMatch(/could not be probed/i);
    expect(message).toContain("Instance dropped in popErrorScope");
    expect(message).not.toMatch(/was rejected/);
    expect(message).not.toMatch(/is renderable/);
  });

  it("names the adapter when one is supplied", () => {
    // Mirrors the GL backend, which prints the selected format *and* driver:
    // an unexplained capability difference is otherwise impossible to diagnose
    // from a user's log.
    expect(describeCaptureProbe(supported, "Intel / UHD 770")).toContain("Intel / UHD 770");
    expect(describeCaptureProbe(supported)).not.toContain(" on ");
  });
});

// ---------------------------------------------------------------------------
// engine integration: the probe runs during acquisition
// ---------------------------------------------------------------------------

/** A device complete enough for `WebGPUEngine` to acquire, plus the two error
 *  scope methods the probe needs. */
function engineFakeDevice(options: { queuedError?: { message: string } | null } = {}) {
  const textures: any[] = [];
  const submits: unknown[][] = [];
  let openScopes = 0;
  const queued = options.queuedError === undefined ? null : options.queuedError;

  const device: any = {
    limits: { maxStorageBufferBindingSize: 1 << 20, maxBufferSize: 1 << 28 },
    adapterInfo: { vendor: "Intel", architecture: "UHD 770", description: "" },
    pushErrorScope: vi.fn(async () => {
      openScopes++;
    }),
    popErrorScope: vi.fn(async () => {
      openScopes--;
      return queued;
    }),
    createTexture: (descriptor: any) => {
      const texture = {
        descriptor,
        destroy: vi.fn(),
        createView: () => ({ marker: "textureView" }),
      };
      textures.push(texture);
      return texture;
    },
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        end: () => {},
        setViewport: () => {},
        setScissorRect: () => {},
      }),
      finish: () => ({ marker: "commandBuffer" }),
    }),
    createShaderModule: (descriptor: any) => ({ descriptor, marker: "shaderModule" }),
    createBindGroupLayout: (descriptor: any) => ({ descriptor, marker: "bindGroupLayout" }),
    createPipelineLayout: (descriptor: any) => ({ descriptor, marker: "pipelineLayout" }),
    createRenderPipeline: (descriptor: any) => ({ descriptor, marker: "renderPipeline" }),
    createBuffer: (descriptor: any) => ({ descriptor, size: descriptor.size, destroy: vi.fn() }),
    createBindGroup: (descriptor: any) => ({ descriptor, marker: "bindGroup" }),
    createSampler: (descriptor: any) => ({ descriptor, marker: "sampler" }),
    queue: {
      submit: (buffers: unknown[]) => submits.push(buffers),
      writeBuffer: () => {},
      writeTexture: () => {},
    },
    destroy: vi.fn(),
  };

  return {
    device,
    textures,
    submits,
    get unbalancedPushes() {
      return openScopes;
    },
  };
}

function fakeCanvas(width = 100, height = 50) {
  const context: any = {
    configure: () => {},
    unconfigure: vi.fn(),
    getCurrentTexture: () => ({ createView: () => ({ marker: "surfaceView" }) }),
  };
  const canvas: any = {
    width,
    height,
    getContext: (id: string) => (id === "webgpu" ? context : null),
  };
  return canvas;
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

/** Drive an engine to ready. The probe is awaited during acquisition but resolves
 *  over several ticks, so wait for its result rather than assuming one was
 *  enough. */
async function acquiredEngine(device: any): Promise<WebGPUEngine> {
  stubGlobals({ requestAdapter: async () => ({ requestDevice: async () => device }) });
  const engine = new WebGPUEngine();
  engine.init(fakeCanvas(), false);
  for (let i = 0; i < 10 && engine.captureProbe === null; ++i) await flush();
  return engine;
}

describe("WebGPUEngine: the capture probe during acquisition", () => {
  let warn: ReturnType<typeof vi.spyOn>;
  let debug: ReturnType<typeof vi.spyOn>;
  let error: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    debug = vi.spyOn(console, "debug").mockImplementation(() => {});
    // Spied at the describe level because a rejection is reported through it and
    // the probe runs during acquisition, before any test body can install a spy.
    error = vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(WebGLEngine.prototype, "init").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("probes and records the result", async () => {
    const fake = engineFakeDevice();
    const engine = await acquiredEngine(fake.device);

    expect(engine.captureProbe).toEqual({
      format: "rgba32float",
      supported: true,
      verified: true,
    });
    expect(fake.device.pushErrorScope).toHaveBeenCalled();
    expect(fake.unbalancedPushes).toBe(0);
  });

  it("reports a supported format without warning", async () => {
    // A warning on the happy path would be noise on every page load.
    const engine = await acquiredEngine(engineFakeDevice().device);

    expect(engine.captureProbe?.supported).toBe(true);
    expect(warn).not.toHaveBeenCalled();
  });

  it("finishes probing before anything is allowed to draw", async () => {
    // An open error scope collects *everyone's* errors, and `popErrorScope()`
    // hands back whichever came first -- so the probe reports whatever was pushed
    // while it waited as a verdict about the capture format. Measured on a real
    // device: a transparent scene drew from `onReady` inside that window, built
    // the OIT count pipeline there, and the engine announced that
    // "rgba32float was rejected" over an error the format had nothing to do with.
    //
    // The orchestrator draws from `onReady`, so that callback firing before the
    // pop *is* the contamination -- and this is what a regression here looks like
    // in the wild rather than in a unit test.
    const fake = engineFakeDevice();
    stubGlobals({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
    const drew = vi.fn();
    const engine = new WebGPUEngine();
    engine.onReady(drew);
    engine.init(fakeCanvas(), false);
    for (let i = 0; i < 10 && engine.captureProbe === null; ++i) await flush();

    expect(drew).toHaveBeenCalled();
    const popped = fake.device.popErrorScope.mock.invocationCallOrder.at(-1);
    expect(popped).toBeDefined();
    // Nothing may build a pipeline, open a pass or draw until the verdict is read.
    expect(drew.mock.invocationCallOrder[0]).toBeGreaterThan(popped!);
    expect(fake.unbalancedPushes).toBe(0);
  });

  it("reports a rejection as an error, not a warning", async () => {
    // Phase 4 gave the capture attachment a writer, so a device that rejects the
    // format is no longer a curiosity worth a warning -- it is an error, and it has
    // to be impossible to miss. It still does not stop acquisition: nothing reads
    // the capture until blend lands, and taking WebGPU down over an unread
    // attachment would be the large silent regression this rules out.
    const fake = engineFakeDevice({ queuedError: { message: "not color renderable" } });
    const engine = await acquiredEngine(fake.device);

    expect(engine.captureProbe?.supported).toBe(false);
    const report = error.mock.calls.map((call) => String(call[0])).join("\n");
    expect(report).toContain("not color renderable");
    // The adapter is named so the report is diagnosable from a log alone.
    expect(report).toContain("Intel");
    expect(warn).not.toHaveBeenCalled();
  });

  it("refuses to rebuild the attachment once the device has rejected the format", async () => {
    // The probe resolves after the first configuration, so what it can gate is every
    // rebuild: a canvas that moved must not hand a later pass an attachment the device
    // told us it cannot render into. That has to be said loudly, not allocated around.
    const fake = engineFakeDevice({ queuedError: { message: "not color renderable" } });
    stubGlobals({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
    const canvas: any = fakeCanvas();
    const engine = new WebGPUEngine();
    engine.init(canvas, false);
    for (let i = 0; i < 10 && engine.captureProbe === null; ++i) await flush();
    expect(engine.captureProbe?.supported).toBe(false);

    canvas.width = 200;
    canvas.height = 100;
    expect(() => engine.beginFrame()).toThrow(/rgba32float/);
  });

  it("a rejected probe does not stop the engine, nor fall back to WebGL", async () => {
    // The decisive behaviour: rendering does not depend on the
    // answer yet, so a negative result must cost nothing. Falling back to WebGL
    // over an unused attachment format would be a large, silent regression.
    const fake = engineFakeDevice({ queuedError: { message: "nope" } });
    stubGlobals({ requestAdapter: async () => ({ requestDevice: async () => fake.device }) });
    const engine = new WebGPUEngine();
    engine.init(fakeCanvas(), false);
    for (let i = 0; i < 10 && engine.captureProbe === null; ++i) await flush();

    expect(engine.isDelegated).toBe(false);
    expect(WebGLEngine.prototype.init).not.toHaveBeenCalled();
    // And the frame path still works.
    engine.setViewport();
    engine.beginFrame();
    engine.present();
  });

  it("treats an interrupted probe as unverified, and stays warning-free", async () => {
    // The measured Dawn/SwiftShader case under the IBL bootstrap: `popErrorScope`
    // throws instead of answering. The engine must store the result, must NOT
    // warn -- a warning would attribute the operational failure to the format,
    // and the structural gate asserts no asygl/IBL warning on this very path --
    // and must keep drawing.
    const fake = engineFakeDevice();
    fake.device.popErrorScope = vi.fn(async () => {
      throw new DOMException("Instance dropped in popErrorScope", "OperationError");
    });
    const engine = await acquiredEngine(fake.device);

    expect(engine.captureProbe).toMatchObject({ supported: true, verified: false });
    expect(engine.captureProbe?.reason ?? "").toContain("Instance dropped");
    // The diagnostic still goes to debug, where it is diagnosable but cannot trip
    // the gate.
    const debugs = debug.mock.calls.map((call) => String(call[0])).join("\n");
    expect(debugs).toContain("could not be probed");
    expect(debugs).toContain("Instance dropped in popErrorScope");
    expect(warn).not.toHaveBeenCalled();
  });

  it("stores nothing when the device has no error scopes", async () => {
    // A test double without scope methods: the probe reports unverified and the
    // engine stays silent, rather than logging on every unit-test run.
    const fake = engineFakeDevice();
    delete (fake.device as any).pushErrorScope;
    delete (fake.device as any).popErrorScope;
    const engine = await acquiredEngine(fake.device);

    expect(engine.captureProbe).toEqual({ format: "rgba32float", supported: true, verified: false });
    expect(warn).not.toHaveBeenCalled();
    expect(debug).not.toHaveBeenCalled();
  });
});
