import { describe, it, expect } from "vitest";
import { WebGLEngine } from "../../src/engine/webgl/webgl";
import { WebGPUEngine } from "../../src/engine/webgpu/webgpu";

/**
 * A frame that is discarded must hand back what it allocated from the page without
 * taking the page's shared programs with it: `saveAttributes()` parks them on the
 * document for every other frame to restore, so deleting them would leave those
 * frames holding dead handles. These tests pin the difference between the two
 * lifecycle methods, which a refactor could otherwise merge by accident.
 */

/** Attribute slots the fake exposes; enough to tell "cleared them all" from "cleared one". */
const MAX_ATTRIBS = 3;

/** Records only what these methods call, so a fake that answered everything would
 *  hide the distinction under test rather than assert it. `order` keeps the sequence,
 *  because the point of some of them is when they happen relative to the deletions. */
function recordingGl() {
  const deleted: string[] = [];
  const order: string[] = [];
  const gl = {
    MAX_VERTEX_ATTRIBS: MAX_ATTRIBS,
    getParameter: () => {
      order.push("getParameter");
      return MAX_ATTRIBS;
    },
    disableVertexAttribArray: (i: number) => void order.push(`disable:${i}`),
    deleteBuffer: (b: unknown) => {
      deleted.push(`buffer:${String(b)}`);
      order.push("deleteBuffer");
    },
    deleteTexture: (t: unknown) => {
      deleted.push(`texture:${String(t)}`);
      order.push("deleteTexture");
    },
    deleteProgram: (p: unknown) => {
      deleted.push(`program:${String(p)}`);
      order.push("deleteProgram");
    },
  };
  return { gl, deleted, order };
}


/** An engine carrying the state these methods act on, without the GL handshake that
 *  `init()` needs: what is under test is which objects each one releases. */
function webglEngineWithFrameState() {
  const { gl, deleted, order } = recordingGl();
  const engine = new WebGLEngine();
  const state = engine as unknown as Record<string, unknown>;
  state.gl = gl;
  state.buffers = new Map([["batch", { vertices: "v", materials: "m", colors: "c", indices: "i" }]]);
  state.ibl = { refl: "refl", diffuse: "diffuse", brdf: "brdf" };
  state.programs = {
    pixel: { program: "pixel" },
    material: { program: "material" },
    color: { program: "color" },
    transparent: { program: "transparent" },
  };
  return { engine, deleted, order };
}

describe("WebGLEngine.releaseFrameResources", () => {
  it("clears every enabled attribute array before deleting a buffer", () => {
    // Deleting a buffer unbinds it from the arrays still enabled, and this context belongs
    // to the page rather than to the frame: one left enabled with nothing bound gets the
    // next frame's drawElements refused. That is what a gallery's second image hit.
    const { engine, order } = webglEngineWithFrameState();
    engine.releaseFrameResources();
    expect(order.filter((c) => c.startsWith("disable:")).length).toBe(MAX_ATTRIBS);
    expect(order.lastIndexOf(`disable:${MAX_ATTRIBS - 1}`))
      .toBeLessThan(order.findIndex((c) => c.startsWith("delete")));
  });

  it("releases this frame's buffers and IBL maps", () => {
    const { engine, deleted } = webglEngineWithFrameState();
    engine.releaseFrameResources();
    expect(deleted.sort()).toEqual(
      ["buffer:c", "buffer:i", "buffer:m", "buffer:v",
       "texture:brdf", "texture:diffuse", "texture:refl"].sort(),
    );
  });

  it("leaves the programs the page shares alone", () => {
    const { engine, deleted } = webglEngineWithFrameState();
    engine.releaseFrameResources();
    expect(deleted.filter((d) => d.startsWith("program:"))).toEqual([]);
  });

  it("does delete them, since dispose() takes the whole engine apart", () => {
    const { engine, deleted } = webglEngineWithFrameState();
    engine.dispose();
    expect(deleted.filter((d) => d.startsWith("program:")).sort()).toEqual(
      ["program:color", "program:material", "program:pixel", "program:transparent"],
    );
  });
});

describe("WebGPUEngine.releaseFrameResources", () => {
  /** A fell-back engine's buffers live in its WebGL delegate, whose programs belong
   *  to the page -- so the delegate is released, not disposed. */
  it("releases a delegate rather than disposing it", () => {
    const calls: string[] = [];
    const engine = new WebGPUEngine();
    (engine as unknown as Record<string, unknown>).delegate = {
      releaseFrameResources: () => void calls.push("released"),
      dispose: () => void calls.push("disposed"),
    };
    engine.releaseFrameResources();
    expect(calls).toEqual(["released"]);
  });
});
