
// AsyGL -- unit test for the WebGL engine's index typed-array builder
//
// The batch's index array element type is chosen by the engine's `indexType`
// capability (uint16 on WebGL1 without OES_element_index_uint / in WebGL2;
// uint32 when the extension is present). buildIndexArray is the single place
// that makes that choice, so we pin it here. (This lives under tests/, run by
// the node project; importing it pulls in no GL, context, or shader source.)

import { describe, it, expect } from "vitest";
import { buildIndexArray } from "../../src/engine/webgl/draw";

describe("buildIndexArray (indexType capability)", () => {
  it("produces a Uint32Array for indexType 'uint32'", () => {
    const arr = buildIndexArray([0, 1, 2, 65535, 65536], "uint32");
    expect(arr).toBeInstanceOf(Uint32Array);
    expect(Array.from(arr)).toEqual([0, 1, 2, 65535, 65536]);
  });

  it("produces a Uint16Array for indexType 'uint16'", () => {
    const arr = buildIndexArray([0, 1, 2, 3], "uint16");
    expect(arr).toBeInstanceOf(Uint16Array);
    expect(Array.from(arr)).toEqual([0, 1, 2, 3]);
  });

  it("the element type tracks the capability, not the data", () => {
    expect(buildIndexArray([0, 1], "uint16")).toBeInstanceOf(Uint16Array);
    expect(buildIndexArray([0, 1], "uint32")).toBeInstanceOf(Uint32Array);
  });
});

