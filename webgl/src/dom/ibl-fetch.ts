
// AsyGL -- IBL texture network fetch + EXR decode (no GL calls)
//
// Does the network fetch and decodes the .exr images (via the page's tinyexr
// `Module`) to raw float pixels (TexData). The ENGINE (engine/webgl/ibl.ts)
// builds the GPU textures from the decoded data.

import type { TexData } from "../engine/renderer";

declare var Module: any;

export async function getReq(req) {
  return (await fetch(req)).arrayBuffer();
}

// Keep the RGB channels of the decoded RGBA pixels (3 floats per pixel).
function rgb(image) {
  return image.getBytes().filter((element, index) => {
    return index % 4 != 3;
  });
}

/** Decode a fetched .exr image buffer to raw float pixels. */
export function decodeEXR(obj): TexData {
  let img = new Module.EXRLoader(obj);
  return {
    width: img.width(),
    height: img.height(),
    data: new Float32Array(rgb(img)),
  };
}
