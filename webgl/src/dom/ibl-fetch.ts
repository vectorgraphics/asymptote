
// AsyGL -- IBL texture network fetch + EXR decode (no GL calls)

declare var Module: any;

export async function getReq(req) {
  return (await fetch(req)).arrayBuffer();
}

export function rgb(image) {
  return image.getBytes().filter((element, index) => {
    return index % 4 != 3;
  });
}

