
// AsyGL -- shared types and configuration

export interface AsyRenderingCanvas {
  canvasWidth: number;
  canvasHeight: number;
  absolute: boolean;

  minBound: number[];
  maxBound: number[];

  orthographic: boolean;
  angleOfView: number;
  initialZoom: number;

  viewportShift: number[];
  viewportMargin: number[];

  background: number[];

  zoomFactor: number;
  zoomPinchFactor: number;
  zoomPinchCap: number;
  zoomStep: number;

  shiftHoldDistance: number;
  shiftWaitTime: number;
  vibrateTime: number;

  ibl: boolean;
  /** Ignored. The engine asks for WebGL2 when a scene needs it -- IBL, whose maps are
   *  textures -- and WebGL1 otherwise, so a page naming a version cannot get one it did
   *  not earn. Kept because the frozen `document.asy` names it. */
  webgl2: boolean;
  /** Nothing in the scene has to be composited per pixel, as emitted by Asymptote.
   *  Absent on a page written before the flag existed, which is the same as false. */
  opaque: boolean;
  autoplay: boolean;

  imageURL: string;
  image: string;

  // Transformation matrix T[4][4] that maps back to user
  // coordinates, with T[i][j] stored as element 4*i+j.
  Transform: number[];

  Centers: any[]; // Array of billboard centers

  // Initial values:
  canvasWidth0: number;
  canvasHeight0: number;
  zoom0: number;

  embedded: boolean;
  canvas: HTMLCanvasElement | null;
}

const asyRenderingCanvas: AsyRenderingCanvas = {
  canvasWidth: 0,
  canvasHeight: 0,
  absolute: false, // true: absolute size; false: scale to canvas

  minBound: [0, 0, 0], // Component-wise minimum bounding box corner
  maxBound: [0, 0, 0], // Component-wise maximum bounding box corner

  orthographic: false, // true: orthographic; false: perspective
  angleOfView: 0, // Field of view angle
  initialZoom: 0, // Initial zoom

  viewportShift: [0, 0], // Viewport shift (for perspective projection)
  viewportMargin: [0, 0], // Margin around viewport

  background: [], // Background color

  zoomFactor: 0, // Zoom base factor
  zoomPinchFactor: 0, // Zoom pinch factor
  zoomPinchCap: 0, // Zoom pinch limit
  zoomStep: 0, // Zoom power step

  shiftHoldDistance: 0, // Shift-mode maximum hold distance (pixels)
  shiftWaitTime: 0, // Shift-mode hold time (milliseconds)
  vibrateTime: 0, // Shift-mode vibrate time (milliseconds)

  ibl: false,
  webgl2: false,
  opaque: false,
  autoplay: true,

  imageURL: "",
  image: "",

  Transform: [],

  Centers: [], // Array of billboard centers

  // Initial values:
  canvasWidth0: 0,
  canvasHeight0: 0,
  zoom0: 0,

  embedded: false, // Is image embedded within another window?
  canvas: null // Rendering canvas
};
if (typeof document !== "undefined") {
  (document as any).asy = asyRenderingCanvas;
}
export const W = asyRenderingCanvas;

