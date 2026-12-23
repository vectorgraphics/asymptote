// Ambient declaration for WGSL shader sources, mirroring the '*.glsl'
// declaration in glsl.d.ts. Shader files are imported as raw text (esbuild
// --loader:.wgsl=text; vitest shader-loader plugin), so the default export
// is the shader source string.
declare module "*.wgsl" {
  const source: string;
  export default source;
}
