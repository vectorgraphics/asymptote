// Regression fixture for the WGSL-as-text loaders.
//
// Imported by wgsl-loader.test.ts to prove that both the esbuild
// (--loader:.wgsl=text) and vitest (shader-loader) paths hand shader source
// to TypeScript as a string. Keep this file: deleting it silently disables the
// only guard against the WGSL loaders regressing.

struct VertexOut {
  @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(@location(0) position: vec4<f32>) -> VertexOut {
  var out: VertexOut;
  out.color = vec4<f32>(1.0, 0.0, 0.0, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  return in.color;
}
