// WebGPU type definitions (@webgpu/types).
//
// `tsconfig.json` restricts `typeRoots` to `src/types`, which suppresses
// TypeScript's automatic inclusion of `node_modules/@types`. A triple-slash
// reference is therefore required to pull in the WebGPU globals (`WebGPU`,
// `GPUDevice`, `GPUAdapter`, ...) that `engine/webgpu/` is written against.
//
// `skipLibCheck` is already enabled, so the package's own declarations are not
// re-checked here.
/// <reference types="@webgpu/types" />
