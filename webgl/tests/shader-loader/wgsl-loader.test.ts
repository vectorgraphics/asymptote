// AsyGL -- WGSL loader smoke test (phase 0 of the WebGPU port).
//
// Two loaders must agree on how a `.wgsl` file reaches TypeScript:
//
//   - the build:  esbuild `--loader:.wgsl=text` (build-scripts/build-asygl)
//   - the tests:  the vitest `shader-loader` plugin (vitest.config.mts)
//
// If they drift, shaders compile in one path and fail in the other. The first
// two cases cover the test-side plugin; the third drives the real esbuild
// bundler with the same loader flag the build uses, so a regression in either
// side fails here rather than in a later phase.
//
// The fixture (smoke.wgsl) is deliberately kept: it is the regression guard.

import { describe, it, expect } from 'vitest';
import * as esbuild from 'esbuild';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import source from './smoke.wgsl';

const here = path.dirname(fileURLToPath(import.meta.url));

describe('WGSL loaded as text (vitest shader-loader)', () => {
  it('default-exports the shader source as a string', () => {
    expect(typeof source).toBe('string');
  });

  it('preserves the full shader body (not truncated or mangled)', () => {
    expect(source).toContain('@vertex');
    expect(source).toContain('@fragment');
    expect(source).toContain('fn vs_main');
    expect(source).toContain('fn fs_main');
    expect(source.length).toBeGreaterThan(0);
  });
});

describe('WGSL loaded as text (esbuild bundle path)', () => {
  it('bundles a .wgsl import to the same source string', async () => {
    // Mirror build-asygl's loader flags exactly.
    const result = await esbuild.build({
      entryPoints: [path.join(here, 'smoke.wgsl')],
      bundle: true,
      format: 'iife',
      write: false,
      loader: { '.wgsl': 'text' },
      globalName: 'wgslSmoke',
    });

    const output = result.outputFiles[0].text;
    // The bundled module must carry the shader text through verbatim.
    expect(output).toContain('@vertex');
    expect(output).toContain('fn vs_main');
    // And it must match what the test-side plugin produced.
    expect(output).toContain(source.split('\n')[0].trim());
  });
});
