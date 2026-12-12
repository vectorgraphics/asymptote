
import { defineConfig, Plugin } from 'vitest/config';

// Simple plugin to load shader source files as raw text, mirroring the
// esbuild --loader:.glsl=text / --loader:.wgsl=text flags used by the build
// (build-scripts/build-asygl). One plugin covers both extensions so the test
// and bundle loaders cannot drift apart.
const SHADER_EXTENSIONS = ['.glsl', '.wgsl'];

function shaderLoader(): Plugin {
  return {
    name: 'shader-loader',
    enforce: 'pre',
    load(id) {
      if (SHADER_EXTENSIONS.some((ext) => id.endsWith(ext))) {
        const fs = require('fs');
        return { code: `export default ${JSON.stringify(fs.readFileSync(id, 'utf-8'))}` };
      }
    },
  };
}

export default defineConfig({
  plugins: [shaderLoader()],
  test: {
    projects: [
      {
        test: {
          name: 'node',
          environment: 'node',
          include: ['tests/**/*.test.ts', 'src/core/__tests__/**/*.test.ts'],
          exclude: ['tests/contract/**', 'tests/golden/**', 'node_modules/**'],
          passWithNoTests: true,
        },
      },
      {
        test: {
          name: 'contract',
          environment: 'jsdom',
          include: ['tests/contract/**/*.test.ts'],
          exclude: ['node_modules/**'],
        },
      },
    ],
  },
});

