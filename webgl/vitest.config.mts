
import { defineConfig, Plugin } from 'vitest/config';

// Simple plugin to load .glsl files as raw text (matching esbuild's
// --loader:.glsl=text behavior).
function glslLoader(): Plugin {
  return {
    name: 'glsl-loader',
    enforce: 'pre',
    load(id) {
      if (id.endsWith('.glsl')) {
        const fs = require('fs');
        return { code: `export default ${JSON.stringify(fs.readFileSync(id, 'utf-8'))}` };
      }
    },
  };
}

export default defineConfig({
  plugins: [glslLoader()],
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

