import { defineConfig } from 'vitest/config';

// Vitest drives the DOM-free unit tests (default `node` environment) and the
// C++<->JS contract smoke test (which must load the built IIFE inside a real
// DOM, so it runs under `jsdom`). The Playwright golden specs in
// tests/golden are *not* vitest tests; they are run separately via
// `npm run test:golden` (see playwright.config.ts).
export default defineConfig({
  test: {
    projects: [
      {
        test: {
          name: 'node',
          environment: 'node',
          include: ['tests/**/*.test.ts'],
          // Contract tests are their own project; golden specs belong to
          // Playwright.
          exclude: ['tests/contract/**', 'tests/golden/**', 'node_modules/**'],
          // No unit tests yet: don't fail the suite when this project is empty.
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
