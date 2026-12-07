
// AsyGL -- boundary test (Invariant 4, enforced)
//
// Walks webgl/src/{core,dom} and asserts the engine-agnostic layers contain no
// WebGL/WebGL2 or GLSL: they must not import a concrete engine (engine/webgl)
// and must not reference any WebGL identifier. A concrete engine (WebGL today,
// WebGPU later) is a drop-in precisely because core/dom depend only on the
// Renderer interface in engine/renderer.ts, never on a backend.
//
// `engine/**` is exempt by construction: only the two directories must be
// clean. The engine/renderer.ts factory is the one place allowed to know the
// concrete engines (Task 1) -- it is under engine/, not core/dom.

import { describe, it, expect } from "vitest";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
// webgl/tests/arch -> webgl/src is two levels up from here.
const srcRoot = path.resolve(here, "../../src");

// Recursively collect .ts files under a directory.
function collectFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = path.join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) out.push(...collectFiles(full));
    else if (name.endsWith(".ts")) out.push(full);
  }
  return out;
}

// Strip /* */ block comments and // line comments (and string literals) so a
// prose mention of "engine/webgl" or "gl." in a comment does not false-positive.
// The removals are intentionally conservative: we only need to avoid flagging
// comments/strings, and every real violation lives in code.
function stripCommentsAndStrings(code: string): string {
  return code
    .replace(/\/\*[\s\S]*?\*\//g, " ") // block comments
    .replace(/\/\/[^\n]*/g, " ") // line comments
    .replace(/'(?:[^'\\]|\\.)*'/g, " '' ") // single-quoted strings
    .replace(/"(?:[^"\\]|\\.)*"/g, ' "" ') // double-quoted strings
    .replace(/`(?:[^`\\]|\\.)*`/g, " `` "); // template literals
}

// A file "imports a concrete engine" if an import/require specifier resolves to
// engine/webgl (or a relative path into it).
function importsConcreteEngine(code: string): string | null {
  const re = /(?:import|export)[^;]*?from\s*['"]([^'"]*)['"]|require\(\s*['"]([^'"]*)['"]\s*\)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(code)) !== null) {
    const spec = m[1] ?? m[2];
    if (spec && /(^|\/)engine\/webgl(\/|$)/.test(spec)) return spec;
  }
  return null;
}

// WebGL identifiers that must not appear in core/dom code. Anchored on the
// context variable `gl.` and the WebGL API entry points (the README's warning
// about false positives: we do not flag bare words like "angle" or "global").
const WEBGL_IDENTIFIERS: Array<[string, RegExp]> = [
  ["gl. (context access)", /\bgl\./],
  ["createShader", /\bcreateShader\b/],
  ["createProgram", /\bcreateProgram\b/],
  ["createBuffer", /\bcreateBuffer\b/],
  ['getContext("webgl" / getContext(\'webgl\')', /getContext\(\s*['"]webgl/],
  ["SHADER_SOURCE", /\bSHADER_SOURCE\b/],
  ["vertexAttribPointer", /\bvertexAttribPointer\b/],
  ["drawElements", /\bdrawElements\b/],
  ["useProgram", /\buseProgram\b/],
  ["bindBuffer", /\bbindBuffer\b/],
  ["texImage2D", /\btexImage2D\b/],
  [".glsl import", /\.glsl['"]/],
];

function violations(code: string): string[] {
  const v: string[] = [];
  const engine = importsConcreteEngine(code);
  if (engine) v.push(`imports concrete engine: ${engine}`);
  for (const [label, re] of WEBGL_IDENTIFIERS) {
    if (re.test(code)) v.push(`references WebGL identifier: ${label}`);
  }
  return v;
}

describe("Invariant 4: core/ and dom/ are engine-agnostic (no WebGL/GLSL)", () => {
  for (const layer of ["core", "dom"]) {
    const dir = path.join(srcRoot, layer);
    const files = collectFiles(dir);

    it(`${layer}/ has source files to check (guard against a silent empty walk)`, () => {
      expect(files.length).toBeGreaterThan(0);
    });

    it(`${layer}/ imports no concrete engine (engine/webgl)`, () => {
      const bad: string[] = [];
      for (const f of files) {
        const spec = importsConcreteEngine(stripCommentsAndStrings(readFileSync(f, "utf-8")));
        if (spec) bad.push(`${path.relative(srcRoot, f)} -> ${spec}`);
      }
      expect(bad, "files importing a concrete engine:\n" + bad.join("\n")).toEqual([]);
    });

    it(`${layer}/ references no WebGL identifier or .glsl`, () => {
      const bad: string[] = [];
      for (const f of files) {
        const found = violations(stripCommentsAndStrings(readFileSync(f, "utf-8")));
        if (found.length) bad.push(`${path.relative(srcRoot, f)}: ${found.join("; ")}`);
      }
      expect(bad, "files referencing WebGL:\n" + bad.join("\n")).toEqual([]);
    });
  }
});

