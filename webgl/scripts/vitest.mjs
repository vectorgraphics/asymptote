// Run vitest with a user data directory this user can publish its API token to.
//
// Vitest publishes an API token under the platform's user data directory and falls back
// to `node_modules/.vitest`. A home directory shared between users leaves neither usable
// -- the second is inside that tree, after all -- because the token file is there, belongs
// to someone else, and every call on it is refused. Vitest then will not start at all.
//
// So: if vitest can read a token where it looks, leave it alone; otherwise point it at a
// directory of this user's own. Nothing here writes, which matters -- a directory another
// user owns passes an access check and still refuses the write, so probing one by writing
// to it is how this script would fail in the very case it exists for.

import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";

/** The file vitest publishes there, named as it names it. */
const TOKEN_FILE = ".vitest-secret-token";

/** Where vitest looks on Unix: its own convention, env-paths v4. */
function userDataDir() {
  return process.env.XDG_DATA_HOME || join(homedir(), ".local/share");
}

function tokenReadable(dir) {
  try {
    readFileSync(join(dir, TOKEN_FILE), "utf8");
    return true;
  } catch {
    return false;
  }
}

// Per user rather than per machine: one fixed name under the temp dir belongs to whoever
// reached it first, which is the clash this avoids rather than causes. Everywhere else the
// token directory is per-user by construction, so there is nothing here to fix and vitest
// runs as it always has.
if (process.platform === "linux" && !tokenReadable(join(userDataDir(), "vitest"))) {
  process.env.XDG_DATA_HOME = join(tmpdir(), `vitest-${process.getuid()}`);
}

/** The CLI vitest's own manifest points at, wherever the tree happens to put it. */
function vitestBin() {
  const manifest = createRequire(import.meta.url).resolve("vitest/package.json");
  const { bin } = JSON.parse(readFileSync(manifest, "utf8"));
  return join(dirname(manifest), typeof bin === "string" ? bin : bin.vitest);
}

const child = spawn(process.execPath, [vitestBin(), ...process.argv.slice(2)], {
  stdio: "inherit",
});
child.on("exit", (code, signal) => {
  process.exitCode = code ?? (signal ? 1 : 0);
});
