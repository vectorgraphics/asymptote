#!/usr/bin/env bash
#
# Generate the HTML fixtures used by the Playwright golden tests from the
# canonical .asy sources in tests/fixtures/.
#
# The generated HTML references the locally-built base/webgl/asygl.js by a
# RELATIVE path -- not an inlined copy and not the CDN -- so the golden tests
# always render with the *current* renderer build (and work offline). Regenerate
# the HTML whenever the C++ scene emitter changes, then re-capture baselines:
#
#   npm run test:golden -- --update-snapshots
#
# If the `asy` binary is not built, this exits 0 and tells you to commit the
# generated HTML by hand: CI runs the golden tests against the committed HTML
# and does not require the C++ build.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"   # webgl/tests
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"                  # repo root
FIX_SRC="$SCRIPT_DIR/fixtures"
FIX_OUT="$SCRIPT_DIR/golden/fixtures"

# Path from a generated HTML (webgl/tests/golden/fixtures/<name>.html) back to
# the renderer build (base/webgl/asygl.js): four levels up, then into base.
ASYGL_REL="../../../../base/webgl/asygl.js"

ASY="$REPO_ROOT/asy"
if [ ! -x "$ASY" ]; then
  echo "asy binary not found at '$ASY'." >&2
  echo "Build Asymptote first, or hand-write the HTML fixtures under" >&2
  echo "'$FIX_OUT' and commit them." >&2
  exit 0
fi

mkdir -p "$FIX_OUT"
shopt -s nullglob
for asy in "$FIX_SRC"/*.asy; do
  name="$(basename "$asy" .asy)"
  out="$FIX_OUT/$name"
  echo "Generating $name.html"
  # -absolute: render the canvas at its exact buffer size (not stretched to the
  # window) so the golden is a fixed, viewport-independent size.
  "$ASY" -f html -absolute -o "$out" "$asy"
  # Point the <script> tag at the local build instead of the CDN so the golden
  # tests render with the current asygl.js. The online HTML emits:
  #   <script
  #   src="https://.../asygl-1.03.js">
  sed -i -E 's#(src=")https://[^"]*asygl[^"]*\.js(")#\1'"$ASYGL_REL"'\2#' "$out.html"
done
echo "Done. Fixtures written to $FIX_OUT"
