#!/usr/bin/env bash
#
# Generate a browser preview for eyeballing the WebGPU engine against WebGL.
#
# Two things this deliberately avoids, both learned the hard way:
#
#   1. No iframes. `webGLStart()` sets `W.embedded = window.top.document !=
#      document`, so any iframe flips the renderer into embedded mode (engine
#      owns an offscreen canvas, composited through 2D drawImage) -- which
#      renders blank here. Each preview must be a top-level page. index.html is
#      therefore a list of links, not a grid of frames.
#
#   2. No headless pixel assertions for WebGPU. Headless Chromium +
#      SwiftShader does not composite WebGPU output into a screenshot at all
#      (verified: even a hand-written "clear to red, draw one triangle" page
#      screenshots as fully transparent). So this preview exists to be looked at
#      in a real browser, not to be diffed in CI.
#
# Usage: tools/make-preview.sh
# Output: webgl/preview/index.html plus one standalone file per fixture/engine.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"   # webgl/tools
WEBGL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"                       # webgl
FIXTURES="$WEBGL_DIR/tests/golden/fixtures"
OUT="$WEBGL_DIR/preview"

# The fixtures live at webgl/tests/golden/fixtures/ and reference the build as
# ../../../../base/webgl/asygl.js. This preview lives one level shallower
# (webgl/preview/), so the same target is two levels up.
ASYGL_REL="../../base/webgl/asygl.js"

if [ ! -f "$WEBGL_DIR/../base/webgl/asygl.js" ]; then
  echo "build missing: run 'npm run build --prefix webgl' first." >&2
  exit 1
fi

mkdir -p "$OUT"

# Rewrite the build path and inject the engine opt-in immediately before the
# first `document.asy.` assignment. The injection has to land *inside* the
# existing <script> block and *after* asygl.js has run, because asygl.js is what
# creates `document.asy`; the choice itself is read later, by createRenderer()
# inside webGLStart().
render() {
  local src="$1" engine="$2" dest="$3"
  awk -v rel="$ASYGL_REL" -v engine="$engine" '
    !injected && /^document\.asy\./ {
      print "document.asy.engine=\x27" engine "\x27;"
      injected = 1
    }
    # Presentation, injected before the closing tags so the page is legible on
    # its own: a label naming the engine, and the canvas scaled 2x (the golden
    # fixtures are small, fixed-size buffers).
    !styled && /<\/head>/ {
      print "<style>"
      print "body{margin:0;background:#202124;font:13px/1.4 system-ui,sans-serif;color:#e8eaed}"
      print "#eng{padding:10px 12px;font-weight:600}"
      print "#eng small{font-weight:400;color:#9aa0a6}"
      print "canvas{display:block;margin:0 12px 12px;background:#fff}"
      print "</style>"
      styled = 1
    }
    !labelled && /<\/body>/ {
      print "<script>"
      print "addEventListener(\"load\",function(){"
      print "  var c=document.getElementById(\"Asymptote\");if(!c)return;"
      print "  c.style.width=(c.width*2)+\"px\";c.style.height=(c.height*2)+\"px\";"
      print "  var d=document.createElement(\"div\");d.id=\"eng\";"
      print "  d.innerHTML=\"ENGINE: \"+document.asy.engine+"
      print "    \" <small>(top-level page; iframes render blank)</small>\";"
      print "  document.body.insertBefore(d,c);});"
      print "</script>"
      labelled = 1
    }
    { gsub(/src="[^"]*asygl[^"]*\.js"/, "src=\"" rel "\""); print }
  ' "$src" > "$dest"
}

names=""
for html in "$FIXTURES"/*.html; do
  name="$(basename "$html" .html)"
  names="$names $name"
  for engine in webgl webgpu; do
    render "$html" "$engine" "$OUT/$name-$engine.html"
  done
done

# Index: plain links, each opening a top-level page in its own tab.
{
  echo '<!doctype html><meta charset="utf-8">'
  echo '<title>AsyGL engine preview -- WebGL vs WebGPU</title>'
  echo '<style>'
  echo 'body{font:14px/1.5 system-ui,sans-serif;margin:20px;background:#202124;color:#e8eaed}'
  echo 'h1{font-size:18px;margin:0 0 6px}p{color:#9aa0a6;max-width:78ch}'
  echo 'table{border-collapse:collapse;margin-top:14px}'
  echo 'td,th{padding:7px 14px;border:1px solid #3c4043;text-align:left}'
  echo 'th{background:#2a2b2e}a{color:#8ab4f8}'
  echo '</style>'
  echo '<h1>AsyGL engine preview</h1>'
  echo '<p>Each row is one fixture. Both columns load the same locally-built'
  echo '<code>base/webgl/asygl.js</code>; only <code>document.asy.engine</code>'
  echo 'differ. <b>Open the links in separate tabs</b> -- these pages must be'
  echo 'top-level, because an iframe sets <code>W.embedded</code> and the'
  echo 'renderer then composites through an offscreen canvas, which renders'
  echo 'blank here.</p>'
  echo '<p>WebGPU also needs a secure context, so open over <code>file://</code>'
  echo 'or a local server.</p>'
  echo '<table><tr><th>fixture</th><th>WebGL</th><th>WebGPU</th></tr>'
  for name in $names; do
    echo "<tr><td>$name</td>"
    echo "<td><a href=\"$name-webgl.html\" target=\"_blank\">$name-webgl.html</a></td>"
    echo "<td><a href=\"$name-webgpu.html\" target=\"_blank\">$name-webgpu.html</a></td>"
    echo '</tr>'
  done
  echo '</table>'
} > "$OUT/index.html"

echo "Wrote $OUT/index.html"
for name in $names; do echo "  $name"; done
echo
echo "Open in a real browser (top-level pages, not iframes):"
echo "  $OUT/index.html"
