#!/usr/bin/env python3
"""Generate the Asymptote example gallery.

Scans a gallery directory and writes one self-contained index page per
directory, plus a root page linking them. Examples are identified by the stem
of their files, and every preview sits beside the source it belongs to:

    <stem>.tex/.asy    source (usually a symlink into examples/ or doc/)
    <stem>.svg         static vector preview
    <stem>.gif         animated preview, which plays inside an <img> by itself
    <stem>.mp4         a movie, which plays inline under its own controls
    <stem>.png         static raster preview
    <stem>.html        interactive WebGL/WebGPU page
    <stem>.pdf         a document, which a .png beside it stands in for

Interactive examples are embedded with <iframe>, which is what the generated
pages are designed for and the one embedding Safari handles reliably.
Interactivity is offered only when the .html actually exists.

Usage:
    asy-gallery.py [-o OUTDIR] [--exclude NAME]... GALLERYDIR
"""

from __future__ import annotations

import argparse
import html
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

INDEX_NAME = "index.html"

# What the directory menu calls the gallery's top level. `subdirectories()` lists a
# directory's children and so never returns the root, which would otherwise have no
# entry of its own to be reached by.
ROOT_LABEL = "SVG"


@dataclass
class Example:
    """One gallery item, resolved to whatever files actually exist.

    Paths are relative to the directory holding the example, so a page written
    into that directory can use them as hrefs directly.
    """

    stem: str
    source: Path | None = None              # <stem>.asy
    embed: tuple[str, Path] | None = None   # ("iframe"|"img", path) in the thumb
    video: Path | None = None               # a movie a <video> element plays inline
    link: Path | None = None                # what clicking the thumbnail opens
    poster: Path | None = None              # still shown until an iframe is asked for

    @property
    def displayable(self) -> bool:
        return (
            self.embed is not None
            or self.video is not None
            or self.link is not None
        )

    @property
    def is_interactive(self) -> bool:
        """True when the preview is a live viewport rather than a picture."""
        return self.embed is not None and self.embed[0] == "iframe"


def _resolve(directory: Path, stem: str) -> Example:
    """Build the Example for `stem` from whatever files exist."""
    ex = Example(stem=stem)

    def rel(*parts: str) -> Path:
        return Path(*parts)

    def exists(*parts: str) -> bool:
        return (directory.joinpath(*parts)).exists()

    # Two examples (inlinemovie, inlinemovie3) ship both a .tex and the .asy
    # extracted from it. There the .tex is the authored source and the .asy an
    # intermediate, so prefer it when both are present.
    for ext in (".tex", ".asy"):
        if exists(f"{stem}{ext}"):
            ex.source = rel(f"{stem}{ext}")
            break

    html_page = f"{stem}.html"
    if exists(html_page):
        # Interactive wins: the preview is a live viewport, not a picture.
        ex.embed = ("iframe", rel(html_page))
        ex.link = rel(html_page)
        # The still that stands in until the frame is asked for, rendered small and
        # beside its source rather than at full size.
        if exists(f"{stem}.png"):
            ex.poster = rel(f"{stem}.png")
    else:
        # A movie is the one preview a browser will play itself without a script or
        # an <iframe>, so it wins over any still. MPEG-1, which is what .mpg holds,
        # is not in that class and stays a download below.
        if exists(f"{stem}.mp4"):
            ex.video = rel(f"{stem}.mp4")
            if exists(f"{stem}.png"):
                ex.poster = rel(f"{stem}.png")
        else:
            # A GIF animates by itself inside an <img>, so it beats any still frame;
            # a vector render beats both.
            preview = next(
                (rel(f"{stem}{e}") for e in (".svg", ".gif", ".png") if exists(f"{stem}{e}")),
                None,
            )
            # A document or a movie no browser plays inline: what the card is about.
            media = next(
                (rel(f"{stem}{e}") for e in (".pdf", ".mpg") if exists(f"{stem}{e}")),
                None,
            )
            if preview is not None:
                ex.embed = ("img", preview)
                # A raster beside a document stands in for it, so the click opens the
                # document; a .svg or .gif is the example itself and opens directly.
                ex.link = media if preview.suffix == ".png" else preview
            elif media is not None:
                ex.link = media

    # A lone raster is an asset another example renders rather than an example:
    # orthocenter.asy pulls piicon.png in with graphic(), so the file has to sit
    # beside it for that render to work, but nothing was ever drawn *of* it.
    # Without a source, vector preview, interactive page, or document there is
    # no example here to show.
    if ex.source is None and not any(
        exists(f"{stem}{ext}") for ext in (".svg", ".html", ".pdf")
    ):
        return None

    return ex


def scan(directory: Path) -> list[Example]:
    """Every displayable example in `directory`, sorted by stem."""
    stems: set[str] = set()
    for pattern in ("*.asy", "*.svg", "*.png", "*.html", "*.pdf"):
        for path in directory.glob(pattern):
            if path.name.startswith(".") or path.name == INDEX_NAME:
                continue
            stems.add(path.stem)

    examples = (_resolve(directory, s) for s in stems)
    return sorted(
        (ex for ex in examples if ex is not None and ex.displayable),
        key=lambda e: e.stem.lower(),
    )


def subdirectories(root: Path) -> list[str]:
    """Paths of `root`'s subdirectories that hold examples, at any depth.

    Hidden directories are skipped, and one holding no example is not listed, so a
    directory of build artefacts -- `__pycache__`, say -- drops out on its own. A
    directory with no examples of its own but examples beneath it is still descended
    into, or its children would have no page to be reached from.
    """
    found: list[str] = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if scan(path):
            found.append(path.name)
        found += [f"{path.name}/{child}" for child in subdirectories(path)]
    return found


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------

STYLE = """\
:root {
  --bg: #fafafa; --text: #222; --primary: #2563eb; --border: #e5e7eb;
  --card: #fff; --muted: #6b7280; --radius: 6px;
  --gutter: clamp(1rem, 4vw, 5rem);
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text); line-height: 1.6;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
    "Helvetica Neue", Arial, sans-serif;
}
a { color: var(--primary); text-decoration: none; }
a:hover { text-decoration: underline; }
header {
  background: var(--card); border-bottom: 1px solid var(--border);
  padding: 0.75rem var(--gutter);
}
.logo { font-size: 1.25rem; font-weight: 700; color: var(--text); }
main { margin: 1rem auto; padding: 0 var(--gutter); }
.layout { display: grid; grid-template-columns: 200px 1fr; gap: 2rem; align-items: start; }
.sidebar { position: sticky; top: 1rem; max-height: calc(100vh - 2rem); overflow: auto; }
.sidebar h2 { font-size: 1rem; margin: 0 0 0.5rem; }
.dirlist { list-style: none; padding: 0; margin: 0; }
.dirlist a {
  display: block; padding: 0.2rem 0.5rem; border-radius: 4px;
  font-size: 0.9rem; white-space: nowrap;
}
.dirlist a:hover { background: #f3f4f6; text-decoration: none; }
.dirlist a.active { background: var(--primary); color: #fff; }
.count { color: var(--muted); font-size: 0.8rem; margin: 0; }
.nav { display: flex; gap: 0.75rem; margin: 0.5rem 0 1rem; }
h1 { text-align: center; margin: 0.5rem 0; font-size: 1.5rem; }

/* Two cards side by side on a phone. auto-fill counts tracks by their maximum,
   so this stays small enough for two to fit a 412px screen's ~380px. */
.gallery {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 150px));
  gap: 1rem; margin: 1.5rem 0; padding: 0; list-style: none;
}
.card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--radius); overflow: hidden; transition: box-shadow 0.15s;
}
.card:hover { box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08); }
/* Thumbnails are padded out to this ratio, so a preview fills the box without being
   stretched or cropped -- the padding takes the image's own background colour. */
.card-thumb {
  position: relative;
  display: flex; align-items: center; justify-content: center;
  aspect-ratio: 4 / 3; background: #fff;
  border-bottom: 1px solid var(--border);
}

/* Filling the box and letting object-fit centre the picture beats asking the flex
   container to centre it: Safari lays an image out from its top edge there, so an
   SVG shorter than the card sits high instead of middle. */
.thumb-img { width: 100%; height: 100%; object-fit: contain; }
.thumb-video { max-width: 100%; max-height: 100%; cursor: pointer; }
/* The browser's own control bar paints a scrim across the whole picture, which is
   heavy-handed on a thumbnail this small, so playback gets a plain button instead
   and the full-size page keeps the native controls. */
.playbtn {
  position: absolute; right: 6px; bottom: 6px;
  display: flex; align-items: center; justify-content: center;
  width: 26px; height: 26px; padding: 0; cursor: pointer;
  border: none; border-radius: 50%;
  background: rgba(0, 0, 0, .6); color: #fff; font-size: 10px; line-height: 1;
}
.playbtn:hover { background: rgba(0, 0, 0, .8); }
.card-thumb.playing .playbtn { display: none; }
/* Static previews pass clicks through to the surrounding link. */
a.card-thumb .thumb-img { pointer-events: none; }
/* A live preview is fetched on demand and laid over its poster. One whose page says
   it draws with WebGL is then left running, so moving away and back keeps the
   reader's camera; on WebKit the rest are released instead -- see
   ACTIVATE_JS. */
.card-thumb[data-src] { cursor: pointer; }
.card-thumb[data-src]:focus-visible { outline: 2px solid var(--primary); outline-offset: -2px; }
iframe.thumb-frame {
  position: absolute; inset: 0; width: 100%; height: 100%;
  border: none; opacity: 0; pointer-events: none; cursor: grab;
}
/* No backdrop: a frame cleared to an opaque colour composites opaque, so a painted one
   covers this still by itself. An unpainted one stays transparent and shows the poster,
   rather than a white card in front of it. */
.card-thumb.live iframe.thumb-frame {
  opacity: 1; pointer-events: auto;
}
iframe.thumb-frame:active { cursor: grabbing; }
.loading {
  position: absolute; bottom: 6px; left: 50%; transform: translateX(-50%);
  padding: .1rem .45rem; border-radius: 3px; pointer-events: none;
  background: rgba(0, 0, 0, .65); color: #fff; font-size: .7rem;
}
.card-body { display: flex; align-items: baseline; gap: 0.5rem; padding: 0.6rem 0.75rem; }
.card-title { flex: 1; min-width: 0; font-size: 0.9rem; overflow-wrap: anywhere; }
.card-links { display: flex; align-items: center; gap: 0.5rem; white-space: nowrap; }
.icon { display: inline-flex; vertical-align: -0.2em; }
.icon svg { width: 14px; height: 14px; fill: none; stroke: currentColor; stroke-width: 1.6; }
.empty { color: var(--muted); font-style: italic; }
@media (max-width: 700px) {
  .layout { grid-template-columns: 1fr; gap: 1rem; }
  .sidebar { position: static; max-height: none; }
}
"""

# Four corner brackets: a dependency-free stand-in for an "expand" glyph.
EXPAND_ICON = (
    '<svg viewBox="0 0 16 16" aria-hidden="true">'
    '<path d="M6 2H2v4M10 2h4v4M6 14H2v-4M10 14h4v-4"/></svg>'
)

# Fetch a preview once the reader asks for it: its URL stays in data-src until
# then, so an untouched thumbnail costs nothing. A frame whose page says it draws
# with WebGL is left running, so moving away and back keeps the reader's camera.
# Every other live frame goes when another card is asked for instead -- see
# release() -- because a transparent one holds a canvas-sized capture attachment
# while its document lives, and which of them those are is only known once the
# page has loaded. Only WebKit releases them, where several at once have cost
# the reader a reload -- and every iOS browser renders through it.
ACTIVATE_JS = """
(function () {
  // asygl binds its shortcuts -- m, x/y/z, +/- -- to the frame's own document, which
  // hears them only while that document holds focus. A live frame is a viewport like
  // any other, so hand it the keyboard; where focusing is refused across origins the
  // reader clicks the frame to focus it instead.
  function focusFrame(frame) {
    try {
      frame.contentWindow.focus();
    } catch (e) {
      // Nothing to do: the frame stays mouse-only.
    }
  }

  // Give up a frame's document, and with it every attachment that document
  // allocated. Dropping src navigates the frame to about:blank, which unloads its
  // document -- measured in Chromium 160: the frame's own pagehide fires and its
  // picture is gone, as it does for an explicit navigation to about:blank. The
  // element stays put, so asking for the card again fetches it.
  function release(box) {
    var frame = box.querySelector("iframe");
    if (!frame) return;
    frame.removeAttribute("src");
    box.classList.remove("live");
    var note = box.querySelector(".loading");
    if (note) note.hidden = true;
  }

  // Does this frame's own page say that nothing in it needs compositing? That is the
  // flag asyGL routes an embedded scene on, and a scene drawn with WebGL costs no
  // attachment worth freeing. A document that cannot be read -- cross-origin, or not
  // loaded yet -- answers no, and so counts as the one worth freeing.
  function drawsWithWebGL(box) {
    try {
      var frame = box.querySelector("iframe");
      var doc = frame && frame.contentDocument;
      return !!(doc && doc.asy && doc.asy.opaque === true);
    } catch (e) {
      return false;
    }
  }

  // WebKit is what runs out of memory: several transparent frames at once have
  // been reported to leave the gallery needing a manual reload, and iOS Chrome
  // to crash. Apple requires every App Store browser to render through it, so
  // one test for that engine settles iOS; Blink is ruled out by the Chrome it
  // also names, and keeps its frames and the camera each of them holds.
  var agent = navigator.userAgent;
  var releasesFrames = /AppleWebKit/.test(agent) &&
      !/Chrome|Chromium/.test(agent);

  // Free every frame a new one would otherwise share its device with: all of them live
  // or on their way in, except those their own page says draw with WebGL. This runs
  // before the fetch rather than after the load because a frame that binds to a device
  // whose creating document has since been discarded never draws -- measured in Chrome.
  function releaseOthers(box) {
    // A page the platform has refused a device to cannot hold an attachment at all: every
    // image on it draws with WebGL, which is cheap enough to keep. Releasing them anyway
    // would cost the reader a reload of every card for nothing -- and that is the common
    // case wherever Vulkan is off. `asyglRefusal` is asyGL's own record of the refusal,
    // kept on this document so a frame arriving later need not await a dead promise. It
    // lives on the document and not on the window, which is where asyGL writes it.
    if (document.asyglRefusal) return;
    var cards = document.querySelectorAll(".card-thumb[data-src]");
    for (var i = 0; i < cards.length; i++) {
      if (cards[i] === box) continue;
      var frame = cards[i].querySelector("iframe");
      // Live and mid-fetch alike: one on its way in shares the device too.
      if (!frame || !frame.getAttribute("src")) continue;
      if (drawsWithWebGL(cards[i])) continue;
      release(cards[i]);
    }
  }

  function activate(box) {
    if (box.classList.contains("live")) return;
    var frame = box.querySelector("iframe");
    // Already carrying its URL means loading or loaded; either way, leave it be.
    if (!frame || frame.getAttribute("src")) return;
    if (releasesFrames) releaseOthers(box);
    frame.src = box.dataset.src;
    var note = box.querySelector(".loading");
    if (note) note.hidden = false;
    frame.addEventListener("load", function () {
      // Released mid-fetch, a frame lands on about:blank, whose load is not this
      // card's picture: marking it live would lay an empty frame over its still.
      if (frame.getAttribute("src") !== box.dataset.src) return;
      box.classList.add("live");
      focusFrame(frame);
      if (note) note.hidden = true;
    }, { once: true });
  }

  var boxes = document.querySelectorAll(".card-thumb[data-src]");
  for (var i = 0; i < boxes.length; i++) {
    var box = boxes[i];
    box.addEventListener("mouseenter", function () { activate(this); });
    box.addEventListener("focusin", function () { activate(this); });
    box.addEventListener("click", function () { activate(this); });
    box.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activate(this);
      }
    });
  }

  // A movie is started by its own button, so the thumbnail never carries the
  // browser's control bar or the scrim painted across the picture with it.
  var movies = document.querySelectorAll(".card-thumb video");
  for (var m = 0; m < movies.length; m++) {
    (function (video) {
      var box = video.parentNode;
      var button = box.querySelector(".playbtn");
      function toggle() {
        if (video.paused) {
          video.play();
          box.classList.add("playing");
        } else {
          video.pause();
          box.classList.remove("playing");
        }
      }
      if (button) button.addEventListener("click", toggle);
      video.addEventListener("click", toggle);
      video.addEventListener("ended", function () {
        box.classList.remove("playing");
      });
    })(movies[m]);
  }

  // The expand box on a movie asks for the movie itself full screen, and only this
  // document can grant it: requestFullscreen() needs its gesture here, so opening the
  // file in a tab would lose it. Without scripting, the link opens the file as before.
  var expands = document.querySelectorAll(".card-links a");
  for (var x = 0; x < expands.length; x++) {
    (function (link) {
      var card = link.closest(".card");
      var video = card && card.querySelector("video.thumb-video");
      // Every other kind of card still opens its file full size, untouched.
      if (!video) return;
      var box = video.closest(".card-thumb");
      link.addEventListener("click", function (event) {
        event.preventDefault();
        video.controls = true;  // pausing and seeking belong in full screen
        if (video.requestFullscreen) {
          var req = video.requestFullscreen();
          if (req && req.catch) req.catch(function () {});
        } else if (video.webkitRequestFullscreen) {
          video.webkitRequestFullscreen();
        } else if (video.webkitEnterFullscreen) {
          video.webkitEnterFullscreen();
        }
        var playing = video.play();
        if (playing && playing.catch) playing.catch(function () {});
        if (box) box.classList.add("playing");
      });
      document.addEventListener("fullscreenchange", function () {
        var full = document.fullscreenElement || video.webkitFullscreenElement;
        if (full) return;
        video.controls = false;  // the thumbnail goes back to being clean
        video.pause();
        if (box) box.classList.remove("playing");
      });
    })(expands[x]);
  }
})();
"""


def _url(path: Path) -> str:
    """Percent-encode a relative path for use in an href or src."""
    return quote(str(path))


def _link(href: Path, label: str, title: str, icon: bool = False) -> str:
    cls = ' class="icon"' if icon else ""
    # An icon-only link has no text content for a screen reader to announce, so
    # it carries the same words as an explicit accessible name.
    aria = f' aria-label="{html.escape(title, quote=True)}"' if icon else ""
    return (
        f'<a{cls} href="{_url(href)}" target="_blank" rel="noopener"'
        f'{aria} title="{html.escape(title, quote=True)}">{label}</a>'
    )


def _card(ex: Example) -> str:
    """One gallery card."""
    name = html.escape(ex.stem)

    if ex.is_interactive:
        _, page = ex.embed
        # A live viewport carries its geometry inline, so it is fetched only
        # when asked for -- on hover, keyboard focus or tap -- and laid over a
        # still. With scripting off there is the still and the full-size link.
        poster = (
            f'<img class="thumb-img" src="{_url(ex.poster)}" alt=""'
            ' loading="lazy">'
            if ex.poster
            else ""
        )
        thumb = (
            f'<div class="card-thumb" data-src="{_url(page)}" tabindex="0"'
            f' aria-label="Load the interactive preview for {name}">'
            f"{poster}"
            f'<iframe class="thumb-frame" title="{name}"'
            f' scrolling="no" tabindex="-1"></iframe>'
            '<span class="loading" hidden>loading</span></div>'
        )
    elif ex.video is not None:
        # A movie plays from its own button rather than the browser's control bar,
        # whose scrim would lie across the picture. Without scripting the poster and
        # the full-size link below are all there is, which is still the whole example.
        poster = (
            f' poster="{_url(ex.poster)}"' if ex.poster else ""
        )
        thumb = (
            f'<div class="card-thumb">'
            f'<video class="thumb-video" src="{_url(ex.video)}"'
            f' playsinline preload="none"{poster}'
            f' title="{name}">Your browser cannot play this movie; the file is'
            f' available to download.</video>'
            '<button type="button" class="playbtn" aria-label="Play '
            f'{name}"><span aria-hidden="true">&#9654;</span></button></div>'
        )
    elif ex.embed:
        _, path = ex.embed
        inner = (
            f'<img class="thumb-img" src="{_url(path)}" alt="{name}"'
            ' loading="lazy">'
        )
        if ex.link:
            thumb = (
                f'<a class="card-thumb" href="{_url(ex.link)}" target="_blank"'
                f' rel="noopener" title="{name}">{inner}</a>'
            )
        else:
            thumb = f'<div class="card-thumb">{inner}</div>'
    elif ex.link:
        # Listed but unpreviewed -- a document or movie whose still could not be made.
        return (
            '<li class="card"><div class="card-body"><span class="card-title">'
            + _link(ex.link, name, name)
            + "</span></div></li>"
        )
    else:  # pragma: no cover -- scan() filters these out
        return ""

    # The name is the link to the source, so an example needs no separate
    # control for it; only the live viewports get one of their own.
    title = (
        _link(ex.source, name, f"View {ex.stem} source")
        if ex.source
        else name
    )

    links = []
    if ex.is_interactive:
        _, page = ex.embed
        links.append(
            _link(page, EXPAND_ICON, f"Open {ex.stem} full size", icon=True)
        )
    elif ex.video is not None:
        # Full size is where the browser's own controls belong, scrim and all.
        links.append(
            _link(ex.video, EXPAND_ICON, f"Open {ex.stem} full size", icon=True)
        )
    links_html = f'<span class="card-links">{"".join(links)}</span>' if links else ""

    return (
        '<li class="card">' + thumb +
        '<div class="card-body"><span class="card-title">' + title + "</span>" +
        links_html + "</div></li>"
    )


def _root_prefix(current: str | None) -> str:
    """Path prefix reaching the gallery root from `current`'s own directory."""
    return "" if current is None else "../" * (current.count("/") + 1)


def _sidebar(dirs: list[str], current: str | None) -> str:
    """Directory navigation, correct relative to wherever the page lives."""
    # Going up is the nav bar's job; listing ".." here as well just says it twice.
    # A nested page needs one "../" per directory above it, not one per page.
    prefix = _root_prefix(current)
    items = []
    # The gallery's own directory is a page like any other, and the menu says so.
    here = ' class="active"' if current is None else ""
    items.append(f'<li><a href="{prefix}{INDEX_NAME}"{here}>{ROOT_LABEL}</a></li>')

    for name in dirs:
        active = ' class="active"' if name == current else ""
        items.append(
            f'<li><a href="{prefix}{_url(Path(name))}/{INDEX_NAME}"{active}>'
            f"{html.escape(name)}</a></li>"
        )
    return (
        '<nav class="sidebar"><h2>Directories</h2><ul class="dirlist">'
        + "".join(items) + "</ul></nav>"
    )


def render_page(
    title: str, examples: list[Example], dirs: list[str], current: str | None
) -> str:
    """A complete index page for one directory."""
    # The logo goes to the gallery root however deep this page is, while "Up" goes
    # to the parent directory's own page.
    root = f"{_root_prefix(current)}{INDEX_NAME}"
    nav = "" if current is None else f'<div class="nav"><a href="../{INDEX_NAME}">Up</a></div>'

    if examples:
        cards = "".join(_card(ex) for ex in examples)
        gallery = f'<ul class="gallery">{cards}</ul>'
        count = f"{len(examples)} example" + ("s" if len(examples) != 1 else "")
        count_html = f'<p class="count">{count}</p>'
    else:
        gallery = '<p class="empty">No examples.</p>'
        count_html = ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{STYLE}</style>
</head>
<body>
<header><a class="logo" href="{root}">Asymptote gallery</a></header>
<main>
{nav}
<div class="layout">
{_sidebar(dirs, current)}
<div>
<h1>{html.escape(title)}</h1>
{count_html}
{gallery}
</div>
</div>
</main>
<script>{ACTIVATE_JS}</script>
</body>
</html>
"""


def generate(root: Path, exclude: set[str], outdir: Path | None) -> int:
    """Write an index for `root` and each of its example-holding subdirs."""
    root = root.resolve()
    out_root = (outdir or root).resolve()
    listed = subdirectories(root)  # everything worth linking to
    # --exclude may name a nested directory or just its last component.
    generated = [d for d in listed if d not in exclude and Path(d).name not in exclude]

    jobs = [(out_root / INDEX_NAME, "Asymptote gallery", None)]
    jobs += [
        (out_root / name / INDEX_NAME, f"Asymptote: {name}", name)
        for name in generated
    ]

    for path, title, current in jobs:
        examples = scan(root if current is None else root / current)
        path.parent.mkdir(parents=True, exist_ok=True)
        page = render_page(title, examples, listed, current)
        path.write_text(page, encoding="utf-8")
        print(f"{path.relative_to(out_root)}: {len(examples)} examples")

    if exclude:
        print("excluded: " + ", ".join(sorted(exclude)), file=sys.stderr)
    return len(jobs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gallerydir", type=Path, help="gallery root to scan")
    parser.add_argument(
        "-o", "--outdir", type=Path, default=None,
        help="write pages here instead of next to the sources",
    )
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="NAME",
        help="still listed, but its page is not written (repeatable)",
    )
    args = parser.parse_args(argv)

    if not args.gallerydir.is_dir():
        parser.error(f"not a directory: {args.gallerydir}")

    generate(args.gallerydir, set(args.exclude), args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
