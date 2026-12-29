#!/usr/bin/env python3
"""Reduce a rendered example to the thumbnail a gallery card shows.

A full-size render is never used again, so only 200px on the long edge is kept. The card
is 4:3, and padding to that with the render's own background beats letting the page
letterbox it in white beside a scene that fills the card, which reads as two different
pictures.
"""

import collections
import sys

from PIL import Image

path = sys.argv[1]

with Image.open(path) as im:
    rgb = im.convert("RGB")

scale = 200 / max(rgb.size)
if scale < 1:
    rgb = rgb.resize((max(1, round(rgb.width * scale)),
                      max(1, round(rgb.height * scale))), Image.LANCZOS)

w, h = rgb.size
aspect = 4 / 3
size = (round(h * aspect), h) if w / h < aspect else (w, round(w / aspect))
if size != (w, h):
    px = rgb.load()
    ring = ([px[x, 0] for x in range(w)] + [px[x, h - 1] for x in range(w)]
            + [px[0, y] for y in range(h)] + [px[w - 1, y] for y in range(h)])
    # The commonest border colour survives a corner that happens to carry geometry.
    canvas = Image.new("RGB", size, collections.Counter(ring).most_common(1)[0][0])
    canvas.paste(rgb, ((size[0] - w) // 2, (size[1] - h) // 2))
    rgb = canvas

rgb.save(path, optimize=True)
