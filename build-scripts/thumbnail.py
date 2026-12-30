#!/usr/bin/env python3
"""Reduce a rendered example to the thumbnail a gallery card shows.

A full-size render is never used again, so it is reduced to `CARD_BOX`, the
card's picture box in device pixels -- 148x111 CSS px at device pixel ratio 3.
`thumbnail()` fits inside that box and never enlarges; the scene keeps its own
aspect there and is then padded out to 4/3 with the commonest colour of its own
border, 4/3 being the card's ratio and not the scene's.
"""

import collections
import sys

from PIL import Image

# The card's picture box in device pixels: its CSS size at device pixel ratio 3.
CARD_BOX = (444, 333)

path = sys.argv[1]

with Image.open(path) as im:
    rgb = im.convert("RGB")

    # thumbnail() keeps the aspect and refuses to enlarge.
    rgb.thumbnail(CARD_BOX, Image.LANCZOS)

    w, h = rgb.size
    aspect = CARD_BOX[0] / CARD_BOX[1]
    size = (round(h * aspect), h) if w / h < aspect else (w, round(w / aspect))
    if size != (w, h):
        px = rgb.load()
        ring = ([px[x, 0] for x in range(w)] + [px[x, h - 1] for x in range(w)]
                + [px[0, y] for y in range(h)]
                + [px[w - 1, y] for y in range(h)])
        # The commonest border colour survives a corner carrying geometry.
        canvas = Image.new("RGB", size, collections.Counter(ring).most_common(1)[0][0])
        canvas.paste(rgb, ((size[0] - w) // 2, (size[1] - h) // 2))
        rgb = canvas

    rgb.save(path, optimize=True)
