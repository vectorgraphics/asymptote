import three;
import solids;

// Golden fixture: a shaded sphere under an *orthographic* projection, so the
// golden set covers both projection types.
size(200);
currentprojection=orthographic(4,5,6);
currentlight=light(white, dir(42,48));
material m=material(gray(0.75));

revolution r=sphere((0,0,0),1);
draw(surface(r), m);
