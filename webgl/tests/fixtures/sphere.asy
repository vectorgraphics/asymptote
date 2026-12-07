import three;
import solids;

// Golden fixture: a solid sphere (a single PBR material) under a directional
// light with a perspective projection.
size(200);
currentprojection=perspective(6,7,8);
currentlight=light(white, dir(42,48));
material m=material(gray(0.75));

revolution r=sphere((0,0,0),1);
draw(surface(r), m);
