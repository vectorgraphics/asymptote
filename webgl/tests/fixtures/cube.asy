import three;

// Golden fixture: a solid unit cube (six planar faces) with a single
// directional light, one material, and a perspective projection.
size(200);
currentprojection=perspective(6,7,8);
currentlight=light(white, dir(42,48));
material m=material(gray(0.75));

triple A=(0,0,0), B=(1,0,0), C=(1,1,0), D=(0,1,0);
triple E=(0,0,1), F=(1,0,1), G=(1,1,1), H=(0,1,1);
draw(surface(A--B--C--D--cycle), m);
draw(surface(E--F--G--H--cycle), m);
draw(surface(A--B--F--E--cycle), m);
draw(surface(B--C--G--F--cycle), m);
draw(surface(C--D--H--G--cycle), m);
draw(surface(D--A--E--H--cycle), m);
