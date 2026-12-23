import three;
import graph3;

// Golden fixture: a tube swept along a space curve (exercises the tube /
// cylindrical-surface path).
size(200);
currentprojection=perspective(6,7,8);
currentlight=light(white, dir(42,48));
material m=material(gray(0.75));

real x(real t){return 0.4*sin(3t);}
real y(real t){return 0.4*(1-cos(3t));}
real z(real t){return 0.35*t;}
path3 p=graph(x,y,z,0,2pi,64,operator ..);
tube T=tube(p,0.12);
draw(T.s, m);
