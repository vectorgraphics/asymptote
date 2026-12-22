
import three;

// Golden fixture: a single Bezier triangle (three corners + one lifted centre
// -> the n==10 triangle subdivision path, core/geometry.ts Render3 /
// core/math.ts Splittri). Added to lock in the u201 coefficient fix (px4x ->
// pxx4), which the original 6 goldens did not exercise.
currentprojection=perspective(-2,5,1);
size(200);
currentlight=light(white, dir(45,30));

surface s=surface((0,0,0)--(3,0,0)--(1.5,3*sqrt(3)/2,0)--cycle,
                  new triple[] {(1.5,sqrt(3)/2,2)});
draw(s,red);

