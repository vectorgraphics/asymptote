import TestLib;
import geometry;

// An arc measured at the focus of an ellipse has the same length in every
// coordinate system.  focusToCenter() subtracted el.angle, which is taken
// relative to the i-axis of the current coordinate system, from an angle taken
// in the coordinates of the picture, so outside the default coordinate system
// the length was off by the rotation of that axis: an arc of one degree came
// out as a fifteenth of the conic it belongs to.
StartTest("focusarclength");

// A drawn path is a Bezier approximation, so allow for its chord error.
bool closeby(real a, real b)
{
  return abs(a - b) <= 1e-3 * max(abs(a), abs(b));
}

void checkarc(arc a)
{
  assert(closeby(arclength(a), arclength((path)a)));
  // a point proportionally along the arc lies on the path drawn from it
  real L = arclength((path)a);
  for (real x : new real[] {0.25, 0.5, 0.75})
    assert(abs(locate(relpoint(a, x)) - point((path)a, arctime((path)a, x * L)))
           <= 1e-3 * max(1, L));
}

void run(string tag)
{
  write("  ", tag);
  circle c = circle((point)(3,1), 2);
  ellipse e = ellipse((point)(3,1), 3, 2, 20);
  real[][] sweeps = {{-60,60},{0,90},{90,180},{180,270},{270,180},{300,60},{0,359}};

  for (bool dr : new bool[] {CCW, CW}) {
    for (real[] t : sweeps) {
      checkarc(arc(c, t[0], t[1], fromCenter, dr));
      checkarc(arc(e, t[0], t[1], fromCenter, dr));
      checkarc(arc(e, t[0], t[1], fromFocus, dr));
    }
  }
}

run("default coordinates");

currentcoordsys = cartesiansystem(i = N, j = W);
run("rotated i=N j=W");

currentcoordsys = cartesiansystem((1,2), dir(30), dir(120));
run("shifted and rotated");

EndTest();
