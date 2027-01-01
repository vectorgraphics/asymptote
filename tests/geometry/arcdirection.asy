import TestLib;
import geometry;
import graph;

// An arc given by angles is drawn counterclockwise when angle2 >= angle1, as
// the manual says of arc(c,r,angle1,angle2) and as plain_arcs.asy and graph.Arc
// do.  The forms taking points keep counting counterclockwise by default, which
// is what those do too.
StartTest("arcdirection");

// The prelude draws a circle out of the four Bezier quarters of unitcircle, so
// its length carries that approximation's error.
bool closeby(real a, real b)
{
  return abs(a - b) <= 1e-3 * max(abs(a), abs(b));
}

void run(string tag)
{
  write("  ", tag);
  point C = (0, 0);
  real r = 2;
  circle c = circle(C, r);
  ellipse el = ellipse(C, 3, 2, 0);
  real[][] angles = {{30,150},{150,30},{300,60},{0,90},{90,0},{0,359},{359,0},{45,45}};

  for (real[] t : angles) {
    real a1 = t[0], a2 = t[1];
    // the same arc as the prelude's, and as graph.Arc's
    assert(closeby(arclength((path)arc(c, a1, a2)), arclength(arc(C, r, a1, a2))));
    assert(closeby(arclength((path)arc(c, a1, a2)), arclength(Arc(C, r, a1, a2))));
    // counterclockwise when angle2 >= angle1, clockwise otherwise
    assert(arc(c, a1, a2).direction == (a2 >= a1 ? CCW : CW));
    // and the same is inferred for an ellipse
    assert(arc(el, a1, a2).direction == (a2 >= a1 ? CCW : CW));
  }

  // an explicit direction still wins
  assert(arc(el, 300, 60, fromCenter, CCW).direction == CCW);
  assert(arc(el, 60, 300, fromCenter, CW).direction == CW);

  // the forms taking points count counterclockwise by default, as in the prelude
  point M = C + r * dir(300), N = C + r * dir(60);
  assert(arc(c, M, N).direction == CCW);
  pair Pc = locate(C), Pm = locate(M), Pn = locate(N);
  assert(closeby(arclength((path)arc(c, M, N)), arclength(arc(Pc, Pm, Pn))));
}

run("default coordinates");

currentcoordsys = cartesiansystem(i = N, j = W);
run("rotated i=N j=W");

EndTest();
