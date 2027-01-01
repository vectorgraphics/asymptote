import TestLib;
import geometry;

// An arc whose two angles coincide sweeps a whole conic rather than nothing:
// setangles() reduces 'arc(c,r,0,360)' to equal angles, and the plain 'arc' of
// the manual draws a full circle in that case, in both directions.  degrees(),
// arclength() and the drawn path have to agree about it, while an arc stopping
// one degree short of a turn must not be mistaken for one.
StartTest("arcfullturn");

bool nearly(real a, real b)
{
  return abs(a - b) <= 1e-9 * max(abs(a), abs(b));
}

// A drawn path is a Bezier approximation, so allow for its chord error.
bool closeby(real a, real b)
{
  return abs(a - b) <= 1e-4 * max(abs(a), abs(b));
}

void checkwhole(arc a, real L)
{
  assert(nearly(abs(degrees(a)), 360));// a whole turn, not an empty arc
  assert((degrees(a) > 0) == a.direction);// swept the requested way round
  assert(nearly(arclength(a), L));// its length is the perimeter of the conic
  path p = (path)a;
  assert(closeby(arclength(p), L));// and so is the path drawn from it
  assert(abs(point(p, 0) - point(p, length(p))) <= 1e-6 * L);// the path closes
  // a point proportionally along the arc lies on the path drawn from it, both
  // ways round: counting one way reflects the arc, the other does not
  real Lp = arclength(p);
  for (real x : new real[] {0.25, 0.75})
    assert(abs(locate(relpoint(a, x)) - point(p, arctime(p, x * Lp)))
           <= 1e-3 * max(1, L));
}

void checkpartial(arc a, real sweep)
{
  assert(nearly(abs(degrees(a)), sweep));
  // the length of the arc agrees with the length of the path drawn from it; a
  // sweep says nothing about the length for angles measured at the focus
  real L = arclength(a);
  assert(abs(L - arclength((path)a)) <= 1e-3 * max(1, L));
}

// The routines drawing an arc of a conic follow the same rule as the plain
// 'arc': ends that coincide run a whole conic.  An unbounded conic has no turn
// to run and is left alone.
void checksamplers(ellipse el, real L)
{
  for (bool dr : new bool[] {CCW, CW}) {
    assert(closeby(arclength(arcfromcenter(el, 90, 90, dr, 270)), L));
    assert(closeby(arclength(arcfromfocus(el, 90, 90, 270, dr)), L));
  }
  // an arc that stops short of a turn is still an arc
  assert(closeby(arclength(arcfromcenter(el, 30, 150, CCW, 270)),
                 arclength(el, 30, 150, CCW, fromCenter)));

}

void run(coordsys R, bool focuslengths)
{
  currentcoordsys = R;
  circle c = circle((point)(3,1), 2);
  ellipse e = ellipse((point)(3,1), 3, 2, 20);
  real Lc = arclength(c), Le = arclength(e);

  for (bool dr : new bool[] {CCW, CW}) {
    // ends that coincide, and ends a whole turn apart, give the same arc
    checkwhole(arc(c, 90, 90, fromCenter, dr), Lc);
    checkwhole(arc(c, 0, 360, fromCenter, dr), Lc);
    checkwhole(arc(c, -45, 315, fromCenter, dr), Lc);
    checkwhole(arc(e, 90, 90, fromCenter, dr), Le);
    checkwhole(arc(e, 200, 560, fromCenter, dr), Le);
    if (e.e != 0) {
      checkwhole(arc(e, 90, 90, fromFocus, dr), Le);
      checkwhole(arc(e, -45, 315, fromFocus, dr), Le);
    }
    // the plain arc of the manual does the same for a circle, though it draws
    // it with the four Bezier quarters of unitcircle and so is coarser
    assert(abs(arclength((path)c) - arclength(arc(locate(c.C), c.r, 90, 90, dr)))
           <= 1e-3 * Lc);
  }

  // one degree short of a turn is not a turn, nor is an ordinary arc
  checksamplers(e, Le);
  checksamplers(ellipse(c.C, c.r, c.r), Lc);// a circle is an ellipse with equal axes
  checkpartial(arc(c, 0, 359, fromCenter, CCW), 359);

  checkpartial(arc(c, 359, 0, fromCenter, CW), 359);
  checkpartial(arc(c, 30, 150, fromCenter, CCW), 120);
  if (focuslengths) {
    // arclength() of an arc measured at the focus is only trustworthy in the
    // default coordinate system, so those arcs are checked there alone
    checkpartial(arc(e, 0, 359, fromFocus, CCW), 359);
    checkpartial(arc(e, 359, 0, fromFocus, CW), 359);
    checkpartial(arc(e, 150, 30, fromFocus, CW), 120);
  }
}

run(defaultcoordsys, true);

run(cartesiansystem((1,2), dir(30), dir(120)), false);

EndTest();
