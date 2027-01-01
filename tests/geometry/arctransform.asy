import TestLib;
import geometry;

// The image of an arc must cover the same points as the image of its path;
// a transformed arc that contains the angle 0 used to turn into the rest of
// the ellipse, even for a shift.
StartTest("arctransform");

bool near(real a, real b, real eps=1e-3)
{
  return abs(a-b) <= eps*max(1,abs(a),abs(b));
}

void checktransform(arc a, transform t)
{
  path p=t*(path) a;
  path q=(path) (t*a);
  assert(near(abs(point(p,0)-point(q,0)),0));
  assert(near(abs(point(p,length(p))-point(q,length(q))),0));
  assert(near(arclength(p),arclength(q)));
  //   The two paths may approximate the arc with different Bezier nodes, so
  //   compare where they are rather than how long they are; this also catches an
  //   arc drawn the wrong way round, which has the same ends and length.
  for(real x : new real[] {0.25,0.5,0.75})
    assert(near(abs(relpoint(p,x)-relpoint(q,x)),0,1e-2));
}

void checklength(arc a)
{
  path p=(path) a;
  real L=arclength(p);
  assert(near(arclength(a),L));
  for(real x : new real[] {0,0.25,0.5,1})
    assert(near(abs(locate(relpoint(a,x))-point(p,arctime(p,x*L))),0,1e-2));
}

transform[] T={shift(2,3),rotate(30),rotate(200,(1,1)),scale(2),scale(-1),
               xscale(-1),reflect((0,0),(1,1)),reflect((1,0),(3,-1)),
               shift(1,2)*rotate(-75)*yscale(-2)};

real[][] angles={{-60,60},{300,60},{0,90},{90,0},{0,180},{180,270},{270,180},
                 {270,360},{45,135},{200,100},
                 //   ends that coincide, or stand a whole turn apart
                 {90,90},{0,360},{-45,315}};

void run(coordsys R, bool lengths)
{
  currentcoordsys=R;
  circle c=circle((point) (3,1),2);
  ellipse e=ellipse((point) (3,1),3,2,20);
  for(real[] A : angles) {
    for(bool dir : new bool[] {CCW,CW}) {
      arc[] arcs={arc(c,A[0],A[1],fromCenter,dir),
                  arc(e,A[0],A[1],fromCenter,dir),
                  arc(e,A[0],A[1],fromFocus,dir)};
      for(arc a : arcs) {
        for(transform t : T)
          checktransform(a,t);
        if(lengths) checklength(a);
      }
    }
  }
}

run(defaultcoordsys,true);
run(cartesiansystem((1,2),dir(30),dir(120)),false);

EndTest();
