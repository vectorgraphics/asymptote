/*****
 * vectorsurface.cc
 *
 * Convert a collection of Bezier patches into resolution-independent
 * two-dimensional vector graphics, with hidden surface removal.
 *
 * Portable Document Format viewers differ widely in how they paint
 * overlapping or abutting shapes. In particular:
 *
 *   - antialiased shapes that merely abut show hairline cracks;
 *   - tensor patches that fold over themselves are painted unpredictably;
 *   - the triangles of a single Gouraud triangle mesh fit together perfectly,
 *     but are not antialiased, whereas clipping paths usually are.
 *
 * The scene is therefore reduced to a short list of layers, each consisting
 * of a single Gouraud triangle mesh that overhangs the precise outline to
 * which it is clipped:
 *
 * 1. Tessellate: approximate the patches by triangles, adaptively, to within
 *    a fraction of a point. Patches that share a boundary curve share the
 *    vertices on it, so there are no cracks between them.
 *
 * 2. Cut the triangles along the silhouette: the curve where the surface
 *    turns away from the viewer. No resulting triangle folds over itself.
 *
 * 3. Cut triangles along the curves where they pass through each other. As
 *    surfaces that cross at a small angle might be closer together than the
 *    error in approximating them by triangles, evaluate the patches themselves
 *    to locate these curves, and to determine which surface is in front.
 *    Parallel surfaces that are nowhere further apart than that error are
 *    considered to coincide: the one drawn last is in front.
 *
 * 4. Compare the depth of each pair of triangles that overlap in projection,
 *    to determine which obscures the other, and discard the hidden triangles.
 *
 * 5. Paint all of the opaque triangles, back to front, as a single base layer.
 *    As this has no internal boundaries, the background can't show through.
 *
 * 6. A mesh isn't antialiased internally. On top of the base layer, therefore,
 *    repaint the bands along silhouettes and creases, as clipped layers, back
 *    to front. Where two such layers of the same surface meet, extend the
 *    lower one slightly underneath the upper one.
 *
 * 7. Paint the transparent triangles, clipped to their visible portions. Here
 *    layers can't be extended beneath each other, so they are divided only
 *    along the silhouettes of whatever is in front.
 *
 * 8. Divide curves into visible and hidden portions, and paint each visible
 *    portion beneath any transparent layers that lie in front of it.
 *****/

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>

#include "vectorsurface.h"

namespace camp {

using std::vector;
using std::unordered_map;

namespace {

inline Vec2 operator+ (const Vec2& a, const Vec2& b)
{return Vec2(a.x+b.x,a.y+b.y);}
inline Vec2 operator- (const Vec2& a, const Vec2& b)
{return Vec2(a.x-b.x,a.y-b.y);}
inline Vec2 operator* (double s, const Vec2& a) {return Vec2(s*a.x,s*a.y);}
inline double dot(const Vec2& a, const Vec2& b) {return a.x*b.x+a.y*b.y;}
inline double cross(const Vec2& a, const Vec2& b) {return a.x*b.y-a.y*b.x;}
inline double cross(const Vec2& a, const Vec2& b, const Vec2& c)
{return cross(b-a,c-a);}
inline double length(const Vec2& a) {return sqrt(dot(a,a));}

inline Vec3 operator+ (const Vec3& a, const Vec3& b)
{return Vec3(a.x+b.x,a.y+b.y,a.z+b.z);}
inline Vec3 operator- (const Vec3& a, const Vec3& b)
{return Vec3(a.x-b.x,a.y-b.y,a.z-b.z);}
inline Vec3 operator* (double s, const Vec3& a)
{return Vec3(s*a.x,s*a.y,s*a.z);}
inline Vec3 operator* (const Vec3& a, const Vec3& b)
{return Vec3(a.x*b.x,a.y*b.y,a.z*b.z);}
inline double dot(const Vec3& a, const Vec3& b)
{return a.x*b.x+a.y*b.y+a.z*b.z;}
inline Vec3 cross(const Vec3& a, const Vec3& b)
{return Vec3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
inline double length(const Vec3& a) {return sqrt(dot(a,a));}
inline Vec3 unit(const Vec3& a)
{
  double r=length(a);
  return r > 0.0 ? (1.0/r)*a : a;
}
template<class V>
inline V interp(const V& a, const V& b, double t) {return (1.0-t)*a+t*b;}

inline double clamp01(double x) {return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);}

inline double maxdiff(const Vec3& a, const Vec3& b)
{
  return std::max(std::max(fabs(a.x-b.x),fabs(a.y-b.y)),fabs(a.z-b.z));
}

typedef uint32_t Index;
const Index none=UINT32_MAX;

// A hashable key consisting of three integers.
struct Key {
  uint64_t a,b,c;
  Key(uint64_t a, uint64_t b, uint64_t c=0) : a(a), b(b), c(c) {}
  bool operator== (const Key& k) const {
    return a == k.a && b == k.b && c == k.c;
  }
};

struct KeyHash {
  static uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  size_t operator() (const Key& k) const {
    return (size_t) mix(k.a+0x9e3779b97f4a7c15ULL*mix(k.b+
                        0x9e3779b97f4a7c15ULL*mix(k.c)));
  }
};

inline Key pairKey(uint64_t a, uint64_t b)
{
  return a < b ? Key(a,b) : Key(b,a);
}

inline Vec3 bezier(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
                   double t)
{
  double s=1.0-t;
  return (s*s*s)*a+(3.0*s*s*t)*b+(3.0*s*t*t)*c+(t*t*t)*d;
}

// One third of the derivative of a Bezier curve
inline Vec3 bezierP(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
                    double t)
{
  double s=1.0-t;
  return (s*s)*(b-a)+(2.0*s*t)*(c-b)+(t*t)*(d-c);
}

// A point in the plane together with a depth, which is an affine function of
// position along any line in the image and increases towards the viewer.
struct Point {
  Vec2 z;
  double depth;
};

// A point common to all of the patches that meet there.
struct Vertex : public Point {
  double scale;      // Size, in bp, of a unit length in space at this point
  double depthscale; // Size, in bp, of a unit change in depth at this point
  Vec3 v;            // Position in eye coordinates
};

// A vertex, as seen by a particular patch
struct Corner {
  Index vertex;
  Index patch;
  double u,v;    // Parameters
  Vec3 normal;   // Unit normal
  double facing; // Cosine of the angle between the normal and the viewer
  // Colors of the side seen when facing is positive and negative
  Vec3 color[2];
};

struct Triangle {
  Index c[3];
  Index region;  // none if hidden
  bool hidden;   // Is this triangle completely obscured by others?
  int side;      // 0 if the normal is directed towards the viewer; otherwise 1
  Index group;   // The entangled transparent regions that contain it, or none
  Index level;   // Number of triangles of the group in front of this one
  Index origin;  // The triangle, before intersections were cut, containing it
};

// A point where an edge is to be split
struct Split {
  double t;      // Parameter, relative to the canonical direction of the edge
  bool contour;  // Does the point lie on the silhouette?
};

typedef vector<Vec2> Polygon;

// The position and partial derivatives of a patch
struct Jet {
  double u,v;
  Vec3 z,du,dv;
};

// A grid of cells, each listing the triangles with bounding boxes that meet it
struct Grid {
  struct Box {
    double x0,y0,x1,y1;
  };
  vector<Box> box;
  double x0,y0,x1,y1;
  double size;
  size_t nx,ny;
  vector<vector<Index> > cells;

  Grid(const vector<Box>& box) : box(box), x0(DBL_MAX), y0(DBL_MAX),
                                 x1(-DBL_MAX), y1(-DBL_MAX), nx(0), ny(0) {
    size_t n=box.size();
    if(n == 0) return;
    double sum=0.0;
    for(const Box& B : box) {
      x0=std::min(x0,B.x0);
      y0=std::min(y0,B.y0);
      x1=std::max(x1,B.x1);
      y1=std::max(y1,B.y1);
      sum += std::max(B.x1-B.x0,B.y1-B.y0);
    }
    size=std::max(1.5*sum/n,1.0e-3*std::max(x1-x0,y1-y0));
    if(!(size > 0.0)) return;
    nx=(size_t) ((x1-x0)/size)+1;
    ny=(size_t) ((y1-y0)/size)+1;
    cells.resize(nx*ny);
    for(size_t i=0; i < n; ++i) {
      size_t X1=X(box[i].x1),Y1=Y(box[i].y1);
      for(size_t x=X(box[i].x0); x <= X1; ++x)
        for(size_t y=Y(box[i].y0); y <= Y1; ++y)
          cells[nx*y+x].push_back(i);
    }
  }
  size_t X(double x) const {return std::min((size_t) ((x-x0)/size),nx-1);}
  size_t Y(double y) const {return std::min((size_t) ((y-y0)/size),ny-1);}
  bool contains(const Vec2& z) const {
    return nx > 0 && z.x >= x0 && z.x <= x1 && z.y >= y0 && z.y <= y1;
  }
  const vector<Index>& cell(const Vec2& z) const {
    return cells[nx*Y(z.y)+X(z.x)];
  }
  // Find, in increasing order, the boxes that meet the given one.
  void find(vector<Index>& found, double X0, double Y0, double X1,
            double Y1) const {
    found.clear();
    if(nx == 0 || X0 > x1 || X1 < x0 || Y0 > y1 || Y1 < y0) return;
    size_t cx=X(X1);
    size_t cy=Y(Y1);
    for(size_t x=X(std::max(X0,x0)); x <= cx; ++x)
      for(size_t y=Y(std::max(Y0,y0)); y <= cy; ++y)
        for(Index k : cells[nx*y+x]) {
          const Box& b=box[k];
          if(b.x0 <= X1 && b.x1 >= X0 && b.y0 <= Y1 && b.y1 >= Y0)
            found.push_back(k);
        }
    std::sort(found.begin(),found.end());
    found.erase(std::unique(found.begin(),found.end()),found.end());
  }
};

} // namespace

// The depth of the plane through three points, as a function of position
struct Plane {
  Vec2 o;
  double depth;
  Vec2 gradient;
  Plane(const Point& a, const Point& b, const Point& c) :
    o(a.z), depth(a.depth) {
    Vec2 p=b.z-a.z;
    Vec2 q=c.z-a.z;
    double P=b.depth-a.depth;
    double Q=c.depth-a.depth;
    double f=1.0/cross(p,q);
    gradient=Vec2(f*(P*q.y-Q*p.y),f*(Q*p.x-P*q.x));
  }
  double operator() (const Vec2& z) const {return depth+dot(gradient,z-o);}
};

struct LayerBuilder;
struct Locator;

class VectorMesh {
  const VectorScene& scene;

  vector<VectorPatch> patches; // In eye coordinates
  vector<Vertex> vertices;
  vector<Corner> corners;
  vector<Triangle> triangles;

  // The curve bounding side i of patch p has index curves[4*p+i]; it is
  // traversed in the canonical direction of the curve unless reversed.
  struct Side {
    Index curve;
    bool reversed;
  };
  vector<Side> sides;

  struct Curve {
    Vec3 P[4];
    Index first,last; // Vertices
    size_t count;     // Number of patches that share this curve
    bool sharp;       // Is this curve a boundary or a crease?
    bool degenerate;  // Is this curve reduced to a point?
  };
  vector<Curve> curves;

  // Patches that are joined, directly or indirectly, along sides belong to the
  // same component.
  vector<Index> component;
  vector<char> isflat; // Does each patch lie in a plane?

  unordered_map<Key,Index,KeyHash> curveVertex; // Vertices on curves
  double fuzz;        // Size of roundoff errors in eye coordinates

  bool positive;      // Does the map to the image preserve orientation?

  // Do not subdivide an edge shorter than minSize, in bp, or one shorter than
  // colorSize solely in order to better approximate the color.
  double minSize,colorSize;

public:
  VectorMesh(const VectorScene& scene) :
    scene(scene), minSize(4.0*scene.outlineTolerance),
    colorSize(1.6*scene.surfaceTolerance) {
    const double *T=scene.T;
    const double *Q=scene.projection;
    positive=(T[1]*T[5]-T[2]*T[4])*(Q[0]*Q[5]-Q[1]*Q[4]) > 0.0;
  }

  void construct(vector<VectorLayer>& L, const VectorLayer *coarse);

  // Tessellation
  Vertex project(const Vec3& v) const;
  Index weld(const Vec3& v,
             unordered_map<Key,vector<Index>,KeyHash>& cells);
  bool hasArea(const VectorPatch& p) const;
  void addPatches();
  void findComponents();
  bool flat(const VectorPatch& p) const {return isflat[&p-&patches[0]];}
  void evaluate(const VectorPatch& p, double u, double v,
                Vec3& z, Vec3& n) const;
  Jet jet(const VectorPatch& p, double u, double v) const;
  Vec2 differential(const Vec3& v, const Vec3& d) const;
  Vec3 normal(const VectorPatch& p, double u, double v) const;
  Vec3 viewer(const Vec3& z) const {
    return scene.infinity ? Vec3(0,0,1) : unit(-1.0*z);
  }
  Vec3 cornerColor(const VectorPatch& p, double u, double v) const;
  Vec3 shade(const VectorPatch& p, double u, double v, const Vec3& z,
             Vec3 n) const;
  double facing(const VectorPatch& p, double u, double v) const;
  Index addCorner(Index patch, double u, double v, bool contour=false);
  int side(const Corner& a, const Corner& b) const;
  bool curveOf(const Corner& a, const Corner& b, Index& curve,
               bool& reversed, double& ta, double& tb) const;
  Key edgeKey(const Corner& a, const Corner& b, bool& forward) const;
  bool needsSplit(const Corner& a, const Corner& b) const;
  bool triangleNeedsSplit(const Triangle& t) const;
  double root(const VectorPatch& p, double u0, double v0, double g0,
              double u1, double v1, double g1) const;
  bool highlight(const Corner& a, const Corner& b, const Vec3& n) const;

  typedef unordered_map<Key,Split,KeyHash> Splits;
  void split(const Splits& splits);
  void refine();
  void cutSilhouette();
  void tessellate();
  void markSharp();

  // Hidden surface removal
  struct Overlap {
    Index front,back;
    double depth; // Greatest separation, in bp, normal to the surfaces
    double area,width; // Dimensions of the overlap, in bp
    Vec2 z;       // Its center
    bool exact;   // Were the surfaces themselves compared?
    bool seam;    // Must the back triangle extend beneath the front one?
  };
  vector<Overlap> overlaps;
  // The opaque triangles that at least partially obscure each triangle
  vector<vector<Index> > covers;
  // The visible portion of each triangle, as a union of convex polygons
  vector<vector<Polygon> > visible;

  Point point(const Triangle& t, int i) const {
    return vertices[corners[t.c[i]].vertex];
  }
  // Is the given triangle seen counterclockwise in the image? This is
  // determined topologically, as roundoff error might invert a sliver.
  bool ccw(const Triangle& t) const {
    return (t.side == 0) == positive;
  }
  size_t surface(const Triangle& t) const {
    return patches[corners[t.c[0]].patch].surface;
  }
  double opacity(const Triangle& t) const {
    return scene.materials[patches[corners[t.c[0]].patch].material].opacity;
  }
  const Vec3& color(const Triangle& t, int i) const {
    return corners[t.c[i]].color[t.side];
  }

  vector<Grid::Box> boxes() const;
  template<class F> void overlapping(F f) const;
  // The segments along which each triangle is to be cut
  struct Cut {
    Vec2 a,b;
  };
  typedef unordered_map<Index,vector<Cut> > Cuts;
  void cut(const Cuts& cuts);

  // How far one surface lies in front of another
  struct Separation {
    double value;  // In bp, normal to the surfaces
    Vec2 gradient; // With respect to position in the image
    bool regular;  // Is the gradient well defined?
  };
  struct Comparison;
  // A part of the image where two surfaces, or two parts of one that aren't
  // connected nearby, lie close together: the intersection P of triangles
  // i < j
  struct Contact {
    Index i,j;
    Polygon P;
    vector<Separation> s; // Separation at the vertices of P
    bool parallel;        // Are the triangles nearly parallel?
    Index cluster;
    bool flipped;         // Are i and j reversed with respect to the cluster?
  };
  // Which of two surfaces is in front, according to the order in which they
  // are drawn; CROSSING means that this varies.
  enum Proximity {CROSSING,EARLIER,LATER};
  // The nature of each contact, indexed by the original triangles
  unordered_map<Key,Proximity,KeyHash> contacts;
  double zero;     // Separations, in bp, attributed to roundoff

  bool joined(const Triangle& s, const Triangle& t) const {
    return component[corners[s.c[0]].patch] ==
      component[corners[t.c[0]].patch];
  }
  double gap(const Triangle& s, const Triangle& t) const;
  double deviation(const Triangle& t) const;
  struct Segment {
    Vec2 a,b;
    Index contact;
  };
  // Estimates the greatest distance, in the image, between the curve where two
  // surfaces cross and a point where the earlier or later one is in front.
  struct Extent {
    double earlier,later;
    Extent() : earlier(0.0), later(0.0) {}
    void add(const Separation& s);
  };
  void trace(const Comparison& compare, const Vec2 *z, const Separation *s,
             Index contact, Extent& extent, vector<Segment>& segments,
             vector<Segment>& edges) const;
  void link(const vector<Contact>& C, const vector<Segment>& segments,
            Cuts& cuts) const;
  void findContacts(vector<Contact>& C, Cuts& cuts);
  void cutPlanar(Index i, Index j, const Polygon& P, Cuts& cuts) const;
  bool creased(Index i, int k) const;
  void cutIntersections();
  void discardNoise();
  bool findGroups();
  bool contains(const Triangle& t, const Vec2& z) const;
  void findLevels();
  void compareDepths();
  void removeHidden();
  void findRegions();

  // Nearly hidden triangles, of which only slivers are visible
  vector<Index> slivers;

  void layers(vector<VectorLayer>& L, const VectorLayer *coarse);
  void addTriangle(LayerBuilder& builder, Index i) const;
  void addVisible(LayerBuilder& builder, Index i) const;
  vector<const Polygon *> exposed(Index i) const;
  bool nearExposed(Index i, const Polygon& p, double distance) const;
  bool addsAll(Index i) const;
  bool nearVisible(Index i, const Polygon& p, double distance) const;
  Polygon edge(Index i, int k) const {
    Polygon P;
    P.push_back(point(triangles[i],k).z);
    P.push_back(point(triangles[i],(k+1)%3).z);
    return P;
  }
  template<class F>
  vector<Index> nearby(vector<Index>& start,
                       unordered_map<Index,double>& distance,
                       double limit, F f) const;
  void base(VectorLayer& layer, const vector<vector<Index> >& members,
            const Locator& locate) const;
  bool exterior(Index i, int k, const Locator& locate) const;
  bool partlyCovered(Index i, const vector<Index>& layerOf) const;
  vector<Index> repaint(const vector<Index>& members,
                        const vector<Index>& layerOf,
                        const vector<char>& needed,
                        const Locator& locate, size_t& skirted) const;
  // Does the color or depth change abruptly across edge k of triangle i?
  bool abrupt(Index i, int k) const {
    const Neighbor& N=neighbors[3*(size_t) i+k];
    return N.triangle == none ||
      (!N.smooth && !triangles[N.triangle].hidden);
  }
  void output(VectorLayer& layer, const vector<Index>& members,
              const vector<Index>& painted, size_t skirted,
              const vector<Index>& layerOf, Index current,
              vector<char>& needed) const;
  friend struct Locator;

  // Curves
  typedef vector<vector<VectorStroke> > Strokes;
  void strokes(Strokes& result, const vector<size_t>& layer) const;
  void dots(Strokes& result, const vector<size_t>& layer, const Grid& grid,
            const VectorCurve& dot) const;
  void fragments(vector<VectorLayer>& L, const vector<size_t>& layer) const;

  struct Neighbor {
    Index triangle; // Adjacent triangle that lies on the same side, or none
    bool smooth;    // Does the color vary continuously across the edge?
  };
  vector<Neighbor> neighbors; // Neighbor i of triangle t: neighbors[3*t+i]
  size_t nregions=0;
  friend struct VectorScene;
};

Vertex VectorMesh::project(const Vec3& v) const
{
  const double *Q=scene.projection;
  const double *T=scene.T;
  Vertex V;
  V.v=v;
  double w=scene.infinity ? 1.0 : Q[12]*v.x+Q[13]*v.y+Q[14]*v.z+Q[15];
  if(!(w > 1.0e-6*fabs(Q[14]))) w=1.0e-6*fabs(Q[14]);
  double f=1.0/w;
  double x=(Q[0]*v.x+Q[1]*v.y+Q[2]*v.z+Q[3])*f;
  double y=(Q[4]*v.x+Q[5]*v.y+Q[6]*v.z+Q[7])*f;
  V.z=Vec2(T[0]+T[1]*x+T[2]*y,T[3]+T[4]*x+T[5]*y);
  V.scale=sqrt(fabs(T[1]*T[5]-T[2]*T[4]))*f;
  if(scene.infinity) {
    V.depth=v.z;
    V.depthscale=V.scale;
  } else {
    // The reciprocal of the distance to the viewer is affine in the image.
    V.depth=f;
    // Since w=-z/d, a change in f corresponds to a change -d*df/f^2 in z.
    V.depthscale=Q[14] != 0.0 ? V.scale/(fabs(Q[14])*f*f) : V.scale;
  }
  return V;
}

// Return the index of the vertex at eye coordinates v, creating it if there
// isn't already one there.
Index VectorMesh::weld(const Vec3& v,
                       unordered_map<Key,vector<Index>,KeyHash>& cells)
{
  double size=4.0*fuzz;
  int64_t i=(int64_t) floor(v.x/size);
  int64_t j=(int64_t) floor(v.y/size);
  int64_t k=(int64_t) floor(v.z/size);
  for(int64_t I=i-1; I <= i+1; ++I)
    for(int64_t J=j-1; J <= j+1; ++J)
      for(int64_t K=k-1; K <= k+1; ++K) {
        auto p=cells.find(Key(I,J,K));
        if(p == cells.end()) continue;
        for(Index q : p->second)
          if(length(vertices[q].v-v) <= fuzz) return q;
      }
  Index q=vertices.size();
  vertices.push_back(project(v));
  cells[Key(i,j,k)].push_back(q);
  return q;
}

// Is a patch, in eye coordinates, more than a curve?
bool VectorMesh::hasArea(const VectorPatch& p) const
{
  double size=0.0;
  size_t m=p.triangular ? 10 : 16;
  for(size_t i=1; i < m; ++i)
    size=std::max(size,length(p.P[i]-p.P[0]));
  // Keep narrow patches, as others might adjoin them, if their normals exceed
  // roundoff error.
  const double tolerance=1.0e-3*fuzz*size;
  const int n=6; // One more than the degree of the normal in u and in v
  for(int i=0; i < n; ++i)
    for(int j=0; j < n; ++j) {
      double u=(i+0.5)/n;
      double v=(j+0.5)/n;
      if(p.triangular) v *= 1.0-u;
      Vec3 z,normal;
      evaluate(p,u,v,z,normal);
      if(length(normal) > tolerance) return true;
    }
  return false;
}

void VectorMesh::addPatches()
{
  const double *M=scene.modelview;
  double size=0.0;
  patches=scene.patches;
  for(VectorPatch& p : patches) {
    size_t n=p.triangular ? 10 : 16;
    for(size_t i=0; i < n; ++i) {
      Vec3 v=p.P[i];
      v=Vec3(M[0]*v.x+M[1]*v.y+M[2]*v.z+M[3],
             M[4]*v.x+M[5]*v.y+M[6]*v.z+M[7],
             M[8]*v.x+M[9]*v.y+M[10]*v.z+M[11]);
      p.P[i]=v;
      size=std::max(size,std::max(std::max(fabs(v.x),fabs(v.y)),fabs(v.z)));
    }
  }
  fuzz=std::max(1.0e-7*size,DBL_MIN*1.0e10);

  // Discard patches that are reduced to a curve or a point: they are invisible,
  // and roundoff error alone determines their normals, so an attempt to resolve
  // their silhouettes would not terminate in a reasonable time.
  size_t count=0;
  for(size_t i=0; i < patches.size(); ++i) {
    const VectorPatch& p=patches[i];
    size_t n=p.triangular ? 10 : 16;
    Vec3 d;
    for(size_t j=1; j < n; ++j)
      if(length(p.P[j]-p.P[0]) > length(d)) d=p.P[j]-p.P[0];
    d=unit(d);
    double width=0.0;
    for(size_t j=1; j < n; ++j) {
      Vec3 v=p.P[j]-p.P[0];
      width=std::max(width,length(v-dot(v,d)*d));
    }
    if(width <= 16.0*fuzz || !hasArea(p)) continue;
    if(count != i) patches[count]=p;
    ++count;
  }
  patches.resize(count);

  unordered_map<Key,vector<Index>,KeyHash> cells;
  unordered_map<Key,vector<Index>,KeyHash> between;
  sides.resize(4*patches.size());

  for(size_t p=0; p < patches.size(); ++p) {
    const Vec3 *P=patches[p].P;
    // Control points along each side, in the order of increasing parameter
    static const int quad[4][4]={{0,4,8,12},{12,13,14,15},{3,7,11,15},
                                 {0,1,2,3}};
    static const int tri[3][4]={{0,1,3,6},{6,7,8,9},{0,2,5,9}};
    int nsides=patches[p].triangular ? 3 : 4;
    for(int i=0; i < nsides; ++i) {
      const int *index=patches[p].triangular ? tri[i] : quad[i];
      Curve c;
      for(int j=0; j < 4; ++j) c.P[j]=P[index[j]];
      c.first=weld(c.P[0],cells);
      c.last=weld(c.P[3],cells);
      c.count=0;
      c.sharp=false;
      c.degenerate=c.first == c.last && length(c.P[1]-c.P[0]) <= fuzz &&
        length(c.P[2]-c.P[0]) <= fuzz;

      vector<Index>& candidates=between[pairKey(c.first,c.last)];
      Index match=none;
      bool reversed=false;
      if(!c.degenerate) {
        for(Index q : candidates) {
          const Curve& C=curves[q];
          if(C.degenerate) continue;
          double tolerance=16.0*fuzz;
          if(C.first == c.first && length(C.P[1]-c.P[1]) <= tolerance &&
             length(C.P[2]-c.P[2]) <= tolerance) {
            match=q;
            break;
          }
          if(C.first == c.last && length(C.P[1]-c.P[2]) <= tolerance &&
             length(C.P[2]-c.P[1]) <= tolerance) {
            match=q;
            reversed=true;
            break;
          }
        }
      }
      if(match == none) {
        match=curves.size();
        curves.push_back(c);
        candidates.push_back(match);
      }
      ++curves[match].count;
      sides[4*p+i].curve=match;
      sides[4*p+i].reversed=reversed;
    }
  }
  findComponents();
}

// Return the representative of the set containing i.
static Index findRoot(vector<Index>& parent, Index i)
{
  while(parent[i] != i) i=parent[i]=parent[parent[i]];
  return i;
}

void VectorMesh::findComponents()
{
  size_t n=patches.size();
  component.resize(n);
  vector<Index> owner(curves.size(),none);
  for(size_t p=0; p < n; ++p) {
    component[p]=p;
    int nsides=patches[p].triangular ? 3 : 4;
    for(int i=0; i < nsides; ++i) {
      Index& q=owner[sides[4*p+i].curve];
      if(q == none) q=p;
      else component[findRoot(component,p)]=findRoot(component,q);
    }
  }
  for(size_t p=0; p < n; ++p) component[p]=findRoot(component,p);

  isflat.assign(n,1);
  for(size_t p=0; p < n; ++p) {
    const Vec3 *P=patches[p].P;
    size_t m=patches[p].triangular ? 10 : 16;
    Vec3 normal;
    for(size_t i=1; i < m; ++i)
      for(size_t j=1; j < i; ++j) {
        Vec3 c=cross(P[i]-P[0],P[j]-P[0]);
        if(length(c) > length(normal)) normal=c;
      }
    normal=unit(normal);
    for(size_t i=1; i < m; ++i)
      if(fabs(dot(normal,P[i]-P[0])) > fuzz) isflat[p]=0;
  }
}

// Evaluate the position and an unnormalized normal of patch p at (u,v).
void VectorMesh::evaluate(const VectorPatch& p, double u, double v,
                          Vec3& z, Vec3& n) const
{
  const Vec3 *P=p.P;
  if(p.triangular) {
    double w=1.0-u-v;
    // P00=P[0]; P10=P[1], P11=P[2]; P20=P[3], P21=P[4], P22=P[5];
    // P30=P[6], P31=P[7], P32=P[8], P33=P[9]
    // Quadratic Bezier triangle obtained by one step of de Casteljau
    Vec3 q00=w*P[0]+u*P[1]+v*P[2];
    Vec3 q10=w*P[1]+u*P[3]+v*P[4];
    Vec3 q11=w*P[2]+u*P[4]+v*P[5];
    Vec3 q20=w*P[3]+u*P[6]+v*P[7];
    Vec3 q21=w*P[4]+u*P[7]+v*P[8];
    Vec3 q22=w*P[5]+u*P[8]+v*P[9];
    Vec3 r0=w*q00+u*q10+v*q11;
    Vec3 r1=w*q10+u*q20+v*q21;
    Vec3 r2=w*q11+u*q21+v*q22;
    z=w*r0+u*r1+v*r2;
    n=cross(r1-r0,r2-r0);
  } else {
    Vec3 a[4],b[4];
    for(int i=0; i < 4; ++i) {
      a[i]=bezier(P[4*i],P[4*i+1],P[4*i+2],P[4*i+3],v);
      b[i]=bezierP(P[4*i],P[4*i+1],P[4*i+2],P[4*i+3],v);
    }
    z=bezier(a[0],a[1],a[2],a[3],u);
    n=cross(bezierP(a[0],a[1],a[2],a[3],u),bezier(b[0],b[1],b[2],b[3],u));
  }
}

Jet VectorMesh::jet(const VectorPatch& p, double u, double v) const
{
  const Vec3 *P=p.P;
  Jet J;
  J.u=u;
  J.v=v;
  if(p.triangular) {
    double w=1.0-u-v;
    Vec3 q00=w*P[0]+u*P[1]+v*P[2];
    Vec3 q10=w*P[1]+u*P[3]+v*P[4];
    Vec3 q11=w*P[2]+u*P[4]+v*P[5];
    Vec3 q20=w*P[3]+u*P[6]+v*P[7];
    Vec3 q21=w*P[4]+u*P[7]+v*P[8];
    Vec3 q22=w*P[5]+u*P[8]+v*P[9];
    Vec3 r0=w*q00+u*q10+v*q11;
    Vec3 r1=w*q10+u*q20+v*q21;
    Vec3 r2=w*q11+u*q21+v*q22;
    J.z=w*r0+u*r1+v*r2;
    J.du=3.0*(r1-r0);
    J.dv=3.0*(r2-r0);
  } else {
    Vec3 a[4],b[4];
    for(int i=0; i < 4; ++i) {
      a[i]=bezier(P[4*i],P[4*i+1],P[4*i+2],P[4*i+3],v);
      b[i]=bezierP(P[4*i],P[4*i+1],P[4*i+2],P[4*i+3],v);
    }
    J.z=bezier(a[0],a[1],a[2],a[3],u);
    J.du=3.0*bezierP(a[0],a[1],a[2],a[3],u);
    J.dv=3.0*bezier(b[0],b[1],b[2],b[3],u);
  }
  return J;
}

// Return the derivative of the projection at v in the direction d.
Vec2 VectorMesh::differential(const Vec3& v, const Vec3& d) const
{
  const double *Q=scene.projection;
  const double *T=scene.T;
  double x=Q[0]*d.x+Q[1]*d.y+Q[2]*d.z;
  double y=Q[4]*d.x+Q[5]*d.y+Q[6]*d.z;
  if(!scene.infinity) {
    double w=Q[12]*v.x+Q[13]*v.y+Q[14]*v.z+Q[15];
    if(!(w > 1.0e-6*fabs(Q[14]))) return Vec2();
    double f=1.0/w;
    double dw=f*(Q[12]*d.x+Q[13]*d.y+Q[14]*d.z);
    x=f*(x-dw*(Q[0]*v.x+Q[1]*v.y+Q[2]*v.z+Q[3]));
    y=f*(y-dw*(Q[4]*v.x+Q[5]*v.y+Q[6]*v.z+Q[7]));
  }
  return Vec2(T[1]*x+T[2]*y,T[4]*x+T[5]*y);
}

// Return a unit normal of patch p at (u,v), even if the patch is singular
// there.
Vec3 VectorMesh::normal(const VectorPatch& p, double u, double v) const
{
  Vec3 z,n;
  evaluate(p,u,v,z,n);
  double r=length(n);
  double size=0.0;
  int m=p.triangular ? 10 : 16;
  for(int i=1; i < m; ++i)
    size=std::max(size,length(p.P[i]-p.P[0]));
  double tolerance=1.0e-7*size*size;
  if(r > tolerance) return unit(n);
  // Approach the singularity from the interior, along a parameter line if
  // possible.
  double center=p.triangular ? 1.0/3.0 : 0.5;
  for(double t=1.0e-5; t < 0.5; t *= 10.0) {
    double U=interp(u,center,t);
    double V=interp(v,center,t);
    if(!p.triangular) {
      evaluate(p,u,V,z,n);
      if(length(n) > t*tolerance) return unit(n);
      evaluate(p,U,v,z,n);
      if(length(n) > t*tolerance) return unit(n);
    }
    evaluate(p,U,V,z,n);
    if(length(n) > t*tolerance) return unit(n);
  }
  return unit(n);
}

double VectorMesh::facing(const VectorPatch& p, double u, double v) const
{
  Vec3 z,n;
  evaluate(p,u,v,z,n);
  return dot(normal(p,u,v),viewer(z));
}

// Interpolate the colors specified at the corners of a patch.
Vec3 VectorMesh::cornerColor(const VectorPatch& p, double u, double v) const
{
  const vector<Vec3>& c=p.colors;
  if(p.triangular)
    return (1.0-u-v)*c[0]+u*c[1]+v*c[2];
  return interp(interp(c[0],c[1],u),interp(c[3],c[2],u),v);
}

// Return the color of a point of patch p with position z and unit normal n
// directed towards the viewer. This should agree with
// base/shaders/fragment.glsl.
Vec3 VectorMesh::shade(const VectorPatch& p, double u, double v, const Vec3& z,
                       Vec3 n) const
{
  const VectorMaterial& m=scene.materials[p.material];
  Vec3 emissive=m.emissive;
  Vec3 diffuse=m.diffuse;
  if(!p.colors.empty()) {
    Vec3 c=cornerColor(p,u,v);
    if(m.lightOn) diffuse=c;
    else emissive=emissive+c;
  }
  Vec3 color=emissive;
  double roughness=1.0-m.shininess;
  double roughness2=roughness*roughness;
  Vec3 V=viewer(z);
  double nv=std::max(dot(n,V),0.0);
  double a=1.0+roughness2;
  double k=0.125*a*a;
  double alpha2=roughness2*roughness2;
  for(const VectorLight& light : scene.lights[m.light]) {
    const Vec3& L=light.direction;
    double nl=dot(n,L);
    if(nl <= 0.0) continue;
    Vec3 h=unit(L+V);
    double nh=std::max(dot(n,h),0.0);
    double denom=nh*nh*(alpha2-1.0)+1.0;
    double D=denom != 0.0 ? alpha2/(denom*denom) : 0.0;
    // The factors nv and nl cancel against the denominator 4*nv*nl.
    double G=1.0/((nv*(1.0-k)+k)*(nl*(1.0-k)+k));
    double f=1.0-std::max(dot(h,V),0.0);
    double f2=f*f;
    double F=m.fresnel0+(1.0-m.fresnel0)*f2*f2*f;
    double reflectance=nv > 0.0 ? 0.25*D*G : 0.0;
    Vec3 dielectric=(1.0-F)*diffuse+(F*reflectance)*m.specular;
    Vec3 metal=reflectance*diffuse;
    color=color+nl*(light.color*interp(dielectric,metal,m.metallic));
  }
  return Vec3(clamp01(color.x),clamp01(color.y),clamp01(color.z));
}

// Determine whether the segment joining corners a and b of the same patch
// lies along a side of the patch.
bool VectorMesh::curveOf(const Corner& a, const Corner& b, Index& curve,
                         bool& reversed, double& ta, double& tb) const
{
  const VectorPatch& p=patches[a.patch];
  int i;
  if(a.v == 0.0 && b.v == 0.0) {i=0; ta=a.u; tb=b.u;}
  else if(p.triangular) {
    if(a.u == 0.0 && b.u == 0.0) {i=2; ta=a.v; tb=b.v;}
    else if(a.u == 1.0-a.v && b.u == 1.0-b.v) {i=1; ta=a.v; tb=b.v;}
    else return false;
  } else {
    if(a.u == 1.0 && b.u == 1.0) {i=1; ta=a.v; tb=b.v;}
    else if(a.v == 1.0 && b.v == 1.0) {i=2; ta=a.u; tb=b.u;}
    else if(a.u == 0.0 && b.u == 0.0) {i=3; ta=a.v; tb=b.v;}
    else return false;
  }
  curve=sides[4*(size_t) a.patch+i].curve;
  reversed=sides[4*(size_t) a.patch+i].reversed;
  if(reversed) {
    ta=1.0-ta;
    tb=1.0-tb;
  }
  return true;
}

// Return a unique key for the edge joining corners a and b, which is shared
// by the corresponding edge of any abutting patch, and determine whether the
// direction from a to b is the canonical one.
Key VectorMesh::edgeKey(const Corner& a, const Corner& b, bool& forward) const
{
  Index curve;
  bool reversed;
  double ta,tb;
  if(curveOf(a,b,curve,reversed,ta,tb)) {
    forward=ta < tb;
    const double scale=1099511627776.0; // 2^40
    uint64_t A=(uint64_t) (scale*std::min(ta,tb));
    uint64_t B=(uint64_t) (scale*std::max(ta,tb));
    return Key(A,B,curve);
  }
  // Use the parameters rather than the vertices, as distinct points of a
  // patch may coincide in space.
  size_t A=&a-&corners[0];
  size_t B=&b-&corners[0];
  forward=A < B;
  return Key(std::min(A,B),std::max(A,B),UINT64_MAX);
}

// Round parameters so that both t and 1-t are represented exactly.
inline double roundParameter(double t)
{
  const double scale=1099511627776.0; // 2^40
  return floor(t*scale+0.5)/scale;
}

Index VectorMesh::addCorner(Index patch, double u, double v, bool contour)
{
  const VectorPatch& p=patches[patch];
  Corner c;
  c.patch=patch;
  c.u=u;
  c.v=v;

  Vec3 z,n;
  evaluate(p,u,v,z,n);
  c.normal=normal(p,u,v);

  // Is this point shared with other patches?
  int n0=0;
  int side[2];
  if(v == 0.0) side[n0++]=0;
  if(p.triangular) {
    if(u == 1.0-v) side[n0++]=1;
    if(u == 0.0 && n0 < 2) side[n0++]=2;
  } else {
    if(u == 1.0) side[n0++]=1;
    if(v == 1.0) side[n0++]=2;
    if(u == 0.0 && n0 < 2) side[n0++]=3;
  }
  c.vertex=none;
  for(int i=0; i < n0; ++i) {
    const Side& s=sides[4*(size_t) patch+side[i]];
    const Curve& C=curves[s.curve];
    double t=side[i] == 0 || (side[i] == 2 && !p.triangular) ? u : v;
    if(s.reversed) t=1.0-t;
    if(C.degenerate || t == 0.0) {c.vertex=C.first; break;}
    if(t == 1.0) {c.vertex=C.last; break;}
    Key key(s.curve,(uint64_t) (1099511627776.0*t));
    auto q=curveVertex.find(key);
    if(q != curveVertex.end()) c.vertex=q->second;
    else {
      c.vertex=vertices.size();
      vertices.push_back(project(bezier(C.P[0],C.P[1],C.P[2],C.P[3],t)));
      curveVertex[key]=c.vertex;
    }
    break;
  }
  if(c.vertex == none) {
    c.vertex=vertices.size();
    vertices.push_back(project(z));
  }

  c.facing=dot(c.normal,viewer(z));
  if(contour || fabs(c.facing) < 1.0e-9) c.facing=0.0;
  c.color[0]=shade(p,u,v,z,c.normal);
  c.color[1]=shade(p,u,v,z,-1.0*c.normal);

  corners.push_back(c);
  return corners.size()-1;
}

// Which side of the surface is visible between a and b (-1 if both are)?
int VectorMesh::side(const Corner& a, const Corner& b) const
{
  if(a.facing >= 0.0 && b.facing >= 0.0) return 0;
  if(a.facing <= 0.0 && b.facing <= 0.0) return 1;
  return -1;
}

// Return true if the edge joining a to b, which has the normal n at its
// midpoint, is too long to resolve a specular highlight.
bool VectorMesh::highlight(const Corner& a, const Corner& b, const Vec3& n)
  const
{
  const VectorMaterial& m=scene.materials[patches[a.patch].material];
  double roughness=1.0-m.shininess;
  double width=std::max(roughness*roughness,0.01);
  double spread=std::max(length(a.normal-n),length(b.normal-n));
  if(spread <= 0.75*width) return false;
  Vec3 V=viewer(0.5*(vertices[a.vertex].v+vertices[b.vertex].v));
  for(const VectorLight& light : scene.lights[m.light]) {
    Vec3 h=unit(light.direction+V);
    double d=std::min(length(n-h),length(n+h));
    if(d < 1.5*spread+2.0*width) return true;
  }
  return false;
}

// Return true if the segment joining a to b is an inadequate approximation to
// the surface.
bool VectorMesh::needsSplit(const Corner& a, const Corner& b) const
{
  const Vertex& A=vertices[a.vertex];
  const Vertex& B=vertices[b.vertex];
  const VectorPatch& p=patches[a.patch];

  Index curve;
  bool reversed;
  double ta,tb;
  bool sharp=false;
  if(curveOf(a,b,curve,reversed,ta,tb)) {
    if(curves[curve].degenerate) return false;
    sharp=curves[curve].sharp;
  }

  double tolerance=sharp ? scene.outlineTolerance : scene.surfaceTolerance;
  int s=side(a,b);
  double span=length(B.z-A.z);
  double contrast=s >= 0 ? maxdiff(a.color[s],b.color[s]) : 0.0;

  bool split=false;      // Is the shape inadequate?
  bool splitcolor=false; // Is the color inadequate?
  double size=0.0;
  Vec3 last=A.v;
  Vec3 middle;
  for(int i=1; i < 4; ++i) {
    double t=0.25*i;
    double u=interp(a.u,b.u,t);
    double v=interp(a.v,b.v,t);
    Vec3 z,n;
    evaluate(p,u,v,z,n);
    n=normal(p,u,v);
    size += length(z-last);
    last=z;
    if(i == 2) middle=n;
    if(split) continue;

    Vertex Z=project(z);
    double error=length(Z.z-interp(A.z,B.z,t));
    if(error > tolerance) split=true;
    // Consider also the displacement in the direction of view.
    else if(length(z-interp(A.v,B.v,t))*Z.scale >
            4.0*scene.surfaceTolerance) split=true;
    else {
      double facing=dot(n,viewer(z));
      if(s >= 0) {
        // Is there a silhouette that crosses this edge twice?
        if((s ? -facing : facing) < -1.0e-6) split=true;
        else {
          Vec3 c=shade(p,u,v,z,s ? -1.0*n : n);
          double e=maxdiff(c,interp(a.color[s],b.color[s],t));
          // Account for the color being displaced as well.
          if(span > 0.0) e += contrast*std::min(error/span,1.0);
          if(e > scene.colorTolerance) splitcolor=true;
        }
      }
    }
  }
  size += length(B.v-last);
  size *= std::max(A.scale,B.scale);
  if(size < minSize) return false;
  if(split) return true;
  if(size < colorSize) return false;
  if(splitcolor) return true;
  if(length(a.normal-middle) > 0.25 || length(b.normal-middle) > 0.25)
    return true;
  return highlight(a,b,middle);
}

// Find the point between (u0,v0) and (u1,v1) where the surface turns away
// from the viewer, given the values g0 and g1 (of opposite sign) of facing.
double VectorMesh::root(const VectorPatch& p, double u0, double v0, double g0,
                        double u1, double v1, double g1) const
{
  double a=0.0,b=1.0;
  double t=0.5;
  int last=0;
  // Apply the Illinois variant of the method of false position.
  for(int i=0; i < 60 && b-a > 1.0e-12; ++i) {
    t=(a*g1-b*g0)/(g1-g0);
    if(!(t > a && t < b)) t=0.5*(a+b);
    double g=facing(p,interp(u0,u1,t),interp(v0,v1,t));
    if(fabs(g) < 1.0e-13) break;
    if((g > 0.0) == (g1 > 0.0)) {
      b=t; g1=g;
      if(last == 1) g0 *= 0.5;
      last=1;
    } else {
      a=t; g0=g;
      if(last == -1) g1 *= 0.5;
      last=-1;
    }
  }
  return t;
}

// Return true if a triangle should be divided in order to better resolve the
// surface in its interior.
bool VectorMesh::triangleNeedsSplit(const Triangle& t) const
{
  const Corner *c[3];
  const Vertex *v[3];
  for(int i=0; i < 3; ++i) {
    c[i]=&corners[t.c[i]];
    v[i]=&vertices[c[i]->vertex];
  }
  const VectorPatch& p=patches[c[0]->patch];
  double size=0.0;
  for(int i=0; i < 3; ++i)
    size=std::max(size,length(v[i]->v-v[(i+1)%3]->v)*v[i]->scale);

  if(size < minSize) return false;

  // Check the center.
  double third=1.0/3.0;
  double u=third*(c[0]->u+c[1]->u+c[2]->u);
  double w=third*(c[0]->v+c[1]->v+c[2]->v);
  Vec3 z,n;
  evaluate(p,u,w,z,n);
  n=normal(p,u,w);
  double facing=dot(n,viewer(z));
  Vertex Z=project(z);
  Vec2 mean=third*(v[0]->z+v[1]->z+v[2]->z);
  if(length(Z.z-mean) > scene.surfaceTolerance) return true;

  int s=side(*c[0],*c[1]);
  int S=side(*c[1],*c[2]);
  int R=side(*c[0],*c[2]);
  if(s >= 0 && S >= 0 && R >= 0) {
    // The surface faces the same way at each corner.
    s=c[0]->facing+c[1]->facing+c[2]->facing >= 0.0 ? 0 : 1;
    if((s ? -facing : facing) < -1.0e-6) return true;
    if(size < colorSize) return false;
    Vec3 color=shade(p,u,w,z,s ? -1.0*n : n);
    return maxdiff(color,third*(c[0]->color[s]+c[1]->color[s]+c[2]->color[s]))
      > scene.colorTolerance;
  }

  // Does the segment that will approximate the silhouette within this
  // triangle deviate significantly from it?
  Vec2 q[2];
  int nq=0;
  for(int i=0; i < 3 && nq < 2; ++i) {
    const Corner& a=*c[i];
    const Corner& b=*c[(i+1)%3];
    if(a.facing*b.facing < 0.0) {
      double t=root(p,a.u,a.v,a.facing,b.u,b.v,b.facing);
      q[nq++]=Vec2(interp(a.u,b.u,t),interp(a.v,b.v,t));
    } else if(a.facing == 0.0)
      q[nq++]=Vec2(a.u,a.v);
  }
  if(nq < 2) return false;

  Vec3 n0;
  Vec3 z0,z1;
  evaluate(p,q[0].x,q[0].y,z0,n0);
  evaluate(p,q[1].x,q[1].y,z1,n0);
  Vec2 a=project(z0).z;
  Vec2 b=project(z1).z;
  Vec2 m=0.5*(q[0]+q[1]);
  Vec2 d=q[1]-q[0];
  Vec2 normal(-0.5*d.y,0.5*d.x);

  // Look for the silhouette on either side of the midpoint of the segment.
  double g=this->facing(p,m.x,m.y);
  if(fabs(g) < 1.0e-9) return false;
  for(int sign=-1; sign <= 1; sign += 2) {
    Vec2 e=m+(double) sign*normal;
    e.x=clamp01(e.x);
    e.y=clamp01(e.y);
    if(p.triangular && e.x+e.y > 1.0) {
      double f=0.5*(e.x+e.y-1.0);
      e.x -= f;
      e.y -= f;
    }
    double ge=this->facing(p,e.x,e.y);
    if(ge*g < 0.0) {
      double t=root(p,m.x,m.y,g,e.x,e.y,ge);
      evaluate(p,interp(m.x,e.x,t),interp(m.y,e.y,t),z0,n0);
      Vec2 r=project(z0).z;
      Vec2 ab=b-a;
      double L=length(ab);
      double deviation=L > 0.0 ? fabs(cross(a,b,r))/L : length(r-a);
      return deviation > scene.outlineTolerance;
    }
  }
  return true;
}

// Subdivide the triangles at the given points of their edges.
void VectorMesh::split(const Splits& splits)
{
  // New corners, indexed by the corners at the ends of an edge
  unordered_map<Key,Index,KeyHash> middle;
  size_t n=triangles.size();
  vector<Triangle> result;
  result.reserve(2*n);

  for(size_t k=0; k < n; ++k) {
    Triangle t=triangles[k];
    Index m[3];
    int count=0;
    for(int i=0; i < 3; ++i) {
      m[i]=none;
      Index a=t.c[i];
      Index b=t.c[(i+1)%3];
      bool forward;
      auto s=splits.find(edgeKey(corners[a],corners[b],forward));
      if(s == splits.end()) continue;
      ++count;
      Key key=pairKey(a,b);
      auto q=middle.find(key);
      if(q != middle.end()) {
        m[i]=q->second;
        continue;
      }
      double f=s->second.t;
      Corner A=corners[a];
      Corner B=corners[b];
      Index curve;
      bool reversed;
      double ta,tb;
      double u,v;
      if(curveOf(A,B,curve,reversed,ta,tb)) {
        // Ensure that abutting patches use precisely the same point.
        double r=roundParameter(forward ? interp(ta,tb,f) : interp(tb,ta,f));
        if(r == ta || r == tb) {
          --count;
          continue;
        }
        if(reversed) r=1.0-r;
        if(A.v == 0.0 && B.v == 0.0) {u=r; v=0.0;}
        else if(patches[A.patch].triangular) {
          v=r;
          u=A.u == 0.0 && B.u == 0.0 ? 0.0 : 1.0-r;
        } else if(A.v == 1.0 && B.v == 1.0) {u=r; v=1.0;}
        else {u=A.u; v=r;}
      } else {
        if(!forward) f=1.0-f;
        u=roundParameter(interp(A.u,B.u,f));
        v=roundParameter(interp(A.v,B.v,f));
      }
      bool contour=s->second.contour;
      if(contour) {
        // This might instead be a silhouette of an abutting patch.
        contour=A.facing*B.facing < 0.0 &&
          fabs(facing(patches[A.patch],u,v)) < 1.0e-4;
      }
      m[i]=addCorner(A.patch,u,v,contour);
      middle[key]=m[i];
    }

    auto add=[&](Index a, Index b, Index c) {
      Triangle T=t;
      T.c[0]=a;
      T.c[1]=b;
      T.c[2]=c;
      T.region=0;
      result.push_back(T);
    };

    if(count == 0) result.push_back(t);
    else if(count == 3) {
      add(t.c[0],m[0],m[2]);
      add(m[0],t.c[1],m[1]);
      add(m[2],m[1],t.c[2]);
      add(m[0],m[1],m[2]);
    } else {
      // Rotate the triangle so that the first edge is divided and, if two
      // edges are divided, the last one is not.
      int r=0;
      while(m[r] == none || (count == 2 && m[(r+2)%3] != none)) ++r;
      Index a=t.c[r],b=t.c[(r+1)%3],c=t.c[(r+2)%3];
      Index d=m[r],e=m[(r+1)%3];
      if(count == 1) {
        add(a,d,c);
        add(d,b,c);
      } else {
        add(d,b,e);
        // Divide the quadrilateral a,d,e,c along its shorter diagonal.
        double ae=length(vertices[corners[a].vertex].v-
                         vertices[corners[e].vertex].v);
        double dc=length(vertices[corners[d].vertex].v-
                         vertices[corners[c].vertex].v);
        if(ae < dc) {
          add(a,d,e);
          add(a,e,c);
        } else {
          add(a,d,c);
          add(d,e,c);
        }
      }
    }
  }
  triangles.swap(result);
}

// Subdivide the triangles until they adequately approximate the surface.
void VectorMesh::refine()
{
  // The outcome for each edge that has already been examined
  unordered_map<Key,bool,KeyHash> examined;
  const Split half={0.5,false};
  for(int pass=0; pass < 24; ++pass) {
    Splits splits;
    for(Triangle& t : triangles) {
      // During refinement, region indicates whether a triangle has already
      // been found to be adequate.
      int longest=-1;
      if(t.region == 0 && triangleNeedsSplit(t)) {
        // Divide the longest edge.
        double size=0.0;
        for(int i=0; i < 3; ++i) {
          const Vertex& a=vertices[corners[t.c[i]].vertex];
          const Vertex& b=vertices[corners[t.c[(i+1)%3]].vertex];
          double L=length(b.v-a.v);
          if(L > size) {
            size=L;
            longest=i;
          }
        }
      }
      t.region=1;
      for(int i=0; i < 3; ++i) {
        const Corner& a=corners[t.c[i]];
        const Corner& b=corners[t.c[(i+1)%3]];
        Index curve;
        bool reversed;
        double ta,tb;
        if(curveOf(a,b,curve,reversed,ta,tb) && curves[curve].degenerate)
          continue;
        bool forward;
        Key key=edgeKey(a,b,forward);
        if(i == longest) {
          splits[key]=half;
          continue;
        }
        if(splits.count(key)) continue;
        Key local=pairKey(t.c[i],t.c[(i+1)%3]);
        auto e=examined.find(local);
        if(e != examined.end()) continue;
        examined[local]=true;
        if(needsSplit(a,b)) splits[key]=half;
      }
    }
    if(splits.empty()) break;
    split(splits);
  }
}

// Divide triangles along the curves where the surface turns away from the
// viewer.
void VectorMesh::cutSilhouette()
{
  for(int pass=0; pass < 4; ++pass) {
    Splits splits;
    for(const Triangle& t : triangles) {
      for(int i=0; i < 3; ++i) {
        const Corner& a=corners[t.c[i]];
        const Corner& b=corners[t.c[(i+1)%3]];
        if(a.facing*b.facing >= 0.0) continue;
        Index curve;
        bool reversed;
        double ta,tb;
        if(curveOf(a,b,curve,reversed,ta,tb) && curves[curve].degenerate)
          continue;
        bool forward;
        Key key=edgeKey(a,b,forward);
        if(splits.count(key)) continue;
        double r=root(patches[a.patch],a.u,a.v,a.facing,b.u,b.v,b.facing);
        Split s={forward ? r : 1.0-r,true};
        splits[key]=s;
      }
    }
    if(splits.empty()) break;
    split(splits);
  }
}

// Identify the curves along which the color of the scene is discontinuous.
void VectorMesh::markSharp()
{
  const int nsamples=3;
  struct Sample {
    bool set;
    Vec3 normal;
    Vec3 color;
    size_t material;
  };
  vector<Sample> samples(nsamples*curves.size());
  for(Sample& s : samples) s.set=false;
  for(size_t p=0; p < patches.size(); ++p) {
    int nsides=patches[p].triangular ? 3 : 4;
    for(int i=0; i < nsides; ++i) {
      const Side& s=sides[4*p+i];
      Curve& c=curves[s.curve];
      if(c.degenerate) continue;
      if(c.count != 2) {
        c.sharp=true;
        continue;
      }
      for(int j=0; j < nsamples; ++j) {
        double T=(j+0.5)/nsamples;
        double t=s.reversed ? 1.0-T : T;
        double u,v;
        if(i == 0) {u=t; v=0.0;}
        else if(patches[p].triangular) {
          v=t;
          u=i == 1 ? 1.0-t : 0.0;
        } else if(i == 1) {u=1.0; v=t;}
        else if(i == 2) {u=t; v=1.0;}
        else {u=0.0; v=t;}
        Vec3 n=normal(patches[p],u,v);
        Vec3 color;
        if(!patches[p].colors.empty()) color=cornerColor(patches[p],u,v);
        Sample& sample=samples[nsamples*(size_t) s.curve+j];
        if(sample.set) {
          if(fabs(dot(n,sample.normal)) < 0.999 ||
             sample.material != patches[p].material ||
             maxdiff(color,sample.color) > scene.colorTolerance)
            c.sharp=true;
        } else {
          sample.set=true;
          sample.normal=n;
          sample.color=color;
          sample.material=patches[p].material;
        }
      }
    }
  }
}

void VectorMesh::tessellate()
{
  addPatches();
  markSharp();

  for(size_t p=0; p < patches.size(); ++p) {
    Triangle t;
    t.side=0;
    t.region=0;
    t.hidden=false;
    auto add=[&](Index a, Index b, Index c) {
      t.c[0]=a;
      t.c[1]=b;
      t.c[2]=c;
      triangles.push_back(t);
    };
    if(patches[p].triangular)
      add(addCorner(p,0,0),addCorner(p,1,0),addCorner(p,0,1));
    else {
      Index c[]={addCorner(p,0,0),addCorner(p,1,0),addCorner(p,1,1),
                 addCorner(p,0,1)};
      Index m=addCorner(p,0.5,0.5);
      for(int i=0; i < 4; ++i)
        add(c[i],c[(i+1)%4],m);
    }
  }

  refine();
  cutSilhouette();

  // Remove degenerate triangles.
  size_t n=0;
  for(const Triangle& t : triangles) {
    Index a=corners[t.c[0]].vertex;
    Index b=corners[t.c[1]].vertex;
    Index c=corners[t.c[2]].vertex;
    if(a == b || b == c || c == a) continue;
    if(cross(vertices[a].z,vertices[b].z,vertices[c].z) == 0.0) continue;
    if(opacity(t) <= 0.0) continue;
    Triangle& T=triangles[n++];
    T=t;
    T.side=corners[t.c[0]].facing+corners[t.c[1]].facing+
      corners[t.c[2]].facing >= 0.0 ? 0 : 1;
  }
  triangles.resize(n);
}

// Return the intersection of two triangles.
static void intersect(const Vec2 *A, const Vec2 *B, Polygon& P)
{
  P.assign(A,A+3);
  double s=cross(B[0],B[1],B[2]) >= 0.0 ? 1.0 : -1.0;
  Polygon R;
  for(int i=0; i < 3 && !P.empty(); ++i) {
    const Vec2& a=B[i];
    const Vec2& b=B[(i+1)%3];
    R.clear();
    size_t n=P.size();
    double d0=s*cross(a,b,P[n-1]);
    for(size_t j=0; j < n; ++j) {
      const Vec2& p=P[(j+n-1)%n];
      const Vec2& q=P[j];
      double d1=s*cross(a,b,q);
      if((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0))
        R.push_back(interp(p,q,d0/(d0-d1)));
      if(d1 >= 0.0) R.push_back(q);
      d0=d1;
    }
    P.swap(R);
  }
}

static double area(const Polygon& P)
{
  double sum=0.0;
  for(size_t i=2; i < P.size(); ++i)
    sum += cross(P[0],P[i-1],P[i]);
  return 0.5*fabs(sum);
}

static double perimeter(const Polygon& P)
{
  double sum=0.0;
  size_t n=P.size();
  for(size_t i=0; i < n; ++i)
    sum += length(P[(i+1)%n]-P[i]);
  return sum;
}

// Is the width of a polygon at most the given value?
static bool thin(const Polygon& P, double width)
{
  return 2.0*area(P) <= width*perimeter(P);
}

static Polygon polygon(const Vec2 *A)
{
  return Polygon(A,A+3);
}

// Return true if two convex polygons lie within the given distance.
static bool near(const Polygon& P, const Polygon& Q, double distance)
{
  const Polygon *R[]={&P,&Q};
  // Does the line through some edge separate the polygons by this distance?
  for(int r=0; r < 2; ++r) {
    const Polygon& A=*R[r];
    const Polygon& B=*R[1-r];
    size_t n=A.size();
    double orientation=0.0;
    for(size_t i=2; i < n; ++i)
      orientation += cross(A[0],A[i-1],A[i]);
    double s=orientation > 0.0 ? 1.0 : -1.0;
    for(size_t i=0; i < n; ++i) {
      const Vec2& a=A[i];
      Vec2 d=A[(i+1)%n]-a;
      double L=length(d);
      if(L == 0.0) continue;
      double closest=DBL_MAX;
      for(const Vec2& b : B)
        closest=std::min(closest,-s*cross(d,b-a)/L);
      if(closest > distance) return false;
    }
  }
  return true;
}

vector<Grid::Box> VectorMesh::boxes() const
{
  size_t n=triangles.size();
  vector<Grid::Box> box(n);
  for(size_t i=0; i < n; ++i) {
    Vec2 a=point(triangles[i],0).z;
    Vec2 b=point(triangles[i],1).z;
    Vec2 c=point(triangles[i],2).z;
    Grid::Box B={std::min(a.x,std::min(b.x,c.x)),
                 std::min(a.y,std::min(b.y,c.y)),
                 std::max(a.x,std::max(b.x,c.x)),
                 std::max(a.y,std::max(b.y,c.y))};
    box[i]=B;
  }
  return box;
}

// Determines whether a point lies within some opaque triangle.
struct Locator {
  const VectorMesh& mesh;
  Grid grid;
  Locator(const VectorMesh& mesh) : mesh(mesh), grid(mesh.boxes()) {}
  bool inside(const Vec2& z) const {
    if(!grid.contains(z)) return false;
    for(Index i : grid.cell(z)) {
      const Triangle& t=mesh.triangles[i];
      if(mesh.opacity(t) < 1.0) continue;
      Vec2 a=mesh.point(t,0).z;
      Vec2 b=mesh.point(t,1).z;
      Vec2 c=mesh.point(t,2).z;
      double A=cross(a,b,z);
      double B=cross(b,c,z);
      double C=cross(c,a,z);
      if((A >= 0.0 && B >= 0.0 && C >= 0.0) ||
         (A <= 0.0 && B <= 0.0 && C <= 0.0)) return true;
    }
    return false;
  }
};

// Call f(i,j) for each pair of triangles i < j with overlapping bounding
// boxes.
template<class F>
void VectorMesh::overlapping(F f) const
{
  Grid grid(boxes());
  for(size_t y=0; y < grid.ny; ++y) {
    for(size_t x=0; x < grid.nx; ++x) {
      const vector<Index>& C=grid.cells[grid.nx*y+x];
      for(size_t k=0; k < C.size(); ++k) {
        const Grid::Box& a=grid.box[C[k]];
        for(size_t l=k+1; l < C.size(); ++l) {
          const Grid::Box& b=grid.box[C[l]];
          double X0=std::max(a.x0,b.x0);
          double Y0=std::max(a.y0,b.y0);
          if(X0 > std::min(a.x1,b.x1) || Y0 > std::min(a.y1,b.y1)) continue;
          // Report each pair only once.
          if(grid.X(X0) != x || grid.Y(Y0) != y) continue;
          f(C[k],C[l]);
        }
      }
    }
  }
}

// Areas (in square bp) and depths (in bp) smaller than these are attributed
// to roundoff.
static const double areaFuzz=1.0e-7;
static const double depthFuzz=1.0e-3;

// Ignore overlaps smaller than this (in square bp).
static const double overlapFuzz=1.0e-4;

// Determine which vertices of the polyline P are needed to approximate, to
// within the given tolerance, the portion between vertices a and b.
static void reduce(const Polygon& P, size_t a, size_t b, double tolerance,
                   vector<char>& keep)
{
  vector<std::pair<size_t,size_t> > stack;
  stack.push_back(std::make_pair(a,b));
  while(!stack.empty()) {
    std::pair<size_t,size_t> r=stack.back();
    stack.pop_back();
    Vec2 a=P[r.first];
    Vec2 d=P[r.second]-a;
    double L=dot(d,d);
    double worst=tolerance;
    size_t w=0;
    for(size_t i=r.first+1; i < r.second; ++i) {
      Vec2 e=P[i]-a;
      double t=L > 0.0 ? clamp01(dot(e,d)/L) : 0.0;
      double h=length(e-t*d);
      if(h > worst) {
        worst=h;
        w=i;
      }
    }
    if(w == 0) continue;
    keep[w]=1;
    stack.push_back(std::make_pair(r.first,w));
    stack.push_back(std::make_pair(w,r.second));
  }
}

// Remove superfluous vertices from a closed polygon.
static void simplify(Polygon& P, double tolerance)
{
  size_t n=P.size();
  if(n < 4) return;
  vector<char> keep(n+1,0);
  // Begin at the vertex furthest from the first one.
  size_t start=0;
  for(size_t i=1; i < n; ++i)
    if(length(P[i]-P[0]) > length(P[start]-P[0])) start=i;
  std::rotate(P.begin(),P.begin()+start,P.end());
  size_t middle=0;
  for(size_t i=1; i < n; ++i)
    if(length(P[i]-P[0]) > length(P[middle]-P[0])) middle=i;
  if(middle == 0) return;
  P.push_back(P[0]);
  keep[0]=keep[middle]=keep[n]=1;
  reduce(P,0,middle,tolerance,keep);
  reduce(P,middle,n,tolerance,keep);
  size_t m=0;
  for(size_t i=0; i < n; ++i)
    if(keep[i]) P[m++]=P[i];
  P.resize(m);
}

// Clip the segment from p to q to the triangle with vertices z, returning in a
// and b the interval that remains, as fractions of the segment.
static bool clip(const Vec2 *z, const Vec2& p, const Vec2& q, double& a,
                 double& b)
{
  double s=cross(z[0],z[1],z[2]) >= 0.0 ? 1.0 : -1.0;
  a=0.0;
  b=1.0;
  for(int k=0; k < 3; ++k) {
    double f=s*cross(z[k],z[(k+1)%3],p);
    double g=s*cross(z[k],z[(k+1)%3],q);
    if(f <= 0.0 && g <= 0.0) return false;
    if(f < 0.0) a=std::max(a,f/(f-g));
    else if(g < 0.0) b=std::min(b,f/(f-g));
  }
  return a < b;
}

// Compares two surfaces near the triangles i and j. Since the approximation of
// surfaces by triangles might be cruder than the distance between them, this
// evaluates the patches themselves unless both are flat.
struct VectorMesh::Comparison {
  const VectorMesh& mesh;
  struct Sheet {
    const VectorPatch *patch;
    Vec2 z[3];
    double u[3],v[3];
    double f;
    Vec3 normal; // Toward the viewer; not of unit length
    Plane plane;
    int side;
    Sheet(const VectorMesh& mesh, const Triangle& t) :
      patch(&mesh.patches[mesh.corners[t.c[0]].patch]),
      plane(mesh.point(t,0),mesh.point(t,1),mesh.point(t,2)), side(t.side) {
      for(int k=0; k < 3; ++k) {
        const Corner& c=mesh.corners[t.c[k]];
        z[k]=mesh.vertices[c.vertex].z;
        u[k]=c.u;
        v[k]=c.v;
      }
      f=1.0/cross(z[0],z[1],z[2]);
      const Vec3& v0=mesh.vertices[mesh.corners[t.c[0]].vertex].v;
      normal=cross(mesh.vertices[mesh.corners[t.c[1]].vertex].v-v0,
                   mesh.vertices[mesh.corners[t.c[2]].vertex].v-v0);
      if(dot(normal,mesh.viewer(v0)) < 0.0) normal=-1.0*normal;
    }
    // Estimate the parameters of the point that is seen at q.
    Vec2 parameters(const Vec2& q) const {
      double a=f*cross(q,z[1],z[2]);
      double b=f*cross(z[0],q,z[2]);
      double c=1.0-a-b;
      return Vec2(a*u[0]+b*u[1]+c*u[2],a*v[0]+b*v[1]+c*v[2]);
    }
  };
  Sheet s,t;
  double depthscale,cosine;

  Comparison(const VectorMesh& mesh, const Triangle& i, const Triangle& j) :
    mesh(mesh), s(mesh,i), t(mesh,j) {
    depthscale=mesh.vertices[mesh.corners[i.c[0]].vertex].depthscale;
    double slope=depthscale*std::max(length(s.plane.gradient),
                                     length(t.plane.gradient));
    cosine=1.0/sqrt(1.0+slope*slope);
  }

  // Compare the triangles.
  Separation planar(const Vec2& z) const {
    double f=depthscale*cosine;
    Separation S={f*(s.plane(z)-t.plane(z)),
                  f*(s.plane.gradient-t.plane.gradient),true};
    return S;
  }

  // Move at most this far, in either parameter, in one step or altogether.
  static double limit(double x, double bound) {
    return std::max(std::min(x,bound),-bound);
  }

  // Find the point of a patch that is seen at z or, if there is none nearby,
  // one that is seen close to it.
  Jet locate(const Sheet& s, const Vec2& z, Vec2& du, Vec2& dv) const {
    Vec2 start=s.parameters(z);
    const Jet J0=mesh.jet(*s.patch,start.x,start.y);
    const Vec2 du0=mesh.differential(J0.z,J0.du);
    const Vec2 dv0=mesh.differential(J0.z,J0.dv);
    Jet J=J0;
    du=du0;
    dv=dv0;
    for(int i=0; true; ++i) {
      if(i > 0) {
        du=mesh.differential(J.z,J.du);
        dv=mesh.differential(J.z,J.dv);
        // Near a silhouette, another point might be seen at z, on the other
        // side of the surface.
        if(cross(du,dv)*cross(du0,dv0) <= 0.0) {
          du=du0;
          dv=dv0;
          return J0;
        }
      }
      Vec2 r=z-mesh.project(J.z).z;
      if(i == 8 || length(r) < 1.0e-10) return J;
      double A=dot(du,du),B=dot(du,dv),C=dot(dv,dv);
      double D=cross(du,dv);
      double p,q;
      if(D*D > 1.0e-6*A*C) {
        p=cross(r,dv)/D;
        q=cross(du,r)/D;
      } else {
        // The surface is seen edge-on.
        double lambda=1.0e-3*(A+C);
        if(lambda <= 1.0e-100) return J;
        double a=dot(du,r),b=dot(dv,r);
        A += lambda;
        C += lambda;
        double f=1.0/(A*C-B*B);
        p=f*(C*a-B*b);
        q=f*(A*b-B*a);
      }
      double u=start.x+limit(J.u+limit(p,0.25)-start.x,0.5);
      double v=start.y+limit(J.v+limit(q,0.25)-start.y,0.5);
      if(u == J.u && v == J.v) return J;
      J=mesh.jet(*s.patch,u,v);
    }
  }

  // How far, in bp, is the surface containing triangle i in front of that
  // containing j, at z?
  Separation operator() (const Vec2& z) const {
    if(mesh.flat(*s.patch) && mesh.flat(*t.patch)) return planar(z);
    Vec2 du,dv;
    Jet S=locate(s,z,du,dv);

    // Find the closest point of the other surface. Unlike the point that is
    // seen at z, this is well defined even where that is seen edge-on.
    double scale=mesh.project(S.z).scale;
    Vec2 start=t.parameters(z);
    Jet T=mesh.jet(*t.patch,start.x,start.y);
    for(int i=0; i < 12; ++i) {
      Vec3 e=S.z-T.z;
      double A=dot(T.du,T.du),B=dot(T.du,T.dv),C=dot(T.dv,T.dv);
      double a=dot(T.du,e),b=dot(T.dv,e);
      if(A*C-B*B <= 1.0e-8*A*C) {
        double lambda=1.0e-3*(A+C);
        if(lambda <= 1.0e-100) break;
        A += lambda;
        C += lambda;
      }
      double f=1.0/(A*C-B*B);
      double u=start.x+limit(T.u+limit(f*(C*a-B*b),0.25)-start.x,0.5);
      double v=start.y+limit(T.v+limit(f*(A*b-B*a),0.25)-start.y,0.5);
      double step=scale*length((u-T.u)*T.du+(v-T.v)*T.dv);
      T=mesh.jet(*t.patch,u,v);
      if(step < 1.0e-6) break;
    }

    // A patch says nothing about the surface beyond its boundary.
    double u=clamp01(T.u);
    double v=clamp01(T.v);
    if(t.patch->triangular && u+v > 1.0) {
      double f=0.5*(u+v-1.0);
      u -= f;
      v -= f;
    }
    if(scale*length((u-T.u)*T.du+(v-T.v)*T.dv) >
       2.0*mesh.scene.surfaceTolerance) return planar(z);

    Vec3 n=cross(T.du,T.dv);
    double r=length(n);
    if(r > 1.0e-6*(dot(T.du,T.du)+dot(T.dv,T.dv))) n=(1.0/r)*n;
    else n=mesh.normal(*t.patch,u,v);
    if(t.side) n=-1.0*n;
    // Near a silhouette, the closest point might belong to the other side.
    if(dot(n,mesh.viewer(T.z)) < 0.0) {
      Vec3 m=cross(S.du,S.dv);
      if(s.side) m=-1.0*m;
      if(s.side != t.side || dot(m,n) <= 0.0) return planar(z);
    }
    // A patch might fold over itself near a corner.
    if(dot(n,t.normal) < 0.0) return planar(z);
    n=scale*n;

    Separation R={dot(n,S.z-T.z),Vec2(),false};
    double D=cross(du,dv);
    if(fabs(D) > 1.0e-6*(dot(du,du)+dot(dv,dv))) {
      double a=dot(n,S.du);
      double b=dot(n,S.dv);
      double f=1.0/D;
      R.gradient=Vec2(f*(a*dv.y-b*du.y),f*(b*du.x-a*dv.x));
      R.regular=true;
    }
    return R;
  }
};

// Return a lower bound, in bp, for the distance between two triangles.
double VectorMesh::gap(const Triangle& s, const Triangle& t) const
{
  Vec3 a[3],b[3];
  double scale=DBL_MAX;
  for(int k=0; k < 3; ++k) {
    const Vertex& p=vertices[corners[s.c[k]].vertex];
    const Vertex& q=vertices[corners[t.c[k]].vertex];
    a[k]=p.v;
    b[k]=q.v;
    scale=std::min(scale,std::min(p.scale,q.scale));
  }
  const Vec3 directions[]={Vec3(1.0,0.0,0.0),Vec3(0.0,1.0,0.0),
                           Vec3(0.0,0.0,1.0),
                           unit(cross(a[1]-a[0],a[2]-a[0])),
                           unit(cross(b[1]-b[0],b[2]-b[0]))};
  double greatest=0.0;
  for(const Vec3& d : directions) {
    double a0=DBL_MAX,a1=-DBL_MAX,b0=DBL_MAX,b1=-DBL_MAX;
    for(int k=0; k < 3; ++k) {
      double x=dot(d,a[k]);
      double y=dot(d,b[k]);
      a0=std::min(a0,x);
      a1=std::max(a1,x);
      b0=std::min(b0,y);
      b1=std::max(b1,y);
    }
    greatest=std::max(greatest,std::max(a0-b1,b0-a1));
  }
  return scale*greatest;
}

// Return a bound, in bp, for the distance between a triangle and the surface
// that it approximates.
double VectorMesh::deviation(const Triangle& t) const
{
  static const double b[4][3]={{0.5,0.5,0.0},{0.0,0.5,0.5},{0.5,0.0,0.5},
                               {1.0/3.0,1.0/3.0,1.0/3.0}};
  const Corner *c[3];
  Vec3 v[3];
  double scale=0.0;
  for(int k=0; k < 3; ++k) {
    c[k]=&corners[t.c[k]];
    v[k]=vertices[c[k]->vertex].v;
    scale=std::max(scale,vertices[c[k]->vertex].scale);
  }
  const VectorPatch& p=patches[c[0]->patch];
  if(flat(p)) return 0.0;
  Vec3 n=unit(cross(v[1]-v[0],v[2]-v[0]));
  double worst=0.0;
  for(int i=0; i < 4; ++i) {
    double u=0.0,w=0.0;
    for(int k=0; k < 3; ++k) {
      u += b[i][k]*c[k]->u;
      w += b[i][k]*c[k]->v;
    }
    worst=std::max(worst,fabs(dot(n,jet(p,u,w).z-v[0])));
  }
  return 2.0*scale*worst;
}

void VectorMesh::Extent::add(const Separation& s)
{
  double h=fabs(s.value);
  if(h <= depthFuzz) return;
  double g=s.regular ? length(s.gradient) : 0.0;
  double& e=s.value > 0.0 ? earlier : later;
  e=std::max(e,g > 1.0e-6 ? h/g : DBL_MAX);
}

// Trace the curve along which two surfaces intersect within the triangle with
// vertices z, given their separation s there. Append to edges the sides of the
// triangle along which they coincide.
void VectorMesh::trace(const Comparison& compare, const Vec2 *z,
                       const Separation *s, Index contact, Extent& extent,
                       vector<Segment>& segments, vector<Segment>& edges) const
{
  // Don't resolve anything smaller than this, in bp.
  const double smallest=25.0*scene.outlineTolerance;
  const double largest=20.0*scene.surfaceTolerance;

  int sign[3];
  int positive=0,negative=0;
  double L=0.0;
  double least=DBL_MAX;
  double slope=DBL_MAX;
  double bend=0.0; // Bound for the change in the gradient
  bool regular=true;
  for(int k=0; k < 3; ++k) {
    double h=s[k].value;
    sign[k]=h > zero ? 1 : (h < -zero ? -1 : 0);
    if(sign[k] > 0) ++positive;
    if(sign[k] < 0) ++negative;
    least=std::min(least,fabs(h));
    slope=std::min(slope,length(s[k].gradient));
    if(!s[k].regular) regular=false;
    int l=(k+1)%3;
    L=std::max(L,length(z[l]-z[k]));
    bend=std::max(bend,length(s[l].gradient-s[k].gradient));
  }
  if(!regular) bend=DBL_MAX;

  bool divide=L > smallest;
  if(divide) {
    if(positive == 3 || negative == 3) {
      if(regular ? least > bend*L : least > 4.0*L) return;
    } else if(positive == 0 && negative == 0) divide=false;
    else if(regular && L <= largest && positive && negative &&
            2.0*bend < slope) divide=false;
  }

  if(divide) {
    // Bisect the longest side.
    int k=0;
    for(int l=1; l < 3; ++l)
      if(length(z[(l+1)%3]-z[l]) > length(z[(k+1)%3]-z[k])) k=l;
    int l=(k+1)%3;
    Vec2 m=0.5*(z[k]+z[l]);
    Separation S=compare(m);
    extent.add(S);
    for(int i=0; i < 2; ++i) {
      Vec2 Z[3]={z[0],z[1],z[2]};
      Separation R[3]={s[0],s[1],s[2]};
      Z[i ? k : l]=m;
      R[i ? k : l]=S;
      trace(compare,Z,R,contact,extent,segments,edges);
    }
    return;
  }

  if(!positive || !negative) {
    if(positive || negative)
      for(int k=0; k < 3; ++k) {
        int l=(k+1)%3;
        if(sign[k] == 0 && sign[l] == 0 && length(z[l]-z[k]) > 1.0e-6) {
          Segment e={z[k],z[l],contact};
          edges.push_back(e);
        }
      }
    return;
  }

  // Find where the curve crosses the sides.
  Vec2 e[2];
  int n=0;
  for(int k=0; k < 3; ++k) {
    if(sign[k] == 0) e[n++]=z[k];
    int l=(k+1)%3;
    if(sign[k]*sign[l] >= 0) continue;
    // Proceed in the same direction for either triangle that has this side.
    bool forward=z[k].x < z[l].x || (z[k].x == z[l].x && z[k].y < z[l].y);
    const Vec2& p=z[forward ? k : l];
    const Vec2& q=z[forward ? l : k];
    double g0=s[forward ? k : l].value;
    double g1=s[forward ? l : k].value;
    double a=0.0,b=1.0;
    double t=0.5;
    int last=0;
    double tolerance=0.001*scene.outlineTolerance/std::max(length(q-p),1.0e-9);
    // Apply the Illinois variant of the method of false position.
    for(int i=0; i < 60 && b-a > tolerance; ++i) {
      double previous=t;
      t=(a*g1-b*g0)/(g1-g0);
      if(!(t > a && t < b)) t=0.5*(a+b);
      if(i > 0 && fabs(t-previous) < 0.1*tolerance) break;
      double g=compare(interp(p,q,t)).value;
      if(fabs(g) <= zero) break;
      if((g > 0.0) == (g1 > 0.0)) {
        b=t; g1=g;
        if(last == 1) g0 *= 0.5;
        last=1;
      } else {
        a=t; g0=g;
        if(last == -1) g1 *= 0.5;
        last=-1;
      }
    }
    e[n++]=interp(p,q,t);
  }
  if(n < 2) return;

  // Approximate the curve between these points.
  std::function<void(const Vec2&, const Vec2&, int)> join=
    [&](const Vec2& a, const Vec2& b, int depth) {
      double L=length(b-a);
      if(depth > 0 && L > smallest) {
        Vec2 m=0.5*(a+b);
        Separation S=compare(m);
        double g=length(S.gradient);
        if(S.regular && fabs(S.value) > 0.5*scene.outlineTolerance*g &&
           fabs(S.value) < 0.5*L*g) {
          m=m-(S.value/(g*g))*S.gradient;
          join(a,m,depth-1);
          join(m,b,depth-1);
          return;
        }
      }
      Segment e={a,b,contact};
      segments.push_back(e);
    };
  join(e[0],e[1],4);
}

// Link segments into curves, simplify these, and cut the triangles along them.
// Since both surfaces are cut along the same curve, no gap appears.
void VectorMesh::link(const vector<Contact>& C,
                      const vector<Segment>& segments, Cuts& cuts) const
{
  // Identify points of the same cluster that are closer together than this.
  const double weld=0.05*scene.outlineTolerance;
  struct Node {
    Vec2 z;
    Index cluster;
    vector<Index> next; // Indices of incident links
  };
  struct Link {
    Index a,b;
    Index contact;
    bool used;
  };
  vector<Node> nodes;
  vector<Link> links;
  unordered_map<Key,vector<Index>,KeyHash> cells;
  auto node=[&](const Vec2& z, Index cluster) {
    int64_t x=(int64_t) floor(z.x/weld);
    int64_t y=(int64_t) floor(z.y/weld);
    for(int64_t X=x-1; X <= x+1; ++X)
      for(int64_t Y=y-1; Y <= y+1; ++Y) {
        auto p=cells.find(Key(X,Y,cluster));
        if(p == cells.end()) continue;
        for(Index q : p->second)
          if(length(nodes[q].z-z) <= weld) return q;
      }
    Node N;
    N.z=z;
    N.cluster=cluster;
    Index q=nodes.size();
    nodes.push_back(N);
    cells[Key(x,y,cluster)].push_back(q);
    return q;
  };
  for(const Segment& s : segments) {
    Index cluster=C[s.contact].cluster;
    Index a=node(s.a,cluster);
    Index b=node(s.b,cluster);
    if(a == b) continue;
    Index k=links.size();
    Link l={a,b,s.contact,false};
    links.push_back(l);
    nodes[a].next.push_back(k);
    nodes[b].next.push_back(k);
  }

  auto follow=[&](Index start, Index k) {
    Polygon P(1,nodes[start].z);
    vector<Index> touched;
    Index a=start;
    while(true) {
      Link& l=links[k];
      l.used=true;
      touched.push_back(C[l.contact].i);
      touched.push_back(C[l.contact].j);
      a=l.a == a ? l.b : l.a;
      if(a == start) break;
      P.push_back(nodes[a].z);
      const vector<Index>& next=nodes[a].next;
      if(next.size() != 2) break;
      k=next[0] == k ? next[1] : next[0];
      if(links[k].used) break;
    }

    // Simplify the curve.
    const double tolerance=scene.outlineTolerance;
    size_t n=P.size();
    if(a == start) {
      simplify(P,tolerance);
      if(P.size() < 3) return;
      P.push_back(P[0]);
    } else {
      vector<char> keep(n,0);
      keep[0]=keep[n-1]=1;
      reduce(P,0,n-1,tolerance,keep);
      size_t m=0;
      for(size_t i=0; i < n; ++i)
        if(keep[i]) P[m++]=P[i];
      P.resize(m);
      if(m == 2 && length(P[1]-P[0]) < scene.outlineTolerance) return;
    }

    // Divide it among the triangles that it crosses.
    std::sort(touched.begin(),touched.end());
    touched.erase(std::unique(touched.begin(),touched.end()),touched.end());
    vector<Grid::Box> box;
    for(Index i : touched) {
      Grid::Box B={DBL_MAX,DBL_MAX,-DBL_MAX,-DBL_MAX};
      for(int k=0; k < 3; ++k) {
        Vec2 z=point(triangles[i],k).z;
        B.x0=std::min(B.x0,z.x);
        B.y0=std::min(B.y0,z.y);
        B.x1=std::max(B.x1,z.x);
        B.y1=std::max(B.y1,z.y);
      }
      box.push_back(B);
    }
    Grid grid(box);
    vector<Index> found;
    for(size_t i=1; i < P.size(); ++i) {
      const Vec2& p=P[i-1];
      const Vec2& q=P[i];
      double L=length(q-p);
      grid.find(found,std::min(p.x,q.x),std::min(p.y,q.y),
                std::max(p.x,q.x),std::max(p.y,q.y));
      for(Index f : found) {
        const Triangle& t=triangles[touched[f]];
        Vec2 z[3];
        for(int k=0; k < 3; ++k) z[k]=point(t,k).z;
        double a,b;
        if(!clip(z,p,q,a,b)) continue;
        // Disregard a triangle of which the curve clips only a corner.
        if((b-a)*L < 0.25*scene.outlineTolerance) continue;
        Cut c={interp(p,q,a),interp(p,q,b)};
        cuts[touched[f]].push_back(c);
      }
    }
  };

  // Begin at the ends of curves; whatever remains is closed.
  for(size_t i=0; i < nodes.size(); ++i)
    if(nodes[i].next.size() != 2)
      for(Index k : nodes[i].next)
        if(!links[k].used) follow(i,k);
  for(size_t k=0; k < links.size(); ++k)
    if(!links[k].used) follow(links[k].a,k);
}

// Does the surface end or bend abruptly at edge k of triangle i?
bool VectorMesh::creased(Index i, int k) const
{
  Index N=neighbors[3*(size_t) i+k].triangle;
  if(N == none) return true;
  const Triangle& s=triangles[i];
  const Triangle& t=triangles[N];
  for(int l=0; l < 3; ++l)
    for(int m : {k,(k+1)%3}) {
      const Corner& a=corners[s.c[m]];
      const Corner& b=corners[t.c[l]];
      if(a.vertex == b.vertex && fabs(dot(a.normal,b.normal)) < 0.98)
        return true;
    }
  return false;
}

// Given pairs of triangles with overlapping bounding boxes, determine which lie
// close together and where they are to be cut.
void VectorMesh::findContacts(vector<Contact>& C, Cuts& cuts)
{
  double scale=0.0;
  for(const Vertex& v : vertices) scale=std::max(scale,v.scale);
  zero=1.0e-9+1.0e-5*fuzz*scale;
  // Parallel surfaces that are nowhere further apart than this are intended to
  // coincide.
  const double tolerance=1.5*scene.surfaceTolerance;

  vector<double> error(triangles.size(),-1.0);
  auto bound=[&](Index i) {
    if(error[i] < 0.0) error[i]=deviation(triangles[i]);
    return error[i];
  };

  // Where a surface folds over, or its patches are smaller than the error in
  // approximating them, parts of it that are connected nearby can overlap.
  // These don't pass through each other.
  const double vicinity=4.0*scene.surfaceTolerance;
  vector<Index> first,incident; // Triangles incident to each vertex
  vector<Index> adjoining;
  // Find the triangles that share with triangle i a side near the polygon P.
  auto adjoin=[&](Index i, const Polygon& P) {
    adjoining.clear();
    const Triangle& t=triangles[i];
    for(int k=0; k < 3; ++k) {
      Index a=corners[t.c[k]].vertex;
      Index b=corners[t.c[(k+1)%3]].vertex;
      Polygon side={vertices[a].z,vertices[b].z};
      if(!near(side,P,vicinity)) continue;
      if(first[b+1]-first[b] < first[a+1]-first[a]) std::swap(a,b);
      for(Index l=first[a]; l < first[a+1]; ++l) {
        const Triangle& u=triangles[incident[l]];
        if(corners[u.c[0]].vertex == b || corners[u.c[1]].vertex == b ||
           corners[u.c[2]].vertex == b) adjoining.push_back(incident[l]);
      }
    }
  };
  // The first triangle found of those connected to a triangle near a square
  unordered_map<Key,Index,KeyHash> representative;
  vector<Index> visited,open[2];
  Index visit=0;
  // Can one get from triangle i to j without moving much further than vicinity
  // from their intersection P?
  auto connected=[&](Index i, Index j, const Polygon& P) {
    if(first.empty()) {
      size_t n=triangles.size();
      first.assign(vertices.size()+1,0);
      incident.resize(3*n);
      visited.assign(n,0);
      for(const Triangle& t : triangles)
        for(int k=0; k < 3; ++k) ++first[corners[t.c[k]].vertex];
      Index sum=0;
      for(Index& f : first) f=sum += f;
      for(size_t l=0; l < n; ++l)
        for(int k=0; k < 3; ++k)
          incident[--first[corners[triangles[l].c[k]].vertex]]=l;
    }

    double x0=DBL_MAX,y0=DBL_MAX,x1=-DBL_MAX,y1=-DBL_MAX;
    for(const Vec2& z : P) {
      x0=std::min(x0,z.x);
      y0=std::min(y0,z.y);
      x1=std::max(x1,z.x);
      y1=std::max(y1,z.y);
    }
    if(std::max(x1-x0,y1-y0) <= vicinity) {
      // There might be many small triangles here, so search only once from each
      // square of a grid.
      int64_t x=(int64_t) floor(0.5*(x0+x1)/vicinity);
      int64_t y=(int64_t) floor(0.5*(y0+y1)/vicinity);
      if(!representative.count(Key(x,y,i))) {
        Vec2 z(x*vicinity,y*vicinity);
        Polygon square={z,z+Vec2(vicinity,0.0),z+Vec2(vicinity,vicinity),
                        z+Vec2(0.0,vicinity)};
        representative[Key(x,y,i)]=i;
        open[0].assign(1,i);
        while(!open[0].empty()) {
          Index k=open[0].back();
          open[0].pop_back();
          adjoin(k,square);
          for(Index N : adjoining)
            if(representative.insert(std::make_pair(Key(x,y,N),i)).second)
              open[0].push_back(N);
        }
      }
      auto p=representative.find(Key(x,y,j));
      return p != representative.end() &&
        p->second == representative[Key(x,y,i)];
    }

    // Search from both triangles at once, always from the one that has reached
    // fewer others, until the searches meet.
    visit += 2;
    size_t next[2]={0,0};
    for(int l=0; l < 2; ++l) {
      open[l].assign(1,l == 0 ? i : j);
      visited[open[l][0]]=visit+l;
    }
    while(next[0] < open[0].size() && next[1] < open[1].size()) {
      int l=open[0].size() <= open[1].size() ? 0 : 1;
      adjoin(open[l][next[l]++],P);
      for(Index N : adjoining) {
        if(visited[N] == visit+1-l) return true;
        if(visited[N] == visit+l) continue;
        visited[N]=visit+l;
        open[l].push_back(N);
      }
    }
    return false;
  };

  unordered_map<Key,Index,KeyHash> index;
  size_t n=0;
  for(size_t k=0; k < C.size(); ++k) {
    Contact c=C[k];
    const Triangle& s=triangles[c.i];
    const Triangle& t=triangles[c.j];
    Vec2 A[3],B[3];
    for(int l=0; l < 3; ++l) {
      A[l]=point(s,l).z;
      B[l]=point(t,l).z;
    }
    intersect(A,B,c.P);
    if(c.P.size() < 3 || area(c.P) < areaFuzz) continue;
    Comparison compare(*this,s,t);
    double low=DBL_MAX,high=-DBL_MAX;
    for(const Vec2& z : c.P) {
      double h=compare.planar(z).value;
      low=std::min(low,h);
      high=std::max(high,h);
    }
    double closest=std::max(low,-high);
    double reach=std::max(tolerance,bound(c.i)+bound(c.j));
    if(closest > reach) continue;
    // Where surfaces are seen nearly edge-on, a triangle might be close to the
    // plane that contains another, but far from the triangle itself.
    if(joined(s,t) && gap(s,t) > reach) continue;
    // Distinct surfaces might share an edge and yet pass through each other.
    if(surface(s) == surface(t) && joined(s,t) &&
       connected(c.i,c.j,c.P)) {
      cutPlanar(c.i,c.j,c.P,cuts);
      continue;
    }
    for(const Vec2& z : c.P) c.s.push_back(compare(z));
    c.parallel=fabs(dot(unit(compare.s.normal),unit(compare.t.normal))) > 0.98;
    c.cluster=n;
    index[Key(c.i,c.j)]=n;
    C[n++]=c;
  }
  C.resize(n);
  if(n == 0) return;

  // Gather adjoining contacts into clusters. Within a single surface, the order
  // of the triangles doesn't indicate which sheet they belong to, so determine
  // whether this is reversed from one contact to the next.
  vector<Index> parent(n),count(n,1);
  vector<char> reversed(n,0); // With respect to the parent
  for(size_t k=0; k < n; ++k) parent[k]=k;
  auto root=[&](Index k, bool& flipped) {
    while(parent[k] != k) {
      if(reversed[k]) flipped=!flipped;
      k=parent[k];
    }
    return k;
  };
  for(size_t k=0; k < n; ++k) {
    // Move to an adjacent triangle of either surface or both.
    Index N[2][4]={{C[k].i},{C[k].j}};
    for(int l=0; l < 2; ++l)
      for(int m=0; m < 3; ++m)
        N[l][m+1]=creased(N[l][0],m) ? none :
          neighbors[3*(size_t) N[l][0]+m].triangle;
    for(Index i : N[0])
      for(Index j : N[1]) {
        if(i == none || j == none) continue;
        auto p=index.find(pairKey(i,j));
        if(p == index.end()) continue;
        bool flipped=i > j;
        Index a=root(k,flipped);
        Index b=root(p->second,flipped);
        if(a == b) continue;
        if(count[a] > count[b]) std::swap(a,b);
        parent[a]=b;
        reversed[a]=flipped;
        count[b] += count[a];
      }
  }
  vector<double> low(n,0.0),high(n,0.0);
  vector<double> balance(n,0.0); // Area where parallel, less that elsewhere
  for(size_t k=0; k < n; ++k) {
    C[k].flipped=false;
    Index r=C[k].cluster=root(k,C[k].flipped);
    balance[r] += C[k].parallel ? area(C[k].P) : -area(C[k].P);
    for(const Separation& s : C[k].s) {
      double h=C[k].flipped ? -s.value : s.value;
      low[r]=std::min(low[r],h);
      high[r]=std::max(high[r],h);
    }
  }

  vector<Extent> extent(n);
  vector<std::pair<Index,Cut> > pending; // Cuts along the sides of triangles
  vector<Segment> segments,edges;
  for(size_t k=0; k < n; ++k) {
    const Contact& c=C[k];
    double l=low[c.cluster];
    double h=high[c.cluster];
    // Surfaces that are intended to coincide shouldn't cut each other to
    // pieces, but if one is consistently in front, respect that, unless they
    // are joined copies of a surface, too close together to distinguish. A
    // surface isn't intended to coincide with itself.
    if(surface(triangles[c.i]) != surface(triangles[c.j]) &&
       balance[c.cluster] > 0.0 && -l <= tolerance && h <= tolerance &&
       ((l < -depthFuzz) == (h > depthFuzz) ||
        (joined(triangles[c.i],triangles[c.j]) &&
         std::max(-l,h) <= scene.outlineTolerance))) {
      contacts[Key(c.i,c.j)]=LATER;
      continue;
    }
    contacts[Key(c.i,c.j)]=CROSSING;
    Extent e;
    for(const Separation& s : c.s) e.add(s);
    Comparison compare(*this,triangles[c.i],triangles[c.j]);
    for(size_t m=2; m < c.P.size(); ++m) {
      Vec2 z[3]={c.P[0],c.P[m-1],c.P[m]};
      Separation s[3]={c.s[0],c.s[m-1],c.s[m]};
      trace(compare,z,s,k,e,segments,edges);
    }
    if(c.flipped) std::swap(e.earlier,e.later);
    Extent& E=extent[c.cluster];
    E.earlier=std::max(E.earlier,e.earlier);
    E.later=std::max(E.later,e.later);

    // Combine edges that were divided.
    for(size_t i=0; i < edges.size(); ++i) {
      Segment e=edges[i];
      for(size_t j=0; j < i;) {
        const Segment& f=edges[j];
        Vec2 d=f.b-f.a;
        double L=length(d);
        d=(1.0/L)*d;
        double a=dot(e.a-f.a,d),b=dot(e.b-f.a,d);
        if(fabs(cross(d,e.a-f.a)) > 1.0e-6 ||
           fabs(cross(d,e.b-f.a)) > 1.0e-6 ||
           std::max(a,b) < -1.0e-6 || std::min(a,b) > L+1.0e-6) {
          ++j;
          continue;
        }
        double low=std::min(0.0,std::min(a,b));
        double high=std::max(L,std::max(a,b));
        Vec2 o=f.a;
        e.a=o+low*d;
        e.b=o+high*d;
        // Combine the result with any others.
        edges.erase(edges.begin()+j);
        --i;
        j=0;
      }
      edges[i]=e;
    }
    for(const Segment& e : edges) {
      if(length(e.b-e.a) < 1.0e-5) continue;
      Cut u={e.a,e.b};
      pending.push_back(std::make_pair((Index) k,u));
    }
    edges.clear();
  }

  // If one surface is in front everywhere, except perhaps in a strip too
  // narrow to be seen, there is no need to cut either of them.
  const double narrow=2.0*scene.outlineTolerance;
  auto crossing=[&](Index k) {
    const Extent& E=extent[C[k].cluster];
    return (E.earlier > narrow) == (E.later > narrow);
  };
  for(size_t k=0; k < n; ++k) {
    Proximity& p=contacts[Key(C[k].i,C[k].j)];
    if(p == CROSSING && !crossing(k))
      p=(extent[C[k].cluster].earlier > narrow) != C[k].flipped ?
        EARLIER : LATER;
  }
  for(const auto& p : pending) {
    if(!crossing(p.first)) continue;
    cuts[C[p.first].i].push_back(p.second);
    cuts[C[p.first].j].push_back(p.second);
  }
  size_t l=0;
  for(size_t k=0; k < segments.size(); ++k)
    if(crossing(segments[k].contact)) segments[l++]=segments[k];
  segments.resize(l);

  link(C,segments,cuts);
}

// Divide triangles i and j, with intersection P in the image, where they pass
// through each other.
void VectorMesh::cutPlanar(Index i, Index j, const Polygon& P,
                           Cuts& cuts) const
{
  const Triangle& s=triangles[i];
  const Triangle& t=triangles[j];
  Plane a(point(s,0),point(s,1),point(s,2));
  Plane b(point(t,0),point(t,1),point(t,2));
  double scale=vertices[corners[s.c[0]].vertex].depthscale;
  double low=0.0,high=0.0;
  vector<double> d(P.size());
  for(size_t k=0; k < P.size(); ++k) {
    d[k]=scale*(a(P[k])-b(P[k]));
    low=std::min(low,d[k]);
    high=std::max(high,d[k]);
  }
  if(low >= -depthFuzz || high <= depthFuzz) return;
  Vec2 e[2];
  int n=0;
  for(size_t k=0; k < P.size() && n < 2; ++k) {
    size_t l=(k+1)%P.size();
    if((d[k] > 0.0) != (d[l] > 0.0))
      e[n++]=interp(P[k],P[l],d[k]/(d[k]-d[l]));
  }
  if(n < 2 || length(e[1]-e[0]) < 1.0e-5) return;
  Cut c={e[0],e[1]};
  cuts[i].push_back(c);
  cuts[j].push_back(c);
}

// Divide triangles along the curves where surfaces pass through each other.
void VectorMesh::cutIntersections()
{
  for(size_t i=0; i < triangles.size(); ++i) triangles[i].origin=i;
  Cuts cuts;
  vector<Contact> C;
  overlapping([&](Index i, Index j) {
    const Triangle& s=triangles[i];
    const Triangle& t=triangles[j];
    if(surface(s) == surface(t) && joined(s,t))
      for(int k=0; k < 3; ++k)
        for(int l=0; l < 3; ++l)
          if(corners[s.c[k]].vertex == corners[t.c[l]].vertex) return;
    Contact c;
    c.i=i;
    c.j=j;
    C.push_back(c);
  });
  findContacts(C,cuts);
  cut(cuts);
}

// A triangle, divided into smaller ones so that given segments are composed of
// their sides
struct Subdivision {
  // Points and segments, in bp, that are closer together than this coincide.
  static constexpr double fuzz=1.0e-6;

  struct Node {
    Vec2 z;
    int edge;     // Edge containing this node (3: interior, 4: a corner)
    Index vertex; // of the mesh, once known
  };
  struct Piece {
    Index n[3];   // Counterclockwise
  };
  vector<Node> nodes;
  vector<Piece> pieces;
  vector<Key> fixed; // Sides that belong to a segment

  // The vertices must be in counterclockwise order; let edge k join z[k] to
  // z[(k+1)%3].
  Subdivision(const Vec2 *z) {
    for(int k=0; k < 3; ++k) {
      Node N={z[k],4,none};
      nodes.push_back(N);
    }
    Piece p={{0,1,2}};
    pieces.push_back(p);
  }

  const Vec2& z(Index i) const {return nodes[i].z;}
  double turn(Index a, Index b, Index c) const {
    return cross(z(a),z(b),z(c));
  }
  bool isFixed(Index a, Index b) const {
    return std::find(fixed.begin(),fixed.end(),pairKey(a,b)) != fixed.end();
  }
  // Return the piece with the directed side from a to b, and its position.
  Index find(Index a, Index b, int& k) const {
    for(size_t i=0; i < pieces.size(); ++i)
      for(k=0; k < 3; ++k)
        if(pieces[i].n[k] == a && pieces[i].n[(k+1)%3] == b) return i;
    return none;
  }

  // Does side (a,b) lie along an edge of the original triangle?
  int edge(Index a, Index b) const {
    for(int e=0; e < 3; ++e)
      if(onEdge(a,e) && onEdge(b,e)) return e;
    return 3;
  }
  bool onEdge(Index i, int e) const {
    return nodes[i].edge == e ||
      (nodes[i].edge == 4 && ((int) i == e || (int) i == (e+1)%3));
  }

  // Add a node on the side from a to b.
  Index divide(Index a, Index b, Vec2 q) {
    Vec2 d=z(b)-z(a);
    q=z(a)+(dot(q-z(a),d)/dot(d,d))*d;
    Node N={q,edge(a,b),none};
    Index c=nodes.size();
    nodes.push_back(N);
    for(int side=0; side < 2; ++side) {
      int k;
      Index i=find(a,b,k);
      if(i != none) {
        Piece p=pieces[i];
        pieces[i].n[(k+1)%3]=c;
        p.n[k]=c;
        pieces.push_back(p);
      }
      std::swap(a,b);
    }
    auto p=std::find(fixed.begin(),fixed.end(),pairKey(a,b));
    if(p != fixed.end()) {
      *p=pairKey(a,c);
      fixed.push_back(pairKey(c,b));
    }
    return c;
  }

  // Add a node at q.
  Index insert(const Vec2& q) {
    for(size_t i=0; i < nodes.size(); ++i)
      if(length(z(i)-q) < 8.0*fuzz) return i;
    // Find the piece that contains q.
    Index best=none;
    int side=0;
    double greatest=-DBL_MAX;
    for(size_t i=0; i < pieces.size(); ++i) {
      double least=DBL_MAX;
      int l=0;
      for(int k=0; k < 3; ++k) {
        const Vec2& a=z(pieces[i].n[k]);
        const Vec2& b=z(pieces[i].n[(k+1)%3]);
        double h=cross(a,b,q)/length(b-a);
        if(h < least) {
          least=h;
          l=k;
        }
      }
      if(least > greatest) {
        greatest=least;
        best=i;
        side=l;
      }
    }
    Piece p=pieces[best];
    if(greatest < fuzz) return divide(p.n[side],p.n[(side+1)%3],q);
    Node N={q,3,none};
    Index c=nodes.size();
    nodes.push_back(N);
    for(int k=0; k < 3; ++k) {
      Piece r={{p.n[k],p.n[(k+1)%3],c}};
      if(k == 0) pieces[best]=r;
      else pieces.push_back(r);
    }
    return c;
  }

  // Replace the side from a to b by the other diagonal, from c to d, of the
  // quadrilateral formed by the pieces that share it, if that is convex.
  bool flip(Index a, Index b, Index& c, Index& d) {
    int k,l;
    Index i=find(a,b,k);
    Index j=find(b,a,l);
    if(i == none || j == none) return false;
    c=pieces[i].n[(k+2)%3];
    d=pieces[j].n[(l+2)%3];
    double least=fuzz*length(z(d)-z(c));
    if(turn(c,d,b) <= least || turn(d,c,a) <= least) return false;
    Piece p={{c,d,b}},q={{d,c,a}};
    pieces[i]=p;
    pieces[j]=q;
    return true;
  }

  // Do segments (a,b) and (c,d), which have no point in common, cross?
  bool crosses(Index a, Index b, Index c, Index d) const {
    if(a == c || a == d || b == c || b == d) return false;
    return (turn(a,b,c) > 0.0) != (turn(a,b,d) > 0.0) &&
      (turn(c,d,a) > 0.0) != (turn(c,d,b) > 0.0);
  }

  // Ensure that the segment from a to b is composed of sides.
  void join(Index a, Index b) {
    vector<Key> stack(1,Key(a,b));
    // This limit is only a precaution.
    for(size_t count=0; !stack.empty() && count < 1000; ++count) {
      Key s=stack.back();
      stack.pop_back();
      a=s.a;
      b=s.b;
      int k;
      if(a == b || isFixed(a,b)) continue;
      if(find(a,b,k) != none || find(b,a,k) != none) {
        fixed.push_back(pairKey(a,b));
        continue;
      }
      // Does the segment pass through a node or cross another segment?
      Index middle=none;
      Vec2 d=z(b)-z(a);
      double L=length(d);
      for(size_t i=0; i < nodes.size() && middle == none; ++i) {
        if(i == a || i == b) continue;
        double t=dot(z(i)-z(a),d)/L;
        if(t > 0.0 && t < L && fabs(cross(d,z(i)-z(a))) < fuzz*L) middle=i;
      }
      for(size_t i=0; i < fixed.size() && middle == none; ++i) {
        Index c=fixed[i].a;
        Index e=fixed[i].b;
        if(!crosses(a,b,c,e)) continue;
        double f=turn(a,b,c);
        double g=turn(a,b,e);
        Vec2 q=interp(z(c),z(e),f/(f-g));
        for(Index n : {a,b,c,e})
          if(length(z(n)-q) < 8.0*fuzz) middle=n;
        if(middle == none) middle=divide(c,e,q);
        else if(middle == a || middle == b) middle=none;
      }
      if(middle != none) {
        stack.push_back(Key(middle,b));
        stack.push_back(Key(a,middle));
        continue;
      }

      // Exchange the sides that cross the segment.
      vector<Key> crossing;
      for(const Piece& p : pieces)
        for(int k=0; k < 3; ++k) {
          Index c=p.n[k];
          Index e=p.n[(k+1)%3];
          if(c < e && crosses(a,b,c,e)) crossing.push_back(Key(c,e));
        }
      size_t limit=4*crossing.size()*crossing.size()+8;
      for(size_t i=0; i < crossing.size() && i < limit; ++i) {
        Index c,e;
        Key s=crossing[i];
        if(isFixed(s.a,s.b)) continue;
        if(!flip(s.a,s.b,c,e)) crossing.push_back(s);
        else if(crosses(a,b,c,e)) crossing.push_back(Key(c,e));
      }
      if(find(a,b,k) != none || find(b,a,k) != none)
        fixed.push_back(pairKey(a,b));
    }
  }

  void add(const Vec2& p, const Vec2& q) {
    Index a=insert(p);
    join(a,insert(q));
  }

  // Avoid slivers where possible, by making the triangulation Delaunay except
  // at fixed sides.
  void improve() {
    for(int pass=0; pass < 8; ++pass) {
      bool changed=false;
      for(size_t i=0; i < pieces.size(); ++i)
        for(int k=0; k < 3; ++k) {
          Index a=pieces[i].n[k];
          Index b=pieces[i].n[(k+1)%3];
          Index c=pieces[i].n[(k+2)%3];
          int l;
          Index j=find(b,a,l);
          if(a > b || j == none || isFixed(a,b)) continue;
          Index d=pieces[j].n[(l+2)%3];
          // Compare the sum of the angles opposite this side with pi.
          Vec2 p=z(a)-z(c),q=z(b)-z(c),r=z(b)-z(d),s=z(a)-z(d);
          double e=cross(p,q)*dot(r,s)+dot(p,q)*cross(r,s);
          double size=length(p)*length(q)*length(r)*length(s);
          if(e < -1.0e-9*size && flip(a,b,c,d)) changed=true;
        }
      if(!changed) break;
    }
  }
};

// Divide triangles along the given segments, maintaining a conforming mesh.
void VectorMesh::cut(const Cuts& cuts)
{
  if(cuts.empty()) return;
  const double fuzz=8.0*Subdivision::fuzz;

  // New vertices on the edges of the original mesh
  unordered_map<Key,vector<Index>,KeyHash> edgePoints;
  // The index of the vertex that is seen at z on an edge, creating it if there
  // isn't already one there.
  auto edgeVertex=[&](Index a, Index b, const Vec2& z) {
    if(a > b) std::swap(a,b);
    vector<Index>& E=edgePoints[Key(a,b)];
    for(Index e : E)
      if(length(vertices[e].z-z) < fuzz) return e;
    Vec2 d=vertices[b].z-vertices[a].z;
    double L=dot(d,d);
    double s=L > 0.0 ? dot(z-vertices[a].z,d)/L : 0.0;
    Vertex V=vertices[a];
    const Vertex& B=vertices[b];
    V.depth=interp(V.depth,B.depth,s);
    V.z=interp(V.z,B.z,s);
    V.v=interp(V.v,B.v,s);
    Index e=vertices.size();
    vertices.push_back(V);
    E.push_back(e);
    return e;
  };

  // The vertices of a triangle, in counterclockwise order
  auto oriented=[&](const Triangle& t, Index *v, int *c) {
    bool forward=cross(point(t,0).z,point(t,1).z,point(t,2).z) >= 0.0;
    for(int k=0; k < 3; ++k) {
      c[k]=forward ? k : 2-k;
      v[k]=corners[t.c[c[k]]].vertex;
    }
    return forward;
  };

  unordered_map<Index,Subdivision> divided;
  for(const auto& c : cuts) {
    Index v[3];
    int order[3];
    oriented(triangles[c.first],v,order);
    Vec2 z[3];
    for(int k=0; k < 3; ++k) z[k]=vertices[v[k]].z;
    Subdivision D(z);
    for(const Cut& s : c.second) {
      double a,b;
      if(!clip(z,s.a,s.b,a,b) || (b-a)*length(s.b-s.a) < fuzz) continue;
      Vec2 p=interp(s.a,s.b,a);
      Vec2 q=interp(s.a,s.b,b);
      bool redundant=false; // Does this lie along an edge of the triangle?
      for(int k=0; k < 3; ++k) {
        Vec2 d=z[(k+1)%3]-z[k];
        double least=fuzz*length(d);
        if(fabs(cross(d,p-z[k])) < least && fabs(cross(d,q-z[k])) < least)
          redundant=true;
      }
      if(!redundant) D.add(p,q);
    }
    if(D.nodes.size() == 3) continue;
    for(Subdivision::Node& N : D.nodes)
      if(N.edge < 3) N.vertex=edgeVertex(v[N.edge],v[(N.edge+1)%3],N.z);
    divided.insert(std::make_pair(c.first,D));
  }

  // Construct the new triangles.
  vector<Triangle> result;
  size_t n=triangles.size();
  for(size_t i=0; i < n; ++i) {
    const Triangle t=triangles[i];
    Index v[3];
    int order[3];
    bool forward=oriented(t,v,order);
    const vector<Index> *E[3];
    bool any=false;
    for(int k=0; k < 3; ++k) {
      auto e=edgePoints.find(pairKey(v[k],v[(k+1)%3]));
      E[k]=e == edgePoints.end() ? nullptr : &e->second;
      if(E[k]) any=true;
    }
    auto p=divided.find(i);
    if(!any && p == divided.end()) {
      result.push_back(t);
      continue;
    }

    Vec2 z[3];
    for(int k=0; k < 3; ++k) z[k]=vertices[v[k]].z;
    double area=cross(z[0],z[1],z[2]);
    if(area == 0.0) continue; // This triangle is invisible.
    Subdivision D=p == divided.end() ? Subdivision(z) : p->second;
    // Conform to the neighbors of this triangle.
    for(int k=0; k < 3; ++k) {
      if(!E[k]) continue;
      for(Index e : *E[k]) {
        bool found=false;
        for(const Subdivision::Node& N : D.nodes)
          if(N.vertex == e) found=true;
        if(found) continue;
        // Find the side that contains this vertex.
        const Vec2& q=vertices[e].z;
        Vec2 d=z[(k+1)%3]-z[k];
        double s=dot(q-z[k],d);
        for(const Subdivision::Piece& P : D.pieces) {
          bool done=false;
          for(int l=0; l < 3 && !done; ++l) {
            Index a=P.n[l];
            Index b=P.n[(l+1)%3];
            if(D.edge(a,b) == k && dot(D.z(a)-z[k],d) < s &&
               s < dot(D.z(b)-z[k],d)) {
              D.nodes[D.divide(a,b,q)].vertex=e;
              done=true;
            }
          }
          if(done) break;
        }
      }
    }
    D.improve();

    Corner C[3];
    for(int k=0; k < 3; ++k) C[k]=corners[t.c[order[k]]];
    double f=1.0/area;
    vector<Index> index;
    for(size_t k=0; k < D.nodes.size(); ++k) {
      if(k < 3) {
        index.push_back(t.c[order[k]]);
        continue;
      }
      const Subdivision::Node& N=D.nodes[k];
      double b[3]={f*cross(N.z,z[1],z[2]),f*cross(z[0],N.z,z[2]),
                   f*cross(z[0],z[1],N.z)};
      Corner c=C[0];
      c.u=c.v=0.0;
      c.normal=Vec3();
      c.color[0]=c.color[1]=Vec3();
      Vec3 p;
      double depth=0.0;
      for(int l=0; l < 3; ++l) {
        c.u += b[l]*C[l].u;
        c.v += b[l]*C[l].v;
        c.normal=c.normal+b[l]*C[l].normal;
        p=p+b[l]*vertices[v[l]].v;
        depth += b[l]*vertices[v[l]].depth;
        for(int m=0; m < 2; ++m)
          c.color[m]=c.color[m]+b[l]*C[l].color[m];
      }
      c.vertex=N.vertex;
      if(c.vertex == none) {
        Vertex V=vertices[v[0]];
        V.z=N.z;
        V.v=p;
        V.depth=depth;
        c.vertex=vertices.size();
        vertices.push_back(V);
      }
      index.push_back(corners.size());
      corners.push_back(c);
    }
    for(const Subdivision::Piece& P : D.pieces) {
      Triangle T=t;
      for(int k=0; k < 3; ++k) T.c[k]=index[P.n[forward ? k : 2-k]];
      if(cross(point(T,0).z,point(T,1).z,point(T,2).z) != 0.0)
        result.push_back(T);
    }
  }
  triangles.swap(result);
}

// Determine which of each pair of overlapping triangles is in front.
void VectorMesh::compareDepths()
{
  Polygon P;
  overlapping([&](Index i, Index j) {
    const Triangle& s=triangles[i];
    const Triangle& t=triangles[j];
    Vec2 A[3],B[3];
    Point p[3],q[3];
    int shared=0;
    for(int k=0; k < 3; ++k) {
      p[k]=point(s,k);
      q[k]=point(t,k);
      for(int l=0; l < 3; ++l)
        if(corners[s.c[k]].vertex == corners[t.c[l]].vertex) ++shared;
      A[k]=p[k].z;
      B[k]=q[k].z;
    }
    // Triangles that abut can overlap only because of roundoff error.
    if(shared && s.region == t.region) return;
    intersect(A,B,P);
    if(P.size() < 3 || area(P) < overlapFuzz) return;
    Plane a(p[0],p[1],p[2]);
    Plane b(q[0],q[1],q[2]);
    double scale=vertices[corners[s.c[0]].vertex].depthscale;
    double extreme=0.0;
    for(const Vec2& z : P) {
      double d=scale*(a(z)-b(z));
      if(fabs(d) > fabs(extreme)) extreme=d;
    }
    double slope=std::max(length(a.gradient),length(b.gradient))*scale;
    Vec2 center;
    for(const Vec2& z : P) center=center+(1.0/P.size())*z;
    Overlap o={i,j,fabs(extreme)/sqrt(1.0+slope*slope),area(P),
               2.0*area(P)/perimeter(P),center,false,false};
    auto c=contacts.find(Key(s.origin,t.origin));
    if(c != contacts.end()) {
      o.exact=true;
      double d=c->second == EARLIER ? 1.0 : 0.0;
      if(c->second == CROSSING) {
        d=Comparison(*this,s,t)(center).value;
        o.depth=fabs(d);
      }
      if(d <= zero) std::swap(o.front,o.back);
      overlaps.push_back(o);
      return;
    }
    if(fabs(extreme) <= depthFuzz) {
      // Let later surfaces obscure earlier ones with which they coincide.
      size_t S=surface(s);
      size_t T=surface(t);
      if(S == T) {
        if(shared) return;
        S=corners[s.c[0]].patch;
        T=corners[t.c[0]].patch;
        if(S == T) return;
      }
      if(S < T) std::swap(o.front,o.back);
    } else if(extreme < 0.0) std::swap(o.front,o.back);
    overlaps.push_back(o);
  });
}

// Transparent surfaces are painted after opaque ones, clipped to their visible
// portions. Among the remaining overlaps, discard those that arise only because
// surfaces that touch are approximate.
void VectorMesh::discardNoise()
{
  auto transparent=[&](Index i) {return opacity(triangles[i]) < 1.0;};
  struct Extent {
    double depth,width;
  };
  unordered_map<Key,Extent,KeyHash> extents;
  for(const Overlap& o : overlaps)
    if(transparent(o.front) && transparent(o.back)) {
      Extent& e=extents[Key(triangles[o.front].region,
                            triangles[o.back].region)];
      e.depth=std::max(e.depth,o.depth);
      e.width=std::max(e.width,o.width);
    }
  const double tolerance=2.0*scene.surfaceTolerance;
  size_t l=0;
  for(size_t i=0; i < overlaps.size(); ++i) {
    Overlap o=overlaps[i];
    if(transparent(o.front) && transparent(o.back) && o.depth <= tolerance) {
      Index f=triangles[o.front].region;
      Index b=triangles[o.back].region;
      if(f == b) {
        if(!o.exact) continue;
      } else {
        auto p=extents.find(Key(b,f));
        if(p != extents.end()) {
          const Extent& e=extents[Key(f,b)];
          if(e.depth <= tolerance &&
             (o.exact ? e.width <= 2.0*scene.outlineTolerance &&
              e.width < 0.5*p->second.width :
              e.depth < 0.5*p->second.depth)) continue;
        }
      }
    }
    overlaps[l++]=o;
  }
  overlaps.resize(l);
}

// A transparent layer can't be extended underneath another one, so divisions
// between layers are visible unless they coincide with an edge in the image.
// Where transparent regions (or a single one) can't be painted in any order
// without dividing them, cut each triangle along the silhouettes of those in
// front of it. Return true if there are any such regions.
bool VectorMesh::findGroups()
{
  vector<vector<Index> > above(nregions);
  vector<char> cyclic(nregions,0);
  auto transparent=[&](Index i) {return opacity(triangles[i]) < 1.0;};
  for(const Overlap& o : overlaps) {
    if(!transparent(o.front) || !transparent(o.back)) continue;
    Index f=triangles[o.front].region;
    Index b=triangles[o.back].region;
    if(f == b) cyclic[f]=1;
    else above[b].push_back(f);
  }
  for(vector<Index>& a : above) {
    std::sort(a.begin(),a.end());
    a.erase(std::unique(a.begin(),a.end()),a.end());
  }

  // Find the strongly connected components (Tarjan's algorithm).
  vector<Index> order(nregions,none),low(nregions,0),component(nregions,none);
  vector<Index> open;
  vector<std::pair<Index,size_t> > stack;
  Index count=0,components=0;
  for(size_t i=0; i < nregions; ++i) {
    if(order[i] != none) continue;
    order[i]=low[i]=count++;
    open.push_back(i);
    stack.push_back(std::make_pair((Index) i,(size_t) 0));
    while(!stack.empty()) {
      Index k=stack.back().first;
      if(stack.back().second < above[k].size()) {
        Index m=above[k][stack.back().second++];
        if(order[m] == none) {
          order[m]=low[m]=count++;
          open.push_back(m);
          stack.push_back(std::make_pair(m,(size_t) 0));
        } else if(component[m] == none)
          low[k]=std::min(low[k],order[m]);
        continue;
      }
      stack.pop_back();
      if(!stack.empty())
        low[stack.back().first]=std::min(low[stack.back().first],low[k]);
      if(low[k] != order[k]) continue;
      bool several=open.back() != k;
      Index m;
      do {
        m=open.back();
        open.pop_back();
        component[m]=components;
        if(several) cyclic[m]=1;
      } while(m != k);
      ++components;
    }
  }

  bool any=false;
  for(Triangle& t : triangles)
    if(t.region != none && cyclic[t.region]) {
      t.group=component[t.region];
      any=true;
    }
  if(!any) return false;

  auto together=[&](const Overlap& o) {
    Index g=triangles[o.front].group;
    return g != none && g == triangles[o.back].group;
  };
  // An edge of the surface might belong to a triangle so thin that its overlaps
  // were ignored. Then use the opposite side of that triangle instead.
  vector<char> thinEdge(triangles.size(),0);
  auto sliver=[&](Index i) {
    Vec2 A[3];
    for(int k=0; k < 3; ++k) A[k]=point(triangles[i],k).z;
    return thin(polygon(A),0.1*scene.outlineTolerance);
  };
  auto exposed=[&](Index i, int k) {
    const Neighbor& N=neighbors[3*(size_t) i+k];
    return N.triangle == none || !N.smooth;
  };
  vector<Index> pending;
  for(size_t i=0; i < triangles.size(); ++i)
    if(triangles[i].group != none &&
       (exposed(i,0) || exposed(i,1) || exposed(i,2)) &&
       sliver(i)) {
      thinEdge[i]=1;
      pending.push_back(i);
    }
  while(!pending.empty()) {
    Index i=pending.back();
    pending.pop_back();
    for(int k=0; k < 3; ++k) {
      if(exposed(i,k)) continue;
      Index N=neighbors[3*(size_t) i+k].triangle;
      if(thinEdge[N] || !sliver(N)) continue;
      thinEdge[N]=1;
      pending.push_back(N);
    }
  }

  unordered_map<Key,char,KeyHash> obscures;
  for(const Overlap& o : overlaps)
    if(together(o) && thinEdge[o.front]) obscures[Key(o.front,o.back)]=1;

  Cuts cuts;
  for(const Overlap& o : overlaps) {
    const Triangle& f=triangles[o.front];
    if(!together(o)) continue;
    for(int k=0; k < 3; ++k) {
      if(!exposed(o.front,k)) {
        Index N=neighbors[3*(size_t) o.front+k].triangle;
        if(!thinEdge[N] || obscures.count(Key(N,o.back))) continue;
      }
      Cut c={point(f,k).z,point(f,(k+1)%3).z};
      if(length(c.b-c.a) > 1.0e-5) cuts[o.back].push_back(c);
    }
  }
  cut(cuts);
  return true;
}

// Does triangle t contain the point z of the image? If z lies on an edge, it
// belongs to precisely one of the triangles on either side.
bool VectorMesh::contains(const Triangle& t, const Vec2& z) const
{
  int left=0;
  for(int k=0; k < 3; ++k) {
    Index a=corners[t.c[k]].vertex;
    Index b=corners[t.c[(k+1)%3]].vertex;
    bool forward=a < b;
    if(!forward) std::swap(a,b);
    if((cross(vertices[a].z,vertices[b].z,z) >= 0.0) == forward) ++left;
  }
  return left == 0 || left == 3;
}

// Determine how many triangles of its group lie in front of each triangle.
void VectorMesh::findLevels()
{
  for(Triangle& t : triangles)
    if(t.group != none) t.level=0;
  size_t l=0;
  auto together=[&](const Overlap& o) {
    return triangles[o.front].group != none &&
    triangles[o.front].group == triangles[o.back].group;
  };
  for(const Overlap& o : overlaps) {
    if(!together(o)) continue;
    const Triangle& f=triangles[o.front];
    Triangle& b=triangles[o.back];
    Vec2 z=(1.0/3.0)*(point(b,0).z+point(b,1).z+point(b,2).z);
    if(contains(f,z)) ++b.level;
  }
  // The levels determine the order in which to paint the triangles.
  for(size_t i=0; i < overlaps.size(); ++i) {
    Overlap o=overlaps[i];
    if(together(o) &&
       triangles[o.front].level >= triangles[o.back].level) continue;
    overlaps[l++]=o;
  }
  overlaps.resize(l);
}

// Remove from the convex polygon P its intersection with a triangle,
// appending the convex pieces that remain to R.
static void subtract(Polygon P, const Vec2 *B, vector<Polygon>& R)
{
  double s=cross(B[0],B[1],B[2]) >= 0.0 ? 1.0 : -1.0;
  size_t start=R.size();
  Polygon whole=P;
  Polygon in,out;
  for(int i=0; i < 3; ++i) {
    const Vec2& a=B[i];
    const Vec2& b=B[(i+1)%3];
    in.clear();
    out.clear();
    size_t n=P.size();
    double d0=s*cross(a,b,P[n-1]);
    for(size_t j=0; j < n; ++j) {
      const Vec2& p=P[(j+n-1)%n];
      const Vec2& q=P[j];
      double d1=s*cross(a,b,q);
      if((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0)) {
        Vec2 z=interp(p,q,d0/(d0-d1));
        in.push_back(z);
        out.push_back(z);
      }
      if(d1 >= 0.0) in.push_back(q);
      if(d1 <= 0.0) out.push_back(q);
      d0=d1;
    }
    if(out.size() >= 3 && area(out) > areaFuzz) R.push_back(out);
    if(in.size() < 3 || area(in) <= areaFuzz) {
      if(i > 0 || R.size() > start) {
        // There is no significant intersection.
        R.resize(start);
        R.push_back(whole);
      }
      return;
    }
    P.swap(in);
  }
}

// Remove the portion of a convex polygon on one side of the line through z.
static void halfplane(Polygon& P, const Vec2& z, const Vec2& inward)
{
  size_t n=P.size();
  if(n == 0) return;
  Polygon R;
  double d0=dot(P[n-1]-z,inward);
  for(size_t j=0; j < n; ++j) {
    const Vec2& p=P[(j+n-1)%n];
    const Vec2& q=P[j];
    double d1=dot(q-z,inward);
    if((d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0))
      R.push_back(interp(p,q,d0/(d0-d1)));
    if(d1 >= 0.0) R.push_back(q);
    d0=d1;
  }
  P.swap(R);
}

// Identify the triangles that are completely hidden, and discard overlaps that
// have no visible consequence.
void VectorMesh::removeHidden()
{
  size_t n=triangles.size();
  covers.resize(n);
  for(const Overlap& o : overlaps)
    if(opacity(triangles[o.front]) >= 1.0)
      covers[o.back].push_back(o.front);

  visible.resize(n);
  vector<Polygon> R;
  auto corner=[&](size_t i, Vec2 *A) {
    for(int k=0; k < 3; ++k) A[k]=point(triangles[i],k).z;
  };
  for(size_t i=0; i < n; ++i) {
    vector<Polygon>& P=visible[i];
    Vec2 A[3],B[3];
    corner(i,A);
    P.assign(1,polygon(A));
    if(covers[i].empty()) continue;
    double total=area(P[0]);
    for(Index j : covers[i]) {
      corner(j,B);
      R.clear();
      for(const Polygon& p : P) subtract(p,B,R);
      P.swap(R);
      if(P.empty()) break;
      // Opaque triangles will be painted over anyway.
      if(P.size() > 200 && opacity(triangles[i]) >= 1.0) {
        P.assign(1,polygon(A));
        break;
      }
    }
    double remaining=0.0;
    for(const Polygon& p : P) remaining += area(p);
    // Disregard slivers that arise because the silhouette is approximate.
    if(remaining <= std::min(0.25*scene.outlineTolerance*perimeter(polygon(A)),
                             0.5*total)) {
      bool negligible=true;
      for(const Polygon& p : P)
        if(!thin(p,scene.outlineTolerance)) negligible=false;
      if(negligible && !P.empty()) {
        P.clear();
        slivers.push_back(i);
      }
    }
  }

  for(size_t i=0; i < n; ++i)
    triangles[i].hidden=visible[i].empty();

  // If the front triangle is hidden wherever it overlaps the back one, it
  // doesn't matter which is painted first.
  size_t l=0;
  Polygon P;
  for(const Overlap& o : overlaps) {
    if(triangles[o.front].hidden || triangles[o.back].hidden) continue;
    Vec2 A[3],B[3];
    corner(o.front,A);
    corner(o.back,B);
    intersect(A,B,P);
    if(P.size() < 3) continue;
    bool matters=false;
    for(const Polygon& p : visible[o.front])
      if(near(p,P,0.5*scene.overlap)) {
        matters=true;
        break;
      }
    if(!matters) continue;
    Overlap O=o;
    overlaps[l++]=O;
  }
  overlaps.resize(l);

  // Where the visible portion of the surface ends because it is hidden by
  // some other triangle, paint the latter afterwards, so that the surface can
  // be extended underneath it.
  unordered_map<Key,Index,KeyHash> order; // Number of overlaps, by region
  unordered_map<Key,Index,KeyHash> known;
  for(size_t i=0; i < overlaps.size(); ++i) {
    const Overlap& o=overlaps[i];
    ++order[Key(triangles[o.front].region,triangles[o.back].region)];
    known[pairKey(o.front,o.back)]=i;
  }

  vector<Overlap> extra;
  vector<Index> stack;
  vector<Index> reached(n,none);
  for(size_t i=0; i < n; ++i) {
    if(triangles[i].hidden || opacity(triangles[i]) < 1.0) continue;
    stack.push_back(i);
    while(!stack.empty()) {
      Index k=stack.back();
      stack.pop_back();
      for(int l=0; l < 3; ++l) {
        Index N=neighbors[3*(size_t) k+l].triangle;
        if(N == none || !triangles[N].hidden || reached[N] == i) continue;
        reached[N]=i;
        Vec2 A[3];
        corner(N,A);
        Polygon T=polygon(A);
        bool close=false;
        for(const Polygon& p : visible[i])
          if(near(p,T,scene.overlap)) {
            close=true;
            break;
          }
        if(!close) continue;
        stack.push_back(N);
        for(Index j : covers[N]) {
          if(triangles[j].hidden || j == i) continue;
          auto K=known.find(pairKey(i,j));
          if(K != known.end() && (K->second == none ||
                                  overlaps[K->second].seam ||
                                  overlaps[K->second].front != j)) continue;
          bool meets=false;
          for(const Polygon& p : visible[i]) {
            for(const Polygon& q : visible[j])
              if(near(p,q,0.25*scene.overlap)) {
                meets=true;
                break;
              }
            if(meets) break;
          }
          if(!meets) continue;
          if(K != known.end()) {
            overlaps[K->second].seam=true;
            continue;
          }
          known[pairKey(i,j)]=none;
          Overlap o={j,(Index) i,0.0,0.0,0.0,Vec2(),false,true};
          extra.push_back(o);
        }
      }
    }
  }

  // Where two regions pass through each other, each hides the other, and
  // either may be painted first; make a consistent choice.
  unordered_map<Key,char,KeyHash> hides;
  for(const Overlap& o : extra)
    hides[Key(triangles[o.front].region,triangles[o.back].region)]=1;
  for(const Overlap& o : extra) {
    Index f=triangles[o.front].region;
    Index b=triangles[o.back].region;
    if(f != b && hides.count(Key(b,f))) {
      auto p=order.find(Key(f,b));
      auto q=order.find(Key(b,f));
      Index P=p == order.end() ? 0 : p->second;
      Index Q=q == order.end() ? 0 : q->second;
      if(P < Q || (P == Q && f < b)) continue;
    }
    overlaps.push_back(o);
  }
}

// Determine adjacency, and partition the triangles into regions within which
// the color varies continuously and the surface doesn't fold over.
void VectorMesh::findRegions()
{
  size_t n=triangles.size();
  Neighbor empty={none,false};
  neighbors.assign(3*n,empty);
  unordered_map<Key,vector<Index>,KeyHash> edges;
  edges.reserve(2*n);
  for(size_t i=0; i < n; ++i)
    for(int k=0; k < 3; ++k)
      edges[pairKey(corners[triangles[i].c[k]].vertex,
                    corners[triangles[i].c[(k+1)%3]].vertex)].
        push_back(3*i+k);

  for(const auto& e : edges) {
    const vector<Index>& E=e.second;
    // Find the pairs of triangles that lie on opposite sides of this edge.
    for(size_t a=0; a < E.size(); ++a) {
      const Triangle& s=triangles[E[a]/3];
      int i=E[a]%3;
      size_t matches=0;
      Index match=none;
      // Where several surfaces meet, consider only the triangles that can be
      // seen (once that is known) if they are opaque and there is just one on
      // either side.
      bool unique=!s.hidden && opacity(s) >= 1.0;
      size_t seen=0;
      Index visible=none;
      for(size_t b=0; b < E.size(); ++b) {
        if(a == b) continue;
        const Triangle& t=triangles[E[b]/3];
        int j=E[b]%3;
        bool same=corners[s.c[i]].vertex == corners[t.c[j]].vertex;
        // The edge must be traversed in opposite directions once both
        // triangles are oriented counterclockwise.
        bool opposite=(ccw(s) == ccw(t)) != same;
        if(!opposite) {
          if(!t.hidden) unique=false;
          continue;
        }
        ++matches;
        match=E[b];
        if(!t.hidden) {
          ++seen;
          visible=E[b];
        }
      }
      if(matches > 1 && unique && seen == 1 &&
         opacity(triangles[visible/3]) >= 1.0) match=visible;
      else if(matches != 1) continue;
      const Triangle& t=triangles[match/3];
      int j=match%3;
      bool same=corners[s.c[i]].vertex == corners[t.c[j]].vertex;
      int j0=same ? j : (j+1)%3;
      int j1=same ? (j+1)%3 : j;
      Neighbor& N=neighbors[E[a]];
      N.triangle=match/3;
      double tolerance=1.5*scene.colorTolerance;
      // Don't divide transparent surfaces at creases, as this would leave a
      // visible seam.
      N.smooth=opacity(s) == opacity(t) && (opacity(s) < 1.0 ||
        (maxdiff(color(s,i),color(t,j0)) <= tolerance &&
         maxdiff(color(s,(i+1)%3),color(t,j1)) <= tolerance));
    }
  }

  for(Triangle& t : triangles) t.region=none;
  nregions=0;
  std::map<std::pair<std::pair<Index,Index>,double>,Index> levels;
  for(Triangle& t : triangles) {
    if(t.level == none || t.hidden) continue;
    auto p=levels.insert(std::make_pair(
             std::make_pair(std::make_pair(t.group,t.level),opacity(t)),
             nregions));
    if(p.second) ++nregions;
    t.region=p.first->second;
  }
  vector<Index> stack;
  for(size_t i=0; i < n; ++i) {
    if(triangles[i].region != none || triangles[i].hidden) continue;
    triangles[i].region=nregions;
    stack.push_back(i);
    while(!stack.empty()) {
      Index k=stack.back();
      stack.pop_back();
      for(int l=0; l < 3; ++l) {
        const Neighbor& N=neighbors[3*(size_t) k+l];
        if(N.triangle == none || !N.smooth) continue;
        Triangle& t=triangles[N.triangle];
        if(t.region != none || t.hidden) continue;
        t.region=nregions;
        stack.push_back(N.triangle);
      }
    }
    ++nregions;
  }
}

// Partition the triangles into layers, back to front.
// If coarse is NULL, construct only the mesh of the base layer.
void VectorMesh::layers(vector<VectorLayer>& L, const VectorLayer *coarse)
{
  size_t n=triangles.size();
  vector<vector<Index> > above(n);
  vector<vector<Index> > blocks(n); // The part of above that affects the order
  vector<Index> blockers(n,0);

  // Opaque regions are painted over one another. Where one of them covers
  // another only in strips too narrow to be seen, don't let that determine the
  // order, as it might prevent a region from being painted all at once.
  const double narrow=2.0*scene.outlineTolerance;
  struct Extent {
    double area,width,x0,y0,x1,y1;
    Extent() : area(0.0), width(0.0), x0(DBL_MAX), y0(DBL_MAX), x1(-DBL_MAX),
               y1(-DBL_MAX) {}
  };
  unordered_map<Key,Extent,KeyHash> extents;
  for(const Overlap& o : overlaps)
    if(opacity(triangles[o.back]) >= 1.0 && o.area > 0.0) {
      Extent& e=extents[Key(triangles[o.front].region,
                            triangles[o.back].region)];
      e.area += o.area;
      e.width=std::max(e.width,o.width);
      e.x0=std::min(e.x0,o.z.x);
      e.y0=std::min(e.y0,o.z.y);
      e.x1=std::max(e.x1,o.z.x);
      e.y1=std::max(e.y1,o.z.y);
    }
  // Does region f visibly cover part of region b? Many narrow overlaps might
  // together cover something wider.
  auto wide=[&](Index f, Index b) {
    auto p=extents.find(Key(f,b));
    if(p == extents.end()) return false;
    const Extent& e=p->second;
    return e.width > narrow ||
      e.area > 4.0*narrow*(length(Vec2(e.x1-e.x0,e.y1-e.y0))+narrow);
  };
  auto negligible=[&](const Overlap& o) {
    if(opacity(triangles[o.back]) < 1.0) return false;
    Index f=triangles[o.front].region;
    Index b=triangles[o.back].region;
    return f != b && !wide(f,b) && (!o.seam || wide(b,f));
  };

  // Paint opaque surfaces first; the transparent ones are clipped to their
  // visible portions.
  auto precedes=[&](const Overlap& o) {
    return (opacity(triangles[o.front]) >= 1.0) ==
    (opacity(triangles[o.back]) >= 1.0);
  };
  size_t opaques=0;
  for(const Overlap& o : overlaps) {
    if(!precedes(o)) continue;
    above[o.back].push_back(o.front);
    if(negligible(o)) continue;
    blocks[o.back].push_back(o.front);
    ++blockers[o.front];
  }
  size_t remaining=0;
  vector<vector<Index> > regions(nregions);
  vector<Index> ready(nregions,0);
  vector<Index> left(nregions,0);
  for(size_t i=0; i < n; ++i) {
    Index r=triangles[i].region;
    if(r == none) continue;
    ++remaining;
    if(opacity(triangles[i]) >= 1.0) ++opaques;
    regions[r].push_back(i);
    ++left[r];
    if(blockers[i] == 0) ++ready[r];
  }

  // Regions that adjoin each other
  vector<vector<Index> > adjacent(nregions);
  for(size_t i=0; i < n; ++i)
    for(int k=0; k < 3; ++k) {
      Index N=neighbors[3*i+k].triangle;
      if(N != none && !triangles[i].hidden && !triangles[N].hidden &&
         triangles[N].region != triangles[i].region)
        adjacent[triangles[i].region].push_back(triangles[N].region);
    }

  vector<Index> layerOf(n,none);
  vector<vector<Index> > members;
  vector<char> chosen(nregions,0);

  while(remaining > 0) {
    Index current=members.size();
    vector<Index> layer;
    double alpha=-1.0;

    // Gather the regions that no longer obscure anything unpainted. Such
    // regions don't overlap each other; they can share a layer unless they
    // abut, as the division between them should be antialiased.
    std::fill(chosen.begin(),chosen.end(),0);
    for(size_t r=0; r < nregions; ++r) {
      if(left[r] == 0 || ready[r] < left[r]) continue;
      double a=opacity(triangles[regions[r][0]]);
      if(alpha >= 0.0 && a != alpha) continue;
      if((opaques > 0) != (a >= 1.0)) continue;
      bool abuts=false;
      if(opaques > 0)
        for(Index s : adjacent[r])
          if(chosen[s]) abuts=true;
      if(abuts) continue;
      alpha=a;
      chosen[r]=1;
      for(Index i : regions[r])
        if(layerOf[i] == none) layer.push_back(i);
    }

    if(layer.empty()) {
      // Paint what we can of some region: preferably, one that will free the
      // most triangles of other regions to be painted without cutting them.
      // Determine which region, if any, is solely responsible for obscuring
      // each region.
      vector<Index> cause(nregions,none);
      vector<char> hopeless(nregions,0);
      for(const Overlap& o : overlaps) {
        if(!precedes(o) || negligible(o) ||
           layerOf[o.front] != none || layerOf[o.back] != none) continue;
        Index r=triangles[o.front].region;
        Index b=triangles[o.back].region;
        if(blockers[o.back] > 0 || b == r || (cause[r] != none &&
                                              cause[r] != b)) hopeless[r]=1;
        cause[r]=b;
      }
      vector<size_t> gain(nregions,0);
      for(size_t r=0; r < nregions; ++r)
        if(left[r] > 0 && !hopeless[r] && cause[r] != none)
          gain[cause[r]] += left[r];
      size_t best=none;
      for(size_t r=0; r < nregions; ++r) {
        if(left[r] == 0 ||
           (opaques > 0) != (opacity(triangles[regions[r][0]]) >= 1.0))
          continue;
        if(best == none || gain[r] > gain[best] ||
           (gain[r] == gain[best] && ready[r] > ready[best])) best=r;
      }
      if(ready[best] > 0) {
        for(Index i : regions[best])
          if(layerOf[i] == none && blockers[i] == 0) layer.push_back(i);
      } else {
        // There is a cyclic overlap: break it at the most distant triangle.
        double depth=DBL_MAX;
        Index k=none;
        for(size_t i=0; i < n; ++i) {
          const Triangle& t=triangles[i];
          if(t.hidden || layerOf[i] != none ||
             (opaques > 0) != (opacity(t) >= 1.0)) continue;
          double d=point(t,0).depth+point(t,1).depth+point(t,2).depth;
          if(d < depth) {
            depth=d;
            k=i;
          }
        }
        layer.push_back(k);
        blockers[k]=0;
        ++ready[triangles[k].region];
      }
    }

    for(Index i : layer) {
      layerOf[i]=current;
      Index r=triangles[i].region;
      --left[r];
      --ready[r];
    }
    for(Index i : layer)
      for(Index j : blocks[i])
        if(layerOf[j] == none && blockers[j] > 0 && --blockers[j] == 0)
          ++ready[triangles[j].region];

    remaining -= layer.size();
    if(opaques > 0) opaques -= layer.size();
    members.push_back(layer);
  }

  bool opaque=false;
  for(const vector<Index>& M : members)
    if(opacity(triangles[M[0]]) >= 1.0) opaque=true;
  Locator locate(*this);
  if(opaque) {
    L.push_back(VectorLayer());
    if(coarse) {
      L.back().vertices=coarse->vertices;
      L.back().flags=coarse->flags;
      L.back().colors=coarse->colors;
    }
    base(L.back(),members,locate);
  }
  if(!coarse) return;
  // Curves and figures might need to be painted before the first transparent
  // layer.
  if(!opaque && !(scene.curves.empty() && scene.figures.empty()))
    L.push_back(VectorLayer());

  const double overlap=scene.overlap;
  vector<char> needed(n,0);
  vector<size_t> position(members.size(),0);
  for(size_t i=0; i < members.size(); ++i) {
    bool transparent=opacity(triangles[members[i][0]]) < 1.0;
    size_t skirted=0;
    vector<Index> M=transparent ? members[i] :
      repaint(members[i],layerOf,needed,locate,skirted);
    if(M.empty()) continue;
    // Whatever lies in front of the area to be painted must be painted again.
    for(Index k : M) {
      if(above[k].empty()) continue;
      Vec2 A[3];
      for(int l=0; l < 3; ++l) A[l]=point(triangles[k],l).z;
      Polygon T=polygon(A);
      bool all=addsAll(k);
      for(Index j : above[k]) {
        if(needed[j]) continue;
        for(int l=0; l < 3; ++l) A[l]=point(triangles[j],l).z;
        if(all ? near(T,polygon(A),overlap) :
           nearExposed(k,polygon(A),overlap)) needed[j]=1;
      }
    }
    position[i]=L.size();
    L.push_back(VectorLayer());
    output(L.back(),members[i],M,skirted,layerOf,i,needed);
  }

  if(scene.curves.empty() && scene.figures.empty()) return;
  // The index of the transparent layer containing each triangle
  vector<size_t> layer(n,0);
  for(size_t i=0; i < n; ++i)
    if(opacity(triangles[i]) < 1.0 && layerOf[i] != none)
      layer[i]=position[layerOf[i]];
  Strokes result(L.size());
  strokes(result,layer);
  for(size_t i=0; i < L.size(); ++i) L[i].strokes.swap(result[i]);
  fragments(L,layer);
}

// Accumulates triangles, and then constructs a layer from them.
struct LayerBuilder {
  // A vertex of the output
  struct Node {
    Vec2 z;
    Vec3 color;  // First color found at this vertex
    Vec2 normal; // Sum of the outward normals to the outline at this vertex
  };
  vector<Node> nodes;
  vector<Key> keys;

  // Vertex v is identified by (v,none); the point where the extension of this
  // layer ends along the edge from v to w is identified by (v,w).
  unordered_map<Key,Index,KeyHash> nodeIndex;

  // The directed edges of the polygons that aren't matched by an edge in the
  // opposite direction, with the colors at their ends
  struct Edge {
    Index a,b;
    Vec3 A,B;
    int count;
  };
  vector<Edge> edges;
  unordered_map<Key,Index,KeyHash> edgeIndex;

  // The triangles to be painted
  struct Tile {
    Index node[3];
    Vec3 color[3];
  };
  vector<Tile> tiles;
  vector<Tile> degenerate; // Those without area

  Index node(const Key& key, const Vec2& z, const Vec3& color) {
    auto p=nodeIndex.find(key);
    if(p != nodeIndex.end()) return p->second;
    Index i=nodes.size();
    nodeIndex[key]=i;
    Node N;
    N.z=z;
    N.color=color;
    nodes.push_back(N);
    keys.push_back(key);
    return i;
  }

  // Add a convex polygon, given in counterclockwise order.
  void add(const vector<Index>& p, const vector<Vec3>& c) {
    size_t n=p.size();
    for(size_t k=2; k < n; ++k) {
      Tile T={{p[0],p[k-1],p[k]},{c[0],c[k-1],c[k]}};
      bool flat=fabs(cross(nodes[p[0]].z,nodes[p[k-1]].z,nodes[p[k]].z)) <=
        2.0*areaFuzz;
      (flat ? degenerate : tiles).push_back(T);
    }
    for(size_t k=0; k < n; ++k) {
      size_t l=(k+1)%n;
      if(p[k] == p[l]) continue;
      auto r=edgeIndex.find(Key(p[l],p[k]));
      if(r != edgeIndex.end() && edges[r->second].count > 0) {
        --edges[r->second].count;
        continue;
      }
      Key key(p[k],p[l]);
      r=edgeIndex.find(key);
      if(r == edgeIndex.end()) {
        Edge e={p[k],p[l],c[k],c[l],1};
        edgeIndex[key]=edges.size();
        edges.push_back(e);
      } else {
        Edge& e=edges[r->second];
        if(e.count == 0) {
          e.A=c[k];
          e.B=c[l];
        }
        ++e.count;
      }
    }
  }

  static void put(VectorLayer& layer, int flag, const Vec2& z,
                  const Vec3& color) {
    layer.flags.push_back(flag);
    layer.vertices.push_back(z);
    layer.colors.push_back(color);
  }

  // Disregard the unmatched edges other than those in E.
  void retain(const unordered_map<Key,char,KeyHash>& E) {
    for(Edge& e : edges) {
      const Key& a=keys[e.a];
      const Key& b=keys[e.b];
      if(a.b != none || b.b != none || !E.count(pairKey(a.a,b.a))) e.count=0;
    }
  }

  void skirt(VectorLayer& layer, double width);
  void mesh(VectorLayer& layer) const;
  void outline(VectorLayer& layer, double tolerance) const;
};

// Overhang the outline, so that pixels which it only partially covers are
// painted with the correct color.
void LayerBuilder::skirt(VectorLayer& layer, double width)
{
  for(const Edge& e : edges) {
    if(e.count == 0) continue;
    Vec2 d=nodes[e.b].z-nodes[e.a].z;
    double L=length(d);
    if(L == 0.0) continue;
    Vec2 normal((1.0/L)*d.y,(-1.0/L)*d.x);
    nodes[e.a].normal=nodes[e.a].normal+normal;
    nodes[e.b].normal=nodes[e.b].normal+normal;
  }
  for(Node& N : nodes) {
    double L=length(N.normal);
    if(L > 0.0) N.normal=(width/L)*N.normal;
  }
  for(const Edge& e : edges) {
    if(e.count == 0) continue;
    const Node& a=nodes[e.a];
    const Node& b=nodes[e.b];
    put(layer,0,a.z,e.A);
    put(layer,0,b.z,e.B);
    put(layer,0,b.z+b.normal,e.B);
    put(layer,2,a.z+a.normal,e.A);
  }
}

// Output the triangles, linked into strips.
void LayerBuilder::mesh(VectorLayer& layer) const
{
  unordered_map<Key,vector<Index>,KeyHash> tileIndex;
  tileIndex.reserve(2*tiles.size());
  for(size_t i=0; i < tiles.size(); ++i)
    for(int k=0; k < 3; ++k)
      tileIndex[pairKey(tiles[i].node[k],tiles[i].node[(k+1)%3])].push_back(i);
  vector<char> used(tiles.size(),0);

  // Renderers paint even a triangle without area, as a thin line. This might
  // fill a crack between its neighbors, but shouldn't obscure them.
  for(const Tile& T : degenerate)
    for(int k=0; k < 3; ++k)
      put(layer,0,nodes[T.node[k]].z,T.color[k]);

  // Find an unused tile that contains the given edge, with the same colors.
  // Return in k the remaining vertex.
  auto find=[&](Index a, const Vec3& A, Index b, const Vec3& B, int& k) {
    for(Index i : tileIndex[pairKey(a,b)]) {
      if(used[i]) continue;
      const Tile& T=tiles[i];
      for(k=0; k < 3; ++k) {
        int l=(k+1)%3,m=(k+2)%3;
        if(T.node[l] == b && T.node[m] == a) std::swap(l,m);
        if(T.node[l] == a && T.node[m] == b &&
           maxdiff(T.color[l],A) < 1.0e-3 && maxdiff(T.color[m],B) < 1.0e-3)
          return i;
      }
    }
    return none;
  };

  for(size_t i=0; i < tiles.size(); ++i) {
    if(used[i]) continue;
    used[i]=1;
    Tile T=tiles[i];
    for(int k=0; k < 3; ++k)
      put(layer,0,nodes[T.node[k]].z,T.color[k]);
    for(int flag=1; true; flag=3-flag) {
      // Alternate between the available edges.
      Index next=none;
      int k=0;
      for(int trial=0; trial < 2; ++trial, flag=3-flag) {
        int l=2-flag;
        next=find(T.node[l],T.color[l],T.node[2],T.color[2],k);
        if(next != none) break;
      }
      if(next == none) break;
      used[next]=1;
      const Tile& N=tiles[next];
      put(layer,flag,nodes[N.node[k]].z,N.color[k]);
      int l=2-flag;
      Tile U={{T.node[l],T.node[2],N.node[k]},{T.color[l],T.color[2],
                                               N.color[k]}};
      T=U;
    }
  }
}

// Link the edges into closed polygons.
void LayerBuilder::outline(VectorLayer& layer, double tolerance) const
{
  vector<vector<Index> > outgoing(nodes.size());
  for(const Edge& e : edges)
    for(int k=0; k < e.count; ++k)
      outgoing[e.a].push_back(e.b);
  for(size_t i=0; i < nodes.size(); ++i) {
    while(!outgoing[i].empty()) {
      Polygon P;
      Index k=i;
      do {
        P.push_back(nodes[k].z);
        Index next=outgoing[k].back();
        outgoing[k].pop_back();
        k=next;
      } while(k != i && !outgoing[k].empty());
      simplify(P,tolerance);
      if(P.size() > 2) layer.outline.push_back(P);
    }
  }
}

// Add triangle i to a layer.
void VectorMesh::addTriangle(LayerBuilder& builder, Index i) const
{
  const Triangle& t=triangles[i];
  bool ccw=this->ccw(t);
  vector<Index> p;
  vector<Vec3> c;
  for(int k=0; k < 3; ++k) {
    int l=ccw ? k : 2-k;
    p.push_back(builder.node(Key(corners[t.c[l]].vertex,none),point(t,l).z,
                             color(t,l)));
    c.push_back(color(t,l));
  }
  builder.add(p,c);
}

// Is the visible portion of triangle i within the given distance of p?
bool VectorMesh::nearVisible(Index i, const Polygon& p, double distance) const
{
  for(const Polygon& v : visible[i])
    if(near(v,p,distance)) return true;
  return false;
}

// Return the portions of the surface in the vicinity of which triangle i is to
// be painted: its own visible portion and, if it is partly hidden, those of
// the triangles of its region that adjoin it, as it may be hidden where it
// meets them.
vector<const Polygon *> VectorMesh::exposed(Index i) const
{
  vector<const Polygon *> E;
  for(const Polygon& v : visible[i]) E.push_back(&v);
  if(covers[i].empty() || opacity(triangles[i]) < 1.0) return E;
  for(int k=0; k < 3; ++k) {
    const Neighbor& N=neighbors[3*(size_t) i+k];
    if(N.triangle == none || !N.smooth || triangles[N.triangle].hidden)
      continue;
    Polygon e=edge(i,k);
    for(const Polygon& v : visible[N.triangle])
      if(near(v,e,scene.outlineTolerance)) E.push_back(&v);
  }
  return E;
}

bool VectorMesh::nearExposed(Index i, const Polygon& p, double distance) const
{
  for(const Polygon *v : exposed(i))
    if(near(*v,p,distance)) return true;
  return false;
}

// Does addVisible add all of triangle i, even though part of it, possibly in
// its interior, may be hidden?
bool VectorMesh::addsAll(Index i) const
{
  const Triangle& t=triangles[i];
  Vec2 A[3];
  for(int k=0; k < 3; ++k) A[k]=point(t,k).z;
  double sum=0.0;
  for(const Polygon& v : visible[i]) sum += area(v);
  if(sum >= (1.0-1.0e-6)*area(polygon(A))) return true;
  // Only what is subsequently painted over may be enlarged.
  if(opacity(t) < 1.0) return false;
  for(int k=0; k < 3; ++k)
    if(!nearExposed(i,Polygon(1,A[k]),scene.overlap)) return false;
  return true;
}

// Add to a layer the visible portion of triangle i and its vicinity.
void VectorMesh::addVisible(LayerBuilder& builder, Index i) const
{
  if(addsAll(i)) {
    addTriangle(builder,i);
    return;
  }

  const double overlap=scene.overlap;
  const Triangle& t=triangles[i];
  Vec2 A[3];
  for(int k=0; k < 3; ++k) A[k]=point(t,k).z;
  Polygon T=polygon(A);
  // Only what is subsequently painted over may be enlarged.
  bool enlarge=opacity(t) >= 1.0;

  if(!ccw(t)) std::reverse(T.begin(),T.end());
  double f=1.0/cross(A[0],A[1],A[2]);
  vector<Index> p;
  vector<Vec3> c;
  vector<Polygon> added,pieces,R;
  for(const Polygon *e : exposed(i)) {
    const Polygon& v=*e;
    // Enlarge this piece within the triangle.
    Polygon Q=enlarge ? T : v;
    if(!enlarge && !ccw(t)) std::reverse(Q.begin(),Q.end());
    size_t n=enlarge ? v.size() : 0;
    double s=0.0;
    for(size_t k=2; k < n; ++k) s += cross(v[0],v[k-1],v[k]);
    s=s > 0.0 ? 1.0 : -1.0;
    for(size_t k=0; k < n; ++k) {
      Vec2 d=v[(k+1)%n]-v[k];
      double L=length(d);
      if(L < 1.0e-6) continue;
      Vec2 inward((-s/L)*d.y,(s/L)*d.x);
      halfplane(Q,v[k]-overlap*inward,inward);
    }
    double x0=DBL_MAX,y0=DBL_MAX,x1=-DBL_MAX,y1=-DBL_MAX;
    for(const Vec2& z : v) {
      x0=std::min(x0,z.x);
      y0=std::min(y0,z.y);
      x1=std::max(x1,z.x);
      y1=std::max(y1,z.y);
    }
    if(enlarge) {
      halfplane(Q,Vec2(x0-overlap,y0),Vec2(1,0));
      halfplane(Q,Vec2(x1+overlap,y0),Vec2(-1,0));
      halfplane(Q,Vec2(x0,y0-overlap),Vec2(0,1));
      halfplane(Q,Vec2(x0,y1+overlap),Vec2(0,-1));
    }
    if(Q.size() < 3) continue;
    // Enlarged pieces might overlap. Add nothing twice, as an edge that is
    // added twice would not be matched by that of the adjoining triangle.
    pieces.assign(1,Q);
    for(const Polygon& P : added)
      for(size_t k=2; k < P.size(); ++k) {
        Vec2 B[3]={P[0],P[k-1],P[k]};
        R.clear();
        for(const Polygon& q : pieces) subtract(q,B,R);
        pieces.swap(R);
      }
    if(enlarge) added.push_back(Q);
    for(const Polygon& q : pieces) {
      p.clear();
      c.clear();
      for(const Vec2& z : q) {
        double b[3]={f*cross(z,A[1],A[2]),f*cross(A[0],z,A[2]),
                     f*cross(A[0],A[1],z)};
        Index vertex=none;
        Vec3 C;
        for(int k=0; k < 3; ++k) {
          C=C+b[k]*color(t,k);
          if(z.x == A[k].x && z.y == A[k].y) vertex=corners[t.c[k]].vertex;
        }
        Key key(vertex,none);
        if(vertex == none) {
          const double scale=1.0e6;
          key=Key((uint64_t) (int64_t) floor(scale*z.x+0.5),
                  (uint64_t) (int64_t) floor(scale*z.y+0.5),1);
        }
        p.push_back(builder.node(key,z,C));
        c.push_back(C);
      }
      builder.add(p,c);
    }
  }
}

// Beginning with the given triangles, find all adjoining triangles allowed by
// the function f that have a vertex within the given limit of the vertices for
// which distance is initially specified, as measured along edges.
template<class F>
vector<Index> VectorMesh::nearby(vector<Index>& start,
                                 unordered_map<Index,double>& distance,
                                 double limit, F f) const
{
  vector<Index> found;
  unordered_map<Index,char> reached;
  while(!start.empty()) {
    vector<Index> next;
    for(Index i : start) {
      const Triangle& t=triangles[i];
      double d[3];
      double closest=DBL_MAX;
      for(int k=0; k < 3; ++k) {
        auto q=distance.find(corners[t.c[k]].vertex);
        d[k]=q == distance.end() ? DBL_MAX : q->second;
        closest=std::min(closest,d[k]);
      }
      if(closest >= limit) continue;
      bool improved=false;
      for(int k=0; k < 3; ++k) {
        for(int l=0; l < 3; ++l) {
          if(k == l || d[l] == DBL_MAX) continue;
          double e=d[l]+length(point(t,k).z-point(t,l).z);
          if(e < d[k]-1.0e-9) {
            d[k]=e;
            distance[corners[t.c[k]].vertex]=e;
            improved=true;
          }
        }
      }
      char& r=reached[i];
      if(!r) found.push_back(i);
      else if(!improved) continue;
      r=1;
      for(int k=0; k < 3; ++k) {
        Index N=neighbors[3*(size_t) i+k].triangle;
        if(N != none && f(N) && (improved || !reached.count(N)))
          next.push_back(N);
      }
    }
    start.swap(next);
  }
  return found;
}

// Construct a layer containing all of the opaque triangles that are visible.
// As the triangles of a mesh fit together perfectly, no cracks can appear
// between them, but the edges in its interior are not antialiased.
void VectorMesh::base(VectorLayer& layer,
                      const vector<vector<Index> >& members,
                      const Locator& locate) const
{
  layer.opacity=1.0;

  LayerBuilder all;
  size_t n=triangles.size();
  for(size_t i=0; i < n; ++i)
    if(opacity(triangles[i]) >= 1.0) addTriangle(all,i);
  all.outline(layer,0.1*scene.outlineTolerance);

  vector<LayerBuilder> parts(1);
  for(Index i : slivers)
    if(opacity(triangles[i]) >= 1.0) addTriangle(parts[0],i);
  for(const vector<Index>& M : members) {
    if(opacity(triangles[M[0]]) < 1.0) continue;
    parts.push_back(LayerBuilder());
    LayerBuilder& b=parts.back();
    unordered_map<Key,char,KeyHash> outer;
    for(Index i : M) {
      addTriangle(b,i);
      if(scene.overlap > 0.0)
        for(int k=0; k < 3; ++k)
          if(neighbors[3*(size_t) i+k].triangle == none &&
             exterior(i,k,locate))
            outer[pairKey(corners[triangles[i].c[k]].vertex,
                          corners[triangles[i].c[(k+1)%3]].vertex)]=1;
    }
    if(scene.overlap > 0.0) {
      b.retain(outer);
      b.skirt(layer,scene.overlap);
    }
  }
  for(const LayerBuilder& b : parts) b.mesh(layer);
}

// Is there nothing opaque on the other side of edge k of triangle i?
bool VectorMesh::exterior(Index i, int k, const Locator& locate) const
{
  const Triangle& t=triangles[i];
  Vec2 a=point(t,k).z;
  Vec2 b=point(t,(k+1)%3).z;
  Vec2 d=b-a;
  double L=length(d);
  if(L == 0.0) return true;
  double f=(ccw(t) ? 1.0 : -1.0)*2.0*scene.outlineTolerance/L;
  Vec2 normal(f*d.y,-f*d.x);
  for(int s=0; s < 3; ++s)
    if(locate.inside(interp(a,b,0.5*s)+normal)) return false;
  return true;
}

// Does the edge of a subsequent layer cross triangle i? If so, its antialiased
// pixels must be blended with the color of triangle i, whereas the base layer
// might already have the color of the subsequent layer there.
bool VectorMesh::partlyCovered(Index i, const vector<Index>& layerOf) const
{
  if(covers[i].empty()) return false;
  const double narrow=2.0*scene.outlineTolerance;
  Vec2 A[3],B[3];
  for(int k=0; k < 3; ++k) A[k]=point(triangles[i],k).z;
  // Disregard strips that are too narrow to be seen.
  Polygon P=polygon(A);
  double hidden=area(P);
  for(const Polygon& v : visible[i]) hidden -= area(v);
  if(2.0*hidden <= narrow*perimeter(P)) return false;
  bool covered=false;
  for(Index j : covers[i]) {
    if(triangles[j].hidden || layerOf[j] == none) continue;
    bool later=layerOf[j] > layerOf[i];
    if(later && covered) continue;
    for(int k=0; k < 3; ++k) B[k]=point(triangles[j],k).z;
    intersect(A,B,P);
    if(P.size() < 3 || !nearExposed(i,P,scene.outlineTolerance)) continue;
    if(later) covered=true;
    // Don't paint over what won't be painted again.
    else if(!thin(P,narrow)) return false;
  }
  return covered;
}

// Determine which triangles of an opaque layer need to be painted again on top
// of the base layer: those near an edge that is to be antialiased, whether it
// is theirs or that of a triangle in front of them, and those that obscure
// something already painted. Only the first skirted of them are to overhang
// their abrupt edges; the rest include any triangles that they overhang.
vector<Index> VectorMesh::repaint(const vector<Index>& members,
                                  const vector<Index>& layerOf,
                                  const vector<char>& needed,
                                  const Locator& locate,
                                  size_t& skirted) const
{
  vector<Index> start;
  unordered_map<Index,double> distance;
  for(Index i : members) {
    const Triangle& t=triangles[i];
    bool any=false;
    for(int k=0; k < 3; ++k) {
      const Neighbor& N=neighbors[3*(size_t) i+k];
      if(N.triangle != none && N.smooth && !triangles[N.triangle].hidden)
        continue;
      if(N.triangle == none && exterior(i,k,locate)) continue;
      if(!nearVisible(i,edge(i,k),0.5*scene.overlap)) continue;
      any=true;
      distance[corners[t.c[k]].vertex]=0.0;
      distance[corners[t.c[(k+1)%3]].vertex]=0.0;
    }
    if(any) start.push_back(i);
  }
  Index current=layerOf[members[0]];
  vector<Index> result=
    nearby(start,distance,2.0*scene.overlap,
           [&](Index i) {return layerOf[i] == current;});
  unordered_map<Index,char> found;
  for(Index i : result) found[i]=1;
  for(Index i : members)
    if(!found.count(i) && (needed[i] || partlyCovered(i,layerOf))) {
      found[i]=1;
      result.push_back(i);
    }
  skirted=result.size();
  const double overlap=scene.overlap;
  const Grid& grid=locate.grid;
  for(size_t s=0; s < skirted; ++s) {
    Index i=result[s];
    for(int k=0; k < 3; ++k) {
      if(!abrupt(i,k)) continue;
      Polygon e=edge(i,k);
      size_t X0=grid.X(std::max(std::min(e[0].x,e[1].x)-overlap,grid.x0));
      size_t X1=grid.X(std::max(e[0].x,e[1].x)+overlap);
      size_t Y0=grid.Y(std::max(std::min(e[0].y,e[1].y)-overlap,grid.y0));
      size_t Y1=grid.Y(std::max(e[0].y,e[1].y)+overlap);
      for(size_t x=X0; x <= X1; ++x)
        for(size_t y=Y0; y <= Y1; ++y)
          for(Index j : grid.cells[grid.nx*y+x])
            if(layerOf[j] == current && !found.count(j) &&
               nearVisible(j,e,overlap)) {
              found[j]=1;
              result.push_back(j);
            }
    }
  }
  return result;
}

// Construct the layer with index current from the given triangles, of which
// only some need to be painted, marking as needed any triangles that must
// subsequently be painted.
void VectorMesh::output(VectorLayer& layer, const vector<Index>& members,
                        const vector<Index>& painted, size_t skirted,
                        const vector<Index>& layerOf, Index current,
                        vector<char>& needed) const
{
  layer.opacity=opacity(triangles[members[0]]);
  const double overlap=scene.overlap;
  LayerBuilder builder; // Determines the outline of the entire layer
  LayerBuilder part;    // The triangles that need to be painted
  bool all=layer.opacity < 1.0;

  // The edges where the color of the surface changes abruptly
  unordered_map<Key,char,KeyHash> edges;
  if(!all)
    for(size_t s=0; s < painted.size(); ++s) {
      Index i=painted[s];
      addVisible(part,i);
      if(s >= skirted) continue;
      const Triangle& t=triangles[i];
      for(int k=0; k < 3; ++k)
        if(abrupt(i,k))
          edges[pairKey(corners[t.c[k]].vertex,
                        corners[t.c[(k+1)%3]].vertex)]=1;
    }

  // The distance (at most) to this layer of vertices that lie beyond a seam,
  // where the layer meets either a subsequent layer or a hidden triangle
  unordered_map<Index,double> distance;
  vector<Index> beyond; // Triangles on the other side of the seam
  // The color of this layer at each vertex of the seam, as seen by the given
  // triangle beyond it, or by any other one (none)
  unordered_map<Key,Vec3,KeyHash> seam;

  // Can this layer be extended underneath triangle i?
  auto extensible=[&](Index i) {
    return layerOf[i] != current && opacity(triangles[i]) >= 1.0 &&
    (triangles[i].hidden || layerOf[i] > current);
  };

  if(all) {
    // Some renderers paint a pixel on the boundary between two triangles with
    // the color of the latter. Where surfaces pass through each other, they
    // exchange levels: alternate the order so that they don't both leave the
    // same color there.
    for(Index i : members)
      if(triangles[i].level == none || triangles[i].level % 2 == 0)
        addVisible(builder,i);
    for(size_t k=members.size(); k > 0; --k) {
      Index i=members[k-1];
      if(triangles[i].level != none && triangles[i].level % 2)
        addVisible(builder,i);
    }
  }

  for(Index i : members) {
    if(all) break;
    addVisible(builder,i);
    const Triangle& t=triangles[i];
    for(int k=0; k < 3; ++k) {
      Index N=neighbors[3*(size_t) i+k].triangle;
      if(N != none && extensible(N) &&
         nearVisible(i,edge(i,k),0.5*overlap)) {
        for(int l : {k,(k+1)%3}) {
          Index v=corners[t.c[l]].vertex;
          distance[v]=0.0;
          seam.insert(std::make_pair(Key(v,N),color(t,l)));
          seam.insert(std::make_pair(Key(v,none),color(t,l)));
        }
        beyond.push_back(N);
      }
    }
  }

  // Extend this layer underneath the triangles near the seam.
  vector<Index> extension=nearby(beyond,distance,overlap,extensible);
  vector<Polygon> uncovered,R;
  vector<Index> P;
  vector<Vec3> c;
  for(Index i : extension) {
    const Triangle& t=triangles[i];
    bool ccw=this->ccw(t);
    int order[3];
    double d[3];
    for(int k=0; k < 3; ++k) {
      order[k]=ccw ? k : 2-k;
      auto q=distance.find(corners[t.c[order[k]]].vertex);
      d[k]=q == distance.end() ? overlap : q->second;
    }

    Polygon q;
    vector<Key> keys;
    c.clear();
    // The color of this layer near vertex k: if the color of the surface isn't
    // continuous across the seam, extend that of the layer.
    auto shade=[&](int k) {
      Index v=corners[t.c[order[k]]].vertex;
      auto s=seam.find(Key(v,i));
      if(s == seam.end()) s=seam.find(Key(v,none));
      if(s != seam.end()) return s->second;
      auto p=builder.nodeIndex.find(Key(v,none));
      return p != builder.nodeIndex.end() ? builder.nodes[p->second].color :
      color(t,order[k]);
    };
    // Add the point where the extension ends on the edge from k to l.
    auto end=[&](int k, int l) {
      Index v=corners[t.c[order[k]]].vertex;
      Index w=corners[t.c[order[l]]].vertex;
      double f=std::min((overlap-d[k])/(d[l]-d[k]),1.0);
      q.push_back(interp(vertices[v].z,vertices[w].z,f));
      keys.push_back(f < 1.0 ? Key(v,w) : Key(w,none));
      c.push_back(interp(shade(k),shade(l),f));
    };
    for(int k=0; k < 3; ++k) {
      int l=(k+1)%3;
      if(d[k] < overlap) {
        q.push_back(point(t,order[k]).z);
        keys.push_back(Key(corners[t.c[order[k]]].vertex,none));
        c.push_back(shade(k));
        if(d[l] >= overlap) end(k,l);
      } else if(d[l] < overlap) end(l,k);
    }
    if(q.size() < 3) continue;

    bool paint=true;
    if(t.hidden) {
      // Will the extension be completely covered by subsequent layers?
      uncovered.assign(1,q);
      for(Index j : covers[i]) {
        if(layerOf[j] == none || layerOf[j] <= current) continue;
        Vec2 B[3];
        for(int k=0; k < 3; ++k) B[k]=point(triangles[j],k).z;
        R.clear();
        for(const Polygon& u : uncovered) subtract(u,B,R);
        uncovered.swap(R);
        if(uncovered.empty()) break;
      }
      bool covered=true;
      double exposed=0.0;
      for(const Polygon& u : uncovered) {
        if(!thin(u,0.5*scene.outlineTolerance)) covered=false;
        exposed += area(u);
      }
      if(!covered) continue;
      for(Index j : covers[i])
        if(layerOf[j] != none && layerOf[j] > current) needed[j]=1;
      // As meshes aren't antialiased, even an exposed sliver would be visible.
      // The base layer already provides the correct color there.
      paint=exposed <= areaFuzz;
    } else {
      // The extension also covers whatever lies in front of this part of
      // triangle i.
      needed[i]=1;
      for(Index j : covers[i]) {
        if(needed[j] || layerOf[j] == none || layerOf[j] <= current) continue;
        Vec2 B[3];
        for(int k=0; k < 3; ++k) B[k]=point(triangles[j],k).z;
        if(near(q,polygon(B),overlap)) needed[j]=1;
      }
    }

    P.clear();
    for(size_t k=0; k < q.size(); ++k)
      P.push_back(builder.node(keys[k],q[k],c[k]));
    builder.add(P,c);
    if(paint && !all) {
      P.clear();
      for(size_t k=0; k < q.size(); ++k)
        P.push_back(part.node(keys[k],q[k],c[k]));
      part.add(P,c);
    }
  }

  if(all) {
    builder.skirt(layer,scene.overlap);
    builder.mesh(layer);
  } else {
    // Elsewhere, the base layer already provides the correct color.
    part.retain(edges);
    part.skirt(layer,scene.overlap);
    part.mesh(layer);
  }
  builder.outline(layer,0.1*scene.outlineTolerance);
}

// Determine whether a dot is visible, and the layer upon which it should be
// painted.
void VectorMesh::dots(Strokes& result, const vector<size_t>& layer,
                      const Grid& grid, const VectorCurve& dot) const
{
  const double *M=scene.modelview;
  const Vec3& v=dot.P[0];
  Vertex V=project(Vec3(M[0]*v.x+M[1]*v.y+M[2]*v.z+M[3],
                        M[4]*v.x+M[5]*v.y+M[6]*v.z+M[7],
                        M[8]*v.x+M[9]*v.y+M[10]*v.z+M[11]));
  double margin=4.0*scene.surfaceTolerance+0.5*dot.width;
  size_t slot=result.size();
  if(grid.contains(V.z))
    for(Index i : grid.cell(V.z)) {
      const Triangle& t=triangles[i];
      bool opaque=opacity(t) >= 1.0;
      if(!opaque && (layer[i] == 0 || layer[i] >= slot)) continue;
      Point q[3]={point(t,0),point(t,1),point(t,2)};
      double A=cross(q[0].z,q[1].z,V.z);
      double B=cross(q[1].z,q[2].z,V.z);
      double C=cross(q[2].z,q[0].z,V.z);
      if(!((A >= 0.0 && B >= 0.0 && C >= 0.0) ||
           (A <= 0.0 && B <= 0.0 && C <= 0.0))) continue;
      Plane plane(q[0],q[1],q[2]);
      double scale=vertices[corners[t.c[0]].vertex].depthscale;
      double slope=length(plane.gradient)*scale;
      if(scale*(plane(V.z)-V.depth) <= margin*sqrt(1.0+slope*slope)) continue;
      if(opaque) return;
      slot=layer[i];
    }
  VectorStroke S;
  S.P.push_back(V.z);
  S.cyclic=false;
  S.style=dot.style;
  result[slot-1].push_back(S);
}

// Determine which portions of the curves are visible, and the layer upon which
// each is to be painted. The argument layer specifies the index of the
// transparent layer (if any) that contains each triangle.
void VectorMesh::strokes(Strokes& result, const vector<size_t>& layer) const
{
  const size_t last=result.size()-1;
  const size_t invisible=SIZE_MAX;
  // Disregard intervals shorter than this, in bp.
  const double shortest=0.25;

  Grid grid(boxes());

  struct Run {
    double a,b;    // Parameters
    double length;
    size_t layer;
  };
  unordered_map<Key,vector<size_t>,KeyHash> previous;

  for(size_t index=0; index < scene.curves.size(); ++index) {
    const VectorCurve& curve=scene.curves[index];
    size_t n=curve.P.size()/3;
    if(n == 0) {
      if(!curve.P.empty()) dots(result,layer,grid,curve);
      continue;
    }
    const double *M=scene.modelview;
    vector<Vec3> P;
    for(const Vec3& v : curve.P)
      P.push_back(Vec3(M[0]*v.x+M[1]*v.y+M[2]*v.z+M[3],
                       M[4]*v.x+M[5]*v.y+M[6]*v.z+M[7],
                       M[8]*v.x+M[9]*v.y+M[10]*v.z+M[11]));

    // Abutting patches share mesh lines, which should be painted only once.
    double tolerance=64.0*fuzz;
    auto round=[&](double x) {
      return (uint64_t) (int64_t) floor(x/(16.0*tolerance)+0.5);
    };
    Vec3 middle=n % 2 ? bezier(P[3*(n/2)],P[3*(n/2)+1],P[3*(n/2)+2],
                               P[3*(n/2)+3],0.5) : P[3*(n/2)];
    vector<size_t>& Q=previous[Key(round(middle.x),round(middle.y),
                                   round(middle.z))];
    bool redundant=false;
    for(size_t q : Q) {
      const VectorCurve& C=scene.curves[q];
      if(C.style != curve.style || C.cyclic != curve.cyclic ||
         C.P.size() != P.size()) continue;
      bool same=true,opposite=true;
      for(size_t k=0; k < P.size(); ++k) {
        const Vec3& v=curve.P[k];
        if(length(C.P[k]-v) > tolerance) same=false;
        if(length(C.P[P.size()-1-k]-v) > tolerance) opposite=false;
      }
      if(same || opposite) redundant=true;
    }
    if(redundant) continue;
    Q.push_back(index);

    vector<Run> runs;
    auto append=[&](double a, double b, double length, size_t layer) {
      if(!runs.empty() && runs.back().layer == layer) {
        runs.back().b=b;
        runs.back().length += length;
      } else {
        Run r={a,b,length,layer};
        runs.push_back(r);
      }
    };

    // A curve is hidden by a triangle that lies at least this far in front of
    // it, as measured, in bp, along the normal to the triangle.
    double margin=4.0*scene.surfaceTolerance+0.5*curve.width;

    vector<Index> candidates;
    struct Interval {
      double a,b;
      size_t layer; // invisible if the triangle is opaque
    };
    vector<Interval> intervals;
    vector<double> breaks;

    for(size_t i=0; i < n; ++i) {
      const Vec3 *p=&P[3*i];
      double scale=std::max(project(p[0]).scale,project(p[3]).scale);
      double bend=scale*std::max(length(p[0]-2.0*p[1]+p[2]),
                                 length(p[1]-2.0*p[2]+p[3]));
      size_t m=(size_t) std::min(std::max(ceil(sqrt(0.75*bend/
                                     (0.5*scene.surfaceTolerance))),1.0),
                                 1000.0);
      Vertex A=project(p[0]);
      for(size_t j=0; j < m; ++j) {
        double t0=i+(double) j/m;
        double t1=i+(double) (j+1)/m;
        Vertex B=project(bezier(p[0],p[1],p[2],p[3],(double) (j+1)/m));
        Vec2 d=B.z-A.z;
        double L=length(d);

        // Find the triangles that this segment meets.
        double x0=std::min(A.z.x,B.z.x);
        double y0=std::min(A.z.y,B.z.y);
        double x1=std::max(A.z.x,B.z.x);
        double y1=std::max(A.z.y,B.z.y);
        grid.find(candidates,x0,y0,x1,y1);

        // Find the portion of the segment that each triangle obscures.
        intervals.clear();
        breaks.assign(1,0.0);
        for(Index k : candidates) {
          const Triangle& t=triangles[k];
          size_t slot=opacity(t) >= 1.0 ? invisible : layer[k];
          if(slot == 0) continue;
          Point q[3]={point(t,0),point(t,1),point(t,2)};
          double s=cross(q[0].z,q[1].z,q[2].z) >= 0.0 ? 1.0 : -1.0;
          double a=0.0,b=1.0;
          auto restrict=[&](double f, double g) {
            // Restrict to where the function that is f at 0 and g at 1 is
            // positive.
            if(f <= 0.0 && g <= 0.0) b=-1.0;
            else if(f < 0.0) a=std::max(a,f/(f-g));
            else if(g < 0.0) b=std::min(b,f/(f-g));
          };
          for(int l=0; l < 3; ++l) {
            const Vec2& u=q[l].z;
            const Vec2& v=q[(l+1)%3].z;
            // Close any gaps due to roundoff error.
            double e=1.0e-6*length(v-u);
            restrict(s*cross(u,v,A.z)+e,s*cross(u,v,B.z)+e);
          }
          if(a > b) continue;
          Plane plane(q[0],q[1],q[2]);
          double depthscale=vertices[corners[t.c[0]].vertex].depthscale;
          double slope=length(plane.gradient)*depthscale;
          double cosine=1.0/sqrt(1.0+slope*slope);
          double f=depthscale*cosine;
          restrict(f*(plane(A.z)-A.depth)-margin,f*(plane(B.z)-B.depth)-margin);
          if(a > b) continue;
          Interval I={a,b,slot};
          intervals.push_back(I);
          breaks.push_back(a);
          breaks.push_back(b);
        }
        breaks.push_back(1.0);
        std::sort(breaks.begin(),breaks.end());
        // Convert a fraction of the projected segment to a curve parameter,
        // allowing for foreshortening.
        auto parameter=[&](double s) {
          if(!scene.infinity) {
            double f=s*B.depth;
            s=f/((1.0-s)*A.depth+f);
          }
          return interp(t0,t1,s);
        };
        for(size_t k=1; k < breaks.size(); ++k) {
          double a=breaks[k-1];
          double b=breaks[k];
          if(b-a < 1.0e-9) continue;
          double c=0.5*(a+b);
          size_t slot=last+1;
          for(const Interval& I : intervals) {
            if(c < I.a || c > I.b) continue;
            if(I.layer == invisible) {
              slot=invisible;
              break;
            }
            slot=std::min(slot,I.layer);
          }
          if(slot != invisible) --slot; // Paint on top of the preceding layer.
          append(parameter(a),parameter(b),(b-a)*L,slot);
        }
        A=B;
      }
    }

    // Disregard curves that are reduced to a point, such as a mesh line at the
    // pole of a sphere.
    double total=0.0;
    for(const Run& r : runs) total += r.length;
    if(total == 0.0) continue;

    // Remove short runs.
    if(runs.size() > 1) {
      vector<Run> R;
      R.swap(runs);
      double carry=0.0;   // Total length of the runs that have been removed
      double start=R[0].a;
      for(const Run& r : R) {
        if(r.length < shortest) {
          if(runs.empty()) carry += r.length;
          else append(r.a,r.b,r.length,runs.back().layer);
        } else if(runs.empty()) append(start,r.b,carry+r.length,r.layer);
        else append(r.a,r.b,r.length,r.layer);
      }
    }

    // Leave room for the line cap where a curve disappears behind a surface.
    for(size_t k=0; k < runs.size(); ++k) {
      Run& r=runs[k];
      if(r.layer == invisible || r.length == 0.0) continue;
      double trim=std::min(0.5*curve.cap/r.length,0.25)*(r.b-r.a);
      if(k+1 < runs.size() && runs[k+1].layer == invisible) r.b -= trim;
      if(k > 0 && runs[k-1].layer == invisible) r.a += trim;
    }

    // Join the ends of a closed curve.
    bool whole=runs.size() == 1;
    double offset=n;
    if(curve.cyclic && runs.size() > 1 &&
       runs[0].layer == runs.back().layer) {
      runs.back().b=offset+runs[0].b;
      runs.erase(runs.begin());
    }

    for(const Run& r : runs) {
      if(r.layer == invisible || r.b <= r.a) continue;
      VectorStroke S;
      S.style=curve.style;
      S.cyclic=curve.cyclic && whole;
      // Approximate the projection of each piece by a cubic.
      size_t pieces=scene.infinity ? 1 : 4;
      size_t k=(size_t) (r.a*pieces);
      double a=r.a;
      while(a < r.b-1.0e-9) {
        ++k;
        double b=std::min((double) k/pieces,r.b);
        if(b <= a+1.0e-9 && b < r.b) continue;
        size_t i=std::min((size_t) floor(0.5*(a+b)),2*n-1);
        const Vec3 *p=&P[3*(i % n)];
        double h=b-a;
        Vec2 z[2],D[2];
        for(int e=0; e < 2; ++e) {
          double t=clamp01((e ? b : a)-i);
          Vec3 v=bezier(p[0],p[1],p[2],p[3],t);
          Vec3 d=h*bezierP(p[0],p[1],p[2],p[3],t);
          z[e]=project(v).z;
          // Differentiate the projection.
          double size=length(d);
          if(size > 0.0) {
            double f=scene.infinity ? 1.0 : 1.0e-4*length(v)/size;
            D[e]=(0.5/f)*(project(v+f*d).z-project(v-f*d).z);
          }
        }
        if(S.P.empty()) S.P.push_back(z[0]);
        S.P.push_back(z[0]+D[0]);
        S.P.push_back(z[1]-D[1]);
        S.P.push_back(z[1]);
        a=b;
      }
      if(S.P.size() > 1)
        result[std::min(r.layer,last)].push_back(S);
    }
  }
}

// Split a convex polygon according to the sign of an affine function.
template<class F>
static void splitPolygon(const Polygon& P, F f, Polygon& positive,
                         Polygon& negative)
{
  positive.clear();
  negative.clear();
  size_t n=P.size();
  for(size_t i=0; i < n; ++i) {
    const Vec2& p=P[i];
    const Vec2& q=P[(i+1) % n];
    double a=f(p);
    double b=f(q);
    if(a >= 0.0) positive.push_back(p);
    if(a <= 0.0) negative.push_back(p);
    if((a > 0.0 && b < 0.0) || (a < 0.0 && b > 0.0)) {
      Vec2 z=interp(p,q,a/(a-b));
      positive.push_back(z);
      negative.push_back(z);
    }
  }
}

static double polygonArea(const Polygon& P)
{
  double sum=0.0;
  for(size_t i=2; i < P.size(); ++i) sum += cross(P[0],P[i-1],P[i]);
  return 0.5*fabs(sum);
}

// Determine which portions of the figures are visible, and the layers upon
// which they are to be painted. The argument layer is as for strokes.
void VectorMesh::fragments(vector<VectorLayer>& L,
                           const vector<size_t>& layer) const
{
  if(scene.figures.empty()) return;
  // Disregard polygons with a smaller area than this, in square bp.
  const double smallest=1.0e-4;
  // Enlarge triangles by this distance, in bp, to close any gaps.
  const double enlarge=1.0e-4;

  Grid grid(boxes());
  vector<Index> candidates;
  Polygon inside,outside,rest;

  for(size_t index=0; index < scene.figures.size(); ++index) {
    const VectorFigure& figure=scene.figures[index];
    const double *M=scene.modelview;
    Vertex V[3];
    for(int k=0; k < 3; ++k) {
      const Vec3& v=figure.plane[k];
      V[k]=project(Vec3(M[0]*v.x+M[1]*v.y+M[2]*v.z+M[3],
                        M[4]*v.x+M[5]*v.y+M[6]*v.z+M[7],
                        M[8]*v.x+M[9]*v.y+M[10]*v.z+M[11]));
    }
    Plane plane(V[0],V[1],V[2]);
    if(!std::isfinite(plane.gradient.x) || !std::isfinite(plane.gradient.y))
      plane.gradient=Vec2();
    double margin=4.0*scene.surfaceTolerance+0.5*figure.width;

    // If the first two points lie on a surface, so does the figure.
    Vec2 middle=0.5*(V[0].z+V[1].z);
    if(grid.contains(middle)) {
      double depth=plane(middle);
      double closest=margin;
      for(Index k : grid.cell(middle)) {
        const Triangle& t=triangles[k];
        Point q[3]={point(t,0),point(t,1),point(t,2)};
        double A=cross(q[0].z,q[1].z,middle);
        double B=cross(q[1].z,q[2].z,middle);
        double C=cross(q[2].z,q[0].z,middle);
        if(!((A >= 0.0 && B >= 0.0 && C >= 0.0) ||
             (A <= 0.0 && B <= 0.0 && C <= 0.0))) continue;
        Plane surface(q[0],q[1],q[2]);
        double depthscale=vertices[corners[t.c[0]].vertex].depthscale;
        double slope=length(surface.gradient)*depthscale;
        double f=depthscale/sqrt(1.0+slope*slope);
        double distance=std::max(fabs(f*(surface(V[0].z)-V[0].depth)),
                                 fabs(f*(surface(V[1].z)-V[1].depth)));
        if(!(distance < closest)) continue;
        closest=distance;
        plane.o=middle;
        plane.depth=depth;
        plane.gradient=surface.gradient;
      }
    }

    const Vec2& m=figure.min;
    const Vec2& M1=figure.max;
    vector<Polygon> visible(1);
    visible[0].push_back(m);
    visible[0].push_back(Vec2(M1.x,m.y));
    visible[0].push_back(M1);
    visible[0].push_back(Vec2(m.x,M1.y));

    // Remove whatever triangle k obscures; return true if there is any.
    auto obscure=[&](Index k) {
      const Triangle& t=triangles[k];
      Point q[3]={point(t,0),point(t,1),point(t,2)};
      double s=cross(q[0].z,q[1].z,q[2].z) >= 0.0 ? 1.0 : -1.0;
      Plane front(q[0],q[1],q[2]);
      double depthscale=vertices[corners[t.c[0]].vertex].depthscale;
      Vec2 g=depthscale*front.gradient;
      Vec2 h=depthscale*plane.gradient;
      double G=1.0+dot(g,g);
      double f=depthscale/sqrt(G);
      // The margin allows a figure to lie on a surface. It doesn't apply to one
      // that meets the surface at a right angle.
      double cosine=(1.0+dot(g,h))/sqrt(G*(1.0+dot(h,h)));
      double offset=margin*cosine*cosine;
      auto side=[&](int l, const Vec2& z) {
        if(l == 3) return f*(front(z)-plane(z))-offset;
        const Vec2& u=q[l].z;
        const Vec2& v=q[(l+1) % 3].z;
        return s*cross(u,v,z)+enlarge*length(v-u);
      };
      bool obscured=false;
      vector<Polygon> remaining;
      for(const Polygon& P : visible) {
        rest=P;
        for(int l=0; l < 4 && !rest.empty(); ++l) {
          splitPolygon(rest,[&](const Vec2& z) {return side(l,z);},inside,
                       outside);
          rest.swap(inside);
        }
        if(rest.size() < 3 || polygonArea(rest) == 0.0) {
          remaining.push_back(P);
          continue;
        }
        obscured=true;
        rest=P;
        for(int l=0; l < 4; ++l) {
          splitPolygon(rest,[&](const Vec2& z) {return side(l,z);},inside,
                       outside);
          if(polygonArea(outside) > smallest) remaining.push_back(outside);
          rest.swap(inside);
        }
      }
      visible.swap(remaining);
      return obscured;
    };

    grid.find(candidates,m.x,m.y,M1.x,M1.y);
    bool whole=true;
    vector<std::pair<size_t,Index> > transparent;
    for(Index k : candidates) {
      if(opacity(triangles[k]) < 1.0) {
        if(layer[k] > 0) transparent.push_back(std::make_pair(layer[k],k));
      } else if(obscure(k)) whole=false;
      if(visible.empty()) break;
    }

    auto paint=[&](size_t slot) {
      VectorFragment F;
      F.figure=index;
      F.whole=whole;
      if(!whole) F.clip=visible;
      L[slot].fragments.push_back(F);
    };

    // Paint the figure beneath each transparent layer that obscures part of it,
    // and then repaint whatever is in front of that layer.
    std::sort(transparent.begin(),transparent.end());
    for(size_t i=0; i < transparent.size() && !visible.empty();) {
      size_t slot=transparent[i].first;
      vector<Polygon> before=visible;
      bool obscured=false;
      for(; i < transparent.size() && transparent[i].first == slot; ++i)
        if(obscure(transparent[i].second)) obscured=true;
      if(obscured) {
        visible.swap(before);
        paint(slot-1);
        visible.swap(before);
        if(figure.once) visible.clear();
        whole=false;
      }
    }
    if(!visible.empty()) paint(L.size()-1);
  }
}

void VectorMesh::construct(vector<VectorLayer>& L, const VectorLayer *coarse)
{
  tessellate();
  for(Triangle& t : triangles) t.group=t.level=none;
  findRegions();
  cutIntersections();
  findRegions();
  compareDepths();
  discardNoise();
  if(findGroups()) {
    findRegions();
    overlaps.clear();
    compareDepths();
    discardNoise();
    findLevels();
  }
  removeHidden();
  findRegions();
  layers(L,coarse);
}

vector<VectorLayer> VectorScene::layers() const
{
  vector<VectorLayer> L;
  if(patches.empty() && curves.empty()) return L;

  // Some renderers omit an occasional row of pixels from a triangle, so begin
  // with a rough approximation of the opaque surfaces.
  VectorScene rough(*this);
  rough.curves.clear();
  rough.figures.clear();
  rough.outlineTolerance *= 10.0;
  rough.surfaceTolerance *= 6.0;
  rough.colorTolerance *= 5.0;
  rough.overlap=0.0;
  vector<VectorLayer> C;
  VectorMesh(rough).construct(C,NULL);
  VectorLayer coarse;
  if(!C.empty()) coarse=C[0];

  VectorMesh(*this).construct(L,&coarse);
  return L;
}

} // namespace camp
