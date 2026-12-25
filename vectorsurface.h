/*****
 * vectorsurface.h
 *
 * Convert a collection of Bezier patches into resolution-independent
 * two-dimensional vector graphics, with hidden surface removal.
 *****/

#ifndef VECTORSURFACE_H
#define VECTORSURFACE_H

#include <cstddef>
#include <vector>

namespace camp {

// Lightweight vectors: unlike pair and triple, these have no virtual base, so
// large numbers of them can be stored compactly outside of the garbage
// collected heap.
struct Vec2 {
  double x,y;
  Vec2(double x=0.0, double y=0.0) : x(x), y(y) {}
};

struct Vec3 {
  double x,y,z;
  Vec3(double x=0.0, double y=0.0, double z=0.0) : x(x), y(y), z(z) {}
};

struct VectorMaterial {
  Vec3 diffuse,emissive,specular; // RGB
  double opacity;
  double shininess,metallic,fresnel0;
  bool lightOn;        // Are vertex colors diffuse (rather than emissive)?
  size_t light;        // Index of the set of lights that apply
};

struct VectorLight {
  Vec3 direction;      // Unit vector, in eye coordinates
  Vec3 color;
};

// A Bezier patch (control point (i,j) is stored in P[4*i+j]) or a
// Bezier triangle (control point (i,j), j <= i, is stored in P[i*(i+1)/2+j]),
// in world coordinates.
struct VectorPatch {
  bool triangular;
  Vec3 P[16];
  std::vector<Vec3> colors; // Empty, or one RGB color per corner
  size_t material;
  size_t surface;      // Later surfaces obscure coincident earlier ones.
};

// A path composed of cubic Bezier segments, or a dot, in world coordinates
struct VectorCurve {
  std::vector<Vec3> P; // 3n+1 control points; for a dot, n=0
  bool cyclic;
  double width;        // Line width, in bp
  double cap;          // Total length, in bp, of the line caps
  size_t style;        // Coincident segments with the same style are redundant.
};

// A visible portion of a curve, or a dot
struct VectorStroke {
  std::vector<Vec2> P; // 3n+1 control points
  bool cyclic;
  size_t style;
};

// A small planar drawing, such as an arrowhead, that surfaces may obscure
struct VectorFigure {
  Vec2 min,max;        // Bounding box of its image, in bp
  Vec3 plane[3];       // Points, in world coordinates, that determine its
                       // plane; the first two are the ends of its axis.
  double width;        // Line width, in bp
  bool once;           // Don't paint any part of this more than once.
};

// The visible portion of a figure
struct VectorFragment {
  size_t figure;       // Index of the figure
  bool whole;          // Is the entire figure visible?
  // Otherwise, clip it to these abutting polygons, which have the same
  // orientation.
  std::vector<std::vector<Vec2> > clip;
};

// A set of triangles that do not overlap each other when projected, to be
// painted over the preceding layers.
struct VectorLayer {
  double opacity;
  // Closed polygons; with the nonzero winding number rule these bound the
  // region to be painted.
  std::vector<std::vector<Vec2> > outline;
  // The vertices of a free-form Gouraud triangle mesh, which overhangs the
  // outline and so must be clipped to it. A vertex with edge flag 0 begins a
  // new triangle, which is completed by the next two vertices. Otherwise, it
  // forms a triangle with the last two (flag 1) or with the first and last
  // (flag 2) vertices of the preceding triangle.
  std::vector<Vec2> vertices;
  std::vector<char> flags;
  std::vector<Vec3> colors;
  // Curves to be painted on top of this layer
  std::vector<VectorStroke> strokes;
  // Figures to be painted on top of these curves
  std::vector<VectorFragment> fragments;
};

struct VectorScene {
  std::vector<VectorCurve> curves;
  std::vector<VectorFigure> figures;
  std::vector<VectorPatch> patches;
  std::vector<VectorMaterial> materials;
  std::vector<std::vector<VectorLight> > lights;

  // Rows of the 4x4 matrix mapping world coordinates to eye coordinates
  // (with the viewer looking in the direction -Z):
  double modelview[16];
  // Rows of the 4x4 matrix mapping eye coordinates to homogeneous image
  // coordinates:
  double projection[16];
  bool infinity;            // Is the viewer infinitely far away?
  // Affine map x'=T[0]+T[1]x+T[2]y, y'=T[3]+T[4]x+T[5]y from image
  // coordinates to PostScript big points:
  double T[6];

  // Resolution parameters, in PostScript big points:
  double outlineTolerance;  // for silhouettes, creases, and boundaries
  double surfaceTolerance;  // for the interior of a surface
  double overlap;           // overlap of abutting layers
  double colorTolerance;    // as a fraction of full intensity

  VectorScene() : infinity(true), outlineTolerance(0.02),
                  surfaceTolerance(0.25), overlap(0.75),
                  colorTolerance(0.012) {}

  // Return the visible portion of the scene, from back to front.
  std::vector<VectorLayer> layers() const;
};

} // namespace camp

#endif
