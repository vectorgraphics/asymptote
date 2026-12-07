import three;

// Golden fixture: per-vertex colored planar patches with nolight (colors are
// used as-is), including one semi-transparent patch to exercise alpha blending.
size(200);
currentprojection=perspective(6,7,8);
currentlight=nolight;

triple a=(0,0,0), b=(1.2,0,0), c=(0.6,1,0);
draw(surface(a--b--c--cycle, new pen[] {red, green, blue}), nolight);

triple d=(0.3,0.3,0.15), e=(1.0,0.4,0.25), f=(0.65,1.0,0.35);
draw(surface(d--e--f--cycle,
  new pen[] {red+opacity(0.3), blue+opacity(0.3), yellow+opacity(0.3)}), nolight);
