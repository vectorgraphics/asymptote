import three;

// Golden fixture: point sprites via pixel(), which the renderer draws with its
// fixed on-screen-size point-sprite (pixel) path.
size(200);
currentprojection=perspective(6,7,8);

triple[] P={(0,0,0),(1,0,0.2),(0.5,1,0.4),(0.2,0.5,0.8),(1,1,0.1),(0.4,0.4,0.5)};
pen[] C={red,green,blue,orange,magenta,gray(0.3)};
for(int i=0; i < P.length; ++i)
  pixel(P[i], C[i], 5);
