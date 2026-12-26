// Temporary. The count of visible_pieces.c for the ladder: pieces of the drawn surface of one state, places in m.
#define main visible_pieces_main
#include "visible_pieces.c"
#undef main
int drawn_pieces(const double*places,double spacing){double p[N][3];long big,rest;for(int i=0;i<N;i++)for(int k=0;k<3;k++)p[i][k]=(float)(places[3*i+k]*100.0);return pieces(p,spacing,&big,&rest);}
