// Temporary. visible_pieces FILE.f32 [plant|plant0|fine] : pieces of the drawn surface, step by step.
// Places in cm, 250 particles, floor y = 0. Density at a point: the sum over particles and floor twins of
// V 315/(64 pi R^3) (1 - r^2/R^2)^3 for r < R. A twin (x, -y, z) belongs to every particle with y < R.
// Grid points at whole multiples of the spacing from the origin, y >= 0; f >= .5 is inside; six neighbours join.
// Read at 1 cm in every step; at .5 cm too where 1 cm shows not one piece, where a particle is away by the
// 10.6 cm chain, and in every tenth step. plant: particles at x > the middle's x are moved 60 cm in x.
// plant0: the same with x > 0. fine: the recording as it is, every step read at .5 cm too.
// Line: step, particles away, pieces at 1 cm, points of the largest piece, points of all others together,
// then the same three at .5 cm or - - -
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define N 250
static const double R=15.299859,V=147.9016,LEVEL=.5;
static double*g;static long*q;static size_t room;
static int pieces(double p[N][3],double h,long*big,long*rest){
  long a[3],n[3];double top=V*315/(64*M_PI*R*R*R);
  for(int k=0;k<3;k++){double l=p[0][k],u=l;for(int i=1;i<N;i++){l=fmin(l,p[i][k]);u=fmax(u,p[i][k]);}
    a[k]=(long)floor((l-R)/h);if(k==1)a[k]=0;n[k]=(long)ceil((u+R)/h)-a[k]+1;}
  size_t M=(size_t)(n[0]*n[1]*n[2]);if(M>room){free(g);free(q);g=malloc(M*sizeof*g);q=malloc(M*sizeof*q);room=M;if(!g||!q)exit(2);}
  memset(g,0,M*sizeof*g);
  for(int i=0;i<N;i++)for(int twin=0;twin<=(p[i][1]<R);twin++){double c[3]={p[i][0],twin?-p[i][1]:p[i][1],p[i][2]};
    for(long x=fmax(0,ceil((c[0]-R)/h)-a[0]);x<n[0]&&(x+a[0])*h<=c[0]+R;x++){double dx=(x+a[0])*h-c[0];
     for(long y=fmax(0,ceil((c[1]-R)/h));y<n[1]&&y*h<=c[1]+R;y++){double dy=y*h-c[1],s=R*R-dx*dx-dy*dy;if(s<=0)continue;s=sqrt(s);
      for(long z=fmax(0,ceil((c[2]-s)/h)-a[2]);z<n[2]&&(z+a[2])*h<=c[2]+s;z++){double dz=(z+a[2])*h-c[2],e=1-(dx*dx+dy*dy+dz*dz)/(R*R);if(e>0)g[(x*n[1]+y)*n[2]+z]+=top*e*e*e;}}}}
  int found=0;*big=*rest=0;
  for(size_t s=0;s<M;s++){if(g[s]<LEVEL)continue;long head=0,tail=0;q[tail++]=(long)s;g[s]=-1;
    while(head<tail){long at=q[head++],z=at%n[2],y=at/n[2]%n[1],x=at/n[2]/n[1];
      long to[6][3]={{x-1,y,z},{x+1,y,z},{x,y-1,z},{x,y+1,z},{x,y,z-1},{x,y,z+1}};
      for(int k=0;k<6;k++){long*t=to[k];if(t[0]<0||t[1]<0||t[2]<0||t[0]>=n[0]||t[1]>=n[1]||t[2]>=n[2])continue;long b=(t[0]*n[1]+t[1])*n[2]+t[2];if(g[b]>=LEVEL){g[b]=-1;q[tail++]=b;}}}
    if(tail>*big){*rest+=*big;*big=tail;}else *rest+=tail;found++;}
  return found;}
static int away(double p[N][3]){int seen[N]={0},best=0;for(int i=0;i<N;i++){if(seen[i])continue;int s[N],h=0,t=0;s[t++]=i;seen[i]=1;
  while(h<t){int j=s[h++];for(int k=0;k<N;k++)if(!seen[k]){double d=0;for(int c=0;c<3;c++)d+=(p[j][c]-p[k][c])*(p[j][c]-p[k][c]);if(d<10.6*10.6){seen[k]=1;s[t++]=k;}}}
  if(t>best)best=t;}return N-best;}
int main(int c,char**v){if(c<2)return 1;FILE*f=fopen(v[1],"rb");if(!f)return 1;int plant=c>2?!strcmp(v[2],"plant")?1:!strcmp(v[2],"plant0")?2:!strcmp(v[2],"fine")?3:-1:0;if(plant<0)return 1;float b[3*N];long step=0;size_t got;
  while((got=fread(b,sizeof(float),3*N,f))==3*N){double p[N][3],m=0;for(int i=0;i<N;i++)for(int k=0;k<3;k++)p[i][k]=b[3*i+k];
    int out=away(p);if(plant==1||plant==2){for(int i=0;i<N;i++)m+=p[i][0]/N;for(int i=0;i<N;i++)if(p[i][0]>(plant==1?m:0))p[i][0]+=60;}
    long b1,r1;int a=pieces(p,1,&b1,&r1);printf("%ld %d %d %ld %ld ",step,out,a,b1,r1);
    if(plant==3||a!=1||out||step%10==0){int d=pieces(p,.5,&b1,&r1);printf("%d %ld %ld\n",d,b1,r1);}else puts("- - -");step++;}
  return got||!step?1:0;}
