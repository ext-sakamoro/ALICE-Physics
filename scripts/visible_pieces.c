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
static double*g;static size_t room;
static int pieces(double p[N][3],double h,long*big,long*rest){
  long a[3],n[3];double top=V*315/(64*M_PI*R*R*R);
  for(int k=0;k<3;k++){double l=p[0][k],u=l;for(int i=1;i<N;i++){l=fmin(l,p[i][k]);u=fmax(u,p[i][k]);}
    a[k]=(long)floor((l-R)/h);if(k==1)a[k]=0;n[k]=(long)ceil((u+R)/h)-a[k]+1;}
  size_t M=(size_t)(n[0]*n[1]*n[2]);if(M>room){free(g);g=malloc(M*sizeof*g);room=M;if(!g)exit(2);}
  memset(g,0,M*sizeof*g);
  static double z2[4096];
  for(int i=0;i<N;i++){long za=fmax(0,ceil((p[i][2]-R)/h)-a[2]),ze=fmin(n[2]-1,floor((p[i][2]+R)/h)-a[2]);if(n[2]>4096)exit(2);for(long z=za;z<=ze;z++){double dz=(z+a[2])*h-p[i][2];z2[z]=dz*dz;}
   for(int twin=0;twin<=(p[i][1]<R);twin++){double c[3]={p[i][0],twin?-p[i][1]:p[i][1],p[i][2]};
    for(long x=fmax(0,ceil((c[0]-R)/h)-a[0]);x<n[0]&&(x+a[0])*h<=c[0]+R;x++){double dx=(x+a[0])*h-c[0];
     for(long y=fmax(0,ceil((c[1]-R)/h));y<n[1]&&y*h<=c[1]+R;y++){double dy=y*h-c[1],s=R*R-dx*dx-dy*dy;if(s<=0)continue;s=sqrt(s);double*restrict w=g+(x*n[1]+y)*n[2];long z0=fmax(0,ceil((c[2]-s)/h)-a[2]),z1=fmin(n[2]-1,floor((c[2]+s)/h)-a[2]);
      double b=dx*dx+dy*dy;for(long z=z0;z<=z1;z++){double e=1-(b+z2[z])*(1/(R*R));e=e>0?e:0;w[z]+=top*e*e*e;}}}}}
  // points of a row next to each other are one run; runs that touch in the row before or the layer before are joined
  typedef struct{long a,b,up;}run;static run*r;static long*first,have,rows;
  if(n[0]*n[1]+1>rows){rows=n[0]*n[1]+1;free(first);first=malloc((size_t)rows*sizeof*first);if(!first)exit(2);}
  long m=0;for(long i=0;i<n[0]*n[1];i++){first[i]=m;double*w=g+i*n[2];for(long z=0;z<n[2];z++)if(w[z]>=LEVEL){long s=z;while(z+1<n[2]&&w[z+1]>=LEVEL)z++;
      if(m==have){have=have?2*have:4096;r=realloc(r,(size_t)have*sizeof*r);if(!r)exit(2);}
      r[m]=(run){s,z,m};m++;}
    first[i+1]=m;
    for(int k=0;k<2;k++){long o=k?i-n[1]:i-1;if(k?o<0:i%n[1]==0)continue;
      for(long p1=first[o],q1=first[i];p1<first[o+1]&&q1<m;){if(r[p1].a<=r[q1].b&&r[q1].a<=r[p1].b){long x=p1,y=q1;while(r[x].up!=x)x=r[x].up=r[r[x].up].up;while(r[y].up!=y)y=r[y].up=r[r[y].up].up;if(x<y)r[y].up=x;else r[x].up=y;}
        if(r[p1].b<r[q1].b)p1++;else q1++;}}}
  int found=0;*big=*rest=0;static long*size,sized;if(m>sized){sized=m;size=realloc(size,(size_t)m*sizeof*size);if(!size)exit(2);}
  for(long i=0;i<m;i++)size[i]=0;
  for(long i=0;i<m;i++){long x=i;while(r[x].up!=x)x=r[x].up;size[x]+=r[i].b-r[i].a+1;}
  for(long i=0;i<m;i++)if(size[i]){found++;if(size[i]>*big){*rest+=*big;*big=size[i];}else *rest+=size[i];}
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
