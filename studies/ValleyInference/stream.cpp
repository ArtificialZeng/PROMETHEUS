#include <cstdint>
#include <cmath>
#include <algorithm>
#include <random>
static double uni(std::mt19937_64& rng){return (rng()>>11)*0x1.0p-53;}
extern "C" void run(int n,int L,int mode,int m,double *profile,double sd,double dark,double lag,
                    double a,double b,double g,int seed,const int8_t *x,double *signal){
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss;
    int k=n/2;
    double memory=.5;
    auto read=[&](double p){
        double z=p*1000.;
        int i=std::min(999,(int)z);
        return profile[i]*(i+1-z)+profile[i+1]*(z-i);
    };
    for(int l=0;l<L;l++){
        if(x[l]<0)k=n-k;
        if(mode<2){
            double t=0.;
            while(true){
                double p=double(k)/n;
                double f=.03+.94*(mode==0?p:std::clamp(read(p),0.,1.));
                double up=(n-k)*(a+.97*g*f+dark),dn=k*(b+.03*g*f+dark);
                t-=std::log(1.-uni(rng))/(up+dn);
                if(t>=1.)break;
                k+=(uni(rng)*(up+dn)<up)?1:-1;
            }
        }else{
            for(int j=0;j<m;j++){
                double p=double(k)/n;
                double y=read(p);
                if(sd>0)y+=sd*gauss(rng);
                double R=.03+.94*std::clamp(y,0.,1.);
                if(lag>0.)memory+=(R-memory)*(-std::expm1(-1./(lag*m)));
                else memory=R;
                double u=a+.97*g*memory+dark,v=b+.03*g*memory+dark;
                double phi=-std::expm1(-(u+v)/m)/(u+v);
                int up=std::binomial_distribution<int>(n-k,phi*u)(rng);
                int dn=std::binomial_distribution<int>(k,phi*v)(rng);
                k+=up-dn;
            }
        }
        if(x[l]<0)k=n-k;
        signal[l]=double(k)/n;
    }
}
