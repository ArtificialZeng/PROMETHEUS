"""Exact continuous-time first passage, excursion bound under a bounded read error."""
from population import *
from scipy.special import logsumexp,gammaln
from scipy.integrate import quad
def branches(p,err=0.,dark=.04,epsilon=.03,delta=.03,g=1.):
    f=epsilon+(1-2*epsilon)*np.clip(p-err,0,1)
    return ((1-p)*(dark+g*((1-delta)*f**2+delta*(1-f)**2)),
            p*(dark+g*((1-delta)*(1-f)**2+delta*f**2)))
def roots(err):
    def slope(t):
        b,d=branches(t,err)
        return b-d
    a=brentq(slope,.499,.7)
    b=brentq(slope,.7,1)
    def integrand(t):
        u,v=branches(t,err)
        return np.log(u/v)
    brr=quad(integrand,a,b)[0]
    return a,b,brr
def eval_latch(N,err):
    low,high,S=roots(err)
    h=N//2;r=round(N*high)
    p=np.arange(N+1)/N
    plus,minus=branches(p,err)
    up=N*plus;dn=N*minus
    # Mean hitting time solving b_i(T_{i+1}-T_i) - d_i(T_i-T_{i-1})=-1
    inc=0.;mean=0.
    for i in range(N,h,-1):
        inc=(1+up[i]*inc)/dn[i]
        if i<=r:mean+=inc
    logs=np.r_[0.,np.cumsum(np.log(dn[h+1:r]/up[h+1:r]))]
    lq=logs[-1]-logsumexp(logs)
    hit_rate=dn[r]*np.exp(lq)
    # from a binomially written state at p=.95 or conditionally initialized at r
    from scipy.stats import binom
    return dict(r=r,mean=mean,rate=hit_rate,risk_1M=min(1,1.e6*hit_rate),max_steps_1pct=.01/hit_rate,write_below=binom.cdf(r-1,N,.95))
def test():
    runs={}
    for err in [0.,.012,.03]:
        rt=roots(err);print('error, roots, barrier',err,rt)
        rr={}
        for n in [32,64,128,256,512,1024]:
            r=eval_latch(n,err)
            print(n,r['r'],'mfpt %.4g risk %.5g max %.4g init %.4g'%(r['mean'],r['risk_1M'],r['max_steps_1pct'],r['write_below']))
            rr[n]=r
        runs[err]=dict(roots=rt,N=rr)
    return runs
if __name__=='__main__':(D/'latch.json').write_text(json.dumps(test(),indent=2))
