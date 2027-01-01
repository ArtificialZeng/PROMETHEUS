"""Exploratory second panel, fixed before its first run, no model tuning on this panel."""
from physical import fit
from weakfit import u,v,T,amp,gamma0
from probe import dump, np
from scipy.integrate import solve_ivp
from scipy.special import expit
def case(seed):
    rng=np.random.default_rng(seed)
    a=rng.uniform(.47,.55); b=rng.uniform(.12,.28)
    speed=rng.uniform(1,5);mid=rng.uniform(.65,2.8)
    noise=1e-6
    c,d,e=rng.uniform(.07,.26),rng.uniform(.9,2.3),rng.uniform(0,6)
    f,g,j=rng.uniform(.06,.15),rng.uniform(.8,2.8),rng.uniform(0,6)
    h,k,o=rng.uniform(.01,.04),rng.uniform(7,13),rng.uniform(0,6)
    m=lambda t:a+b*(.35*t/T+.65*expit(speed*(t-mid)))
    l=lambda t:1+c*np.cos(d*t+e)
    G=lambda t:gamma0*np.exp(f*(np.sin(g*t+j)-np.sin(j))+h*(np.cos(k*t+o)-np.cos(o)))
    def sol(s,r):
        return solve_ivp(lambda t,r:l(t)*(.5-m(t)/r),(s,0),np.atleast_1d(r),dense_output=True,
                    atol=2e-15,rtol=2.5e-14,method="DOP853").sol
    t=np.linspace(0,T,701);H=sol(T,2*m(T));R=H(t)[0]
    def row(s):
        z=H(s)[0]**2-2*G(s)*amp*v
        assert min(z)>.15
        r=np.sqrt(z)
        q=(R[0]**2-(sol(s,r)(0) if s>0 else r)**2)/2
        return q+.28*np.arctan(1.55*q)
    Y=np.array([row(s) for s in (u+1)*T/2])
    return Y+rng.normal(0,noise,Y.shape),dict(t=t,r=R,m=m(t))
if __name__=='__main__':
    rows=[]
    for seed in range(500,532):
        y,ref=case(seed)
        response=fit(y,ref=ref,reg=2.e-6,normalize="fast")
        rows.append(dict(seed=seed,**response))
        print(seed,response['mass'],response['ok'],flush=True)
    dump('holdout.csv',rows)
    print('median and max',np.quantile([r['mass'] for r in rows],[.5,1]),np.quantile([r['rad'] for r in rows],[.5,1]))
