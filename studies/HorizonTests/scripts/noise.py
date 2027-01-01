"""Matched noise trial on the original surface, followed by separate out-of-family stress tests."""
import numpy as np
from scipy.integrate import solve_ivp
from physical import fit, A,T
from weakfit import u,v,amp,gamma0
from probe import dump
np.seterr(over='raise',invalid='raise')
def unseen(index):
    # Same pulse convention, independent histories, not refit for each variant.
    t=np.linspace(0,T,701)
    geo=lambda t: t/T
    if index==1:
        m=lambda t: .48+.29*geo(t)+.017*np.sin(4*np.pi*geo(t))
        l=lambda t: 1.05+.18*np.cos(1.8*t+.43)
        g=lambda t: gamma0*np.exp(.12*np.sin(2.4*t))
    elif index==2:
        m=lambda t: .5+.18/(1+np.exp(-11*(t-1.8)))
        l=lambda t: 1+.2*np.cos(1.45*t+.17)
        g=lambda t: gamma0*np.exp(.10*np.sin(2*t))
    elif index==3:
        m=lambda t: .54+.20*geo(t)
        l=lambda t: 1+.18*np.cos(1.3*t+.16)
        g=lambda t: gamma0*np.exp(.12*np.sin(2.5*t)+.025*np.sin(11*t))
    def sol(s,r):
        return solve_ivp(lambda a,b:l(a)*(.5-m(a)/b),(s,0),np.atleast_1d(r),dense_output=True,
            atol=2e-15,rtol=2.5e-14,method="DOP853").sol
    h=sol(T,2*m(T)); radius=h(t)[0]
    def row(s):
        r=np.sqrt(h(s)[0]**2-2*g(s)*amp*v)
        a=sol(s,r)(0) if s>0 else r
        q=(radius[0]**2-a**2)/2
        return 1.2*q+.3*np.tanh(2*q)
    return np.array([row(s) for s in (u+1)*T/2]),dict(t=t,r=radius,m=m(t))
if __name__=='__main__':
    rows=[]
    for idx in range(4):
        Y,ref=(A,None) if idx==0 else unseen(idx)
        if ref is not None: np.savez('results/alt%d.npz'%idx,Y=Y,**ref)
        for noise in ([1e-8,1e-6,1e-5] if idx==0 else [1e-6]):
            for seed in (range(100,132) if idx==0 else range(200,212)):
                obs=Y+noise*np.random.default_rng(seed).normal(size=Y.shape)
                kw={} if ref is None else {'ref':ref}
                info=fit(obs,km=6,reg=2*noise,**kw)
                rows.append(dict(history=idx,std=noise,seed=seed,**info))
            group=[r for r in rows if r['history']==idx and r['std']==noise]
            print(idx,noise,len(group),np.quantile([r['mass'] for r in group],[0,.5,1]),
                  np.quantile([r['rad'] for r in group],[.5,1]),sum(r['ok'] for r in group),flush=True)
            dump('noisetrials.csv',rows)
