"""Bounds on least worst-case absorbed probe photons, not just incident photons."""
from transfer import *
def cost(sh,loops=70):
    tones=np.arange(-180,181,5)/1000
    X,A,y=grid(sh,tones,True)
    assert A.min()>0
    B=np.hstack([X,-X]); Y=np.vstack([B,-B]); rhs=np.r_[y,-y]+.01
    lb=0.;ub=np.inf;agg=A.mean(axis=0);mix=np.ones(len(A))/len(A)
    hp=0.;baseline=0.
    S=.01
    for n in range(loops+1):
        z=np.sqrt(agg) if n>0 else np.ones(len(tones))
        c=np.tile(z,2)
        sol=linprog(c,Y,rhs,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert sol.success
        w=sol.x[:len(tones)]-sol.x[len(tones):]
        dual=sol.ineqlin.marginals
        estimate=rhs@dual/max(1.,(Y.T@dual/c).max())
        m=abs(w)/z*(abs(w)@z)/(S**2)
        loss=A@m
        if n==0:
            baseline=loss.max();continue
        if estimate>lb:lb=estimate;agg_best=agg.copy();cert=dual;mix_best=mix.copy()
        if loss.max()<ub:ub=loss.max();best=w;phot=m
        k=loss.argmax()
        agg+=(2/(2+n))*(A[k]-agg)
        mix*=1-2/(2+n);mix[k]+=2/(2+n)
        if ub/(lb/S)**2-1<1.e-5:break
    # primal and dual witnesses
    np.savez_compressed(out/'certificate.npz',Y=Y,rhs=rhs,A=A,w=best,m=phot,agg=agg_best,dual=cert,mix=mix_best)
    nz=abs(best)>1.e-7
    V,L,z=grid(sh,tones[nz],False)
    return dict(iterations=n,incident=phot.sum(),lower=(lb/S)**2,upper=ub,baseline=baseline,ratio=ub/baseline,
        testerr=np.max(abs(V@best[nz]-z)),testcost=(L@phot[nz]).max(),tones=tones[nz].tolist(),weights=best[nz].tolist(),
        probe=phot[nz].tolist(),min_alpha=A.min(),max_alpha=A.max(),trainerr=np.max(abs(X@best-y)),sigma=np.sqrt(np.sum(best[nz]**2/phot[nz])))
if __name__=='__main__':
    r=cost(Sheet(out/(REF+'.npz')))
    print(r);(out/'cost.json').write_text(json.dumps(r,indent=2))
