"""One optical design shared across alternative WSe2 model kernels, centered per spectrum."""
from continuous import *
def compute_all():
    tags=[j for j in json.loads((out/'reader.json').read_text()) if j.startswith('WSe2')]
    tones=np.arange(-180,181,5)/1000
    sheets=[Sheet(out/(f+'.npz')) for f in tags]
    train=[grid(sh,tones,True) for sh in sheets]
    X,A,y=[np.concatenate([a[j] for a in train]) for j in [0,1,2]]
    ok=abs(y)>.199
    score=(-X[ok]*np.sign(y[ok,None])).min(axis=0)
    t=tones[score.argmax()]
    print('shared sign tone',t,score.max(),flush=True)
    full=dict(tones=t,score=score.max())
    K=killed()
    for tune in np.unique([-.005,t]):
        limits_all=[]
        for sh,key in zip(sheets,tags):
            r,_,_=enclosure(sh,tone=tune,n=10)
            limits_all.append(r)
            print(tune,key,r.min(),risk(r,K,1.e5),flush=True)
        r=np.min(limits_all,axis=0)
        full[str(tune)]=dict(margins=np.array(limits_all).tolist(),tags=tags,one=threshold(r,K,8,.01),micro=threshold(r,K,8,1.e-6),bound100k=risk(r,K,1.e5),bound200k=risk(r,K,2.e5))
        print('joint',tune,full[str(tune)]['one'],full[str(tune)]['micro'],flush=True)
    B=np.hstack([X,-X]);Y=np.vstack([B,-B]);z=np.r_[y,-y]
    for budget in [67.544,100,200,1000]:
        CC=np.vstack([np.c_[Y,-np.ones(len(Y))],np.r_[np.ones(B.shape[1]),0.]])
        rhs=np.r_[z,budget]
        sol=linprog(np.r_[np.zeros(B.shape[1]),1.],CC,rhs,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1.e-9})
        assert sol.success
        w=sol.x[:len(tones)]-sol.x[len(tones):2*len(tones)]
        assert np.max(abs(X@w-y))<=sol.fun+1.e-7 and abs(w).sum()<=budget+1e-7
        # weak dual with finite L1 budget: convex combination of signed residuals
        dual=np.maximum(-sol.ineqlin.marginals[:-1],0)
        dual/=dual.sum()
        lower=-(z@dual)-budget*np.max(abs(Y[:,:len(tones)].T@dual))
        nz=abs(w)>1.e-9
        maxerr=[]
        for sh in sheets:
            V,L,y0=grid(sh,tones[nz],False)
            maxerr.append(np.max(abs(V@w[nz]-y0)))
        full['budget'+str(budget)]=dict(shots=(abs(w).sum()/.01)**2,tones=tones[nz].tolist(),w=w[nz].tolist(),err=maxerr,
                                      train=sol.fun,lower=lower,dual=dual.tolist())
        print(budget,lower,sol.fun,max(maxerr),np.sum(nz),flush=True)
    return full
if __name__=='__main__':(out/'joint.json').write_text(json.dumps(compute_all(),indent=2))
