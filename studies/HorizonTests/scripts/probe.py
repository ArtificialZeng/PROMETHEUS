"""Intervene on trained NN readouts. The known adjoint gives the boundary velocity at s=0."""
from pathlib import Path
import numpy as np,csv,json
from scipy.special import softmax, expit, logsumexp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
D=Path("data");out=Path("results")
def dump(f,rows):
    with open(out/f,'w',newline='') as fd:
        w=csv.DictWriter(fd,list(rows[0]));w.writeheader();w.writerows(rows)
def system(name,rtol=1e-10):
    f=np.load(D/(name+'.npz'))
    X,W,y,klist=f['X'],f['W'],f['y'],f['targets']
    Xv=X[128:256];X=X[:128];P=np.eye(W.shape[1])[y[:len(X)]]
    def F(t,B):
        return (X.T@(P-softmax(X@B.reshape(W.shape),axis=1))/len(X)).ravel()
    T=.2
    def go(B,h,keep=False,delta=rtol):
        if h==0: return B
        s=solve_ivp(F,(0,h),B.ravel(),method='DOP853',rtol=delta,atol=delta*1e-2,dense_output=keep)
        assert s.success
        if keep:return s.sol
        return s.y[:,-1].reshape(W.shape)
    sol=go(W,T,True); WT=sol(T).reshape(W.shape)
    pred=softmax(Xv@WT,axis=1)
    def obs(B,k):return softmax(Xv@B,axis=1)[:,k].mean()
    def adj(k):
        a=-pred[:,k,None]*pred;a[:,k]+=pred[:,k]
        L=(Xv.T@a/len(Xv)).ravel()
        def ivp(t,L):
            pr=softmax(X@sol(t).reshape(W.shape),axis=1)
            A=X@L.reshape(W.shape)
            return (X.T@(pr*(A-(pr*A).sum(axis=1,keepdims=True)))/len(X)).ravel()
        s=solve_ivp(ivp,(T,0),L,method='DOP853',rtol=rtol,atol=rtol*1e-3)
        assert s.success
        return s.y[:,-1].reshape(W.shape)
    A=X@W
    def record(k):
        L=adj(k)
        b=L[-1,k]
        assert b>0
        U=X@L
        other=A.copy();other[:,k]=-np.inf
        margin=A[:,k]-logsumexp(other,axis=1)
        weights=(U[:,k]-(softmax(other,axis=1)*U).sum(1))/b
        p=expit(margin);v=p*(1-p)
        d1,d2,d3,d4=[float(-np.mean(weights*c*v)) for c in (1,1-2*p,1-6*v,(1-2*p)*(1-12*v))]
        vel=lambda z:float(-np.mean(weights*(expit(margin+z)-p)))
        aa=3*d2*d4;bb=5*d3*d3
        rec=dict(run=name,target=k,slope=b,V1=d1,V2=d2,V3=d3,V4=d4,J=d2*d4/d3**2,
                defect=abs(aa-bb)/(abs(aa)+abs(bb)),V2V3positive=int(d2>0 and d3>0))
        # Cross-check directly with the entire RHS, independent of the sigmoid expansion
        for i in range(-4,5):
            rec['z'+str(i)]=vel(i)
            G=W.copy();G[-1,k]+=i
            assert abs(float((F(0,G)-F(0,W))@L.ravel()/b)-vel(i))<1.e-11
        return rec,margin,weights
    def surface(k,z,s):
        base=obs(WT,k)
        def err(x):
            B=W.copy();B[-1,k]+=x
            B=go(B,s);B[-1,k]-=z
            B=go(B,T-s)
            return obs(B,k)-base
        if s==0:return z
        root=brentq(err,z-.8,z+.8,xtol=1e-13)
        return root
    return klist,record,surface
if __name__=='__main__':
    rows=[];samples=[];surfaces=[];stability=[]
    for f in sorted(D.glob("*.json")):
        n=f.stem; ks,rec,surf=system(n)
        _,rec2,_=system(n,rtol=2e-12)
        for k in ks:
            r,mg,w=rec(k);r2,_,_=rec2(k)
            rows.append(r2);samples.extend(dict(run=n,target=k,i=i,margin=m,weight=a) for i,(m,a) in enumerate(zip(mg,w)))
            stability.append(dict(run=n,target=k,maxvel=max(abs(r['z'+str(j)]-r2['z'+str(j)]) for j in range(-4,5)),
                maxder=max(abs(r['V'+str(j)]-r2['V'+str(j)]) for j in range(1,5)),defect=abs(r['defect']-r2['defect'])))
        print(n,len(rows),flush=True)
    dump('jets.csv',rows);dump('margin_weights.csv',samples);dump('tolerance.csv',stability)
    # A root solve follows a distinct code path, without access to the adjoint.
    for n in ('digits11','lm11'):
        ks,rec,surf=system(n,rtol=2.e-12)
        for k in ks[:2]:
            r,_,_=rec(k)
            for z in range(-4,5):
                h=.0005; a=surf(k,z,h);b=surf(k,z,2*h)
                v=(3*z-4*a+b)/(2*h)
                surfaces.append(dict(run=n,target=k,z=z,Y0=z,Yh=a,Y2h=b,adj=r['z'+str(z)],root=v,
                           err=abs(v-r['z'+str(z)])))
            print(n,k,max(e['err'] for e in surfaces),flush=True)
    dump('root_surfaces.csv',surfaces)
