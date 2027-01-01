"""Weak inversion in the physical variables. Fit mass directly to pulse responses."""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import least_squares
from weakfit import A,truth,T,X,Z,wz,wx,x,z,zz,amp,basis,gamma0
from probe import dump
# Gauss nodes for equations, spectrally integrated from each node to terminal time
N=len(x); F=C.chebvander(x,N-1)
def primitive(xout):
    P=C.chebint(np.eye(N))
    return (C.chebval(1,P)[:,None]-C.chebval(xout,P)).T@np.linalg.inv(F)*T/2
J=primitive(x)
def fit(Y,km=6,kl=10,kg=13,ref=truth,keep=False,mom=19,reg=0,init=None,white=True,normalize=False):
    domain=amp
    if normalize:
        from weakfit import v,u
        coef=C.chebfit(v,Y.T,10)
        grad=C.chebval(0,C.chebder(coef))
        eta=grad/grad[0]
        if normalize=='fast':
            f=C.chebfit(u,np.log(eta),30)
            f[:11]=0
            eta=np.exp(C.chebval(u,f)-C.chebval(-1,f))
        assert min(eta)>.1
        domain=amp*min(eta)
        zn=v[None,:]*min(eta)/eta[:,None]
        cp=C.chebfit(v,Y.T,18)
        Y=C.chebval(zn,cp[:, :,None],tensor=False)
    z=domain*zz[None,:]
    H,Ht=basis(x,mom,T/2)
    H=H*wx;Ht=Ht*wx
    Q,Qz=basis(zz,7,domain)
    Yq=(X@Y@Z.T)*wz
    c0=Ht@Yq@Q.T
    L=km+1; G=L+kl+1; size=G+kg
    Id=np.eye(size)
    def arrays(x):
        from math import comb
        tau=(1+x)/2
        base=np.stack([comb(km,j)*tau**j*(1-tau)**(km-j) for j in range(km+1)],axis=1)
        M=np.cumsum(base[:,::-1],axis=1)[:,::-1]@Id[:L]
        W=C.chebvander(x,kl)@Id[L:G]
        I=Id[G:]
        C0=np.vstack([np.zeros((1,len(I[0]))),I])
        U=C.chebvander(x,kg)@C0-C.chebval(-1,C0)
        Up=C.chebval(x,C.chebder(C0)).T*2/T
        return M,W,U,Up
    M,W,U,Up=arrays(x)
    terminal=Id[:L].sum(0)
    def block(g,gz):return ((Yq*g)@Qz.T+(Yq*gz)@Q.T)
    a1=block(z,1.)
    init0=np.zeros(size)
    init0[0]=np.log(.55);init0[1:L]=.22/km;init0[L]=1
    if init is None:init=init0
    def geom(p):
        m=np.exp(M@p); lam=W@p; gamma=gamma0*np.exp(U@p)
        term=2*np.exp(terminal@p)
        R=np.full_like(m,term)
        for _ in range(10):
            e=R-term+J@(lam*(.5-m/R))
            Aeq=np.eye(N)+J*(lam*m/R**2)
            R-=np.linalg.solve(Aeq,e)
            if abs(e).max()<2e-14:break
        return m,lam,gamma,R,term,Aeq
    scales=np.r_[np.r_[0, np.ones(km)*km],np.arange(kl+1)**2,np.arange(1,kg+1)**2]*reg
    whit=None
    def objective(p,jac=False,compute=False):
        m,lam,gamma,R,term,Aeq=geom(p)
        w=lam/R; d=gamma/R**2
        if min(R)<.1 or max(d)*domain*2>.99 or min(lam)<.1:
            if jac:return np.vstack([np.full((c0.size,len(p)),1e3*p),np.diag(scales)])
            return np.r_[np.full(c0.size,1e3+500*(p@p)),scales*p]
        q=np.sqrt(1-2*d[:,None]*z)
        B=block(z/(1+q),.5/q)
        if compute:
            # noise operator for the integrated transport equations
            G=(z/(1+q))*w[:,None]-(Up@p)[:,None]*z
            Gz=(.5/q)*w[:,None]-(Up@p)[:,None]
            Z0=(Q*wz)@Z
            Z1=(Qz[None,:,:]*(wz*G)[:,None,:]+Q[None,:,:]*(wz*Gz)[:,None,:])@Z
            C1=(Ht@X)[:,None,:,None]*Z0[None,:,None,:]+np.einsum("ia,ajk,al->ijlk",H,Z1,X,optimize=True)
            cs=C1.reshape(c0.size,-1)
            from scipy.linalg import solve_triangular
            mat=cs@cs.T
            return solve_triangular(np.linalg.cholesky(mat+1e-11*np.eye(len(cs))),np.eye(len(cs)),lower=True)
        if not jac:
            loss=(c0+H@(B*w[:,None]-a1*(Up@p)[:,None])).ravel()
            return np.r_[loss if whit is None else whit@loss,scales*p]
        # Differentiate the collocation equations implicitly
        dR=np.linalg.solve(Aeq,term*terminal-J@((.5-m/R)[:,None]*W-(lam*m/R)[:,None]*M))
        dw=W/R[:,None]-(w/R)[:,None]*dR
        dd=d[:,None]*(U-2*dR/R[:,None])
        Bd=block(z**2/(q*(1+q)**2),.5*z/q**3)
        deriv=B[:,:,None]*dw[:,None,:]+(Bd*w[:,None])[:,:,None]*dd[:,None,:]-a1[:,:,None]*Up[:,None,:]
        jacob=(H@deriv.reshape(N,-1)).reshape(c0.size,-1)
        return np.vstack([jacob if whit is None else whit@jacob,np.diag(scales)])
    lb=np.full(size,-np.inf)
    lb[1:L]=0.
    for j in range(2 if white else 1):
        if j:whit=objective(init,compute=True)
        res=least_squares(objective,init,jac=lambda p:objective(p,True),method="trf",bounds=(lb,np.inf),x_scale="jac",max_nfev=420,xtol=2e-12,ftol=1e-11,gtol=None)
        init=res.x
    p=res.x
    m,lam,gamma,R,term,Aeq=geom(p)
    xx=2*ref['t']/T-1
    R1=term-primitive(xx)@(lam*(.5-m/R))
    m1=np.exp(arrays(xx)[0]@p)
    sub=np.abs(xx)<.9
    if keep:return R1,m1,p
    return dict(km=km,kl=kl,kg=kg,rad=float(np.max(abs(R1[sub]/ref['r'][sub]-1))),
             mass=float(np.max(abs(m1[sub]/ref['m'][sub]-1))),cost=float(np.linalg.norm(res.fun)),
             ok=int(res.success),drops=int(np.any(np.diff(m1)<0)),nfev=res.nfev)
