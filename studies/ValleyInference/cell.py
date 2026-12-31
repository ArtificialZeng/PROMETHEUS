"""Small-q optical expansion: Gaussian integration on four Duffy triangles, atomic units."""
import numpy as np
from numpy.polynomial.legendre import leggauss
def average(chi,W0,n,m):
    cell=chi.qpd.gd.cell_cv
    reciprocal=2*np.pi*np.linalg.inv(cell).T
    C=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])@reciprocal[:2]/(2*n)
    rr,ww=leggauss(m)
    rr=(rr+1)/2
    u,v=[i.ravel() for i in np.meshgrid(rr,rr)]
    wgt=(ww[:,None]*ww[None,:]).ravel()*u/8
    # normalized area, four triangles each with weight 1/4
    q=np.vstack([u[:,None]*(a+v[:,None]*(b-a)) for a,b in zip(C,np.roll(C,-1,axis=0))])
    wt=np.tile(wgt,4)
    assert abs(wt.sum()-1)<1.e-12
    r=np.linalg.norm(q,axis=1)
    v0=-4*np.pi*np.expm1(-r*cell[2,2]/2)/r**2
    X=chi.chi0_WxvG[0,0,:,1:]
    Y=chi.chi0_WxvG[0,1,:,1:].T
    B=W0[1:,1:]
    L=-chi.chi0_Wvv[0]-X@B@Y
    head=1/(1/v0+np.sum((q@L)*q,axis=1))
    assert head.real.min()>0
    W=np.zeros_like(W0)
    W[0,0]=wt@head
    W[1:,1:]=B+(B@Y)@(q.T@((wt*head)[:,None]*q))@(X@B)
    return W, L,wt@v0
