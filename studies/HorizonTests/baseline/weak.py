"""Recover parameters from a weak form in z, using synthetic Y alone.
Compare two candidate dimensions without differentiating the observations in z.
"""
from pathlib import Path
from numpy.polynomial import chebyshev as C, legendre as L
import numpy as np
from scipy.optimize import minimize_scalar
import csv,json
from verify import check,dump
out=Path("results")
raw=np.genfromtxt(out/"pulses.csv",names=True,delimiter=",")
ts=raw["t"].reshape(51,26)[:,0]
zs=raw["z"][:26]; amp=max(zs);u=2*ts/ts[-1]-1
T=ts[-1]
Y0=raw["Y"].reshape(51,26)
ref=np.genfromtxt(out/"curves_D4.csv",names=True,delimiter=",")
xx=2*ref["t"]/T-1
ix=abs(xx)<.9
x,w=L.leggauss(72);z=amp*x
polys=np.eye(10)
test=L.legval(x,polys)*(1-x**2)
grad=(L.legval(x,L.legder(polys))*(1-x**2)-L.legval(x,polys)*2*x)/amp
def weak(noise,p,seed=282):
    Y=Y0+np.random.default_rng(seed).normal(0,noise,Y0.shape)
    coef=C.chebfit(u,Y,19)
    yy=C.chebval(x,C.chebfit(zs/amp,C.chebval(u,coef),14))
    yt=C.chebval(x,C.chebfit(zs/amp,C.chebval(u,C.chebder(coef))*2/T,14))
    rows=[]
    for y,s in zip(yy,yt):
        b=test@(s*w)
        f=(grad*z+test)@(y*w)
        def residual(d,full=False):
            G=(1-(1-p*d*z)**((p-1)/p)-(p-1)*d*z)/((p-1)*d**2)
            Gz=((1-p*d*z)**(-1/p)-1)/d
            g=(grad*G+test*Gz)@(y*w)
            A=np.stack([f,g],axis=1)
            par=np.linalg.lstsq(A[:6],b[:6],rcond=None)[0]
            e=A@par-b
            return [*par,d,np.sum(e[:6]**2),np.sum(e[6:]**2)] if full else np.sum(e[:6]**2)
        result=minimize_scalar(residual,bounds=(.02,.69),method="bounded",options={'xatol':1e-11})
        rows.append(residual(result.x,True))
    l,B,d,train,hold=np.array(rows).T
    mid=np.abs(u)<.91
    info=dict(noise=noise,candidate=p+2,train=float(np.sqrt(train[mid].mean()/6)),heldout=float(np.sqrt(hold[mid].mean()/4)))
    if p==2:
        fit=lambda z:C.chebfit(u,z,12,w=np.sqrt(1-u*u))
        omega=2*B/((p-1)*d)
        slope=omega*(p-1)/2-l
        intc=C.chebint(fit(slope))*T/2
        gam=.42*np.exp(.17*np.sin(.2)+C.chebval(xx,intc)-C.chebval(-1,intc))
        delta=np.exp(C.chebval(xx,fit(np.log(d))))
        clk=C.chebval(xx,fit(omega))
        rad=(gam/delta)**.5
        dr=rad*.5*(C.chebval(xx,fit(slope))-C.chebval(xx,C.chebder(fit(np.log(d))))*2/T)
        mass=rad/2-dr/clk
        info['Rrel']=float(np.max(abs(rad[ix]/ref['r'][ix]-1)))
        info['Mrel']=float(np.max(abs(mass[ix]/ref['m'][ix]-1)))
    else:info.update(Rrel='',Mrel='')
    return info
if __name__=='__main__':
    rows=[]
    for noise in (0.,1e-10,1e-8,1e-6,1e-5,1e-4):
        for p in [2,3]:
            info=weak(noise,p)
            print(info)
            rows.append(info)
    dump("weak.csv",rows)
    assert rows[4]['Rrel']<.01 and rows[4]['Mrel']<.05
    assert rows[4]['heldout']<rows[5]['heldout']
    print("PASS weak")
