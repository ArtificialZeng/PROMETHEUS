"""Numerical diagnostic of the two lower-bound mechanisms using common labels."""
import numpy as np
from scipy.special import expit
from scipy.integrate import solve_ivp
from probe import dump
def pair(n,distributed):
    h=.5/n
    # Compact C^7 test bumps. The mathematical proof uses C-infinity versions.
    def curves(t):
        if distributed:
            r=1.5-.1*(1-t)**2;p=.2*(1-t)
            x=np.where((t>.25)&(t<.75),np.mod((t-.25)/h,1),0.)
            c=.0007*h*h
        else:
            x0=(t-.5)/h; e=.5/h
            q=expit(-e)
            r=1.5-.14*(h*(np.logaddexp(0,-x0)-np.logaddexp(0,-e))-q*(1-t))
            p=.14*(expit(-x0)-q)
            x=np.clip(x0+.5,0,1);c=.0002*h
        a=np.sin(np.pi*x);b=np.cos(np.pi*x)
        dr=c*2*b*a**9
        dp=2*c*np.pi/h*(9*b*b*a**8-a**10)
        return r,p,r+dr,p+dp
    ts=np.arange(n*256+1)/(n*256)
    r,p,R,P=curves(ts)
    m=r*(.5-p);M=R*(.5-P)
    assert min(np.diff(m))>-1e-12 and min(np.diff(M))>-1e-12 and abs(M[-1]*2-R[-1])<1e-10
    def rhs(t,y):
        r,_,R,_=curves(t)
        w=1/np.array([[r],[R]])
        z=y.reshape(2,-1)
        return (w*z/(1+np.sqrt(1-.8*w*w*z))).ravel()
    z=np.linspace(-.35,.35,33)
    sol=solve_ivp(rhs,(0,1),np.tile(z,2),t_eval=ts,method='DOP853',max_step=h/16,rtol=1.e-12,atol=1.e-14)
    assert sol.success
    a,b=sol.y.reshape(2,33,-1)
    return dict(kind='many' if distributed else 'front',n=n,h=h,level=float(np.max(abs(a-b))),
          radius=max(abs(R-r)),mass=max(abs(M-m)),rad1=np.trapezoid(abs(R-r),ts),mass1=np.trapezoid(abs(M-m),ts))
if __name__=='__main__':
    out=[]
    for d in (1,0):
        rows=[pair(n,d) for n in [2,4,8,16,32]]
        out.extend(rows)
        print(d,[(k,round(float(np.log2(rows[-2][k]/rows[-1][k])),5)) for k in ['level','radius','mass','rad1','mass1']])
    dump('sharpness.csv',out)
