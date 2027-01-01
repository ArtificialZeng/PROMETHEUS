"""Joint space-time weak inversion. Exact D4 shape imposed only for the conditional benchmark."""
import numpy as np
from numpy.polynomial import chebyshev as C,legendre as L
r=np.genfromtxt('input/pulses.csv',names=True,delimiter=',')
truth=np.genfromtxt('input/curves_D4.csv',names=True,delimiter=',')
T=3.5;amp=.46
A=r['Y'].reshape(51,26)
u=2*r['t'].reshape(A.shape)[:,0]/T-1; v=r['z'][:26]/amp
gamma0=.42*np.exp(.17*np.sin(.2))
def mat(a,b):
    return C.chebvander(b,len(a)-1)@np.linalg.inv(C.chebvander(a,len(a)-1))
def basis(x,J,scale):
    B=L.legval(x,np.eye(J))
    Bp=L.legval(x,L.legder(np.eye(J)))
    return B*(1-x*x), (Bp*(1-x*x)-2*x*B)/scale
x,wx=L.leggauss(52); zz,wz=L.leggauss(32)
z=amp*zz[None,:]
X=mat(u,x);Z=mat(v,zz)
