"""Independent algebra, exact cubature bound, and finite-graph partition functions."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from fractions import Fraction as F
from math import factorial,isqrt
from itertools import product
from functools import lru_cache
import numpy as np

def integral(n=64,D=10**6):
    # On box i use u <= mean of the degree-8 Taylor upper bounds.
    c=[]
    for i in range(n):
        x=F(157*i,50*n)
        t=sum((-1)**k*x**(2*k)/factorial(2*k) for k in range(5))
        c.append(-(-D*t//1))
    s=0; den=3*D
    for i,j,k in product(range(n),repeat=3):
        if i+j+k==0: continue
        v=c[i]+c[j]+c[k]
        assert v<den
        if v>0:
            # Upward round D times the positive part of the integrand.
            s+=1+isqrt(D*D*v*v*(den+v)//(den*den*(den-v)))
    bound=F(s,D*n**3)+F(5,n*n)
    print('K3 exact upper bound',bound,'decimal',float(bound))
    assert bound<F(19,50)

def destroy(m,i):
    a=np.zeros((2**m,2**m))
    for j in range(2**m):
        if j>>i&1:
            a[j^(1<<i),j]=(-1)**((j%2**i).bit_count())
    return a

def dot(a,b):
    return sum(x@y for x,y in zip(a,b))
def triple(plus,z):
    return ((plus+plus.T)/2,(plus-plus.T)/2j,z)
def electronic(L,a):
    m=2*L; eye=np.eye(2**m)
    c=[destroy(m,i) for i in range(m)]
    S=[]; P=[]; pair=[]
    for j in range(L):
        u,d=c[2*j:2*j+2]; n1=u.T@u; n2=d.T@d
        S.append(triple(u.T@d,(n1-n2)/2))
        pair.append(u.T@d.T)
        P.append(triple((-1)**j*pair[-1],(n1+n2-eye)/2))
    H=0
    for i in range(L):
        j=(i+1)%L
        B=sum(c[2*i+s].T@c[2*j+s] for s in (0,1))
        B=B+B.T
        spin=dot(S[i],S[j]); eta=dot(P[i],P[j])
        assert np.max(abs(B@B-eye+4*(spin+eta)))<1e-12
        H=H-B@B+4*(a-1)*spin
    R=np.column_stack([m[:,0] for m in pair])
    Pband=R.T@H@R
    assert np.max(abs(H@R-R@Pband))<1e-12
    assert np.allclose(np.linalg.eigvalsh(Pband),np.sort(-4-4*np.cos(2*np.pi*np.arange(L)/L)))
    return H.real

def graphs():
    # For every subgraph of a six-cycle, test adding any missing link.
    L=6
    I=np.eye(2)
    def mat(i,A):
        t=np.array([[1.]])
        for j in range(L): t=np.kron(t,A if i==j else I)
        return t
    plus=np.array([[0.,1.],[0.,0.]])
    S=[triple(mat(i,plus),mat(i,np.diag([.5,-.5]))) for i in range(L)]
    edge=[dot(S[i],S[(i+1)%L]).real for i in range(L)]
    @lru_cache(None)
    def pressure(mask,beta):
        H=sum((m for i,m in enumerate(edge) if mask>>i&1),np.zeros_like(edge[0]))
        return np.logaddexp.reduce(-beta*np.linalg.eigvalsh(H))/beta
    for beta in (1.,4.,16.):
        gains=[pressure(mask|1<<i,beta)-pressure(mask,beta)
               for mask in range(1<<L) for i in range(L) if not mask>>i&1]
        print('cycle C6 beta',beta,'checks',len(gains),'minimum gain',min(gains))
        assert min(gains)>1/512

def sectors():
    L=4
    for a in (.75,1.,1.25):
        H=electronic(L,a)
        beta=.7
        direct=np.exp(-beta*np.linalg.eigvalsh(H)).sum()
        sector=0.
        for t in product((0,1),repeat=L):
            M=np.zeros((2**L,2**L))
            for b in range(2**L):
                M[b,b]=-L
                for i in range(L):
                    j=(i+1)%L
                    if t[i]!=t[j]: continue
                    g=4*(a if t[i] else 1)
                    diff=((b>>i)^(b>>j))&1
                    M[b,b]+=g*(1-2*diff)/4
                    if diff:M[b^(1<<i)^(1<<j),b]+=g/2
            sector+=np.exp(-beta*np.linalg.eigvalsh(M)).sum()
        print('C4 a',a,'relative trace discrepancy %.3g'%abs(sector/direct-1))
        assert abs(sector/direct-1)<1e-11

if __name__=='__main__':
    integral()
    sectors()
    graphs()
    print('All checks passed.')
