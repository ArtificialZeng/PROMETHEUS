"""Independent tests of the Peierls threshold note. Units J = 1."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from itertools import combinations_with_replacement
from math import sqrt,cos,pi,acos
import numpy as np
import scipy
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import eigsh
from scipy.linalg import eig_banded

def leading(t,v,s,x,n=180):
    h=np.zeros((3,n))
    h[0,:]=-8
    h[0,0]+=v+2-12*s+(4+8*s)*x
    h[1,:-1]=-2*t*sqrt(x)
    h[2,:-2]=4*x-2
    return eig_banded(h,lower=True,eigvals_only=True,select='i',select_range=(0,0))[0]

def scan():
    tests=0
    mindiff=100.
    for t in (0,.1,.5,sqrt(2),2,3.5,4,5):
        q=min(t/4,1)
        sep=-12-8*q*q-4*max(t-4,0)
        for v in (0,.6,4):
            sc=(2*(q+sqrt(1+q*q))**2+2+v)/12
            for s in (0,.2,.5,.95,1,min(sc,1),min(sc+.05,1)):
                d=12*s-2-v
                exact=-8-d-4/d if d>2 and s>sc else sep
                vals=[leading(t,v,s,x) for x in np.linspace(0,1,61)]
                mindiff=min(mindiff,min(vals)-exact)
                if exact<sep-1.e-5 and d>2.5:
                    assert abs(vals[0]-exact)<1.e-9
                tests+=len(vals)
    print('half-line finite sections',tests,'min numerical minus lower bound %.3g'%mindiff)
    assert mindiff>-2.e-10
    h=0.0005
    curv=2*(leading(sqrt(2),0,.5,(1-cos(h))/2)-leading(sqrt(2),0,.5,0))/h**2
    print('threshold curvature %.8f'%curv)
    assert abs(curv-1)<2.e-5

def ring(L,M,K,two):
    # Particle 1 at zero, particle 2 at r, all phonons relative to particle 1.
    # Opposite spins are distinguishable. Include every signed r, including 0.
    assert L%2==0
    configs=[(r,p) for r in (range(L) if two else [None])
             for m in range(M+1) for p in combinations_with_replacement(range(L),m)]
    pos={k:i for i,k in enumerate(configs)}
    phon=np.array([len(p) for r,p in configs],float)
    double=np.array([r==0 for r,p in configs],float)
    T=[]; W=[]
    for j,(r,p) in enumerate(configs):
        for e in range(1+int(two)):
            for d in (-1,1):
                shift=d if e==0 else 0
                phase=(-1)**shift if K==pi else np.exp(-1j*K*shift)
                rr=None if r is None else (r+(d if e else -d))%L
                def translated(quanta):
                    return pos[(rr,tuple(sorted((i-shift)%L for i in quanta)))]
                T.append((translated(p),j,-sqrt(2)*phase))
                left=(0 if e==0 else r)+min(d,0)
                for site,sign in [(left,1),(left+1,-1)]:
                    a=site%L
                    if len(p)<M:
                        W.append((translated(p+(a,)),j,sign*phase*sqrt(p.count(a)+1)))
                    if a in p:
                        pp=list(p);pp.remove(a)
                        W.append((translated(pp),j,sign*phase*sqrt(p.count(a))))
    def matrix(moves):
        rows,cols,vals=zip(*moves)
        mat=coo_matrix((vals,(rows,cols)),shape=(len(pos),)*2).tocsr()
        assert np.max(np.abs((mat-mat.conjugate().T).data),initial=0.)<1e-12
        return mat
    return phon,double,matrix(T),matrix(W)

def bottom(block,omega,shift=0.):
    n,d,T,W=block
    H=diags(omega*(n+d)+shift*d)+T+sqrt(omega)*W
    rng=np.random.default_rng(42)
    return eigsh(H,which='SA',k=1,tol=2.e-12,v0=rng.normal(size=len(d)),return_eigenvectors=False)[0]

def finite(L,M):
    k=acos(1/sqrt(8))
    one=ring(L,M,k,False)
    two=ring(L,M,pi,True)
    print('L',L,'phonon cutoff',M,'dimensions',len(one[0]),len(two[0]))
    n,d,T,W=two
    z=np.flatnonzero(n+d==0)
    inv=np.divide(1,n+d,out=np.zeros_like(n),where=n+d!=0)
    eff=(T[z,:][:,z]-W[z,:]@diags(inv)@W[:,z]).toarray()
    e0=np.linalg.eigvalsh(eff)[0]
    print('Epi leading on ring %.10f   deviation from -13 %.3g'%(e0,e0+13))
    print('Omega   Omega*(E1+6.5)  Omega*(Epi-e0)   difference   shifted residual')
    for om in [128,512,2048,8192]:
        a=bottom(one,om); b=bottom(two,om)
        c=bottom(two,om,127/9)
        b-=e0+13; c-=e0+13
        print('%5d    %12.6f    %12.6f    %12.6f      %12.6f'%
              (om,(a+6.5)*om,(b+13)*om,(2*a-b)*om,(2*a-c)*om))
    return om*(a+6.5),om*(b+13),om*(2*a-c)

if __name__=='__main__':
    print('numpy',np.__version__,'scipy',scipy.__version__)
    scan()
    finite(24,2)
    for M in (2,3):
        values=finite(48 if M==2 else 28,M)
        print('expected infinite-volume limits',59/4,-9/4,0)
        assert max(abs(x-y) for x,y in zip(values,(59/4,-9/4,0)))<.3
