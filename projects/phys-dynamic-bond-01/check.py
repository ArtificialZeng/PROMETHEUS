"""Local and finite-volume audits. No finite check proves the large-volume theorem."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from math import exp, log, sqrt, factorial, isqrt
from fractions import Fraction as F
from itertools import product,permutations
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

def flux_audit(L):
    # Choose the seam at one of the two mirrors. The normal coordinate
    # is relabelled so that the positive half is [0,L/2).
    count=0
    for mu in range(3):
        def sign(p,j):
            return (-1)**(sum(p[:j]) + int(p[j]==L-1))
        def mirror(p):
            return tuple(L-1-x if k==mu else x for k,x in enumerate(p))
        def step(p,j):
            return tuple((x+(k==j))%L for k,x in enumerate(p))
        def sigma(p):
            # s_mu into the low face includes the minus seam sign.
            return -(-1)**(sum(p)-p[mu]+sum(p[:mu]))
        for p in product(range(L),repeat=3):
            for i,j in ((0,1),(1,2),(2,0)):
                assert sign(p,i)*sign(step(p,i),j)*sign(p,j)*sign(step(p,j),i)==-1
            if p[mu]>=L//2:continue
            if p[mu] in (0,L//2-1):
                s=sign(mirror(p),mu) if p[mu]==0 else sign(p,mu)
                assert sigma(p)==(-1)**sum(p)*s
            for j in range(3):
                u=step(p,j)
                if u[mu]>=L//2:continue
                r=mirror(u if j==mu else p)
                assert sign(r,j)==sigma(p)*sigma(u)*sign(p,j)
                count+=1
    print('gauge checks L',L,'internal links',count)

def data():
    I=np.eye(16)
    c=[destroy(4,i) for i in range(4)]
    b=sum(c[i].T@c[i+2] for i in range(2))
    b=b+b.T
    eta=[(sum(a.T@a for a in c[i:i+2])-I)/2 for i in (0,2)]
    d=c[:2]+[-1j*a for a in c[2:]]
    gamma=[[y for a in d[j:j+2] for y in (a+a.conj().T,1j*(a.conj().T-a))]
           for j in (0,2)]
    return b,eta,gamma

def wick():
    b,eta,G=data()
    assert np.allclose(b, .5j*sum(x@y for x,y in zip(*G)))
    mats=[[1j*(-1)**i*a@b for a in g for b in g] for i,g in enumerate(G)]
    for i,M in enumerate(mats):
        assert np.allclose((M[1]-M[4]+M[11]-M[14])/8,eta[i]*(-1)**i)
    assert np.allclose(sum(x@y for x,y in zip(*mats))/4,b@b)
    # Sum over every time ordering of a pair vertex and one external
    # even two-Majorana insertion. Graded and even trace conventions must agree.
    a=G[0][0]; c=G[0][1]; e=G[1][0]; f=G[1][1]
    def ordered(seq,perm):
        ordered_ids=sorted(range(len(seq)),key=lambda i:perm.index(seq[i][0]))
        sign=(-1)**sum(i>j for k,i in enumerate(ordered_ids) for j in ordered_ids[k+1:])
        z=np.eye(16)
        for i in ordered_ids:z=z@seq[i][1]
        return sign*z
    for perm in permutations(range(3)):
        source=[(2,a),(2,c)]
        lhs=-ordered([(0,a),(0,e),(1,c),(1,f)]+source,perm)
        rhs=ordered([(0,a),(1,c),(0,e),(1,f)]+source,perm)
        assert np.allclose(lhs,rhs)
    print('Majorana hopping, bilocal factors, source normalization and time signs OK')

def comm(A,B):
    return A@B-B@A

def gibbs(H,beta):
    val,U=np.linalg.eigh(H)
    w=np.exp(-beta*(val-val[0]))
    return (U*(w/w.sum()))@U.T

def dimer(om,cut,beta=6,t=.025):
    B,T,_=data()
    I=np.eye(16); u=np.eye(cut+1)
    b=np.diag(np.sqrt(np.arange(1,cut+1)),1)
    g=sqrt(om)/2
    H=om*np.kron(I,b.T@b)-np.kron(B,t*u+g*(b.T+b))
    rho=gibbs(H,beta)
    O=T[0]-T[1]
    bare=np.kron(O,u)
    A=bare+g/om*np.kron(comm(B,O),b.T-b)
    effective=-B@B/4-t*B
    Cref=np.kron(comm(O,comm(effective,O)),u)
    def expect(z):return np.sum(rho*z.T)
    return (expect(comm(bare,comm(H,bare))),expect(comm(A,comm(H,A))),expect(Cref),
           expect(np.kron(-T[0]@T[1],u)))

def oscillators():
    print('single bond | bare C | corrected C | effective C in full state | -eta_z eta_z')
    diffs=[]
    for om in (8.,32.,128.,512.):
        a=dimer(om,10)
        alt=dimer(om,13)
        assert max(abs(x-y) for x,y in zip(a,alt))<2.e-7
        print('%5g  '%om+'  '.join('%.8f'%v for v in a))
        diffs.append(abs(a[1]-a[2]))
    assert diffs[-1]<.004 and diffs[-1]<diffs[0]/20
    assert abs(a[0]-a[2])>.1

def margins():
    beta=2**19
    # Any contour has a sixth of its bonds in one matching.
    # Use the first term and a uniform ratio majorant for its tail.
    q=144*exp(-beta/6144)
    s=12*(2+5)**3*q/(1-(9/7)**3*q)
    print('small-contour series upper bound %.4g'%s)
    assert s<1.e-20
    assert log(2)-beta/1024 < -beta/2048
    assert 1/256+sqrt(20/256)/2<3/16
    assert 1/(1+exp(10))+10*exp(20)*1e-20<1.e-3
    assert (.75-log(4)/beta-9e-3/4)/9>.08
    floor=.08-sqrt(.08/2)*.38-2/(2*beta)
    print('biased lower margin %.9f, zero bias %.9f'%(floor,2*floor*exp(-.7)))
    assert 2*floor*exp(-.7)>.003
    assert 12*exp(8)*1e-6<1/4
    print('scalar checks OK')

if __name__=='__main__':
    integral()
    for n in (4,8,16):flux_audit(n)
    wick()
    oscillators()
    margins()
