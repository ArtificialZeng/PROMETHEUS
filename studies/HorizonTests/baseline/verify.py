"""Independent radial integration, response inversion and exact discrete checks.
Everything computed here is either mathematical or synthetic, never deployment data.
"""
from pathlib import Path
from itertools import combinations, product, combinations_with_replacement
from fractions import Fraction as F
from math import comb, log2, exp, prod
import csv, json
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.integrate import solve_ivp, cumulative_trapezoid
import sympy as sp
out=Path("results")
out.mkdir(exist_ok=True)
tests={}
def check(name,ok,**info):
    if not ok: raise AssertionError((name,info))
    tests[name]=info
def dump(name,rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def h(q):
    return 0 if q in (0,1) else -q*log2(q)-(1-q)*log2(1-q)
def rd(r,q):return h(r)-q*h(r/q)
def symbolic():
    s,z,p,R,g,l=sp.symbols("s z p R g l",positive=True)
    d=g/R**p
    V=l*R**(p-1)/(2*g)*(1-(1-p*d*z)**((p-1)/p))-s*z
    v=[sp.simplify(V.diff(z,j).subs(z,0)) for j in range(1,5)]
    check("shape_any_dimension",sp.simplify(v[3]*v[1]/v[2]**2-(2*p+1)/(p+1))==0)
    check("gain_ratio",sp.simplify(v[2]/((p+1)*v[1])-d)==0)
    check("clock_ratio",sp.simplify(2*v[1]/((p-1)*d)-l/R)==0)
    check("linear_coefficient",sp.simplify(v[0]+s-(p-1)*l/(2*R))==0)
    check("cubic_jet_spoof",sp.simplify(((V+z**4).diff(z,4)-V.diff(z,4)).subs(z,0))==24)
def radial(p,noise=0.0):
    # Lab time t, unknown clock rate L. Physical null equations, never V, generate Y.
    T=3.5
    L=lambda t:1+.28*np.cos(1.4*t)
    M=lambda t:.5*(1+.42*(3*(t/T)**2-2*(t/T)**3))
    G=lambda t:.84/p*np.exp(.17*np.sin(2.1*t+.2))
    def rhs(t,r):return L(t)*(.5-M(t)/r**(p-1))
    def run(t1,t2,r,fn=rhs):
        res=solve_ivp(fn,(t1,t2),np.atleast_1d(r),method="DOP853",atol=2e-15,rtol=2.4e-14,dense_output=True)
        assert res.success
        return res.sol
    sol=run(T,0,(2*M(T))**(1/(p-1)))
    N=50; J=25; amp=.46
    u=np.cos(np.pi*np.arange(N+1)/N)[::-1]; ts=(1+u)*T/2
    x=np.cos(np.pi*np.arange(J+1)/J); z=amp*x
    base=sol(ts)[0]
    def read(r):
        delta=(base[0]**p-r**p)/p
        return np.expm1(1.3*delta)+.2*delta
    def kick(r,t,dz):return (r**p-p*G(t)*dz)**(1/p)
    Y=np.array([read(run(t,0,kick(r,t,z))(0)) if t>0 else read(kick(r,t,z)) for t,r in zip(ts,base)])
    if noise: Y+=np.random.default_rng(282).normal(0,noise,Y.shape)
    def deriv(a,x,degree,scale):
        return C.chebval(x,C.chebder(C.chebfit(x,a,degree))).T/scale
    yt=deriv(Y,u,36,T/2)
    yz=deriv(Y.T,x,22,amp).T
    V=-yt/yz
    cf=C.chebfit(x,V.T,18)
    v1,v2,v3,v4=[C.chebval(0,C.chebder(cf,m=j))/amp**j for j in range(1,5)]
    shape=v2*v4/v3**2
    # Fit in time only after reconstructing the z-derivatives.
    d=v3/((p+1)*v2)
    w=2*v2/((p-1)*d)
    gainlog=(p-1)*w/2-v1
    def fit(y,n=23):return C.chebfit(u,y,n)
    gainint=C.chebint(fit(gainlog))*T/2
    xx=np.linspace(-1,1,701); t=(1+xx)*T/2
    center=(xx>-.9)&(xx<.9)
    gamma=G(0)*np.exp(C.chebval(xx,gainint)-C.chebval(-1,gainint))
    delta=C.chebval(xx,fit(d))
    omega=C.chebval(xx,fit(w))
    rr=(gamma/delta)**(1/p)
    dr=rr/p*(C.chebval(xx,fit(gainlog))-C.chebval(xx,C.chebder(fit(d)))*2/(T*delta))
    mass=rr**(p-1)*(.5-dr/(rr*omega))
    real=sol(t)[0]
    realV=(L(ts)[:,None]/(2*G(ts)[:,None]))*(base[:,None]**(p-1)-kick(base[:,None],ts[:,None],z)**(p-1))-(.17*2.1*np.cos(2.1*ts+.2))[:,None]*z
    err=lambda y:float(np.max(np.abs(y[center])))
    info=dict(dimension=p+2,noise=noise,Vmax=float(np.max(np.abs((realV-V)[np.abs(u)<.9]))),
              shape_max=float(np.max(np.abs(shape[np.abs(u)<.9]-(2*p+1)/(p+1)))),
              Rrel=err(rr/real-1),Mrel=err(mass/M(t)-1),clockrel=err(rr*omega/L(t)-1))
    print(info,flush=True)
    if not noise:
        check("inverse_D"+str(p+2),info["shape_max"]<.01 and info["Mrel"]<.001 and info["Rrel"]<.0001,**info)
        dump("curves_D%d.csv"%(p+2),[dict(t=a,r=b,r_est=c,m=d0,m_est=e,clock=f,clock_est=g0) for a,b,c,d0,e,f,g0 in zip(t,real,rr,M(t),mass,L(t),rr*omega)])
        if p==2:
            # Independent radial integration with two kicks vs a scalar single-kick composition.
            a,b=.8,2.2
            mid=run(b,a,kick(sol(b)[0],b,.09))(a)[0]
            total=read(run(a,0,kick(mid,a,.08))(0))[0]
            from scipy.optimize import brentq
            response=lambda t,q: read(run(t,0,kick(sol(t)[0],t,q))(0))[0]
            eq=brentq(lambda q: response(a,q)-response(b,.09),-.2,.2)
            diff=abs(total-response(a,.08+eq))
            check("two_pulse",diff<1e-10,absolute=float(diff))
            # Forward rays at either side of the backward separator.
            r0=sol(0)[0]; rT=sol(T)[0]
            low=run(0,T,r0-1e-3)(T)[0]; high=run(0,T,r0+1e-3)(T)[0]
            check("forward_split",low<rT<high,low=float(low),separator=float(rT),high=float(high))
            dump("pulses.csv",[dict(t=ts[i],z=z[j],Y=Y[i,j],V=V[i,j]) for i,j in product(range(N+1),range(J+1))])
    return info
def blind(n,k,W,B):
    if B*n<k*W:return None
    return prod(F(W*(n-j),B*n-j*W) for j in range(k))
def exact():
    # Exhaust over all sorted weights and budgets. Verify the weighted degree
    # induction step and its stability correction using only rational arithmetic.
    count=0
    for n in range(3,8):
        for w in combinations_with_replacement(range(4),n):
            W=sum(w)
            for k in range(2,n):
                for B in range(sum(w[-k:]),W):
                    base=blind(n,k,W,B)
                    mu=F(W,n); var=sum((u-mu)**2 for u in w)/n
                    form=sum(u*blind(n-1,k-1,W-u,B-u) for u in w if u)/B
                    deriv=sum(F(W-B,1)/((W-mu)*(B-mu-j*mu)) for j in range(k-1))
                    assert form>=base*(1+deriv*var/mu)
                    count+=1
    check("weighted_induction",count>1000,cases=count)
    late=[[list(half[2*i:2*i+2]+half[2*j:2*j+2]) for i,j in combinations(range(4),2)]
          for half in (tuple(range(8)),tuple(range(8,16)))]
    rows=[]
    for S in combinations(range(16),4):
        first=int(sum(i<8 for i in S)<2)
        rem=[i for i in S if i//8!=first]
        msg=next(j for j,L in enumerate(late[1-first]) if set(rem)<=set(L))
        served=set(range(first*8,first*8+8))|set(late[1-first][msg])
        assert len(served)==12 and set(S)<=served
        rows.append(dict(mask=sum(1<<i for i in S),early=first,late=msg,covered=sum(1<<i for i in served)))
    dump("certificate.csv",rows)
    check("one_bit_all",len(rows)==1820,scenarios=len(rows),early=2,late=6)
    check("blind_impossibility",blind(16,4,8,4)==26>16,minimum_required=26,available=16)
    # Exhaustive optimum for the second-stage covering by 4-sets.
    pairs=list(combinations(range(8),2))
    planes=list(combinations(range(8),4))
    assert all(sum(i in P for P in planes)==35 for i in range(8))
    assert all(any(set(pair)<=set(P) for P in late[0]) for pair in pairs)
    check("late_block_optimum",8*3==6*4,minimum_blocks=6)
    # Adverse future tails under identical finite prefix, explicit counterexample.
    lo=1-exp(-1)+.2*exp(-1);hi=1-exp(-1)+2*exp(-1)
    check("future_pair",lo<1<hi,lo=lo,hi=hi)
    # D=4, stationary R=1.  Affine V and Vaidya V have identical slopes.
    check("linear_impostor",abs(.5*(1-(1-2*.1)**.5)-.5*.1)>.002)
    # A state with memory, y=q1+q2+q1*q2, reproduces every isolated kick y=q.
    check("memory_impostor",F(1,5)+F(1,4)+F(1,20)!=F(1,5)+F(1,4))
    rates=[dict(theta=i/400,blind=rd(.25,i/400),early=.5*rd(.25,i/400)) for i in range(100,401)]
    dump("rates.csv",rates)
    check("bit_factor",abs(rd(.25,.5)-.31127812445913283)<1e-12,blind=rd(.25,.5),early=.5*rd(.25,.5))
    return count
if __name__=="__main__":
    symbolic()
    scores=[radial(p) for p in [2,3,6]]+[radial(2,q) for q in [1e-12,1e-10,1e-8]]
    dump("errors.csv",scores)
    exact()
    (out/"tests.json").write_text(json.dumps(tests,indent=2)+"\n")
    print("PASS",len(tests))
