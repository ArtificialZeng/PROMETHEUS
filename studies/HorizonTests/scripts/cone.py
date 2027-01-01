"""Minimax profile of the radical family. Exact rational brackets for decimal input."""
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
import numpy as np
import csv, json
from probe import dump
quad=list(combinations(range(9),4))
def contrast(Y,g):
    i,j,k,l=g
    r=F(j-i,l-i);t=F(k-i,l-i)
    a=Y[j]-(1-r)*Y[i]-r*Y[l]
    b=Y[k]-(1-t)*Y[i]-t*Y[l]
    return r,t,a,b
def bracket(Y):
    # Broadcast the bisection. The final witness does not rely on this branch search.
    info=[contrast(Y,Q) for Q in quad]
    r,t,a,b=np.array(info,float).T
    i,j,k,l=np.array(quad).T
    ori=np.where(-a*t-b*(1-r)>=0,1.,-1.)
    def two(x):
        u=np.sqrt(1-x*np.arange(-4,5)/4)
        R=t*(1-t)/(r*(1-r))*(u[i]+u[j])*(u[l]+u[j])/((u[i]+u[k])*(u[l]+u[k]))
        g=ori*(b-a*R)/(2*(t+(1-r)*R))
        return np.max(g),np.min(g)
    lo,hi=-1.,1.
    for _ in range(52):
        mid=(lo+hi)/2
        if sum(two(mid))>=0:hi=mid
        else:lo=mid
    x=F(-1) if sum(two(-1))>=0 else (F(1) if sum(two(1))<=0 else F((lo+hi)/2))
    if abs(float(x))>1-8e-16:x=F(1 if x>0 else -1)
    # Rational enclosures by integer square roots. Two monotone envelopes.
    n=10**34
    U=[]
    for j in range(-4,5):
        v=1-x*j/4
        s=isqrt((n*n*v.numerator)//v.denominator)
        U.append((F(s,n),F(s+1,n)))
    inc,dec,upper=[],[],[]
    for (i,j,k,l),(r,t,a,b) in zip(quad,info):
        def ratio(h):
            u=lambda i,j,d: U[i][d]+U[j][d]
            return t*(1-t)/(r*(1-r))*u(i,j,h)*u(l,j,h)/(u(i,k,1-h)*u(l,k,1-h))
        sign=1 if (-a*t-b*(1-r))>=0 else -1
        f=lambda R: sign*(b-a*R)/(2*(t+(1-r)*R))
        A,B=f(ratio(0)),f(ratio(1))
        assert A<=B
        inc.append(A);dec.append(-B);upper.append(max(abs(A),abs(B)))
    lb=max(0,max(inc) if x==-1 else max(dec) if x==1 else min(max(inc),max(dec)));ub=max(upper)
    assert lb<=ub
    def tag(v):return '/'.join(str(x-4) for x in quad[v.index(max(v))])
    return float(lb),float(ub),float(x),tag(inc),tag(dec),int(10**12*lb),-int((-10**12*ub)//1)
def run():
    out=[]
    for row in csv.DictReader(open('results/jets.csv')):
        y=[F(row['z'+str(i)]) for i in range(-4,5)]
        a,b,x,q1,q2,lo,hi=bracket(y)
        assert 0<lo<=hi and hi-lo<=100000
        out.append(dict(run=row['run'],target=row['target'],lower_trillionths=lo,upper_trillionths=hi,theta=x,
                     left_support=q2,right_support=q1,relative=lo*1.e-12/max(map(abs,map(float,y)))))
    dump('distances.csv',out)
    for name in ('digits','lm',''):
        r=[row for row in out if row['run'].startswith(name)]
        g=[row for row in csv.DictReader(open('results/jets.csv')) if row['run'].startswith(name)]
        print(name,len(r),'distance',np.quantile([a['lower_trillionths']*1.e-12 for a in r],[0,.5,1]),'relative',np.quantile([a['relative'] for a in r],[0,.5,1]))
        for id in ['defect','J','V1','slope']:print(id,np.quantile([float(a[id]) for a in g],[0,.5,1]))
        print('signs',sum(int(a['V2V3positive']) for a in g))
    print('tol',np.max(np.genfromtxt('results/tolerance.csv',delimiter=',',skip_header=1,usecols=[2,3,4]),axis=0))
if __name__=='__main__':run()
