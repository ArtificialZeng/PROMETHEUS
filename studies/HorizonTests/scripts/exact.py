"""Exact jet and nine-amplitude exclusion for scalar logit adaptation."""
from cone import bracket
from probe import dump
from fractions import Fraction as F
from math import factorial
from pathlib import Path
from statistics import median
import csv
B=2**24
def expbounds(k):
    if k<0:
        a,b=expbounds(-k)
        return 1/b,1/a
    t=sum((F(k**i,factorial(i)) for i in range(52)),F(0))
    return t,t+2*F(k**52,factorial(52))
def test(P):
    n=len(P)
    v=[p*(B-p) for p in P]
    a=-F(sum(u*(B-2*p) for u,p in zip(v,P)),n*B**3)
    b=-F(sum(u*(B**2-6*u) for u in v),n*B**4)
    c=-F(sum(u*(B-2*p)*(B**2-12*u) for u,p in zip(v,P)),n*B**5)
    I=3*a*c-5*b*b
    assert b and I and max(P)<B+1 and min(P)>=0
    rows=[]
    # Each sigmoid is enclosed in a single cell of width 1e-24 or two adjacent ones.
    M=10**24
    for k in range(-4,5):
        l,h=expbounds(k)
        def f(t,p):return p*t.numerator*M//(p*t.numerator+(B-p)*t.denominator)
        dl,dh=sum(f(l,p) for p in P),sum(f(h,p)+1 for p in P)
        assert dh-dl<=2*n
        rows.append(F(sum(P),n*B)-F(dl+dh,2*n*M))
    _,_,_,_,_,lo,hi=bracket(rows)
    assert hi-lo<=10 and lo>1
    # |dp(z)/dp| <= exp(4) < 55 . A nominal probability changed by at most
    # .5/B affects differences by <=56*.5/B. Upper and lower operations outward.
    robust=F(lo-1,10**12)-F(28,B)
    assert robust>0
    return dict(V2=str(a),V3=str(b),V4=str(c),J=str(a*c/b**2),cleared=str(I),
        defect=float(abs(I)/(3*abs(a*c)+5*b*b)),lb12=lo-1,ub12=hi+1,
        any_in_cell_lb12=int(robust*10**12))
if __name__=='__main__':
    assert expbounds(4)[1]<55
    out=[]
    for row in csv.DictReader(open('results/controller.csv')):
        P=[int(row['n%d'%i]) for i in range(128)]
        out.append(dict(run=row['run'],target=row['target'],**test(P)))
    dump('scalar.csv',out)
    for k in ['defect','lb12','any_in_cell_lb12','J']:
        v=[float(F(r[k])) for r in out]
        print(k,min(v),median(v),max(v))
