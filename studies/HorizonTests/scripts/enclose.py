"""Certify protocol B for the exact binary64 frozen features and head weights.
No floating-point matrix product or transcendental function is trusted here.
"""
from fractions import Fraction as F
from pathlib import Path
import csv
from probe import dump
import numpy as np
B=2**24; S=2**40; Q=2**96
def up(a,b):return -((-a)//b)
def quant(x):
    n,d=float(x).as_integer_ratio()
    return n*S//d
def negexp(t):
    # t is a positive integer in units 1/(S*S). Divide by 256 for the alternating expansion.
    assert 0<=t<=256*S*S
    a=t*(Q//(S*S*256))
    low=high=Q
    for j in range(20,0,-1):
        low,high=Q-up(a*high,Q*j),Q-(a*low//(Q*j))
    low=max(0,low-up(Q,51090942171709440000)) # 21!
    for _ in range(8):low,high=low*low//Q,up(high*high,Q)
    return low,high
def certificate(run):
    data=np.load(Path('data')/(run+'.npz'))
    X,W=data['X'][:128],data['W']
    X,W=[np.array([[quant(x) for x in row] for row in block],dtype=object) for block in (X,W)]
    # True logit time S^2 differs by at most sum(|Xhat|+|What|+1).
    err=X.shape[1]*(max(abs(x) for x in X.flat)+max(abs(x) for x in W.flat)+1)
    logits=X@W
    assert isinstance(logits[0,0],int)
    out=[]
    for row in logits:
        upper=max(row)+err
        bounds=[(negexp(upper-x+err)[0],negexp(upper-x-err)[1]) for x in row]
        s=sum(x[0] for x in bounds);t=sum(x[1] for x in bounds)
        assert 0<s<=t
        out.append([(F(a,t),F(b,s)) for a,b in bounds])
    return out
def run():
    ctrl=list(csv.DictReader(open('results/controller.csv')))
    jets=list(csv.DictReader(open('results/scalar.csv')))
    assert len(ctrl)==len(jets)==65
    out=[];old=None
    from math import factorial
    assert factorial(21)==51090942171709440000
    for r,j in zip(ctrl,jets):
        assert (r['run'],r['target'])==(j['run'],j['target'])
        if old!=r['run']:
            old=r['run'];P=certificate(old)
        diff=max(abs(z-F(int(r['n%d'%i]),B)) for i,p in enumerate(P) for z in p[int(r['target'])])
        assert diff<F(1,B)
        a,b,c,I=[abs(F(j[k])) for k in ('V2','V3','V4','cleared')]
        e=F(1,B)
        err=3*(a+c+e)*e+5*(2*b+2*e)*2*e
        assert b>2*e and I>72*err
        lower=F(int(j['lb12']),10**12)-56*e
        assert lower>F(35717,10**8)
        out.append(dict(run=old,target=r['target'],probability_error=str(diff),Ierror=str(err),
                        absI_over_error=float(I/err),absV3_lower=str(b-2*e),distance_lower=str(lower)))
    dump('enclosed.csv',out)
    print('max probability displacement',max(float(F(q['probability_error'])) for q in out))
    print('min I/error',min(q['absI_over_error'] for q in out),'min D',min(float(F(q['distance_lower'])) for q in out))
if __name__=='__main__':run()
