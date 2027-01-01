"""Finite-time decisions without knowledge of the future disturbance.
Exact integer enclosures apply to the explicitly quantized controller.
"""
import numpy as np,csv
from fractions import Fraction as F
from scipy.special import softmax
from pathlib import Path
from probe import dump
B=2**24
N=1024
# For x in [0,1], e^x after degree 18 has tail <= 2/19!.
def exbounds(x):
    t=s=F(1)
    for j in range(1,19):
        t*=x/j;s+=t
    l=int(B*s)
    assert t*x/19*2*B<1
    return l,l+2
expgrid=[exbounds(F(i,N)) for i in range(N+1)]
def intervals(P,labels,shock):
    # Fixed point arithmetic down and up. Bound e through B, and probabilities to 1/B.
    n=len(P); unit=200*n*B
    def rate(i):
        low,high=expgrid[i]
        # Fits signed 64 bits since B^3 does not. Use Python big integers for this step.
        down=sum((p*low*B)//(p*low+(B-p)*B) for p in P)
        up=sum(-((-p*high*B)//(p*high+(B-p)*B)) for p in P)
        base=(20-shock)*n*B-200*labels*B
        return base+200*down,base+200*up
    if rate(0)[1]<=0:return None,None
    if rate(0)[0]<=0:raise ArithmeticError("refine")
    a=b=0
    for i in range(N+1):
        lo,hi=rate(i)
        if i:a+=unit*B//hi
        if i<N:b+=-((-unit*B)//lo)
    return F(a,N*B),F(b,N*B)
def run():
    rows=[];src=[]
    for f in sorted(Path('data').glob('*.json')):
        data=np.load(f.with_suffix(".npz"));X=data['X'][:128]; y=data['y'][:128]
        logits=X@data['W'];p0=softmax(logits,axis=1)
        for k in data['targets']:
            P=[int(round(B*p)) for p in p0[:,k]]
            count=int(sum(y==k))
            src.append(dict(run=f.stem,target=k,labels=count,**{'n%d'%i:v for i,v in enumerate(P)}))
            a,b=intervals(P,count,-3);c,d=intervals(P,count,3)
            def view(v):return 'inf' if v is None else str(v)
            def label(t):
                if d is not None and d<=t:return 'all'
                if a is None or a>t:return 'none'
                if b<=t and (c is None or c>t):return 'both'
                return 'rounding'
            rows.append(dict(run=f.stem,target=k,fastLo=view(a),fastHi=view(b),slowLo=view(c),slowHi=view(d),
                          **{'T%d'%t:label(t) for t in [6,8,10,12]}))
    dump('online.csv',rows);dump('controller.csv',src)
    from collections import Counter
    for key in ('digits','lm',''):
        for t in [6,8,10,12]:print(key,t,Counter(r['T%d'%t] for r in rows if r['run'].startswith(key)))
    assert not any('rounding' in row.values() for row in rows)
if __name__=='__main__':run()
