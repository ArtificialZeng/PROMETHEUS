"""Exact fourth-order sums at tau=sqrt(2), v=0, kappa=1."""
from collections import defaultdict
from fractions import Fraction as F
import sympy as s

# Origin at particle 1. An unnormalised pair uses both signs of r.
# Use monomials in creation operators, with the factorial in the norm.
def moves(r,ph):
    for i in range(1 if r is None else 2):
        for d in (-1,1):
            dx=d if i==0 else 0
            newr=None if r is None else r+d-2*dx
            left=(0 if i==0 else r)+min(d,0)
            yield newr,tuple(a-dx for a in ph),left-dx,dx

def create(psi,w):
    out=defaultdict(int)
    for (r,ph),u in psi.items():
        for rr,p,left,dx in moves(r,ph):
            for j in (0,1):
                out[rr,tuple(sorted(p+(left+j,)))]+=u*(w**dx)*(1-2*j)
    return out

def hop(psi,w):
    out=defaultdict(int)
    for (r,ph),u in psi.items():
        for rr,p,left,dx in moves(r,ph):
            out[rr,p]-=u*(w**dx)*s.sqrt(2)
    return out

def dot(u,v,conj=lambda a:a):
    return sum(conj(a)*v.get((r,p),0)*(2 if len(p)==2 and p[0]==p[1] else 1)
               for (r,p),a in u.items())

def pair(n):
    r=2*n+1
    a=create({(r,()):1,(-r,()):-1},F(-1))
    a={k:y/(2 if k[0]==0 else 1) for k,y in a.items()}
    return a,create(a,F(-1))

def sums(ell):
    h=lambda n,d:dot(pair(n)[ell],pair(n+d)[ell])
    rows=[[h(n,d) for d in range(ell+2)] for n in range(7)]
    assert all(row==rows[2] for row in rows[3:])
    print('pair kernel',ell+1,[[str(a) for a in row] for row in rows[:3]])
    z=F(-1,2)
    weights=[1,z**2,z**4/(1-z**2)]
    return (1-z*z)/2*sum(weights[n]*sum(u*z**d*(1 if d==0 else 2)
                              for d,u in enumerate(row)) for n,row in enumerate(rows[:3]))

def main():
    w=(s.sqrt(2)+s.I*s.sqrt(14))/4
    a=create({(None,()):1},w)
    b=create(a,w)
    A,B,C=[s.simplify(s.expand_complex(dot(u,v,s.conjugate))) for (u,v) in
           [(a,a),(a,hop(a,w)),(b,b)]]
    e1=B+s.Rational(13,2)*A-C/2
    print('single',A,B,C,'correction',e1)
    X,Y=sums(0),sums(1)
    e2=13*X-Y/2
    print('pair',X,Y,'correction',e2)
    delta=(2*e1-e2)*s.Rational(4,9)
    print('shift',delta)
    assert e1==s.Rational(59,4) and e2==F(-9,4) and delta==s.Rational(127,9)
if __name__=='__main__':main()
