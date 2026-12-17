"""Checks for the coherent-overlap note. Python 3.10+, NumPy, SciPy, SymPy.

Exact arithmetic tests finite identities. Floating-point trials only construct
lower bounds up to rounding. They cannot certify global optimality or priority.
"""
import math
from itertools import product
import numpy as np
import sympy as sy
from scipy.optimize import minimize


def check(ok):
    if not ok:
        raise AssertionError("identity check failed")


def transpose(lam):
    return tuple(sum(a >= k for a in lam) for k in range(1, max(lam, default=0)+1))


def skew(lam, tau, p):
    if len(tau)>len(lam) or any(a>b for a,b in zip(tau,lam)):
        return sy.Integer(0)
    if not lam:
        return sy.Integer(1)
    h = [sy.Integer(1)]
    for k in range(1, sum(lam)+1):
        h.append(sum(p[j-1]*h[k-j] for j in range(1,k+1))/k)
    def entry(i,j):
        a = lam[i] - (tau[j] if j<len(tau) else 0) + j-i
        return h[a] if a>=0 else 0
    return sy.Matrix([[entry(i,j) for j in range(len(lam))] for i in range(len(lam))]).det()


def exact_tests():
    for L,M in product(range(1,21), repeat=2):
        B = sy.Rational(L,L+M)**L * sy.Rational(M,L+M)**M
        ref = sy.Rational(1,2)**(L+M)
        check((B==ref) if M==L else B>ref)
    print("400 rectangle comparisons, equality exactly on the diagonal")
    shapes = [(),(1,),(2,),(1,1),(3,),(2,1),(1,1,1)]
    count = 0
    z = sy.Symbol("z")
    for m in range(2,9):
        # Nonreal Schur parameters. Use exact complex rational arithmetic.
        P = sy.Poly(1,z,domain="QQ_I")
        F = sy.Integer(1)
        for j in range(1,m+1):
            c = sy.Rational((-1)**j,j+3) + sy.I*sy.Rational(1,2*j+5)
            rev = sy.Poly.from_list([u.conjugate() for u in reversed(P.all_coeffs())],z,domain="QQ_I")
            P = P*sy.Poly(z,z,domain="QQ_I")+rev.mul_ground(c)
            F *= (1-sy.expand(c*c.conjugate()))**j
        star = sy.Poly.from_list([u.conjugate() for u in reversed(P.all_coeffs())],z,domain="QQ_I")
        check(P.resultant(star)==F)
        # Independent Weyl alternants on distinct real rational points.
        x = [sy.Rational((-1)**i*(i+1),m+2) for i in range(m)]
        p = [sum(y**j for y in x) for j in range(1,4)]
        n = [sum(y**(-j) for y in x) for j in range(1,4)]
        def alt(w):
            return sy.Matrix([[y**(a+m-j-1) for j,a in enumerate(w)] for y in x]).det()
        denom = alt([0]*m)
        for a,b in product(shapes, repeat=2):
            if len(a)+len(b)>m:
                continue
            w = list(a)+[0]*(m-len(a)-len(b))+[-t for t in reversed(b)]
            comp = sum((-1)**sum(t)*skew(a,t,p)*skew(b,transpose(t),n) for t in shapes)
            check(alt(w)==denom*comp)
            count += 1
    print("7 exact complex resultants and",count,"rational character identities")


def one_box(m,L,sign):
    # Positive real reflection parameters align every summand of the
    # first power sum. We report a trial value, not a certified optimum.
    a = L/(m+L)
    j = np.arange(1,m)
    def fg(c):
        q = c[-1]
        y = c[:-1]
        factor = q**sign
        p = y[0] + y[1:]@y[:-1] + factor*y[-1]
        lp = L*np.log(q*q/a)+m*np.log((1-q*q)/(1-a))
        val = lp + j@np.log1p(-y*y) + 2*np.log(p)
        grad = np.r_[1.,y[:-1]] + np.r_[y[1:],factor]
        grad = 2*grad/p-2*j*y/(1-y*y)
        dq = 2*L/q-2*m*q/(1-q*q) + 2*sign*q**(sign-1)*y[-1]/p
        return -val, -np.r_[grad,dq]
    c0 = np.r_[.6,.25,.1,np.zeros(m-4),math.sqrt(a)]
    c0[-2] = a**(sign/2)/m
    r = minimize(fg,c0,jac=True,bounds=[(0.,.99)]*(m-1)+[(.15,.95)],
                 method="L-BFGS-B",options={"ftol":1e-15,"gtol":1e-10,"maxiter":4000})
    check(np.isfinite(r.fun) and np.max(np.abs(r.jac))<2e-4)
    return m*(1-r.fun)


if __name__ == "__main__":
    exact_tests()
    print("Square background, M*log(e*trial ratio), add and remove")
    for m in [16,32,64,128,256,512]:
        print(f"{m:4d}  {one_box(m,m,1):.8f}  {one_box(m,m,-1):.8f}")
    print("Predicted limits: 0.5 and 2")
