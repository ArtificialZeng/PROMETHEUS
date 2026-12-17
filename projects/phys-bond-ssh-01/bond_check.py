"""Cross-checks for 'Can light bond bipolarons gain energy by clustering?'

Run with Python 3.10+ and NumPy/SciPy. No data files are required.
Explicit fermion occupation basis and matrix products, independent of the
spin identity and charge-sector comparison used in the candidate proof.
These finite tests cannot prove an infinite-lattice theorem.
"""
from itertools import combinations, product
from math import sqrt
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh


def require(ok, where):
    if not ok:
        raise AssertionError(where)


def geometry(name):
    if name == "ring6":
        n, edges = 6, [(i, (i + 1) % 6) for i in range(6)]
    elif name == "cube":
        n, edges = 8, [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < i ^ b]
    elif name == "K44":
        n, edges = 8, list(product(range(4), range(4, 8)))
    else:
        raise ValueError(name)
    nbr = [set() for _ in range(n)]
    for i, j in edges:
        nbr[i].add(j)
        nbr[j].add(i)
    z = len(nbr[0])
    require(all(len(s) == z for s in nbr), "regularity")
    require(not any(nbr[i] & nbr[j] for i, j in edges), "triangle")
    return n, edges, nbr, z


def count_check(name):
    n, edges, nbr, z = geometry(name)
    # A good site belongs to an isolated edge of the induced singles graph.
    def counts(x):
        s = {i for i in range(n) if x[i] == 1}
        bad = set(s)
        for i, j in edges:
            if i in s and j in s and not ((nbr[i] | nbr[j]) & (s - {i, j})):
                bad.difference_update([i, j])
        return s, bad

    cases = 0
    for x in product(range(3), repeat=n):
        s, bad = counts(x)
        m, r, d = len(s), len(bad), x.count(2)
        create = [0, 0]
        remove = [0, 0]
        marked = 0
        for i, j in edges:
            dirty = int(bool((nbr[i] | nbr[j]) & (s - {i, j})))
            if {x[i], x[j]} == {0, 2}:
                create[dirty] += 1
            elif x[i] == x[j] == 1:
                remove[dirty] += 2
            elif (i in s) != (j in s):
                a, b = (i, j) if i in s else (j, i)
                y = list(x)
                y[a], y[b] = y[b], y[a]
                sy, by = counts(y)
                # A move from a good site leaves its original partner isolated.
                if a not in bad:
                    partner, = nbr[a] & s
                    require(partner in by and not (nbr[partner] & sy), ("move", x, a, b))
                if a in bad or b not in by:
                    marked += 1
        require(marked <= z*z*r, "marked degree")
        require(create[0] <= z*d and create[1] <= z*(z-1)*m, "creation")
        require(remove[0] == m-r and remove[1] <= z*r, "removal")
        cases += 1
    return cases


def build(name, N, U, V):
    n, edges, _, z = geometry(name)
    # Spin SU(2) ensures the ground multiplet has a minimum-|Sz| member.
    def bits(k):
        return [sum(1 << i for i in c) for c in combinations(range(n), k)]
    b = [a | (d << n) for a, d in product(bits((N+1)//2), bits(N//2))]
    idx = {x: k for k, x in enumerate(b)}
    dim = len(b)
    number = np.array([[((x >> i) & 1) + ((x >> (i+n)) & 1)
                        for i in range(n)] for x in b])
    W = U*(number == 2).sum(1) + V*sum(number[:,i]*number[:,j] for i,j in edges)
    mats = []
    for i, j in edges:
        row, col, val = [], [], []
        for h, x in enumerate(b):
            for a, d in [(i,j), (i+n,j+n)]:
                lo, hi = sorted((a,d))
                if ((x >> lo) ^ (x >> hi)) & 1:
                    mask = (1 << hi) - (1 << (lo+1))
                    sign = (-1)**((x & mask).bit_count())
                    row.append(idx[x ^ (1 << hi) ^ (1 << lo)])
                    col.append(h)
                    val.append(sign)
        B = sp.csr_matrix((val, (row,col)), shape=(dim, dim), dtype=float)
        require((B-B.T).nnz == 0, "Hermiticity")
        mats.append(B)
    return sp.diags(W, format="csr"), mats, z


def energy(H):
    if H.shape[0] <= 100:
        return float(np.linalg.eigvalsh(H.toarray())[0])
    v0 = np.random.default_rng(41).normal(size=H.shape[0])
    e, v = eigsh(H, k=1, which="SA", tol=1e-11, v0=v0)
    require(np.linalg.norm(H@v[:,0]-e[0]*v[:,0]) < 1e-7, "residual")
    return float(e[0])


def bounds(z, J, U, V, t):
    ed = U/2 - 2*z*J
    delta = (z-1)*J + (V-U)/2
    if t == 0:
        return (ed+min(0,delta),)*2
    co = 2*z*(sqrt(z)+sqrt(2*(z-1)))
    require(delta > co*abs(t), "outside stated domain")
    def f(x):
        return -2*z*t*t/(x+sqrt(x*x+4*z*t*t))
    de = (delta+sqrt(delta*delta-co*co*t*t))/2
    return ed+f(de), ed+f(delta)



def square_packing():
    """Independent packing search on the 8 x 8 torus using only edge conflicts."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    L = 8
    shapes, edges = [], []
    for x, y in product(range(L), repeat=2):
        i = L*x+y
        r = L*x+(y+1)%L
        u = L*((x+1)%L)+y
        v = L*((x+1)%L)+(y+1)%L
        edges.extend([{i, r}, {i, u}])
        shapes.extend([{i, r}, {i, u}, {i, r, u, v}])
    A = np.array([[bool(edge & tile) for tile in shapes] for edge in edges],float)
    weight = np.array(list(map(len, shapes)))
    res = milp(-weight, integrality=np.ones(len(weight)), bounds=Bounds(0,1),
               constraints=LinearConstraint(A, 0, 1),
               options={'mip_rel_gap':0.0, 'time_limit':60.0})
    require(res.success and abs(res.fun+32)<1e-7, ("8x8 packing", res.message))
    sol = np.rint(res.x).astype(int)
    require(weight @ sol == 32 and np.all(A @ sol <= 1), "packing feasibility")
    print("8x8 square torus, MILP maximum coverage:", int(weight@sol))

    # Check the connected spin components on examples. Here
    # 1+4 S_i.S_j is twice the spin swap on a singly occupied bond.
    for k in (2,3,4,5,6):
        for graph in ("path","cycle") if k >= 4 and k % 2 == 0 else ("path",):
            bonds = [(i,i+1) for i in range(k-1)]
            if graph == "cycle":
                bonds.append((0,k-1))
            h = np.zeros((1<<k,1<<k))
            for i,j in bonds:
                for x in range(1<<k):
                    flip = ((x>>i) ^ (x>>j)) & 1
                    y = x ^ (flip << i) ^ (flip << j)
                    h[x,y] += 2
            e = np.linalg.eigvalsh(h)[0]
            expected = (k==2 or (k==4 and graph=="cycle"))
            require(e>=-k-1e-9 and (abs(e+k)<1e-9)==expected, ("spin",k,graph,e))
            print(f"  {graph} {k} spin contribution={e:.9f}, slack={e+k:.9f}")


def numerical():
    J = 1.0
    cases = 0
    for name in ("ring6", "cube", "K44"):
        n, edges, _, z = geometry(name)
        print(name, "charge sectors checked:", count_check(name))
        for U, V in [(0.0, 0.0), (1.0, 0.5), (2*z+1.0, 0.0), (2*z-2.0, 0.0)]:
            for N in (1, 2, 3, 4, 6):
                W, mats, _ = build(name, N, U, V)
                H0 = W-J*sum(B@B for B in mats)
                for t in ([0.0, 0.025, -0.05] if U <= 1 else [0.0]):
                    e = energy(H0 - t*sum(mats))/N
                    lo, hi = bounds(z,J,U,V,t)
                    require(lo-1e-8 <= e, ("lower",name,N,U,V,t,lo,e))
                    if N == 2:
                        require(e <= hi+1e-8, ("upper",name,N,U,V,t,e,hi))
                    cases += 1
                    if U == 1 and t == -0.05 and N in (2,4):
                        print(f"  N={N} E/N={e:.10f} lower={lo:.10f} pair upper={hi:.10f}")
    print("electronic spectra checked:", cases)

    # Test the order-one-phonon variational subspace in the full model.
    # A finite cutoff gives an upper bound, not the full ground energy.
    J, U, V, t, om = 1., 1., .5, .025, 200.
    for name in ("ring6", "cube", "K44"):
        W, mats, z = build(name, 2, U, V)
        he = W-t*sum(mats)
        unit = sp.eye(he.shape[0], format="csr")
        link = sp.hstack([sqrt(J*om)*B for B in mats])
        exc = sp.kron(sp.eye(len(mats)), he+om*unit)
        H = sp.bmat([[he,link],[link.T,exc]],format="csr")
        lo, hi = bounds(z,J,U,V,t)
        eta = (2*z*J/om)*(max(U,V)+2*z*abs(t)-2*hi)
        e = energy(H)/2
        require(lo-1e-8 <= e <= hi+eta+1e-8, ("phonons",name,e,lo,hi+eta))
        print(f"{name} one-phonon E2/2={e:.9f} in [{lo:.9f},{hi+eta:.9f}]")
    print("Square lattice example at z=4, J=1, U=2, V=0.5")
    for t in (.05,.025,.0125):
        lo,hi = bounds(4,1,2,.5,t)
        eta = 8/1000*(2+8*t-2*hi)
        print(f"t={t} lower={lo:.10f} pair upper={hi:.10f} width={hi-lo:.10g} "
              f"eta(1000)={eta:.9f} binding >= {2*(-4-4*abs(t)-hi-eta):.8f}")
    square_packing()
    print("All checks passed.")


if __name__ == "__main__":
    numerical()
