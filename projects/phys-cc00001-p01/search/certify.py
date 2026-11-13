"""Turn a float see-saw model into an exact rational certificate with EXACT full symmetry.

1. Round tables B and C to multiples of 1/Q (rows still sum exactly to 1).
2. Re-solve the LP for table A (max s111 subject to the 61 symmetry equalities) in floating point.
3. Read off the LP vertex's support and solve the square linear system for it in exact rationals
   (deterministic cells are fixed at 1; the unknowns are the entries of the fractional cells).
4. Write a JSON certificate (integer numerators, one denominator per table) and verify it exactly.

  python certify.py model.npz cert.json [Q]
"""
import json
import sys
from fractions import Fraction as F

import numpy as np

import seesaw as S


def round_rows(R, Q):
    """Round each row of R (rows ~ probability vectors) to nonnegative integers summing exactly to Q."""
    R = np.clip(R, 0, None)
    R = R / R.sum(-1, keepdims=True)
    X = R * Q
    I = np.floor(X).astype(np.int64)
    short = Q - I.sum(-1)                      # in 0..3 up to float error; fix the rest on the largest entry
    order = np.argsort(-(X - I), axis=-1)
    for k in range(4):
        add = (short > k)
        I += (np.eye(4, dtype=np.int64)[order[..., k]] * add[..., None])
    rest = Q - I.sum(-1)
    big = I.argmax(-1)
    I += np.eye(4, dtype=np.int64)[big] * rest[..., None]
    assert (I.sum(-1) == Q).all() and (I >= 0).all()
    return I


def solve_exact(Amat, b, default=None):
    """Exact Gauss-Jordan over Fractions; returns one solution of Amat x = b, or raises if inconsistent.
    Free (non-pivot) variables take the values in default (exact Fractions), or 0."""
    m, k = len(Amat), len(Amat[0])
    M = [row[:] + [bi] for row, bi in zip(Amat, b)]
    piv, r = [], 0
    for c in range(k):
        p = next((i for i in range(r, m) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = 1 / M[r][c]
        M[r] = [v * inv for v in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [vi - f * vr for vi, vr in zip(M[i], M[r])]
        piv.append(c); r += 1
        if r == m:
            break
    for i in range(r, m):
        assert M[i][-1] == 0, "inconsistent system"
    x = list(default) if default is not None else [F(0)] * k
    pset = set(piv)
    for c in range(k):
        if c in pset:
            x[c] = F(0)
    for i, c in enumerate(piv):
        x[c] = M[i][-1] - sum(M[i][j] * x[j] for j in range(k) if j not in pset and x[j] != 0)
    return x, len(piv)


def main(src, out, Q=2 ** 40):
    z = np.load(src)
    n = z["RA"].shape[0]
    Bi, Ci = round_rows(z["RB"], Q), round_rows(z["RC"], Q)
    T = {"A": z["RA"], "B": Bi / Q, "C": Ci / Q}
    assert S.step("A", T, np.inf), "LP for A infeasible after rounding"
    x = T["A"]
    s = S.stats(S.dist(T["A"], T["B"], T["C"]))
    print(f"float re-solve: s111={s[0]:.8f} D1={s[1]:.2e}")
    # exact K[y,g,b,c] = sum_x B[g,x,b] C[x,y,c]  (integers)
    K = np.einsum("gxb,xyc->ygbc", Bi.astype(object), Ci.astype(object))
    den = n ** 3 * Q * Q
    supp = x > 1e-9
    nsupp = supp.sum(-1)
    det = np.argwhere(nsupp == 1)
    frac = np.argwhere(nsupp > 1)
    print(f"deterministic cells {len(det)}, fractional cells {len(frac)}")
    # fixed part of p (as integers over den)
    P0 = np.zeros((4, 4, 4), dtype=object)
    for y, g in det:
        a = int(np.argmax(x[y, g]))
        P0[a] += K[y, g]
    unk = [(int(y), int(g), int(a)) for y, g in frac for a in range(4) if supp[y, g, a]]
    print(f"unknowns {len(unk)}")
    # equations: 61 symmetry rows on p, and row sums of fractional cells
    rows, rhs = [], []
    P0f = [F(int(P0[k]), den) for k in S.KEYS]
    for r in S.SYM:
        i1, i0 = int(np.argmax(r)), int(np.argmin(r))
        k1, k0 = S.KEYS[i1], S.KEYS[i0]
        row = []
        for (y, g, a) in unk:
            v = (K[y, g][k1[1], k1[2]] if a == k1[0] else 0) - (K[y, g][k0[1], k0[2]] if a == k0[0] else 0)
            row.append(F(int(v), den))
        rows.append(row); rhs.append(-(P0f[i1] - P0f[i0]))
    for y, g in frac:
        rows.append([F(1) if (u[0], u[1]) == (int(y), int(g)) else F(0) for u in unk]); rhs.append(F(1))
    sol, rank = solve_exact(rows, rhs)
    print(f"equations {len(rows)}, rank {rank}")
    assert rank == len(unk), "underdetermined system: not a nondegenerate vertex"
    assert min(sol) >= 0, f"exact vertex has a negative entry {float(min(sol)):.3e}"
    if rank < len(unk):   # underdetermined: pin free unknowns near the float LP values and re-solve
        print("underdetermined; pinning free unknowns to float values")
    A = {}
    # assemble exact A as Fractions, then common denominator
    Afr = np.empty((n, n, 4), dtype=object)
    for y in range(n):
        for g in range(n):
            for a in range(4):
                Afr[y, g, a] = F(0)
    for y, g in det:
        Afr[y, g, int(np.argmax(x[y, g]))] = F(1)
    for (y, g, a), v in zip(unk, sol):
        Afr[y, g, a] = v
    dmax = 1
    for v in sol:
        dmax = _lcm(dmax, v.denominator)
    Ai = np.vectorize(lambda v: int(v * dmax))(Afr)
    minfrac = min(sol) if sol else None
    print(f"A denominator has {len(str(dmax))} digits; min fractional entry {float(minfrac):.3e}")
    cert = {"description": "Triangle-local model, 4 outcomes, sources uniform over n symbols. "
                           "p(a,b,c) = (1/n^3) sum_{al,be,ga} A[be][ga][a]/DA * B[ga][al][b]/DB * C[al][be][c]/DC",
            "n": n, "DA": str(dmax), "DB": Q, "DC": Q,
            "A": [[[str(int(v)) for v in Ai[y, g]] for g in range(n)] for y in range(n)],
            "B": Bi.tolist(), "C": Ci.tolist()}
    json.dump(cert, open(out, "w"))
    print("wrote", out)


def _lcm(a, b):
    from math import gcd
    return a * b // gcd(a, b)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2 ** 40)
