"""Exact rational certificate with EXACT full symmetry from a float see-saw model.

Why three stages: the B-C marginal of p does not depend on Alice's table, so before Alice's LP can hit the
symmetric subspace exactly, B and C must give an exactly symmetric B-C marginal.
  1. C <- C rounded to multiples of 1/Q.
  2. B <- B rounded, then an exact correction (moves of probability mass inside cells) that makes the B-C
     marginal exactly of symmetric form (all diagonal entries equal, all off-diagonal entries equal).
  3. A <- LP vertex (max s111 under the 61 symmetry equalities), re-solved exactly in rationals on its support.
  python certify2.py model.npz cert.json
"""
import json
import sys
from fractions import Fraction as F
from math import gcd

import numpy as np
from scipy.optimize import linprog

import seesaw as S
from certify import round_rows, solve_exact

Q = 2 ** 20


def lcm(a, b):
    return a * b // gcd(a, b)


def common(Tfr):
    """Fractions array -> (int numerators as object array, denominator)."""
    d = 1
    for v in Tfr.flat:
        d = lcm(d, v.denominator)
    return np.vectorize(lambda v: int(v * d), otypes=[object])(Tfr), d


def bc_rows():
    """14 functionals on the 4x4 B-C marginal that vanish iff it has symmetric form."""
    rows = []
    diag = [(k, k) for k in range(4)]
    off = [(b, c) for b in range(4) for c in range(4) if b != c]
    for grp in (diag, off):
        for (b, c) in grp[1:]:
            r = np.zeros((4, 4)); r[b, c] = 1; r[grp[0]] = -1; rows.append(r)
    return rows


def fix_C(Ci, n):
    """Exact moves inside cells of C (ints over Q) so that Charlie's marginal is exactly uniform.
    Returns Fractions array. The C marginal does not depend on A or B, so this must hold before anything else."""
    Cfr = np.vectorize(lambda v: F(int(v), Q), otypes=[object])(Ci)
    tot = n * n
    exc = [F(int(Ci[..., c].sum()), Q) - F(tot, 4) for c in range(4)]   # excess, in units of cells
    print("  C marginal excess (cells):", [float(e) for e in exc])
    for c_from in range(4):
        for c_to in range(4):
            while exc[c_from] > 0 and exc[c_to] < 0:
                amt = min(exc[c_from], -exc[c_to])
                # take it from the cell with the most mass on c_from
                idx = np.unravel_index(np.argmax(np.vectorize(float)(Cfr[..., c_from])), (n, n))
                amt = min(amt, Cfr[idx][c_from])
                Cfr[idx][c_from] -= amt; Cfr[idx][c_to] += amt
                exc[c_from] -= amt; exc[c_to] += amt
    assert all(e == 0 for e in exc)
    return Cfr


def fix_B(Bi, Ci, n):
    """Exact correction of B (ints over Q) so that the B-C marginal has symmetric form. Returns Fractions array."""
    Ci, DC = Ci
    Cs = Ci.sum(1)                              # Cs[alpha, c] = sum_beta C[alpha,beta,c]  (ints over DC)
    # marginal numerators: m[b,c] = sum_{g,x} B[g,x,b] Cs[x,c]   (denominator n^3 Q^2)
    m = np.einsum("gxb,xc->bc", Bi.astype(object), Cs.astype(object))
    R = bc_rows()
    den = F(1, n ** 3 * Q * DC)
    r = [sum(F(int(m[i, j])) * den * int(rr[i, j]) for i in range(4) for j in range(4)) for rr in R]
    print("  B-C marginal residual before fix:", max(abs(float(v)) for v in r))
    # candidate moves: (cell g,x) with majority outcome bs, move t (probability) from bs to b
    bs = Bi.argmax(-1)
    cand, vecs = [], []
    for x in range(n):
        for b_from in range(4):
            cells = np.argwhere(bs[:, x] == b_from)
            if len(cells) == 0:
                continue
            g = int(cells[np.argmax(Bi[cells[:, 0], x, b_from])][0])
            for b_to in range(4):
                if b_to == b_from:
                    continue
                eff = np.zeros((4, 4))
                eff[b_to] += np.array(Cs[x], dtype=float) / DC; eff[b_from] -= np.array(Cs[x], dtype=float) / DC
                vecs.append([float((eff * rr).sum()) / n ** 3 for rr in R])
                cand.append((g, x, b_from, b_to))
    D = np.array(vecs).T
    rf = -np.array([float(v) for v in r]); rho = np.abs(rf).max(); sig = np.abs(D).max()
    res = linprog(np.ones(len(cand)), A_eq=D / sig, b_eq=rf / rho, bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    sup = [j for j in np.argsort(-res.x) if res.x[j] > 1e-9]
    print(f"  LP support {len(sup)} moves")
    # exact solve on the support
    Mx = []
    for rr in R:
        row = []
        for j in sup:
            g, x, bf, bt = cand[j]
            row.append(F(int(sum(Cs[x][c] * int(rr[bt][c]) for c in range(4))) -
                         int(sum(Cs[x][c] * int(rr[bf][c]) for c in range(4))), n ** 3 * DC))
        Mx.append(row)
    t, rank = solve_exact(Mx, [-v for v in r])
    assert min(t) >= 0, "negative move"
    Bfr = np.vectorize(lambda v: F(int(v), Q), otypes=[object])(Bi)
    for j, tj in zip(sup, t):
        g, x, bf, bt = cand[j]
        Bfr[g, x, bt] += tj; Bfr[g, x, bf] -= tj
        assert Bfr[g, x, bf] >= 0
    print(f"  B fixed with {len(sup)} moves, max move {float(max(t)):.2e}, rank {rank}")
    return Bfr


def main(src, out):
    z = np.load(src)
    n = z["RA"].shape[0]
    Ci, DC = common(fix_C(round_rows(z["RC"], Q), n))
    Bfr = fix_B(round_rows(z["RB"], Q), (Ci, DC), n)
    Bi, DB = common(Bfr)
    # float LP for A with the exact B, C
    T = {"A": z["RA"].copy(), "B": np.array(Bfr, dtype=float), "C": np.array(Ci, dtype=float) / DC}
    M = S.lin_map("A", T["A"], T["B"], T["C"])
    from scipy import sparse
    A_eq = sparse.vstack([sparse.csr_matrix(S.SYM @ M * n ** 2), sparse.kron(sparse.eye(n * n), np.ones((1, 4)))]).tocsr()
    b_eq = np.concatenate([np.zeros(len(S.SYM)), np.ones(n * n)])
    res = linprog(-(S.E111 @ M), A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
    assert res.status == 0, res.message
    x = res.x.reshape(n, n, 4)
    print(f"  float A-LP: s111={-res.fun:.8f}")
    # exact K[y,g,b,c] = sum_x B[g,x,b] C[x,y,c]   (p has denominator n^3 DB DC when A is in probability units)
    K = np.einsum("gxb,xyc->ygbc", Bi, Ci)
    den = n ** 3 * DB * DC
    # (a) rationalise the float vertex on a 2^-48 grid, rows summing exactly to 1
    G = 2 ** 48
    xi = round_rows(np.where(x > 1e-12, x, 0.0), G)
    Afr = np.vectorize(lambda v: F(int(v), G), otypes=[object])(xi)
    def residual(Afr):
        P = np.einsum("yga,ygbc->abc", Afr, K)
        p = [P[k] / den for k in S.KEYS]
        out = []
        for r in S.SYM:
            i1, i0 = int(np.argmax(r)), int(np.argmin(r))
            out.append(p[i1] - p[i0])
        return out, p
    r, _ = residual(Afr)
    print(f"  residual after rationalising: {max(abs(float(v)) for v in r):.2e}")
    # (b) exact correction: move probability t >= 0 from the active outcome of deterministic cells to another outcome
    det = [(int(y), int(g)) for y, g in np.argwhere(xi.max(-1) == G)]
    cand, cols = [], []
    for (y, g) in det:
        a0 = int(np.argmax(xi[y, g]))
        Kf = np.array(K[y, g], dtype=float)
        for a in range(4):
            if a == a0:
                continue
            d = np.zeros((4, 4, 4)); d[a] += Kf; d[a0] -= Kf
            cols.append(S.SYM @ d.reshape(64)); cand.append((y, g, a0, a))
    V = np.array(cols).T
    rf = -np.array([float(v) for v in r])
    sig, rho = np.abs(V).max(), np.abs(rf).max()
    keep = np.abs(V).max(1) > 1e-9 * sig          # drop the A-independent rows (identically zero)
    res = linprog(np.ones(V.shape[1]), A_eq=V[keep] / sig, b_eq=rf[keep] / rho, bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    sup = [j for j in range(V.shape[1]) if res.x[j] > 1e-9]
    print(f"  correction LP: {keep.sum()} active constraints, support {len(sup)} moves")
    rows = []
    for i, rr in enumerate(S.SYM):
        i1, i0 = int(np.argmax(rr)), int(np.argmin(rr))
        k1, k0 = S.KEYS[i1], S.KEYS[i0]
        row = []
        for j in sup:
            y, g, a0, a = cand[j]
            v = 0
            for (aa, sgn) in ((a, 1), (a0, -1)):
                v += sgn * ((K[y, g][k1[1], k1[2]] if aa == k1[0] else 0) - (K[y, g][k0[1], k0[2]] if aa == k0[0] else 0))
            row.append(F(int(v), den))
        rows.append(row)
    t, rank = solve_exact(rows, [-v for v in r])
    print(f"  exact correction: rank {rank}, min t {float(min(t)):.2e}, max t {float(max(t)):.2e}")
    assert min(t) >= 0
    for j, tj in zip(sup, t):
        y, g, a0, a = cand[j]
        Afr[y, g, a] += tj; Afr[y, g, a0] -= tj
        assert Afr[y, g, a0] >= 0
    r2, p = residual(Afr)
    assert all(v == 0 for v in r2), "not exactly symmetric"
    print(f"  exactly symmetric; s111 = {float(sum(p[21 * k] for k in range(4))):.10f}")
    Ai, DA = common(Afr)
    cert = {"description": "Triangle-local model with 4 outcomes; each source uniform over n symbols. "
                           "p(a,b,c) = (1/n^3) sum_{al,be,ga} (A[be][ga][a]/DA) (B[ga][al][b]/DB) (C[al][be][c]/DC). "
                           "A: Alice's response to (beta,gamma); B: Bob's to (gamma,alpha); C: Charlie's to (alpha,beta).",
            "n": n, "DA": str(DA), "DB": str(DB), "DC": str(DC),
            "A": [[[str(v) for v in Ai[y, g]] for g in range(n)] for y in range(n)],
            "B": [[[str(v) for v in Bi[g, x]] for x in range(n)] for g in range(n)],
            "C": [[[str(int(v)) for v in Ci[x, y]] for y in range(n)] for x in range(n)]}
    json.dump(cert, open(out, "w"))
    print("wrote", out, f"(DA has {len(str(DA))} digits, DB {len(str(DB))})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
