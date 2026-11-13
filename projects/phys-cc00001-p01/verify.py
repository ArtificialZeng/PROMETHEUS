"""Independent exact verifier for triangle-network local models (arXiv:2405.08939 notation).

A model is three response tables with integer entries over a common denominator Q:
  A[b, g, a]  (Alice sees sources beta, gamma), B[g, al, b], C[al, be, c]
each source takes n values with probability 1/n. p(a,b,c) = sum A B C / (n^3 Q^3).
Validity: entries >= 0, every row sums to Q. Then p is triangle-local by construction.
"""
import itertools
import sys
from fractions import Fraction as F

import numpy as np

KEYS = list(itertools.product(range(4), repeat=3))
CLS = {"111": [k for k in KEYS if len(set(k)) == 1], "112": [k for k in KEYS if len(set(k)) == 2],
       "123": [k for k in KEYS if len(set(k)) == 3]}


def distribution(A, B, C, Q):
    """Exact p as a dict of Fractions. A, B, C are int64 arrays [src1, src2, outcome]."""
    n = A.shape[0]
    for T in (A, B, C):
        assert T.shape == (n, n, 4) and T.dtype.kind == "i"
        assert (T >= 0).all(), "negative probability"
        assert (T.sum(-1) == Q).all(), "row does not sum to 1"
    # p[a,b,c] = sum_{al,be,ga} A[be,ga,a] B[ga,al,b] C[al,be,c]; python ints to avoid overflow
    AB = np.einsum("yga,gxb->xyab", A.astype(object), B.astype(object))   # x=alpha, y=beta
    P = np.einsum("xyab,xyc->abc", AB, C.astype(object))
    den = n ** 3 * Q ** 3
    return {k: F(int(P[k]), den) for k in KEYS}


def stats(p):
    assert sum(p.values()) == 1
    s = {c: sum(p[k] for k in CLS[c]) for c in CLS}
    D1 = D2 = F(0)
    for c, ks in CLS.items():
        m = s[c] / len(ks)
        for k in ks:
            D1 += abs(p[k] - m)
            D2 += (p[k] - m) ** 2
    return s, D1, D2


def report(name, p):
    s, D1, D2 = stats(p)
    v9 = s["111"] - F("0.475") * D1
    v10 = s["111"] - F("5.211") * D2
    prl = F("0.0922") * s["111"] - F("0.9078") * D2
    print(f"{name}\n  s111={float(s['111']):.7f} s112={float(s['112']):.7f} s123={float(s['123']):.7f}"
          f"  D1={float(D1):.3e} D2={float(D2):.3e}  exactly symmetric: {D1 == 0}")
    print(f"  Eq.(9)  s111-0.475 D1 = {float(v9):.6f}  bound 0.289  violated: {v9 > F('0.289')}")
    print(f"  Eq.(10) s111-5.211 D2 = {float(v10):.6f}  bound 0.316  violated: {v10 > F('0.316')}")
    print(f"  PRL(14) .0922 s111-.9078 D2 = {float(prl):.7f}  bound 0.0264  violated: {prl > F('0.0264')}"
          f"  (experiment ~0.0304)")
    return s, D1, D2


if __name__ == "__main__":
    import json
    fl = json.load(open(sys.argv[1]))
    n = len(fl["Alice"])
    oh = lambda M: np.eye(4, dtype=np.int64)[np.array(M)]
    # authors' convention (their flag_plotter): Alice[beta][gamma], Bob[alpha][gamma] (transposed), Charlie[alpha][beta]
    report("authors' flags_high111.json", distribution(oh(fl["Alice"]), oh(np.array(fl["Bob"]).T), oh(fl["Charlie"]), 1))
    z = np.load(sys.argv[2])
    T = {k: np.rint(z[k] * 1024).astype(np.int64) for k in ("RA", "RB", "RC")}
    report("LP see-saw model rounded to 1/1024", distribution(T["RA"], T["RB"], T["RC"], 1024))
