"""Stand-alone exact check of a triangle-local certificate (JSON from certify2.py). Needs only numpy.

Checks: every entry >= 0, every row of every table sums exactly to its denominator, then computes p exactly
in rational arithmetic and reports s111, the symmetry penalties and the three inequalities.
  python verify_cert.py cert.json
"""
import json
import sys
from fractions import Fraction as F

import numpy as np

from verify import report

c = json.load(open(sys.argv[1]))
n = c["n"]
T = {}
for k in "ABC":
    M = np.array([[[int(v) for v in cell] for cell in row] for row in c[k]], dtype=object)
    d = int(c["D" + k])
    assert M.shape == (n, n, 4)
    assert all(v >= 0 for v in M.flat), f"table {k} has a negative entry"
    assert all(sum(M[i, j]) == d for i in range(n) for j in range(n)), f"a row of {k} does not sum to 1"
    T[k] = (M, d)
(A, DA), (B, DB), (C, DC) = T["A"], T["B"], T["C"]
K = np.einsum("gxb,xyc->ygbc", B, C)            # sum over alpha
P = np.einsum("yga,ygbc->abc", A, K)            # sum over beta, gamma
den = n ** 3 * DA * DB * DC
p = {(a, b, cc): F(int(P[a, b, cc]), den) for a in range(4) for b in range(4) for cc in range(4)}
print("all entries nonnegative, all rows sum to 1: the model is a valid triangle-local model")
s, D1, D2 = report(sys.argv[1], p)
print("exact values: s111 =", s["111"].limit_denominator(10 ** 12), " (float", float(s["111"]), ")")
if len(sys.argv) > 2:   # save the exact distribution for later checks
    json.dump({"%d%d%d" % k: f"{v.numerator}/{v.denominator}" for k, v in p.items()}, open(sys.argv[2], "w"))
    print("exact p written to", sys.argv[2])
