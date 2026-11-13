"""Check certified local distributions against every conjectured inequality in the authors' published tables
(github.com/tkrivachy/triangle-nonlocality-symmetric-subspace, data/ws_*.txt and delta_ws_*.txt):
   f_w(p) = w s111 - (1-w) Delta_l(p)  <=  f_w(p_EJM) - delta_w,   p_EJM: s111 = 25/64, Delta = 0.
Only w with delta_w > 1e-4 are counted (the w = 0 row is a trivial artefact).
  python table_check.py p1.json [p2.json ...]
"""
import json
import sys
from fractions import Fraction as F

import numpy as np

from verify import stats

S111_EJM = F(25, 64)
tables = {}
for l, tag in ((1, "l1_fine"), (2, "l2_fine"), (2, "l2_coarse")):
    w = np.loadtxt(f"authors_data/ws_{tag}.txt"); d = np.loadtxt(f"authors_data/delta_ws_{tag}.txt")
    tables[tag] = (l, [(float(a), float(b)) for a, b in zip(w, d) if b > 1e-4])
for path in sys.argv[1:]:
    p = {tuple(int(ch) for ch in k): F(v) for k, v in json.load(open(path)).items()}
    s, D1, D2 = stats(p)
    print(f"{path}: s111={float(s['111']):.6f} D1={float(D1):.3e} D2={float(D2):.3e}")
    for tag, (l, rows) in tables.items():
        D = D1 if l == 1 else D2
        viol = []
        for w, dw in rows:
            lhs = w * float(s["111"]) - (1 - w) * float(D)
            rhs = w * float(S111_EJM) - dw
            if lhs > rhs:
                viol.append((w, lhs - rhs))
        print(f"   {tag}: violates {len(viol)} of {len(rows)} conjectured inequalities"
              + (f"; w range {min(v[0] for v in viol):.4f}-{max(v[0] for v in viol):.4f}, "
                 f"largest margin {max(v[1] for v in viol):.4f}" if viol else ""))
