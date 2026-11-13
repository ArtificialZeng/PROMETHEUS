"""Exact rational certificate (no symmetry required): round each table to multiples of 1/Q with exact row sums.
For the penalised inequalities (Eq. 10, PRL Eq. 14) the value moves by ~1/Q, far below the margins.
  python certify_plain.py model.npz cert.json [Q]
"""
import json
import sys

import numpy as np

from certify import round_rows

z = np.load(sys.argv[1]); Q = int(sys.argv[3]) if len(sys.argv) > 3 else 2 ** 20
n = z["RA"].shape[0]
T = {k: round_rows(z["R" + k], Q) for k in "ABC"}
cert = {"description": "Triangle-local model with 4 outcomes; each source uniform over n symbols. "
                       "p(a,b,c) = (1/n^3) sum_{al,be,ga} (A[be][ga][a]/DA) (B[ga][al][b]/DB) (C[al][be][c]/DC).",
        "n": n, "DA": str(Q), "DB": str(Q), "DC": str(Q)}
for k in "ABC":
    cert[k] = [[[str(int(v)) for v in T[k][i, j]] for j in range(n)] for i in range(n)]
json.dump(cert, open(sys.argv[2], "w"))
print("wrote", sys.argv[2])
