"""Block-exact QP see-saw minimising the Euclidean distance ||p - P_exp||_2 between a triangle-local p and the
experimental distribution of PRL 136, 180202 (their neural network reports 0.0230 +- 0.0027).
Note: party labels/orders matter here (unlike s111 and Delta). P_exp[a,b,c] from prl_data.N.
  python dist_saw.py start out.npz cycles
"""
import sys
import time

import cvxpy as cp
import numpy as np
from scipy import sparse

import seesaw as S
from prl_data import N

PEXP = (N / N.sum()).reshape(64)


def dstep(free, T):
    n = T["A"].shape[0]
    M = S.lin_map(free, T["A"], T["B"], T["C"])
    x = cp.Variable(n * n * 4)
    Rs = sparse.csr_matrix(sparse.kron(sparse.eye(n * n), np.ones((1, 4))))
    prob = cp.Problem(cp.Minimize(cp.sum_squares(M @ x - PEXP)), [x >= 0, Rs @ x == 1])
    prob.solve(solver=cp.CLARABEL)
    if x.value is None:
        return False
    X = np.clip(x.value.reshape(n, n, 4), 0, None)
    T[free] = X / X.sum(-1, keepdims=True)
    return True


def dist(T):
    return np.linalg.norm(S.dist(T["A"], T["B"], T["C"]) - PEXP)


def relabel(T, perm_out, perm_party=None):
    """apply an outcome relabelling (same for all parties) to a model"""
    return {k: T[k][..., perm_out] for k in "ABC"}


if __name__ == "__main__":
    T = S.load(sys.argv[1]); out = sys.argv[2]; cycles = int(sys.argv[3])
    # outcome labels are arbitrary in our models: pick the relabelling (same for all parties) closest to P_exp
    import itertools
    best = min(itertools.permutations(range(4)), key=lambda pm: dist(relabel(T, list(pm))))
    T = relabel(T, list(best))
    print(f"start distance {dist(T):.5f} (outcome relabelling {best})", flush=True)
    for c in range(cycles):
        for fr in "ABC":
            t = time.time(); dstep(fr, T)
            print(f" cyc {c} {fr} distance={dist(T):.6f} ({time.time()-t:.1f}s)", flush=True)
        np.savez(out, RA=T["A"], RB=T["B"], RC=T["C"])
