"""Block-exact QP see-saw for the square-penalty objectives: maximise  s111(p) - lam * Delta2(p).
Eq.(10) of arXiv:2405.08939 is lam = 5.211 (bound 0.316); PRL 136,180202 Eq.(14) is lam = 0.9078/0.0922 = 9.846
(bound 0.0264/0.0922 = 0.28633; experiment ~0.0304/0.0922 = 0.3297).
  python qpsaw.py start out.npz cycles lam
"""
import sys
import time

import cvxpy as cp
import numpy as np

import seesaw as S


def qstep(free, T, lam):
    n = T["A"].shape[0]
    M = S.lin_map(free, T["A"], T["B"], T["C"])
    x = cp.Variable(n * n * 4)
    p = M @ x
    obj = cp.Maximize(S.E111 @ p - lam * cp.sum_squares(S.DEV @ p))
    R = np.kron(np.eye(n * n), np.ones((1, 4)))
    from scipy import sparse
    Rs = sparse.csr_matrix(sparse.kron(sparse.eye(n * n), np.ones((1, 4))))
    prob = cp.Problem(obj, [x >= 0, Rs @ x == 1])
    prob.solve(solver=cp.CLARABEL)
    if x.value is None:
        return False
    X = np.clip(x.value.reshape(n, n, 4), 0, None)
    T[free] = X / X.sum(-1, keepdims=True)
    return True


if __name__ == "__main__":
    T = S.load(sys.argv[1]); out = sys.argv[2]; cycles = int(sys.argv[3]); lam = float(sys.argv[4])
    s = S.stats(S.dist(T["A"], T["B"], T["C"]))
    print(f"start s111={s[0]:.7f} D2={s[2]:.2e} f={s[0]-lam*s[2]:.7f}", flush=True)
    for cyc in range(cycles):
        for fr in "ABC":
            t = time.time(); ok = qstep(fr, T, lam)
            s = S.stats(S.dist(T["A"], T["B"], T["C"]))
            print(f" cyc {cyc} {fr} ok={ok} s111={s[0]:.7f} D1={s[1]:.2e} D2={s[2]:.2e} f={s[0]-lam*s[2]:.7f} "
                  f"({time.time()-t:.1f}s)", flush=True)
        np.savez(out, RA=T["A"], RB=T["B"], RC=T["C"])
