"""LP see-saw for triangle-local models with 4 outcomes (arXiv:2405.08939 setting).

Tables: RA[beta,gamma,a], RB[gamma,alpha,b], RC[alpha,beta,c]; each source uniform over n symbols.
With two tables fixed, p is linear in the third, so each step solves an LP exactly:
  maximise s111(p) - mu * Delta1(p)      (mu = inf: exact symmetry as equality constraints)
Cycling A -> B -> C never decreases the objective.

  python seesaw.py start.npz|flags.json|random:<n>:<seed> out.npz cycles mu
"""
import itertools
import json
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

KEYS = list(itertools.product(range(4), repeat=3))
CLS = [[i for i, k in enumerate(KEYS) if len(set(k)) == s] for s in (1, 2, 3)]
E111 = np.zeros(64)
E111[[21 * k for k in range(4)]] = 1.0
DEV = np.eye(64)   # DEV @ p = p(k) - mean of k's class
for X in CLS:
    for i in X:
        DEV[i, X] -= 1.0 / len(X)
SYM = []           # 61 rows: p(k) - p(k0) within each class
for X in CLS:
    for i in X[1:]:
        r = np.zeros(64); r[i] = 1; r[X[0]] = -1; SYM.append(r)
SYM = np.array(SYM)


def dist(RA, RB, RC):
    n = RA.shape[0]
    return np.einsum("yga,gxb,xyc->abc", RA, RB, RC, optimize=True).reshape(64) / n ** 3


def stats(p):
    d = DEV @ p
    return p @ E111, np.abs(d).sum(), (d ** 2).sum()


def lin_map(free, RA, RB, RC):
    """M (64 x n*n*4) with p = M @ vec(free table)."""
    n = RA.shape[0]
    if free == "A":     # x[y,g,a]; K[y,g,b,c] = sum_x RB[g,x,b] RC[x,y,c]
        K = np.einsum("gxb,xyc->ygbc", RB, RC, optimize=True)
        M = np.einsum("ygbc,ad->abcygd", K, np.eye(4))
    elif free == "B":   # x[g,x,b]; K[g,x,a,c] = sum_y RA[y,g,a] RC[x,y,c]
        K = np.einsum("yga,xyc->gxac", RA, RC, optimize=True)
        M = np.einsum("gxac,bd->abcgxd", K, np.eye(4))
    else:               # x[x,y,c]; K[x,y,a,b] = sum_g RA[y,g,a] RB[g,x,b]
        K = np.einsum("yga,gxb->xyab", RA, RB, optimize=True)
        M = np.einsum("xyab,cd->abcxyd", K, np.eye(4))
    return M.reshape(64, n * n * 4) / n ** 3


def step(free, T, mu):
    RA, RB, RC = T["A"], T["B"], T["C"]
    n = RA.shape[0]
    M = lin_map(free, RA, RB, RC)
    nv = n * n * 4
    rowsum = sparse.kron(sparse.eye(n * n), np.ones((1, 4)))
    if np.isinf(mu):
        A_eq = sparse.vstack([sparse.csr_matrix(SYM @ M * n ** 2), rowsum]).tocsr()   # rescaled rows
        b_eq = np.concatenate([np.zeros(len(SYM)), np.ones(n * n)])
        res = linprog(-(E111 @ M) * n ** 2, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
        x = res.x if res.status == 0 else None
        if x is None:   # float drift made the hard constraints infeasible: fall back to a stiff penalty
            return step(free, T, 200.0)
    else:
        DM = DEV @ M
        A_ub = sparse.vstack([sparse.hstack([sparse.csr_matrix(DM), -sparse.eye(64)]),
                              sparse.hstack([sparse.csr_matrix(-DM), -sparse.eye(64)])]).tocsr()
        A_eq = sparse.hstack([rowsum, sparse.csr_matrix((n * n, 64))]).tocsr()
        c = np.concatenate([-(E111 @ M), mu * np.ones(64)])
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(128), A_eq=A_eq, b_eq=np.ones(n * n),
                      bounds=[(0, 1)] * nv + [(0, None)] * 64, method="highs")
        x = res.x[:nv] if res.status == 0 else None
    if x is None:
        return False
    T[free] = np.clip(x.reshape(n, n, 4), 0, 1)
    T[free] /= T[free].sum(-1, keepdims=True)
    return True


def load(spec):
    if spec.startswith("random:"):
        _, n, seed = spec.split(":")
        rng = np.random.default_rng(int(seed)); n = int(n)
        return {k: np.eye(4)[rng.integers(0, 4, (n, n))] for k in "ABC"}
    if spec.endswith(".json"):
        fl = json.load(open(spec)); oh = lambda F: np.eye(4)[np.array(F)]
        return {"A": oh(fl["Alice"]), "B": oh(np.array(fl["Bob"]).T), "C": oh(fl["Charlie"])}
    z = np.load(spec)
    return {"A": z["RA"], "B": z["RB"], "C": z["RC"]}


if __name__ == "__main__":
    T = load(sys.argv[1]); out = sys.argv[2]; cycles = int(sys.argv[3]); mu = float(sys.argv[4])
    s = stats(dist(T["A"], T["B"], T["C"]))
    print(f"start s111={s[0]:.7f} D1={s[1]:.2e} D2={s[2]:.2e}", flush=True)
    best = -1
    for cyc in range(cycles):
        for fr in "ABC":
            t = time.time(); ok = step(fr, T, mu)
            s = stats(dist(T["A"], T["B"], T["C"]))
            print(f" cyc {cyc} {fr} ok={ok} s111={s[0]:.7f} D1={s[1]:.2e} D2={s[2]:.2e} "
                  f"f9={s[0]-0.475*s[1]:.6f} ({time.time()-t:.1f}s)", flush=True)
        np.savez(out, RA=T["A"], RB=T["B"], RC=T["C"])
