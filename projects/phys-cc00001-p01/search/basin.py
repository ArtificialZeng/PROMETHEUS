"""Basin hopping around block-exact QP see-saw: perturb a random block of cells in one table, re-optimise a few
cycles, keep the result if the objective s111 - lam*Delta2 improved.  python basin.py start out.npz trials lam seed"""
import sys
import time

import numpy as np

import qpsaw
import seesaw as S

Z = S.load(sys.argv[1]); out = sys.argv[2]; trials = int(sys.argv[3]); lam = float(sys.argv[4])
rng = np.random.default_rng(int(sys.argv[5]))
f = lambda T: (lambda s: s[0] - lam * s[2])(S.stats(S.dist(T["A"], T["B"], T["C"])))
best = {k: v.copy() for k, v in Z.items()}; fb = f(best)
print(f"start f={fb:.7f}", flush=True)
for t in range(trials):
    T = {k: v.copy() for k, v in best.items()}
    n = T["A"].shape[0]
    who = rng.choice(list("ABC"))
    frac = rng.choice([0.02, 0.05, 0.1])
    if rng.random() < 0.5:   # random scattered cells
        mask = rng.random((n, n)) < frac
    else:                    # a rectangle of source values
        h = int(n * np.sqrt(frac)) + 1; i0, j0 = rng.integers(0, n - h, 2)
        mask = np.zeros((n, n), bool); mask[i0:i0 + h, j0:j0 + h] = True
    T[who][mask] = np.eye(4)[rng.integers(0, 4, mask.sum())]
    t0 = time.time()
    for c in range(3):
        for fr in "ABC":
            qpsaw.qstep(fr, T, lam)
    ft = f(T)
    acc = ft > fb + 1e-9
    if acc:
        best, fb = T, ft
        np.savez(out, RA=best["A"], RB=best["B"], RC=best["C"])
    print(f" trial {t} {who} frac={frac} -> f={ft:.7f} best={fb:.7f} {'ACCEPT' if acc else ''} ({time.time()-t0:.0f}s)",
          flush=True)
