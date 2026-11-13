"""Stand-alone: PRL 136, 180202 experimental counts -> s111, Delta, Eq. (14) left-hand side and its Poisson sigma,
and the significance against a given local value.   python prl_counts_check.py [local_value ...]"""
import itertools
import sys

import numpy as np

from prl_data import N

KEYS = list(itertools.product(range(4), repeat=3))


def lhs(P):
    s111 = sum(P[k, k, k] for k in range(4))
    D = 0.0
    for size in (1, 2, 3):
        v = np.array([P[k] for k in KEYS if len(set(k)) == size])
        D += ((v - v.mean()) ** 2).sum()
    return s111, D, 0.0922 * s111 - 0.9078 * D


s, D, L = lhs(N / N.sum())
rng = np.random.default_rng(1)
draws = [lhs((lambda X: X / X.sum())(rng.poisson(N)))[2] for _ in range(20000)]
sig = float(np.std(draws))
print(f"events {N.sum()}  s111 = {s:.5f}  Delta = {D:.3e}  LHS of Eq.(14) = {L:.5f} +- {sig:.5f} (Poisson)")
for v in [0.0264] + [float(x) for x in sys.argv[1:]]:
    print(f"  vs {v:.5f}: margin {L - v:.5f} = {(L - v) / sig:.1f} sigma")
