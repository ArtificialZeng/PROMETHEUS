"""Collect every number quoted in the note from the certified distributions and the PRL raw counts.
Writes paper/numbers.tex (LaTeX macros), paper/numbers.json and paper/fig_l2.pdf.
  python make_numbers.py   (expects runs/p_S.json: exactly symmetric model; runs/p_P.json: Eq. (14) model)
"""
import json
import os
from fractions import Fraction as F

import numpy as np

from prl_data import N
from verify import stats

os.makedirs("paper", exist_ok=True)
MODELS = {"S": "runs/p_S.json", "P": "runs/p_P.json", "R": "runs/p_R.json"}   # R: optimised for the w = 0.1843 table entry
DIST_BEST = "0.0259"   # best Euclidean distance to P_exp reached by dist_saw.py (runs/dist_*.log)
EJM = 25 / 64


def load(path):
    p = {tuple(int(ch) for ch in k): F(v) for k, v in json.load(open(path)).items()}
    s, D1, D2 = stats(p)
    return {"s111": float(s["111"]), "s112": float(s["112"]), "s123": float(s["123"]), "D1": float(D1), "D2": float(D2),
            "exact_sym": D1 == 0}


def table(tag):
    w = np.loadtxt(f"authors_data/ws_{tag}.txt"); d = np.loadtxt(f"authors_data/delta_ws_{tag}.txt")
    return [(float(a), float(b)) for a, b in zip(w, d) if b > 1e-4]


def fw(m, w, l):
    return w * m["s111"] - (1 - w) * (m["D1"] if l == 1 else m["D2"])


M = {k: load(v) for k, v in MODELS.items()}
prl = lambda m: 0.0922 * m["s111"] - 0.9078 * m["D2"]
out = {"models": M}
# published inequality tables
for tag, l in (("l1_fine", 1), ("l2_fine", 2), ("l2_coarse", 2)):
    rows = table(tag)
    viol = [(w, max(fw(m, w, l) - (w * EJM - dw) for m in M.values())) for w, dw in rows]
    out[tag] = {"n": len(rows), "violated": sum(v > 0 for _, v in viol), "rows": viol}
# experiment
P = N / N.sum()
pe = {(a, b, c): F(int(N[a, b, c]), int(N.sum())) for a in range(4) for b in range(4) for c in range(4)}
se, _, de = stats(pe)
exp = {"s111": float(se["111"]), "D2": float(de), "total": int(N.sum())}
exp["prl"] = 0.0922 * exp["s111"] - 0.9078 * exp["D2"]
rng = np.random.default_rng(1)
draws = []
for _ in range(20000):
    X = rng.poisson(N); q = X / X.sum()
    m = np.zeros(3)
    keys = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    vals = {k: q[k] for k in keys}
    cls = {1: [], 2: [], 3: []}
    for k in keys:
        cls[len(set(k))].append(vals[k])
    D2 = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in cls.values())
    draws.append(0.0922 * sum(vals[(k, k, k)] for k in range(4)) - 0.9078 * D2)
exp["sigma"] = float(np.std(draws))
best_local = max(prl(m) for m in M.values())
exp["sig_vs_bound"] = (exp["prl"] - 0.0264) / exp["sigma"]
exp["sig_vs_best"] = (exp["prl"] - best_local) / exp["sigma"]
out["experiment"] = exp
out["best_local_prl"] = best_local
json.dump(out, open("paper/numbers.json", "w"), indent=1)

f6 = lambda x: f"{x:.6f}"
mac = {
    "sSym": f"{M['S']['s111']:.5f}", "sSymTwo": f"{M['S']['s112']:.5f}", "sSymThree": f"{M['S']['s123']:.5f}",
    "nineSym": f"{M['S']['s111'] - 0.475 * M['S']['D1']:.5f}", "prlSym": f"{prl(M['S']):.5f}",
    "sP": f"{M['P']['s111']:.5f}", "sPTwo": f"{M['P']['s112']:.5f}", "sPThree": f"{M['P']['s123']:.5f}",
    "tenMargin": f"{M['P']['s111'] - 5.211 * M['P']['D2'] - 0.316:.4f}",
    "wmaxtwo": f"{max(w for w, v in out['l2_fine']['rows'] if v > 0):.3f}",
    "distBest": DIST_BEST, "DtwoP": f"{M['P']['D2'] * 1e4:.3f}", "DoneP": f"{M['P']['D1']:.4f}",
    "tenP": f"{M['P']['s111'] - 5.211 * M['P']['D2']:.5f}", "prlP": f"{prl(M['P']):.5f}", "nineP": f"{M['P']['s111'] - 0.475 * M['P']['D1']:.5f}",
    "tenSym": f"{M['S']['s111']:.5f}",
    "prlBest": f"{best_local:.5f}",
    "lonev": str(out["l1_fine"]["violated"]), "lonen": str(out["l1_fine"]["n"]),
    "ltwov": str(out["l2_fine"]["violated"]), "ltwon": str(out["l2_fine"]["n"]),
    "lcv": str(out["l2_coarse"]["violated"]), "lcn": str(out["l2_coarse"]["n"]),
    "expTotal": str(exp["total"]), "expS": f"{exp['s111']:.5f}", "expD": f"{exp['D2'] * 1e4:.3f}",
    "expPRL": f"{exp['prl']:.5f}", "expSigma": f"{exp['sigma']:.5f}",
    "sigBound": f"{exp['sig_vs_bound']:.1f}", "sigBest": f"{exp['sig_vs_best']:.1f}",
    "marginOld": f"{exp['prl'] - 0.0264:.4f}", "marginNew": f"{exp['prl'] - best_local:.4f}",
}
with open("paper/numbers.tex", "w") as fh:
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(json.dumps({k: mac[k] for k in mac}, indent=0))

# figure: l = 2 family, value of f_w - (f_w(EJM) - delta_w); > 0 means the conjectured inequality is violated
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = table("l2_fine")
ws = np.array([w for w, _ in rows]); dws = np.array([d for _, d in rows])
loc = np.array([max(fw(m, w, 2) for m in M.values()) - (w * EJM - d) for w, d in rows])
ex = np.array([w * exp["s111"] - (1 - w) * exp["D2"] - (w * EJM - d) for w, d in rows])
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.axhline(0, color="#888888", lw=0.8, ls="--")
ax.plot(ws, ex, "o-", color="#c55a11", lw=1.5, ms=4, label="experiment (Wang et al.)")
ax.plot(ws, loc, "s-", color="#1f4e79", lw=1.5, ms=4, label="best certified local model")
ax.set_xlabel("$w$"); ax.set_ylabel(r"$f_w(p)-f_w(p_{\rm EJM})+\delta_w$")
ax.legend(frameon=False, fontsize=7, loc="lower left")
ax.tick_params(labelsize=7); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("paper/fig_l2.pdf"); fig.savefig("paper/fig_l2.png", dpi=200)
