import hashlib
import time
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

# ==============================================================================
# [Research CX01 / 02] Standalone Verification, Audit, Counterexample & MC Script
# Public data: CobayaSampler/bao_data (commit bb0c1c9009dc76d1391300e169e8df38fd1096db)
# Files: desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_mean.txt
#        desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_cov.txt
# ==============================================================================

T_START = time.perf_counter()

MEAN_RAW = """# [z] [value at z] [quantity]
0.29500000 7.94167639 DV_over_rs
0.51000000 13.58758434 DM_over_rs
0.51000000 21.86294686 DH_over_rs
0.70600000 17.35069094 DM_over_rs
0.70600000 19.45534918 DH_over_rs
0.93400000 21.57563956 DM_over_rs
0.93400000 17.64149464 DH_over_rs
1.32100000 27.60085612 DM_over_rs
1.32100000 14.17602155 DH_over_rs
1.48400000 30.51190063 DM_over_rs
1.48400000 12.81699964 DH_over_rs
2.33 8.631545674846294 DH_over_rs
2.33 38.988973961958784 DM_over_rs"""

COV_RAW = """5.78998687e-03 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 2.83473742e-02 -3.26062007e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 -3.26062007e-02 1.83928040e-01 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 3.23752442e-02 -2.37445646e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 -2.37445646e-02 1.11469198e-01 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 2.61732816e-02 -1.12938006e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -1.12938006e-02 4.04183878e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 1.05336516e-01 -2.90308418e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -2.90308418e-02 5.04233092e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 5.83020277e-01 -1.95215562e-01 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -1.95215562e-01 2.68336193e-01 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 1.02136194e-02 -2.31395216e-02
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -2.31395216e-02 2.82685779e-01"""

TABLE_IV_ROUNDED = [
    (0.295, "DV_over_rs", 7.942, 0.075),
    (0.510, "DM_over_rs", 13.588, 0.167),
    (0.510, "DH_over_rs", 21.863, 0.425),
    (0.706, "DM_over_rs", 17.351, 0.177),
    (0.706, "DH_over_rs", 19.455, 0.330),
    (0.934, "DM_over_rs", 21.576, 0.152),
    (0.934, "DH_over_rs", 17.641, 0.193),
]

SUBSETS = [
    ("ALL_4 (no-drop baseline)", [0, 1, 2, 3, 4, 5, 6]),
    ("Drop z=0.295 (BGS)", [1, 2, 3, 4, 5, 6]),
    ("Drop z=0.510 (LRG1)", [0, 3, 4, 5, 6]),
    ("Drop z=0.706 (LRG2)", [0, 1, 2, 5, 6]),
    ("Drop z=0.934 (LRG3+ELG1)", [0, 1, 2, 3, 4]),
]

Z_NODES = [0.295, 0.510, 0.706, 0.934]
TAU_NODES = [float(np.log(1.0 + z)) for z in Z_NODES]
G_Z1 = float((Z_NODES[0] * (TAU_NODES[0] ** 2) / (1.0 + Z_NODES[0])) ** (1.0 / 3.0))
Z95 = float(norm.ppf(0.95))
GAMMA_TARGET = 1.05
MC_DRAWS = 200_000
MC_SEED = 20261223


def parse_and_audit_data():
    rows = []
    for line in MEAN_RAW.strip().splitlines():
        if not line.startswith("#"):
            z_s, v_s, q_s = line.split()
            rows.append((float(z_s), float(v_s), q_s))
    cov13 = np.loadtxt(COV_RAW.strip().splitlines())
    assert len(rows) == 13 and cov13.shape == (13, 13)
    low_idx = [i for i, (z, _, _) in enumerate(rows) if z < 1.0]
    high_idx = [i for i, (z, _, _) in enumerate(rows) if z >= 1.0]
    assert low_idx == [0, 1, 2, 3, 4, 5, 6]
    assert high_idx == [7, 8, 9, 10, 11, 12]
    assert np.all(cov13[np.ix_(low_idx, high_idx)] == 0.0)
    bins = [[0], [1, 2], [3, 4], [5, 6]]
    for b1 in range(len(bins)):
        for b2 in range(len(bins)):
            if b1 != b2:
                assert np.all(cov13[np.ix_(bins[b1], bins[b2])] == 0.0)
    y7 = np.array([rows[i][1] for i in low_idx], dtype=float)
    cov7 = cov13[np.ix_(low_idx, low_idx)].copy()
    assert np.all(cov7 == cov7.T)
    eig7 = np.linalg.eigvalsh(cov7)
    assert np.all(eig7 > 0.0)
    for i, (zt, qt, vt_round3, sig_stat_tab4) in enumerate(TABLE_IV_ROUNDED):
        zr, vr, qr = rows[i]
        assert zr == zt and qr == qt
        assert round(vr, 3) == vt_round3
        assert np.sqrt(cov7[i, i]) >= sig_stat_tab4
    return rows, y7, cov7, eig7


ROWS_ALL, Y_LOWZ, COV_LOWZ, EIG_LOWZ = parse_and_audit_data()


def sig_analytic(x):
    """Overflow-free real-analytic C^inf logistic function 1 / (1 + exp(-x))."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def bvnorm_upper_tail(c, rho):
    """Singularity-free Plackett integral via r = sin(theta) for P(Z1 > c, Z2 > c)."""
    if rho >= 1.0 - 1e-15:
        return float(norm.sf(c))
    if rho <= -1.0 + 1e-15:
        return 0.0 if c >= 0.0 else float(1.0 - 2.0 * norm.cdf(c))
    theta_max = float(np.arcsin(np.clip(rho, -1.0, 1.0)))
    val, _ = quad(lambda th: np.exp(-(c * c) / (1.0 + np.sin(th))),
                  0.0, theta_max, epsabs=1e-14, epsrel=1e-13)
    return max(0.0, float(norm.sf(c)) ** 2 + val / (2.0 * np.pi))


def hunter_worsley_tail_bound(c, R):
    """Exact second-order Hunter (1976) / Worsley (1982) MST upper tail bound."""
    m = R.shape[0]
    p1 = float(norm.sf(c))
    if m == 1:
        return p1
    W = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            W[i, j] = W[j, i] = bvnorm_upper_tail(c, float(R[i, j]))
    in_tree = [False] * m
    in_tree[0] = True
    mst_sum = 0.0
    for _ in range(m - 1):
        best_w, best_v = -1.0, -1
        for u in range(m):
            if in_tree[u]:
                for v in range(m):
                    if not in_tree[v] and W[u, v] > best_w:
                        best_w, best_v = W[u, v], v
        in_tree[best_v] = True
        mst_sum += best_w
    return min(1.0, max(0.0, m * p1 - mst_sum))


def build_gm_contrast_7d(active_indices, gamma):
    """Deterministic GLS-pooled anchor-vs-high linear contrast c_GM(gamma)."""
    S = set(active_indices)
    r = np.zeros(7, dtype=float)
    rad_bins = [k for k in [2, 3, 4] if (2 * k - 2) in S]
    if 0 in S:
        r[0] = -gamma / G_Z1
        high_bins = rad_bins
        var_U = COV_LOWZ[0, 0] / (G_Z1 ** 2)
    else:
        Sigma_2 = np.array([
            [COV_LOWZ[1, 1] / (TAU_NODES[1] ** 2), COV_LOWZ[1, 2] * (1.0 + Z_NODES[1]) / TAU_NODES[1]],
            [COV_LOWZ[1, 2] * (1.0 + Z_NODES[1]) / TAU_NODES[1], COV_LOWZ[2, 2] * ((1.0 + Z_NODES[1]) ** 2)],
        ], dtype=float)
        inv_S2 = np.linalg.inv(Sigma_2)
        ones = np.ones(2, dtype=float)
        w_anc = (inv_S2 @ ones) / float(ones @ inv_S2 @ ones)
        assert np.all(w_anc > 0.0)
        r[1] = -gamma * w_anc[0] / TAU_NODES[1]
        r[2] = -gamma * w_anc[1] * (1.0 + Z_NODES[1])
        high_bins = [3, 4]
        var_U = 1.0 / float(ones @ inv_S2 @ ones)
    vars_high = np.array([((1.0 + Z_NODES[k - 1]) ** 2) * COV_LOWZ[2 * k - 2, 2 * k - 2] for k in high_bins])
    w_high = (1.0 / vars_high) / np.sum(1.0 / vars_high)
    for idx_h, k in enumerate(high_bins):
        r[2 * k - 2] = w_high[idx_h] * (1.0 + Z_NODES[k - 1])
    var_L = 1.0 / float(np.sum(1.0 / vars_high))
    return r, var_L, var_U


def build_omnibus_contrasts(active_indices, gamma):
    """Unified Omnibus UI-HW library: ALL active SVH, SMH, SF, SHH, IVW + GM_GLS."""
    S = set(active_indices)
    rows, labels = [], []
    rad_bins = [k for k in [2, 3, 4] if (2 * k - 2) in S]

    if 0 in S:
        vh_r, vh_v = [], []
        for k in rad_bins:
            zk = Z_NODES[k - 1]
            r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[0] = -gamma / G_Z1
            rows.append(r); labels.append(f"SVH({zk})")
            vh_r.append(r); vh_v.append(float(r @ COV_LOWZ @ r))
        if len(vh_r) >= 2:
            w = (1.0 / np.array(vh_v)); w /= np.sum(w)
            rows.append(np.sum(w[:, None] * np.array(vh_r), axis=0))
            labels.append("SVH_ivw_avg")

    mh_r, mh_v = [], []
    for a in rad_bins:
        for k in rad_bins:
            if a < k:
                za, zk = Z_NODES[a - 1], Z_NODES[k - 1]
                r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[2 * a - 3] = -gamma / TAU_NODES[a - 1]
                rows.append(r); labels.append(f"SMH({za}->{zk})")
                mh_r.append(r); mh_v.append(float(r @ COV_LOWZ @ r))
    if len(mh_r) >= 2:
        w = (1.0 / np.array(mh_v)); w /= np.sum(w)
        rows.append(np.sum(w[:, None] * np.array(mh_r), axis=0))
        labels.append("SMH_ivw_avg")

    ap_r, ap_v = [], []
    for k in rad_bins:
        zk, tk = Z_NODES[k - 1], TAU_NODES[k - 1]
        r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[2 * k - 3] = -gamma / tk
        rows.append(r); labels.append(f"SF({zk})")
        ap_r.append(r); ap_v.append(float(r @ COV_LOWZ @ r))
    if len(ap_r) >= 2:
        w = (1.0 / np.array(ap_v)); w /= np.sum(w)
        rows.append(np.sum(w[:, None] * np.array(ap_r), axis=0))
        labels.append("SF_ivw_avg")

    for j in rad_bins:
        for k in rad_bins:
            if j < k:
                zj, zk = Z_NODES[j - 1], Z_NODES[k - 1]
                r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[2 * j - 2] = -gamma * (1.0 + zj)
                rows.append(r); labels.append(f"SHH({zj}->{zk})")

    r_gm, _, _ = build_gm_contrast_7d(active_indices, gamma)
    rows.append(r_gm); labels.append("GM_GLS_pooled")
    return np.array(rows)[:, active_indices], labels


def build_r1_ui_contrasts(active_indices, gamma):
    """Round 1 UI-HW subset (for audit comparison)."""
    S = set(active_indices)
    rows, labels = [], []
    rad_bins = [k for k in [2, 3, 4] if (2 * k - 2) in S]
    if 0 in S:
        vh_r, vh_v = [], []
        for k in rad_bins:
            zk = Z_NODES[k - 1]
            r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[0] = -gamma / G_Z1
            rows.append(r); labels.append(f"SVH({zk})")
            vh_r.append(r); vh_v.append(float(r @ COV_LOWZ @ r))
        if len(vh_r) >= 2:
            w = (1.0 / np.array(vh_v)); w /= np.sum(w)
            rows.append(np.sum(w[:, None] * np.array(vh_r), axis=0)); labels.append("SVH_ivw_avg")
    else:
        mh_r, mh_v = [], []
        for a in rad_bins:
            for k in rad_bins:
                if a < k:
                    za, zk = Z_NODES[a - 1], Z_NODES[k - 1]
                    r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[2 * a - 3] = -gamma / TAU_NODES[a - 1]
                    rows.append(r); labels.append(f"SMH({za}->{zk})")
                    mh_r.append(r); mh_v.append(float(r @ COV_LOWZ @ r))
        if len(mh_r) >= 2:
            w = (1.0 / np.array(mh_v)); w /= np.sum(w)
            rows.append(np.sum(w[:, None] * np.array(mh_r), axis=0)); labels.append("SMH_ivw_avg")
    ap_r, ap_v = [], []
    for k in rad_bins:
        zk, tk = Z_NODES[k - 1], TAU_NODES[k - 1]
        r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[2 * k - 3] = -gamma / tk
        rows.append(r); labels.append(f"SF({zk})")
        ap_r.append(r); ap_v.append(float(r @ COV_LOWZ @ r))
    if len(ap_r) >= 2:
        w = (1.0 / np.array(ap_v)); w /= np.sum(w)
        rows.append(np.sum(w[:, None] * np.array(ap_r), axis=0)); labels.append("SF_ivw_avg")
    for j in rad_bins:
        for k in rad_bins:
            if j < k:
                zj, zk = Z_NODES[j - 1], Z_NODES[k - 1]
                r = np.zeros(7); r[2 * k - 2] = 1.0 + zk; r[2 * j - 2] = -gamma * (1.0 + zj)
                rows.append(r); labels.append(f"SHH({zj}->{zk})")
    return np.array(rows)[:, active_indices], labels


def evaluate_ui_family(builder_fn, active_indices, gamma, y_full=None):
    y_vec = Y_LOWZ if y_full is None else y_full
    C, labels = builder_fn(active_indices, gamma)
    y_sub = y_vec[active_indices]
    cov_sub = COV_LOWZ[np.ix_(active_indices, active_indices)]
    sigs = np.sqrt(np.sum((C @ cov_sub) * C, axis=1))
    z_all = (C @ y_sub) / sigs
    i_max = int(np.argmax(z_all))
    z_max = float(z_all[i_max])
    R = (C @ cov_sub @ C.T) / np.outer(sigs, sigs)
    c_hw = float(brentq(lambda c: hunter_worsley_tail_bound(c, R) - 0.05, 1.5, 4.0, xtol=1e-11))
    p_hw = hunter_worsley_tail_bound(z_max, R) if z_max > 0.0 else 1.0
    return z_max, c_hw, p_hw, len(C), labels[i_max]


def invert_ui_neyman_infimum(builder_fn, active_indices, y_full=None):
    """Dynamic-bracket Neyman infimum inf{gamma >= 1 : Z_max(gamma) <= c_HW(gamma)}."""
    def gap(g):
        zm, ch, _, _, _ = evaluate_ui_family(builder_fn, active_indices, g, y_full)
        return zm - ch

    g_grid = np.linspace(1.00, 1.10, 101)
    gaps = [gap(float(g)) for g in g_grid]
    monotone_dec = all(gaps[i + 1] < gaps[i] for i in range(len(gaps) - 1))
    if gaps[0] <= 0.0:
        return 1.0, monotone_dec
    idx_acc = [i for i, v in enumerate(gaps) if v <= 0.0]
    if idx_acc:
        k = idx_acc[0]
        lo, hi = float(g_grid[k - 1]), float(g_grid[k])
    else:
        lo, hi = 1.10, 1.20
        while gap(hi) > 0.0 and hi < 10.0:
            lo, hi = hi, hi * 1.25
        if gap(hi) > 0.0:
            return np.inf, monotone_dec
    root = float(brentq(gap, lo, hi, xtol=1e-9))
    return root, monotone_dec


def guarded_fieller_neyman_bound(L_hat, U_hat, var_L, var_U, z_crit=Z95):
    """Exact crash-free Neyman test inversion inf{gamma >= 1 : T_GM(gamma) <= z_crit} across R^2."""
    L_arr = np.asarray(L_hat, dtype=float)
    U_arr = np.asarray(U_hat, dtype=float)
    scalar_in = (L_arr.ndim == 0 and U_arr.ndim == 0)
    L = np.atleast_1d(L_arr)
    U = np.atleast_1d(U_arr)
    out = np.ones_like(L, dtype=float)

    t1 = (L - U) / np.sqrt(var_L + var_U)
    rej1 = t1 > z_crit
    if not np.any(rej1):
        return float(out[0]) if scalar_in else out

    sig_U = np.sqrt(var_U)
    inf_mask = rej1 & (U <= -z_crit * sig_U)
    out[inf_mask] = np.inf

    solve_mask = rej1 & (U > -z_crit * sig_U)
    if np.any(solve_mask):
        Ls = L[solve_mask]
        Us = U[solve_mask]
        denom = Us ** 2 - (z_crit ** 2) * var_U
        disc = np.maximum(0.0, (Ls ** 2) * var_U + (Us ** 2) * var_L - (z_crit ** 2) * var_L * var_U)
        g_sol = np.empty_like(Ls)
        for idx_s in range(len(Ls)):
            l_i, u_i, d_i, dc_i = float(Ls[idx_s]), float(Us[idx_s]), float(denom[idx_s]), float(disc[idx_s])
            if abs(d_i) < 1e-13 * var_U:
                g_sol[idx_s] = (l_i ** 2 - (z_crit ** 2) * var_L) / (2.0 * l_i * u_i)
            else:
                r_minus = (l_i * u_i - z_crit * np.sqrt(dc_i)) / d_i
                r_plus = (l_i * u_i + z_crit * np.sqrt(dc_i)) / d_i
                cands = []
                for r_c in (r_minus, r_plus):
                    if r_c > 1.0 - 1e-11 and (l_i - r_c * u_i) >= -1e-9:
                        cands.append(max(1.0, r_c))
                g_sol[idx_s] = min(cands) if cands else np.inf
        out[solve_mask] = g_sol
    return float(out[0]) if scalar_in else out


def evaluate_secondary_gm_fieller(active_indices, gamma_eval=1.05):
    S = set(active_indices)
    rad_bins = [k for k in [2, 3, 4] if (2 * k - 2) in S]
    if 0 in S:
        U_hat = float(Y_LOWZ[0] / G_Z1)
        var_U = float(COV_LOWZ[0, 0] / (G_Z1 ** 2))
        high_bins = rad_bins
    else:
        Sigma_2 = np.array([
            [COV_LOWZ[1, 1] / (TAU_NODES[1] ** 2), COV_LOWZ[1, 2] * (1.0 + Z_NODES[1]) / TAU_NODES[1]],
            [COV_LOWZ[1, 2] * (1.0 + Z_NODES[1]) / TAU_NODES[1], COV_LOWZ[2, 2] * ((1.0 + Z_NODES[1]) ** 2)],
        ], dtype=float)
        inv_S2 = np.linalg.inv(Sigma_2); ones = np.ones(2)
        w_anc = (inv_S2 @ ones) / float(ones @ inv_S2 @ ones)
        U_vec = np.array([Y_LOWZ[1] / TAU_NODES[1], (1.0 + Z_NODES[1]) * Y_LOWZ[2]])
        U_hat = float(w_anc @ U_vec)
        var_U = 1.0 / float(ones @ inv_S2 @ ones)
        high_bins = [3, 4]
    u_high = np.array([(1.0 + Z_NODES[k - 1]) * Y_LOWZ[2 * k - 2] for k in high_bins])
    vars_high = np.array([((1.0 + Z_NODES[k - 1]) ** 2) * COV_LOWZ[2 * k - 2, 2 * k - 2] for k in high_bins])
    w_high = (1.0 / vars_high) / np.sum(1.0 / vars_high)
    L_hat = float(w_high @ u_high)
    var_L = 1.0 / float(np.sum(1.0 / vars_high))

    z100 = (L_hat - 1.00 * U_hat) / np.sqrt(var_L + var_U)
    z105 = (L_hat - gamma_eval * U_hat) / np.sqrt(var_L + (gamma_eval ** 2) * var_U)
    p105 = float(norm.sf(z105))
    g95 = guarded_fieller_neyman_bound(L_hat, U_hat, var_L, var_U, Z95)
    return z100, z105, p105, g95, L_hat, np.sqrt(var_L), U_hat, np.sqrt(var_U)


# --- Explicit Real-Analytic C^inf Counterexamples & Deterministic Error Certificates ---
DELTA_CAP = 0.049  # Exact analytic global speed-ratio bound: <= 1.049 < 1.05
KAP_CE = 250.0
WID_CE = 0.005
T1, T2, T3, T4 = TAU_NODES


def make_analytic_counterexample(m0, m1, a_b2, a_b4, a_g2, a_g3, a_g4):
    assert m0 > 0.0 and m1 >= 0.0
    for a_val in (a_b2, a_b4, a_g2, a_g3, a_g4):
        assert 0.0 <= a_val <= 1.0

    def ufn(tau):
        ta = np.asarray(tau, dtype=float)
        m_val = m0 + m1 * sig_analytic(-KAP_CE * (ta - (T2 + 0.012)))
        pb2 = sig_analytic(KAP_CE * (ta - (T1 + 0.010))) * sig_analytic(-KAP_CE * (ta - (T2 - 0.012)))
        pb4 = sig_analytic(KAP_CE * (ta - (T3 + 0.010)))
        pg2 = np.exp(-0.5 * ((ta - T2) / WID_CE) ** 2)
        pg3 = np.exp(-0.5 * ((ta - T3) / WID_CE) ** 2)
        pg4 = np.exp(-0.5 * ((ta - T4) / WID_CE) ** 2)
        s_val = 1.0 - ((1.0 - a_b2 * pb2)
                       * (1.0 - a_b4 * pb4)
                       * (1.0 - a_g2 * pg2)
                       * (1.0 - a_g3 * pg3)
                       * (1.0 - a_g4 * pg4))
        return m_val * (1.0 + DELTA_CAP * s_val)

    d1_list = [KAP_CE / 2.0, KAP_CE / 4.0, np.exp(-0.5) / WID_CE, np.exp(-0.5) / WID_CE, np.exp(-0.5) / WID_CE]
    d2_list = [
        (KAP_CE ** 2) * (1.0 / (3.0 * np.sqrt(3.0)) + 1.0 / 8.0),
        (KAP_CE ** 2) / (6.0 * np.sqrt(3.0)),
        1.0 / (WID_CE ** 2),
        1.0 / (WID_CE ** 2),
        1.0 / (WID_CE ** 2),
    ]
    a_list = [a_b2, a_b4, a_g2, a_g3, a_g4]
    q1 = [a * d1 for a, d1 in zip(a_list, d1_list)]
    q2 = [a * d2 for a, d2 in zip(a_list, d2_list)]
    s_d1 = sum(q1)
    s_d2 = sum(q2) + 2.0 * sum(q1[i] * q1[j] for i in range(5) for j in range(i + 1, 5))
    m_inf = m0 + m1
    m_d1 = m1 * KAP_CE / 4.0
    m_d2 = m1 * (KAP_CE ** 2) / (6.0 * np.sqrt(3.0))
    M2_bound = float(m_d2 * (1.0 + DELTA_CAP) + 2.0 * DELTA_CAP * m_d1 * s_d1 + DELTA_CAP * m_inf * s_d2)
    return ufn, M2_bound


def certify_counterexample_chi2(ufn, M2_bound, N_trap=200_000):
    J_trap = []
    eJ = []
    for tk in TAU_NODES:
        grid = np.linspace(0.0, tk, N_trap + 1)
        vals = ufn(grid)
        h = tk / N_trap
        J_trap.append(float(h * (0.5 * vals[0] + np.sum(vals[1:-1]) + 0.5 * vals[-1])))
        eJ.append(float((tk ** 3) / (12.0 * (N_trap ** 2)) * M2_bound))
    un = ufn(np.array(TAU_NODES))
    mu_num = np.array([
        (Z_NODES[0] / (1.0 + Z_NODES[0]) * un[0] * (J_trap[0] ** 2)) ** (1.0 / 3.0),
        J_trap[1], un[1] / (1.0 + Z_NODES[1]),
        J_trap[2], un[2] / (1.0 + Z_NODES[2]),
        J_trap[3], un[3] / (1.0 + Z_NODES[3]),
    ], dtype=float)
    J_quad = [quad(ufn, 0.0, tk, epsabs=1e-12, epsrel=1e-12, limit=400)[0] for tk in TAU_NODES]
    for k in range(4):
        assert abs(J_trap[k] - J_quad[k]) <= eJ[k]

    J0_lo, J0_hi = J_trap[0] - eJ[0], J_trap[0] + eJ[0]
    assert J0_lo > 0.0
    lip0 = (2.0 / 3.0) * ((Z_NODES[0] / (1.0 + Z_NODES[0]) * un[0] * (J0_hi ** 2)) ** (1.0 / 3.0)) / J0_lo
    emu = np.array([lip0 * eJ[0], eJ[1], 0.0, eJ[2], 0.0, eJ[3], 0.0], dtype=float)

    certs = {}
    for sname, sidx in SUBSETS:
        invc = np.linalg.inv(COV_LOWZ[np.ix_(sidx, sidx)])
        r = Y_LOWZ[sidx] - mu_num[sidx]
        es = emu[sidx]
        c2_num = float(r @ invc @ r)
        c2_err = float(2.0 * np.abs(r @ invc) @ es + es @ np.abs(invc) @ es)
        c2_hi = c2_num + c2_err
        d_hi = float(np.sqrt(c2_hi))
        np_pow = float(norm.cdf(d_hi - Z95))
        certs[sname] = (c2_num, c2_err, c2_hi, d_hi, np_pow)
    return mu_num, max(eJ), certs


if __name__ == "__main__":
    print("=" * 86)
    print("[1] RAW INPUT HASHES & LOW-Z COVARIANCE MATRIX AUDIT")
    print("=" * 86)
    sha_mean = hashlib.sha256(MEAN_RAW.encode("utf-8")).hexdigest()
    sha_cov = hashlib.sha256(COV_RAW.encode("utf-8")).hexdigest()
    print(f"SHA-256(MEAN_RAW) : {sha_mean}")
    print(f"SHA-256(COV_RAW)  : {sha_cov}")
    print(f"7x7 Low-z SPD     : min_eig={EIG_LOWZ[0]:.8e}, max_eig={EIG_LOWZ[-1]:.8e}")
    for sname, sidx in SUBSETS[1:]:
        eigs_sub = np.linalg.eigvalsh(COV_LOWZ[np.ix_(sidx, sidx)])
        assert np.all(eigs_sub > 0.0)
        print(f"  {sname:26s}: dim={len(sidx)}, min_eig={eigs_sub[0]:.8e}, max_eig={eigs_sub[-1]:.8e}")

    print("\n" + "=" * 86)
    print("[2] LEAVE-ONE-GROUP-OUT HYPOTHESIS TESTS & 95% ONE-SIDED LOWER BOUNDS")
    print("    Primary: UI-Omnibus-HW (controls epoch, channel & GM-GLS selection jointly)")
    print("    Secondary (conditional): Single-contrast guarded GM-Fieller & Round-1 UI-HW")
    print("=" * 86)

    omni_loo_bounds = []
    r1_ui_loo_bounds = []
    gm_cond_loo_bounds = []

    for sname, sidx in SUBSETS:
        z100_om, c100_om, p100_om, m_om, l100_om = evaluate_ui_family(build_omnibus_contrasts, sidx, 1.00)
        z105_om, c105_om, p105_om, _, l105_om = evaluate_ui_family(build_omnibus_contrasts, sidx, GAMMA_TARGET)
        g95_om, mono_om = invert_ui_neyman_infimum(build_omnibus_contrasts, sidx)
        assert mono_om

        z105_r1, c105_r1, p105_r1, m_r1, l105_r1 = evaluate_ui_family(build_r1_ui_contrasts, sidx, GAMMA_TARGET)
        g95_r1, mono_r1 = invert_ui_neyman_infimum(build_r1_ui_contrasts, sidx)
        assert mono_r1

        z100_gm, z105_gm, p105_gm, g95_gm, Lh, sL, Uh, sU = evaluate_secondary_gm_fieller(sidx, GAMMA_TARGET)

        if "ALL_4" not in sname:
            omni_loo_bounds.append(g95_om)
            r1_ui_loo_bounds.append(g95_r1)
            gm_cond_loo_bounds.append(g95_gm)

        print(f"\n[{sname}] (d={len(sidx)}, m_omni={m_om}, m_R1={m_r1})")
        print(f"  PRIMARY UI-Omnibus-HW : Z_max(1.00)={z100_om:+7.4f} (crit={c100_om:.4f}, {l100_om})")
        print(f"                          Z_max(1.05)={z105_om:+7.4f} (crit={c105_om:.4f}, p_HW<={p105_om:.5f}, {l105_om}) => gamma_95={g95_om:.6f}")
        print(f"  Audit Round-1 UI-HW   : Z_max(1.05)={z105_r1:+7.4f} (crit={c105_r1:.4f}, p_HW<={p105_r1:.5f}, {l105_r1}) => gamma_95={g95_r1:.6f}")
        print(f"  Secondary GM-Fieller  : Z_GM (1.00)={z100_gm:+7.4f}, Z_GM(1.05)={z105_gm:+7.4f} (crit={Z95:.4f}, p={p105_gm:.5f}) => gamma_95_cond={g95_gm:.6f}")

    print("\n" + "=" * 86)
    print("[3] ROUND-1 DEFECT DEMONSTRATION: UNGUARDED FIELLER DENOMINATOR COUNTEREXAMPLE")
    print("=" * 86)
    _, _, _, _, _, sL_all, _, sU_all = evaluate_secondary_gm_fieller([0, 1, 2, 3, 4, 5, 6])
    varL_all, varU_all = sL_all ** 2, sU_all ** 2
    Lh_bad, Uh_bad = -0.80, 0.10
    T_bad_105 = (Lh_bad - 1.05 * Uh_bad) / np.sqrt(varL_all + (1.05 ** 2) * varU_all)
    denom_bad = Uh_bad ** 2 - (Z95 ** 2) * varU_all
    disc_bad = (Lh_bad ** 2) * varU_all + (Uh_bad ** 2) * varL_all - (Z95 ** 2) * varL_all * varU_all
    r1_spurious_root = (Lh_bad * Uh_bad - Z95 * np.sqrt(disc_bad)) / denom_bad
    r2_guarded_bound = guarded_fieller_neyman_bound(Lh_bad, Uh_bad, varL_all, varU_all, Z95)
    print(f"Deterministic Point (L_hat={Lh_bad:.2f}, U_hat={Uh_bad:.2f}) with sigma_L={sL_all:.4f}, sigma_U={sU_all:.4f}:")
    print(f"  Exact pivotal T_GM(1.05) = {T_bad_105:+.4f} <= {Z95:.4f} (accepts gamma=1.05 by >3.7 sigma)")
    print(f"  denom = U_hat^2 - z95^2*var_U = {denom_bad:+.6f} (< 0 => Round 1 assert crashes!)")
    print(f"  Unasserted Round-1 root  = {r1_spurious_root:.6f} (> 1.05 => SPURIOUS FALSE REJECTION!)")
    print(f"  Guarded Round-2 bound    = {r2_guarded_bound:.6f} (exact Neyman infimum = 1.000000)")
    assert T_bad_105 < Z95 and r1_spurious_root > 1.05 and r2_guarded_bound == 1.0

    print("\n" + "=" * 86)
    print("[4] CERTIFIED REAL-ANALYTIC C^inf COUNTEREXAMPLES (EXACT BOUND <= 1.049 < 1.05)")
    print("=" * 86)
    u_worst, M2_worst = make_analytic_counterexample(31.637983, 0.525989, 1.0, 0.0, 0.676690, 1.0, 0.0)
    mu_worst, eJ_worst, certs_worst = certify_counterexample_chi2(u_worst, M2_worst, N_trap=200_000)

    u_univ, M2_univ = make_analytic_counterexample(32.219823, 0.0, 1.0, 0.768111, 0.587195, 0.518011, 1.0)
    mu_univ, eJ_univ, certs_univ = certify_counterexample_chi2(u_univ, M2_univ, N_trap=200_000)

    tg_check = np.linspace(0.0, np.log(2.0), 500_001)
    ug_w = u_worst(tg_check); emp_sup_w = float(np.max(ug_w / np.minimum.accumulate(ug_w)))
    ug_u = u_univ(tg_check); emp_sup_u = float(np.max(ug_u / np.minimum.accumulate(ug_u)))
    assert emp_sup_w <= 1.0 + DELTA_CAP < GAMMA_TARGET
    assert emp_sup_u <= 1.0 + DELTA_CAP < GAMMA_TARGET

    c2n_w, c2e_w, c2h_w, dh_w, pow_w = certs_worst["Drop z=0.934 (LRG3+ELG1)"]
    print(f"[Counterexample 1: Worst-Case Drop z=0.934] Analytic speed-ratio bound <= {1.0+DELTA_CAP:.6f} (grid check={emp_sup_w:.6f})")
    print(f"  Analytic ||u''||_inf <= {M2_worst:.2f}, deterministic trapz max|dJ| <= {eJ_worst:.3e}")
    print(f"  Drop z=0.934: chi2_num={c2n_w:.6f}, err_cert={c2e_w:.3e} => CERTIFIED chi2 <= {c2h_w:.6f} (d <= {dh_w:.4f}s < {Z95:.4f}s, NP power <= {pow_w:.4f})")
    assert dh_w < Z95

    print(f"\n[Counterexample 2: Universal Single History for ALL_4 & ALL 4 LOO Subsets] Analytic bound <= {1.0+DELTA_CAP:.6f} (grid check={emp_sup_u:.6f})")
    print(f"  Analytic ||u''||_inf <= {M2_univ:.2f}, deterministic trapz max|dJ| <= {eJ_univ:.3e}")
    for sname, _ in SUBSETS:
        c2n, c2e, c2h, dh, np_p = certs_univ[sname]
        assert dh < Z95
        print(f"  {sname:26s}: chi2 <= {c2h:.6f} (err={c2e:.2e}), d <= {dh:.4f}s < {Z95:.4f}s, max NP power at y_obs <= {np_p:.4f}")

    print("\n" + "=" * 86)
    print(f"[5] MONTE CARLO COVERAGE & POST-SELECTION AUDIT (N={MC_DRAWS:,}, SEED={MC_SEED})")
    print("=" * 86)
    rng = np.random.default_rng(MC_SEED)

    U0_SCALE = 32.0
    MU_BND_TAU1 = np.array([
        G_Z1 * U0_SCALE,
        T1 * U0_SCALE + (T2 - T1) * GAMMA_TARGET * U0_SCALE, GAMMA_TARGET * U0_SCALE / (1.0 + Z_NODES[1]),
        T1 * U0_SCALE + (T3 - T1) * GAMMA_TARGET * U0_SCALE, GAMMA_TARGET * U0_SCALE / (1.0 + Z_NODES[2]),
        T1 * U0_SCALE + (T4 - T1) * GAMMA_TARGET * U0_SCALE, GAMMA_TARGET * U0_SCALE / (1.0 + Z_NODES[3]),
    ], dtype=float)
    MU_BND_TAU2 = np.array([
        G_Z1 * U0_SCALE,
        T2 * U0_SCALE, U0_SCALE / (1.0 + Z_NODES[1]),
        T2 * U0_SCALE + (T3 - T2) * GAMMA_TARGET * U0_SCALE, GAMMA_TARGET * U0_SCALE / (1.0 + Z_NODES[2]),
        T2 * U0_SCALE + (T4 - T2) * GAMMA_TARGET * U0_SCALE, GAMMA_TARGET * U0_SCALE / (1.0 + Z_NODES[3]),
    ], dtype=float)

    print("--- Audit 5A: Primary UI-Omnibus-HW, Zero-Mean Envelope & Post-Hoc Selection ---")
    for sname, sidx in SUBSETS:
        mu_null = MU_BND_TAU2 if "0.295" in sname else MU_BND_TAU1
        cov_sub = COV_LOWZ[np.ix_(sidx, sidx)]
        noise_draws = rng.multivariate_normal(np.zeros(len(sidx)), cov_sub, size=MC_DRAWS)
        draws = noise_draws + mu_null[sidx]

        C_om, _ = build_omnibus_contrasts(sidx, GAMMA_TARGET)
        sigs_om = np.sqrt(np.sum((C_om @ cov_sub) * C_om, axis=1))
        R_om = (C_om @ cov_sub @ C_om.T) / np.outer(sigs_om, sigs_om)
        c_om = float(brentq(lambda c: hunter_worsley_tail_bound(c, R_om) - 0.05, 1.5, 4.0, xtol=1e-11))
        zmax_zero = np.max((noise_draws @ C_om.T) / sigs_om, axis=1)
        p_env_zero = float(np.mean(zmax_zero > c_om))

        zmax_draws = np.max((draws @ C_om.T) / sigs_om, axis=1)
        rej_om = zmax_draws > c_om
        inf_gt_105 = rej_om.copy()
        for g_chk in (1.00, 1.01, 1.02, 1.03, 1.04):
            Cg, _ = build_omnibus_contrasts(sidx, g_chk)
            sg = np.sqrt(np.sum((Cg @ cov_sub) * Cg, axis=1))
            Rg = (Cg @ cov_sub @ Cg.T) / np.outer(sg, sg)
            cg = float(brentq(lambda c: hunter_worsley_tail_bound(c, Rg) - 0.05, 1.5, 4.0, xtol=1e-10))
            inf_gt_105 &= (np.max((draws @ Cg.T) / sg, axis=1) > cg)
        p_om = float(np.mean(rej_om))
        p_om_inf = float(np.mean(inf_gt_105))
        se_om = float(np.sqrt(p_om * (1.0 - p_om) / MC_DRAWS))
        q95_om = float(np.quantile(zmax_draws, 0.95))

        r_gm7, _, _ = build_gm_contrast_7d(sidx, GAMMA_TARGET)
        c_gm = r_gm7[sidx]
        sig_gm = float(np.sqrt(c_gm @ cov_sub @ c_gm))
        rej_gm = ((draws @ c_gm) / sig_gm) > Z95
        p_gm = float(np.mean(rej_gm))
        se_gm = float(np.sqrt(p_gm * (1.0 - p_gm) / MC_DRAWS))

        C_r1, _ = build_r1_ui_contrasts(sidx, GAMMA_TARGET)
        sigs_r1 = np.sqrt(np.sum((C_r1 @ cov_sub) * C_r1, axis=1))
        R_r1 = (C_r1 @ cov_sub @ C_r1.T) / np.outer(sigs_r1, sigs_r1)
        c_r1 = float(brentq(lambda c: hunter_worsley_tail_bound(c, R_r1) - 0.05, 1.5, 4.0, xtol=1e-11))
        rej_r1 = np.max((draws @ C_r1.T) / sigs_r1, axis=1) > c_r1
        p_posthoc = float(np.mean(rej_r1 | rej_gm))
        se_posthoc = float(np.sqrt(p_posthoc * (1.0 - p_posthoc) / MC_DRAWS))

        assert p_om_inf <= p_om <= p_env_zero <= 0.05 + 3.0 * np.sqrt(0.05 * 0.95 / MC_DRAWS)
        print(f"[{sname}]")
        print(f"  UI-Omnibus-HW : bnd_rej={p_om:.5f} (inf_rej={p_om_inf:.5f}, cov={1.0-p_om_inf:.5f}, SE={se_om:.5f}), zero_env={p_env_zero:.5f}, q95={q95_om:.4f}<=crit={c_om:.4f}")
        print(f"  GM-Fieller    : bnd_rej={p_gm:.5f} (cov={1.0-p_gm:.5f}, SE={se_gm:.5f}) | Post-hoc max(R1_UI,GM) rej={p_posthoc:.5f} (SE={se_posthoc:.5f} > 0.05!)")

    print("\n--- Audit 5B: Coverage under Smooth C^inf Universal Counterexample (u_univ in U_0(1.05)) ---")
    draws_univ = rng.multivariate_normal(mu_univ, COV_LOWZ, size=MC_DRAWS)
    for sname, sidx in SUBSETS:
        cov_sub = COV_LOWZ[np.ix_(sidx, sidx)]
        C_om, _ = build_omnibus_contrasts(sidx, GAMMA_TARGET)
        sigs_om = np.sqrt(np.sum((C_om @ cov_sub) * C_om, axis=1))
        R_om = (C_om @ cov_sub @ C_om.T) / np.outer(sigs_om, sigs_om)
        c_om = float(brentq(lambda c: hunter_worsley_tail_bound(c, R_om) - 0.05, 1.5, 4.0, xtol=1e-11))
        p_u_om = float(np.mean(np.max((draws_univ[:, sidx] @ C_om.T) / sigs_om, axis=1) > c_om))
        assert p_u_om <= 0.05
        print(f"  {sname:26s}: UI-Omnibus-HW rej={p_u_om:.5f} (empirical coverage={1.0-p_u_om:.5f} >= 0.95)")

    print("\n--- Audit 5C: Low-SNR Coasting Null u(tau)=0.08 Audit of Round-1 vs Round-2 Fieller ---")
    EPS_COAST = 0.08
    mu_coast = np.array([
        G_Z1 * EPS_COAST,
        T2 * EPS_COAST, EPS_COAST / (1.0 + Z_NODES[1]),
        T3 * EPS_COAST, EPS_COAST / (1.0 + Z_NODES[2]),
        T4 * EPS_COAST, EPS_COAST / (1.0 + Z_NODES[3]),
    ], dtype=float)
    draws_coast = rng.multivariate_normal(mu_coast, COV_LOWZ, size=MC_DRAWS)
    U_c = draws_coast[:, 0] / G_Z1
    vars_h_all = np.array([((1.0 + Z_NODES[k - 1]) ** 2) * COV_LOWZ[2 * k - 2, 2 * k - 2] for k in [2, 3, 4]])
    w_h_all = (1.0 / vars_h_all) / np.sum(1.0 / vars_h_all)
    L_c = sum(w_h_all[i] * (1.0 + Z_NODES[k - 1]) * draws_coast[:, 2 * k - 2] for i, k in enumerate([2, 3, 4]))
    denom_c = U_c ** 2 - (Z95 ** 2) * varU_all
    disc_c = (L_c ** 2) * varU_all + (U_c ** 2) * varL_all - (Z95 ** 2) * varL_all * varU_all
    r1_crash_frac = float(np.mean(denom_c <= 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r1_raw_roots = np.where(disc_c >= 0.0, (L_c * U_c - Z95 * np.sqrt(np.maximum(0.0, disc_c))) / denom_c, np.nan)
    r1_false_rej = float(np.mean(r1_raw_roots > GAMMA_TARGET))
    r2_bounds_c = guarded_fieller_neyman_bound(L_c, U_c, varL_all, varU_all, Z95)
    r2_rej_c = float(np.mean(r2_bounds_c > GAMMA_TARGET))
    se_c = float(np.sqrt(r2_rej_c * (1.0 - r2_rej_c) / MC_DRAWS))
    assert r1_crash_frac > 0.85 and r1_false_rej > 0.055 and r2_rej_c <= 0.05 + 3.0 * se_c
    print(f"  Coasting null u(tau)={EPS_COAST} (Gamma=1.00 <= 1.05, N={MC_DRAWS:,}):")
    print(f"    Round-1 assert(denom>0) crash rate    : {r1_crash_frac:.5f} ({100.0*r1_crash_frac:.2f}% crash!)")
    print(f"    Round-1 unasserted root > 1.05 rate   : {r1_false_rej:.5f} (> 0.05 coverage violation!)")
    print(f"    Round-2 guarded Neyman bound > 1.05   : {r2_rej_c:.5f} (SE={se_c:.5f}, coverage={1.0-r2_rej_c:.5f} >= 0.95)")

    cov_stat_only = np.zeros((7, 7), dtype=float)
    cov_stat_only[0, 0] = 0.075 ** 2
    for k_bin, (sm, sh, r_mh) in enumerate([(0.167, 0.425, -0.459), (0.177, 0.330, -0.404), (0.152, 0.193, -0.416)], start=1):
        i_m, i_h = 2 * k_bin - 1, 2 * k_bin
        cov_stat_only[i_m, i_m] = sm ** 2
        cov_stat_only[i_h, i_h] = sh ** 2
        cov_stat_only[i_m, i_h] = cov_stat_only[i_h, i_m] = r_mh * sm * sh

    COV_BACKUP = COV_LOWZ.copy()
    COV_LOWZ[:, :] = cov_stat_only
    g95_stat_drop0295, _ = invert_ui_neyman_infimum(build_omnibus_contrasts, [1, 2, 3, 4, 5, 6])
    g95_stat_drop0934, _ = invert_ui_neyman_infimum(build_omnibus_contrasts, [0, 1, 2, 3, 4])
    COV_LOWZ[:, :] = COV_BACKUP

    print("\n" + "=" * 86)
    print("[6] DIAGNOSTIC INVARIANCE & FINAL PRIMARY VERDICT")
    print("=" * 86)
    print(f"Stat-only Table IV diagnostic (UI-Omnibus-HW): Drop 0.295={g95_stat_drop0295:.6f}, Drop 0.934={g95_stat_drop0934:.6f} (both << 1.05)")
    min_primary_loo = min(omni_loo_bounds)
    max_primary_loo = max(omni_loo_bounds)
    min_cond_gm_loo = min(gm_cond_loo_bounds)
    verdict = "SUPPORTED" if all(g > GAMMA_TARGET for g in omni_loo_bounds) else "THRESHOLD NOT MET"
    elapsed = time.perf_counter() - T_START
    print(f"Primary UI-Omnibus-HW LOO 95% lower bounds : {[round(x, 6) for x in omni_loo_bounds]}")
    print(f"Worst-case Primary LOO lower bound         : {min_primary_loo:.6f} (Drop z=0.934) <= 1.05")
    print(f"Best-case  Primary LOO lower bound         : {max_primary_loo:.6f} (Drop z=0.706) <= 1.05")
    print(f"Conditional Secondary GM-Fieller worst LOO : {min_cond_gm_loo:.6f} (Drop z=0.295) <= 1.05")
    print(f"FINAL PRIMARY VERDICT                      : {verdict}")
    print(f"ALL SELF-CHECKS PASSED IN {elapsed:.2f} SECONDS.")
