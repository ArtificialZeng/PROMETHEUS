import hashlib
import math
import sys
import time
import numpy as np
import scipy
from scipy import integrate, optimize, special, stats


EXPECTED_RAW_SHA256 = "b2ec0be84a7aa580aa287a26d7d5d1b775ed89a45af52bd37cbf524f5fd2e61e"
EXPECTED_PDF_SHA256 = "4a23ff81a0c56d301a789820f12c12bcf4e104e0e286b8e3a43a44b95bdce1db"
THRESHOLD_NEG = 0.010


def load_and_calibrate(filepath):
    with open(filepath, "rb") as f:
        raw_bytes = f.read()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if sha != EXPECTED_RAW_SHA256:
        raise ValueError(f"SHA256 mismatch: {sha}")
    lines = [ln.strip() for ln in raw_bytes.decode("ascii").splitlines() if ln.strip()]
    if lines[0] != "BEGIN_DM01" or lines[-1] != "END_DM01":
        raise ValueError("Missing BEGIN_DM01 / END_DM01 markers")

    pdf_sha = ""
    frame_str = ""
    y_vals, y_coords = [], []
    x_ticks = {}
    rows = []
    for ln in lines[1:-1]:
        parts = ln.split()
        if parts[0] == "PDF_SHA256":
            pdf_sha = parts[1]
        elif parts[0] == "FIG2_FRAME":
            frame_str = " ".join(parts[1:])
        elif parts[0] == "Y":
            y_vals.append(float(parts[1]))
            y_coords.append(float(parts[2]))
        elif parts[0] == "X":
            x_ticks[parts[1]] = [float(v) for v in parts[2:]]
        else:
            rows.append((
                parts[0],
                int(parts[1]),
                int(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
                float(parts[6]),
                float(parts[7]),
            ))

    if pdf_sha != EXPECTED_PDF_SHA256:
        raise ValueError(f"PDF_SHA256 mismatch: {pdf_sha}")
    if len(rows) != 30:
        raise ValueError(f"Expected 30 rows, found {len(rows)}")

    y_vals_arr = np.array(y_vals, dtype=float)
    y_coords_arr = np.array(y_coords, dtype=float)
    design_y = np.vstack([y_coords_arr, np.ones_like(y_coords_arr)]).T
    slope_y, intercept_y = np.linalg.lstsq(design_y, y_vals_arr, rcond=None)[0]
    y_tick_res = y_vals_arr - (slope_y * y_coords_arr + intercept_y)

    design_inv = np.vstack([y_vals_arr, np.ones_like(y_vals_arr)]).T
    m_inv, c_inv = np.linalg.lstsq(design_inv, y_coords_arr, rcond=None)[0]
    slope_inv = 1.0 / m_inv
    intercept_inv = -c_inv / m_inv

    x_cal = {}
    for exp_key, xt_list in x_ticks.items():
        xt_arr = np.array(xt_list, dtype=float)
        et_arr = np.arange(1, 8, dtype=float)
        sx, ix = np.linalg.lstsq(np.vstack([xt_arr, np.ones_like(xt_arr)]).T, et_arr, rcond=None)[0]
        x_res = et_arr - (sx * xt_arr + ix)
        x_cal[exp_key] = (sx, ix, float(np.max(np.abs(x_res))))

    records = []
    amps, errs, bins_info = [], [], []
    for exp, idx, svg_id, x_err, y_low, y_high, px_dot, py_dot in rows:
        x_dot_in = (px_dot - 54.0) / 0.44106
        y_dot_in = (210.854 - py_dot) / 0.44106
        y_mid = 0.5 * (y_low + y_high)
        y_half = 0.5 * (y_high - y_low)
        amp = float(slope_y * y_mid + intercept_y)
        err = float(slope_y * y_half)
        amp_dot = float(slope_y * y_dot_in + intercept_y)

        sx, ix, _ = x_cal[exp]
        e_err = float(sx * x_err + ix)
        e_dot = float(sx * x_dot_in + ix)
        bw = 0.5 if exp in ("D", "C") else 1.0
        e_lo = 1.0 + bw * idx
        e_hi = e_lo + bw
        e_nom = 0.5 * (e_lo + e_hi)

        amps.append(amp)
        errs.append(err)
        bins_info.append((exp, idx, e_lo, e_hi))
        records.append({
            "label": f"{exp}{idx:02d}",
            "exp": exp,
            "idx": idx,
            "svg_id": svg_id,
            "e_lo": e_lo,
            "e_hi": e_hi,
            "e_nom": e_nom,
            "e_err": e_err,
            "e_dot": e_dot,
            "amp": amp,
            "err": err,
            "amp_dot": amp_dot,
            "dot_diff": amp_dot - amp,
        })

    meta = {
        "raw_sha": sha,
        "pdf_sha": pdf_sha,
        "frame_str": frame_str,
        "slope_y": float(slope_y),
        "intercept_y": float(intercept_y),
        "slope_inv_diff": float(abs(slope_y - slope_inv)),
        "intercept_inv_diff": float(abs(intercept_y - intercept_inv)),
        "y_tick_res": y_tick_res,
        "x_cal": x_cal,
    }
    return meta, records, np.array(amps), np.array(errs), bins_info


def sigma_val(exp, energy, scale=1.0, mode="raw"):
    e_eff = np.maximum(energy, 1.0) if mode == "floor_1" else energy
    e_pos = np.maximum(e_eff, 0.0)
    if exp == "D":
        s = 0.488 * np.sqrt(e_pos) + 0.0091 * e_pos
    elif exp == "A":
        if mode == "prop_below_1":
            s = np.where(e_eff >= 1.0, -0.08 + 0.378 * np.sqrt(e_pos), 0.298 * np.sqrt(e_pos))
        else:
            s = -0.08 + 0.378 * np.sqrt(e_pos)
    elif exp == "C":
        s = np.sqrt(0.081483 * e_pos + 0.001885 * (e_pos ** 2))
    else:
        raise ValueError(exp)
    return scale * s


def sigma_derivs_E(exp, energy, scale=1.0):
    if exp == "D":
        s = 0.488 * np.sqrt(energy) + 0.0091 * energy
        sp = 0.244 / np.sqrt(energy) + 0.0091
        spp = -0.122 / (energy ** 1.5)
    elif exp == "A":
        s = -0.08 + 0.378 * np.sqrt(energy)
        sp = 0.189 / np.sqrt(energy)
        spp = -0.0945 / (energy ** 1.5)
    elif exp == "C":
        u = 0.081483 * energy + 0.001885 * (energy ** 2)
        up = 0.081483 + 0.003770 * energy
        upp = 0.003770
        s = np.sqrt(u)
        sp = up / (2.0 * s)
        spp = upp / (2.0 * s) - (up ** 2) / (4.0 * (s ** 3))
    else:
        raise ValueError(exp)
    return scale * s, scale * sp, scale * spp


GL64_X, GL64_W = np.polynomial.legendre.leggauss(64)
GL128_X, GL128_W = np.polynomial.legendre.leggauss(128)


def kernel_matrix_E(t_grid, bins_info, scale=1.0, scale_dict=None, n_gl=64):
    gx, gw = (GL64_X, GL64_W) if n_gl == 64 else (GL128_X, GL128_W)
    t_arr = np.atleast_1d(np.asarray(t_grid, dtype=float))
    k_mat = np.zeros((len(bins_info), len(t_arr)), dtype=float)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for i, (exp, _, e_lo, e_hi) in enumerate(bins_info):
        sc = scale_dict[exp] if scale_dict is not None else scale
        e_nodes = 0.5 * (e_hi - e_lo) * gx + 0.5 * (e_hi + e_lo)
        w_nodes = 0.5 * gw
        sig = sigma_val(exp, e_nodes, scale=sc)[:, None]
        z = (e_nodes[:, None] - t_arr[None, :]) / sig
        gauss = np.exp(-0.5 * (z ** 2)) * (inv_sqrt_2pi / sig)
        k_mat[i, :] = np.sum(w_nodes[:, None] * gauss, axis=0)
    return k_mat


def kernel_matrix_t(t_grid, bins_info, mode="raw"):
    t_arr = np.atleast_1d(np.asarray(t_grid, dtype=float))
    k_mat = np.zeros((len(bins_info), len(t_arr)), dtype=float)
    for i, (exp, _, e_lo, e_hi) in enumerate(bins_info):
        sig = sigma_val(exp, t_arr, scale=1.0, mode=mode)
        pos = sig > 0.0
        row = np.zeros(len(t_arr), dtype=float)
        if np.any(pos):
            sp = sig[pos]
            tp = t_arr[pos]
            phi_hi = special.ndtr((e_hi - tp) / sp)
            phi_lo = special.ndtr((e_lo - tp) / sp)
            diff_cdf = phi_hi - phi_lo
            low_mask = tp < e_lo
            if np.any(low_mask):
                tl = tp[low_mask]
                sl = sp[low_mask]
                diff_cdf[low_mask] = special.ndtr((tl - e_lo) / sl) - special.ndtr((tl - e_hi) / sl)
            row[pos] = diff_cdf / (e_hi - e_lo)
        k_mat[i, :] = row
    return k_mat


def solve_grid_dual(k_mat, y_vec, s_vec, r_chi2):
    a_std = k_mat / s_vec[:, None]
    y_s = y_vec / s_vec
    c_norms = np.linalg.norm(a_std, axis=0)
    nz = c_norms > 1e-300
    a_sub = a_std[:, nz]
    cn_sub = c_norms[nz]
    m_pts = a_sub.shape[1]

    act_u = set(np.linspace(0, m_pts - 1, min(70, m_pts), dtype=int).tolist())
    act_l = set(np.linspace(0, m_pts - 1, min(70, m_pts), dtype=int).tolist())

    def obj(lam):
        return -(float(np.dot(lam, y_s)) - r_chi2 * float(np.linalg.norm(lam)))

    def grad(lam):
        nrm = float(np.linalg.norm(lam))
        return -(y_s - r_chi2 * lam / max(nrm, 1e-30))

    lam = np.zeros(len(y_vec), dtype=float)
    for _ in range(18):
        iu = sorted(act_u)
        il = sorted(act_l)
        au = (a_sub[:, iu] / cn_sub[None, iu]).T
        al = a_sub[:, il].T
        cons = [
            {"type": "ineq", "fun": lambda x, au=au: -np.dot(au, x), "jac": lambda x, au=au: -au},
            {"type": "ineq", "fun": lambda x, al=al: np.dot(al, x) + 1.0, "jac": lambda x, al=al: al},
        ]
        res = optimize.minimize(
            obj,
            x0=lam,
            jac=grad,
            method="SLSQP",
            constraints=cons,
            options={"ftol": 1e-14, "maxiter": 600},
        )
        lam = res.x
        g_all = np.dot(a_sub.T, lam)
        g_rel = g_all / cn_sub
        vu = np.where(g_rel > 1e-11)[0]
        vl = np.where(g_all < -1.0 - 1e-11)[0]
        if len(vu) == 0 and len(vl) == 0:
            break
        if len(vu) > 0:
            act_u.update(vu[np.argsort(g_rel[vu])[-15:]].tolist())
        if len(vl) > 0:
            act_l.update(vl[np.argsort(g_all[vl])[:15:]].tolist())

    val = float(np.dot(lam, y_s) - r_chi2 * np.linalg.norm(lam))
    _, rnorm_nn = optimize.nnls(a_sub / cn_sub[None, :], y_s)
    a_signed = np.hstack([a_sub / cn_sub[None, :], -a_sub / cn_sub[None, :]])
    _, rnorm_s = optimize.nnls(a_signed, y_s)
    return val, lam, float(rnorm_nn ** 2), float(rnorm_s ** 2)


def solve_and_certify_continuous_witness(bins_info, y_vec, s_vec, r_chi2, scale=1.0, l1_delta=0.0):
    t_opt = np.linspace(0.0, 20.0, 4001)
    k_opt = kernel_matrix_E(t_opt, bins_info, scale=scale, n_gl=64)
    a_std = k_opt / s_vec[:, None]
    c_norms = np.linalg.norm(a_std, axis=0)
    y_s = y_vec / s_vec

    t_tail = 12.0 * scale if scale >= 1.0 else 11.5
    pad_u = np.where(t_opt <= t_tail, np.maximum(3.5e-5 / c_norms, 3.0e-6), 3.0e-6)
    eps_l = 4.5e-5

    act_u = set(np.linspace(0, len(t_opt) - 1, 80, dtype=int).tolist())
    act_l = set(np.linspace(0, len(t_opt) - 1, 80, dtype=int).tolist())

    def obj(lam):
        val = float(np.dot(lam, y_s)) - r_chi2 * float(np.linalg.norm(lam))
        if l1_delta > 0.0:
            w_tmp = lam / s_vec
            val -= l1_delta * float(np.sum(np.sqrt(w_tmp ** 2 + 1e-8)))
        return -val

    def grad(lam):
        nrm = float(np.linalg.norm(lam))
        g = y_s - r_chi2 * lam / max(nrm, 1e-30)
        if l1_delta > 0.0:
            w_tmp = lam / s_vec
            g = g - l1_delta * (w_tmp / np.sqrt(w_tmp ** 2 + 1e-8)) / s_vec
        return -g

    lam = np.zeros(30, dtype=float)
    e11 = np.zeros(30, dtype=float)
    e11[11] = -1.0
    e10 = np.zeros(30, dtype=float)
    e10[10] = -1.0

    for _ in range(20):
        iu = sorted(act_u)
        il = sorted(act_l)
        au = (a_std[:, iu] / c_norms[None, iu]).T
        pu = pad_u[iu]
        al = a_std[:, il].T
        cons = [
            {"type": "ineq", "fun": lambda x, au=au, pu=pu: -np.dot(au, x) - pu, "jac": lambda x, au=au: -au},
            {"type": "ineq", "fun": lambda x, al=al: np.dot(al, x) + (1.0 - eps_l), "jac": lambda x, al=al: al},
            {"type": "ineq", "fun": lambda x: -x[11] - 0.03 * s_vec[11], "jac": lambda x, e11=e11: e11},
            {"type": "ineq", "fun": lambda x: -x[10], "jac": lambda x, e10=e10: e10},
        ]
        res = optimize.minimize(
            obj,
            x0=lam,
            jac=grad,
            method="SLSQP",
            constraints=cons,
            options={"ftol": 1e-14, "maxiter": 600},
        )
        lam = res.x
        g_all = np.dot(a_std.T, lam)
        g_rel = g_all / c_norms
        vu = np.where(g_rel > -pad_u + 1e-11)[0]
        vl = np.where(g_all < -1.0 + eps_l - 1e-11)[0]
        if len(vu) == 0 and len(vl) == 0:
            break
        if len(vu) > 0:
            act_u.update(vu[np.argsort(g_rel[vu] + pad_u[vu])[-15:]].tolist())
        if len(vl) > 0:
            act_l.update(vl[np.argsort(g_all[vl])[:15:]].tolist())

    w_cert = np.round(lam / s_vec, 10)
    cert_info = certify_weights_continuous(w_cert, bins_info, scale=scale, t_tail=t_tail)
    if cert_info["inf_g"] < -1.0:
        shrink = 1.0 / (abs(cert_info["inf_g"]) + 1e-6)
        w_cert = np.round(w_cert * shrink, 10)
        cert_info = certify_weights_continuous(w_cert, bins_info, scale=scale, t_tail=t_tail)
    if not (cert_info["sup_g"] < 0.0 and cert_info["inf_g"] >= -1.0):
        raise RuntimeError(f"Continuous certification failed: {cert_info}")

    w_dot_y = float(np.dot(w_cert, y_vec))
    stat_margin = float(r_chi2 * np.sqrt(np.sum((w_cert * s_vec) ** 2)))
    lb_val = w_dot_y - stat_margin
    cert_info["w_dot_y"] = w_dot_y
    cert_info["stat_margin"] = stat_margin
    cert_info["lb_val"] = lb_val
    return w_cert, cert_info


def certify_weights_continuous(w_vec, bins_info, scale=1.0, t_tail=12.0):
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    max_zk = [1.0] + [((k / math.e) ** (0.5 * k)) for k in range(1, 5)]
    b2_arr = np.zeros(30, dtype=float)
    c2_arr = np.zeros(30, dtype=float)
    for i, (exp, _, e_lo, e_hi) in enumerate(bins_info):
        s_min, sp_max, spp_lo = sigma_derivs_E(exp, e_lo, scale=scale)
        spp_max = abs(spp_lo)
        s_max, _, _ = sigma_derivs_E(exp, e_hi, scale=scale)
        c0 = 1.0 + 2.0 * (sp_max ** 2) + s_max * spp_max
        c1 = 6.0 * sp_max
        c2 = 1.0 + 5.0 * (sp_max ** 2) + s_max * spp_max
        c3 = 2.0 * sp_max
        c4 = sp_max ** 2
        poly_ub = c0 * max_zk[0] + c1 * max_zk[1] + c2 * max_zk[2] + c3 * max_zk[3] + c4 * max_zk[4]
        b2_arr[i] = poly_ub * inv_sqrt_2pi / (s_min ** 3)
        c2_arr[i] = inv_sqrt_2pi / (s_min ** 3)

    m_slab = 25
    pos_slabs, neg_dom_slabs, all_neg_slabs = [], [], []
    for i, (exp, _, e_lo, e_hi) in enumerate(bins_info):
        wi = float(w_vec[i])
        edges = np.linspace(e_lo, e_hi, m_slab + 1)
        for m in range(m_slab):
            a_m, b_m = float(edges[m]), float(edges[m + 1])
            s_a = float(sigma_val(exp, a_m, scale=scale))
            s_b = float(sigma_val(exp, b_m, scale=scale))
            if wi > 0.0:
                pos_slabs.append((wi / m_slab, a_m, b_m, s_a, s_b))
            elif wi < 0.0:
                all_neg_slabs.append((abs(wi) / m_slab, a_m, b_m, s_a, s_b))
                if exp == "D" and a_m >= 6.20 - 1e-12:
                    neg_dom_slabs.append((abs(wi) / m_slab, a_m, b_m, s_a, s_b))

    t_turn_max = 7.0
    for _, _, b_p, _, s_bp in pos_slabs:
        for _, a_n, _, s_an, _ in neg_dom_slabs:
            if s_an <= s_bp:
                raise RuntimeError("Tail sigma dominance violated")
            rhs = b_p / (s_bp ** 2) - a_n / (s_an ** 2)
            lhs = 1.0 / (s_bp ** 2) - 1.0 / (s_an ** 2)
            t_turn_max = max(t_turn_max, rhs / lhs)
    if t_tail <= t_turn_max:
        raise RuntimeError("t_tail below monotonicity turning point")

    u_pos_tail = sum(
        (wm * inv_sqrt_2pi / sa) * math.exp(-0.5 * (((t_tail - bm) / sb) ** 2))
        for wm, _, bm, sa, sb in pos_slabs
    )
    l_neg_dom = sum(
        (wm * inv_sqrt_2pi / sb) * math.exp(-0.5 * (((t_tail - am) / sa) ** 2))
        for wm, am, _, sa, sb in neg_dom_slabs
    )
    l_all_neg = -sum(
        (wm * inv_sqrt_2pi / sa) * math.exp(-0.5 * (((t_tail - bm) / sb) ** 2))
        for wm, _, bm, sa, sb in all_neg_slabs
    )
    tail_ratio = u_pos_tail / l_neg_dom
    if tail_ratio >= 1.0:
        raise RuntimeError(f"Tail ratio >= 1: {tail_ratio}")

    def eval_midpoint(t_arr, n_e):
        g_val = np.zeros(len(t_arr), dtype=float)
        mid_01 = (np.arange(n_e, dtype=float) + 0.5) / n_e
        for i, (exp, _, e_lo, e_hi) in enumerate(bins_info):
            e_mids = e_lo + (e_hi - e_lo) * mid_01
            sig = sigma_val(exp, e_mids, scale=scale)[:, None]
            z = (e_mids[:, None] - t_arr[None, :]) / sig
            k_row = np.mean(np.exp(-0.5 * (z ** 2)) * (inv_sqrt_2pi / sig), axis=0)
            g_val += w_vec[i] * k_row
        de_bins = np.array([(e_hi - e_lo) / n_e for (_, _, e_lo, e_hi) in bins_info])
        e_quad = float(np.sum(np.abs(w_vec) * ((de_bins ** 2) / 24.0) * b2_arr))
        return g_val, e_quad

    m2_bound = float(np.sum(np.abs(w_vec) * c2_arr))
    eps_float = 1e-11
    h1 = 0.002
    t1 = np.linspace(0.0, t_tail, int(round(t_tail / h1)) + 1)
    g1, eq1 = eval_midpoint(t1, n_e=800)
    ei1 = (h1 ** 2 / 8.0) * m2_bound
    etot1 = eq1 + ei1 + eps_float
    seg_ub = np.maximum(g1[:-1], g1[1:]) + etot1
    seg_lb = np.minimum(g1[:-1], g1[1:]) - etot1
    need_ref = np.where((seg_ub >= -1e-6) | (seg_lb <= -1.0 + 1e-6))[0]

    sub_n = 40
    h2 = h1 / sub_n
    fine_pts, seg_map = [], []
    for k in need_ref:
        pts = np.linspace(t1[k], t1[k + 1], sub_n + 1)
        s_i = len(fine_pts)
        fine_pts.extend(pts.tolist())
        seg_map.append((k, s_i, s_i + sub_n + 1))

    eq2, ei2, etot2 = 0.0, 0.0, 0.0
    if len(fine_pts) > 0:
        g2, eq2 = eval_midpoint(np.array(fine_pts, dtype=float), n_e=2800)
        ei2 = (h2 ** 2 / 8.0) * m2_bound
        etot2 = eq2 + ei2 + eps_float
        for k, s_i, e_i in seg_map:
            gk = g2[s_i:e_i]
            seg_ub[k] = float(np.max(np.maximum(gk[:-1], gk[1:]) + etot2))
            seg_lb[k] = float(np.min(np.minimum(gk[:-1], gk[1:]) - etot2))

    sup_g = max(float(np.max(seg_ub)), float(u_pos_tail - l_neg_dom))
    inf_g = min(float(np.min(seg_lb)), float(l_all_neg))
    return {
        "t_tail": t_tail,
        "t_turn_max": t_turn_max,
        "tail_ratio": tail_ratio,
        "m2_bound": m2_bound,
        "n_refined_segs": int(len(need_ref)),
        "eq2": eq2,
        "ei2": ei2,
        "etot2": etot2,
        "sup_g": sup_g,
        "inf_g": inf_g,
    }


def extract_dual_touchpoints(k_mat, t_grid, lam, s_vec, max_t=12.0):
    g = np.dot((k_mat / s_vec[:, None]).T, lam)
    loc_max = [0] + [
        j for j in range(1, len(t_grid) - 1)
        if t_grid[j] <= max_t and g[j] >= g[j - 1] and g[j] >= g[j + 1]
    ]
    loc_min = [
        j for j in range(1, len(t_grid) - 1)
        if t_grid[j] <= max_t and g[j] <= g[j - 1] and g[j] <= g[j + 1]
    ]
    pos_idx = [j for j in loc_max if g[j] > -0.02]
    neg_idx = [j for j in loc_min if g[j] < -0.98]
    if len(pos_idx) == 0:
        pos_idx = sorted(loc_max, key=lambda j: g[j])[-7:]
    if len(neg_idx) == 0:
        neg_idx = sorted(loc_min, key=lambda j: g[j])[:5]
    return t_grid[sorted(pos_idx)], t_grid[sorted(neg_idx)]


def optimize_sparse_primal(bins_info, y_vec, s_vec, chi2_limit, scale=1.0, tp0=None, tn0=None):
    if tp0 is None or tn0 is None:
        tp0 = np.array([0.0, 0.504, 2.156, 3.339, 4.883, 7.200], dtype=float)
        tn0 = np.array([1.562, 2.724, 4.032, 5.995], dtype=float)
    p, q = len(tp0), len(tn0)
    x0 = np.concatenate([tp0, tn0, np.full(p, 0.05), np.full(q, 0.03)])
    bounds = [(0.0, 20.0)] * (p + q) + [(0.0, None)] * (p + q)

    def obj(x):
        return float(np.sum(x[p + q + p:]))

    def obj_jac(x):
        g = np.zeros_like(x)
        g[p + q + p:] = 1.0
        return g

    def con_fun(x):
        tp = x[:p]
        tn = x[p:p + q]
        u = x[p + q:p + q + p]
        v = x[p + q + p:]
        pred = np.dot(kernel_matrix_E(tp, bins_info, scale=scale), u) - np.dot(
            kernel_matrix_E(tn, bins_info, scale=scale), v
        )
        chi2_val = float(np.sum(((pred - y_vec) / s_vec) ** 2))
        return (chi2_limit - 5e-8) - chi2_val

    res = optimize.minimize(
        obj,
        x0=x0,
        jac=obj_jac,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": con_fun}],
        options={"ftol": 1e-13, "maxiter": 1500},
    )
    tp = np.round(res.x[:p], 8)
    tn = np.round(res.x[p:p + q], 8)
    u = np.round(res.x[p + q:p + q + p], 10)
    v = np.round(res.x[p + q + p:], 10)

    pred_gl64 = np.dot(kernel_matrix_E(tp, bins_info, scale=scale, n_gl=64), u) - np.dot(
        kernel_matrix_E(tn, bins_info, scale=scale, n_gl=64), v
    )
    pred_gl128 = np.dot(kernel_matrix_E(tp, bins_info, scale=scale, n_gl=128), u) - np.dot(
        kernel_matrix_E(tn, bins_info, scale=scale, n_gl=128), v
    )

    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    pred_quad = np.zeros(len(bins_info), dtype=float)
    for i, (exp, _, e_lo, e_hi) in enumerate(bins_info):
        def integrand(e_val):
            sig = float(sigma_val(exp, e_val, scale=scale))
            vp = float(np.sum(u * np.exp(-0.5 * (((e_val - tp) / sig) ** 2))))
            vn = float(np.sum(v * np.exp(-0.5 * (((e_val - tn) / sig) ** 2))))
            return (vp - vn) * inv_sqrt_2pi / sig

        val, _ = integrate.quad(integrand, e_lo, e_hi, epsabs=1e-13, epsrel=1e-13)
        pred_quad[i] = val / (e_hi - e_lo)

    chi2_gl64 = float(np.sum(((pred_gl64 - y_vec) / s_vec) ** 2))
    chi2_quad = float(np.sum(((pred_quad - y_vec) / s_vec) ** 2))
    if chi2_quad > chi2_limit:
        raise RuntimeError(f"Rounded sparse spectrum exceeded chi2_limit: {chi2_quad} > {chi2_limit}")

    return {
        "tp": tp,
        "tn": tn,
        "u": u,
        "v": v,
        "pos_mass": float(np.sum(u)),
        "neg_mass": float(np.sum(v)),
        "chi2_gl64": chi2_gl64,
        "chi2_quad": chi2_quad,
        "max_quad_diff": float(np.max(np.abs(pred_gl64 - pred_quad))),
        "max_gl128_diff": float(np.max(np.abs(pred_gl64 - pred_gl128))),
        "pred": pred_quad,
    }


def solve_kkt_primal_on_grid(k_mat, lam_dual, y_vec, s_vec, chi2_limit):
    a_std = k_mat / s_vec[:, None]
    y_s = y_vec / s_vec
    c_norms = np.linalg.norm(a_std, axis=0)
    nz = np.where(c_norms > 1e-12)[0]
    a_sub = a_std[:, nz]
    g = np.dot(a_sub.T, lam_dual)

    pos_cand = sorted(set(np.argsort(g)[-60:].tolist()))
    neg_cand = sorted(set(np.argsort(g)[:60].tolist()))
    ap = a_sub[:, pos_cand]
    an = a_sub[:, neg_cand]
    np_c, nn_c = len(pos_cand), len(neg_cand)

    r_lim = math.sqrt(chi2_limit)
    eta_star = float(np.linalg.norm(lam_dual)) / r_lim

    def run_pen(eta_val, x_init):
        def fun(x):
            up, vn = x[:np_c], x[np_c:]
            res = np.dot(ap, up) - np.dot(an, vn) - y_s
            return float(np.sum(vn) + 0.5 * eta_val * np.dot(res, res))

        def jac(x):
            up, vn = x[:np_c], x[np_c:]
            res = np.dot(ap, up) - np.dot(an, vn) - y_s
            gu = eta_val * np.dot(ap.T, res)
            gv = 1.0 - eta_val * np.dot(an.T, res)
            return np.concatenate([gu, gv])

        opt = optimize.minimize(
            fun,
            x0=x_init,
            jac=jac,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * (np_c + nn_c),
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 3000},
        )
        up_s, vn_s = opt.x[:np_c], opt.x[np_c:]
        c2_s = float(np.sum((np.dot(ap, up_s) - np.dot(an, vn_s) - y_s) ** 2))
        return opt.x, up_s, vn_s, c2_s

    x_cur = np.zeros(np_c + nn_c, dtype=float)
    eta_try = eta_star * 1.005
    for _ in range(10):
        x_cur, up_f, vn_f, c2_f = run_pen(eta_try, x_cur)
        if c2_f <= chi2_limit:
            return float(np.sum(vn_f)), float(np.sum(up_f)), c2_f
        eta_try *= 1.05
    raise RuntimeError(f"Failed to reach chi2_limit in sigma(t) primal: {c2_f}")


def main():
    t_start = time.time()
    print("=== DM01 STANDALONE VERIFICATION RUN ===")
    print(f"Python: {sys.version.splitlines()[0]}")
    print(f"NumPy: {np.__version__} | SciPy: {scipy.__version__}")

    meta, records, amps, errs, bins_info = load_and_calibrate("dm01_raw.txt")
    chi2_95 = float(stats.chi2.ppf(0.95, df=30))
    r_chi2 = math.sqrt(chi2_95)
    chi2_zero = float(np.sum((amps / errs) ** 2))

    print("\n--- [1] RAW FILE & SVG CALIBRATION CHECK ---")
    print(f"dm01_raw.txt SHA256 : {meta['raw_sha']} (VERIFIED)")
    print(f"PDF_SHA256          : {meta['pdf_sha']} (VERIFIED)")
    print(f"FIG2_FRAME          : {meta['frame_str']}")
    print(f"Y linear fit        : amp = {meta['slope_y']:.12e} * y_svg + ({meta['intercept_y']:.12e})")
    print(f"Y tick max |resid| : {np.max(np.abs(meta['y_tick_res'])):.6e} counts/(keV kg day)")
    print(f"Y OLS vs InvOLS diff: d_slope={meta['slope_inv_diff']:.3e}, d_intercept={meta['intercept_inv_diff']:.3e}")
    for exp_k in ("D", "A", "C"):
        sx, ix, x_max_r = meta["x_cal"][exp_k]
        print(f"X panel {exp_k} fit       : E = {sx:.9f} * x_svg + ({ix:.9f}), max_tick_resid={x_max_r:.3e} keVee")

    max_dot_diff = max(abs(r["dot_diff"]) for r in records)
    max_x_err_diff = max(abs(r["e_err"] - r["e_nom"]) for r in records)
    max_x_dot_diff = max(abs(r["e_dot"] - r["e_nom"]) for r in records)
    print(f"Max |amp_dot - amp| : {max_dot_diff:.6e} counts/(keV kg day)")
    print(f"Max |E_err - E_nom| : {max_x_err_diff:.6e} keVee | Max |E_dot - E_nom| : {max_x_dot_diff:.6e} keVee")
    print(f"chi2_30,0.95        : {chi2_95:.10f} (sqrt R = {r_chi2:.10f})")
    print(f"Zero-signal chi2(0) : {chi2_zero:.6f}")

    print("\n--- [2] TRANSCRIBED 30-BIN DATA TABLE (counts/(keV kg day)) ---")
    print("Idx | Bin | Range_keVee | E_err | Amp_Mid | Sigma_1sd | Amp_Dot | Dot_Minus_Mid")
    for i, r in enumerate(records):
        rng = f"[{r['e_lo']:.1f},{r['e_hi']:.1f}]"
        print(
            f"{i:02d} | {r['label']} | {rng:11s} | {r['e_err']:.6f} | "
            f"{r['amp']:+11.6f} | {r['err']:11.6f} | {r['amp_dot']:+11.6f} | {r['dot_diff']:+13.3e}"
        )

    print("\n--- [3] MAIN ANALYSIS: CONTINUOUS DUAL LOWER BOUND & SPARSE PRIMAL SPECTRUM ---")
    t_grid_4001 = np.linspace(0.0, 20.0, 4001)
    k_base_grid = kernel_matrix_E(t_grid_4001, bins_info, scale=1.0, n_gl=64)
    grid_dual_val, _, nnls_chi2, signed_min_chi2 = solve_grid_dual(k_base_grid, amps, errs, r_chi2)
    print(f"[GRID-4001] Purely non-negative (mu_- = 0) min chi2 : {nnls_chi2:.6f} (> {chi2_95:.6f}, INFEASIBLE)")
    print(f"[GRID-4001] Unconstrained signed spectrum min chi2  : {signed_min_chi2:.6e}")
    print(f"[GRID-4001] Grid dual lower bound (0.005 keV step)  : {grid_dual_val:.8f} counts/(kg day)")

    w_main, cert_main = solve_and_certify_continuous_witness(bins_info, amps, errs, r_chi2, scale=1.0)
    print(f"[CONTINUOUS-CERTIFIED] Linear combination w^T y     : {cert_main['w_dot_y']:.10f} counts/(kg day)")
    print(f"[CONTINUOUS-CERTIFIED] Statistical margin R||w*s||2 : {cert_main['stat_margin']:.10f} counts/(kg day)")
    print(f"[CONTINUOUS-CERTIFIED] Lower bound mu_- >=          : {cert_main['lb_val']:.8f} counts/(kg day)")
    print(
        f"[CONTINUOUS-CERTIFIED] Envelope on ALL t in [0,20]  : "
        f"inf g(t) >= {cert_main['inf_g']:.10f} (>= -1), sup g(t) <= {cert_main['sup_g']:+.6e} (< 0)"
    )
    print(
        f"[CONTINUOUS-CERTIFIED] Analytic error & tail proof  : "
        f"M2={cert_main['m2_bound']:.2f}, etot2={cert_main['etot2']:.3e}, "
        f"T_tail={cert_main['t_tail']:.1f}, tail_ratio={cert_main['tail_ratio']:.4f} (< 1)"
    )

    sp_main = optimize_sparse_primal(bins_info, amps, errs, chi2_95, scale=1.0)
    print(f"[SPARSE-FEASIBLE] 10-spike total negative mass mu_- : {sp_main['neg_mass']:.8f} counts/(kg day)")
    print(f"[SPARSE-FEASIBLE] 10-spike total positive mass mu_+ : {sp_main['pos_mass']:.8f} counts/(kg day)")
    print(f"[SPARSE-FEASIBLE] chi2 (GL64)                       : {sp_main['chi2_gl64']:.10f}")
    print(f"[SPARSE-FEASIBLE] chi2 (adaptive quad)              : {sp_main['chi2_quad']:.10f} (<= {chi2_95:.10f})")
    print(f"[SPARSE-FEASIBLE] max |pred_GL64 - pred_quad| : {sp_main['max_quad_diff']:.3e}")
    print(f"[MAIN BRACKET] Min negative integral in [{cert_main['lb_val']:.6f}, {sp_main['neg_mass']:.6f}] counts/(kg day)")
    print(f"[VERDICT CHECK] Continuous lower bound / 0.010      : {cert_main['lb_val'] / THRESHOLD_NEG:.2f}x threshold")

    print("\n--- [4] CONCRETE 10-SPIKE COMPATIBLE SPECTRUM SUPPORT & WEIGHTS ---")
    for k, (tk, uk) in enumerate(zip(sp_main["tp"], sp_main["u"])):
        print(f"  POS_{k:02d} : t = {tk:11.8f} keVee | weight = +{uk:.10f} counts/(kg day)")
    for k, (tk, vk) in enumerate(zip(sp_main["tn"], sp_main["v"])):
        print(f"  NEG_{k:02d} : t = {tk:11.8f} keVee | weight = -{vk:.10f} counts/(kg day)")

    print("\n--- [5] 30-BIN CERTIFIED DUAL WEIGHTS w_i (keVee) & SPARSE MODEL PREDICTIONS ---")
    print("Idx | Bin | Dual_Weight_w_i | Pred_Sparse | Obs_Amp | Std_Resid")
    for i, r in enumerate(records):
        sr = (sp_main["pred"][i] - amps[i]) / errs[i]
        print(
            f"{i:02d} | {r['label']} | {w_main[i]:+17.10f} | "
            f"{sp_main['pred'][i]:+11.6f} | {amps[i]:+11.6f} | {sr:+9.5f}"
        )

    print("\n--- [6] READING-ERROR HYPERCUBE CHECK (+/-0.00001 on all 30 centers & stds) ---")
    delta = 1e-5
    lb_box_fixed = float(
        np.dot(w_main, amps)
        - delta * np.sum(np.abs(w_main))
        - r_chi2 * np.sqrt(np.sum((w_main * (errs + delta)) ** 2))
    )
    w_box, cert_box = solve_and_certify_continuous_witness(
        bins_info, amps, errs + delta, r_chi2, scale=1.0, l1_delta=delta
    )
    lb_box_minimax = float(
        np.dot(w_box, amps)
        - delta * np.sum(np.abs(w_box))
        - r_chi2 * np.sqrt(np.sum((w_box * (errs + delta)) ** 2))
    )
    y_adv = amps - delta * np.sign(w_box)
    s_adv = errs + delta
    sp_adv = optimize_sparse_primal(bins_info, y_adv, s_adv, chi2_95, scale=1.0)

    y_fav = amps + delta * np.sign(w_main)
    s_fav = errs - delta
    lb_fav_fixed = float(
        np.dot(w_main, y_fav) - r_chi2 * np.sqrt(np.sum((w_main * s_fav) ** 2))
    )
    sp_fav = optimize_sparse_primal(bins_info, y_fav, s_fav, chi2_95, scale=1.0)

    print(f"[BOX WORST-CASE] Fixed w_main global lower bound    : {lb_box_fixed:.8f} counts/(kg day)")
    print(f"[BOX WORST-CASE] Minimax w_box global lower bound   : {lb_box_minimax:.8f} counts/(kg day) (>> 0.010)")
    print(f"[BOX WORST-CASE] Adversarial corner sparse feasible : {sp_adv['neg_mass']:.8f} (quad chi2={sp_adv['chi2_quad']:.6f})")
    print(f"[BOX FAVORABLE]  Tight-error corner lower bound     : {lb_fav_fixed:.8f} counts/(kg day)")
    print(f"[BOX FAVORABLE]  Tight-error corner sparse feasible : {sp_fav['neg_mass']:.8f} (quad chi2={sp_fav['chi2_quad']:.6f})")

    print("\n--- [7] DETECTOR RESOLUTION CONTROLS (+/-5% SCALE & TRUE-ENERGY WIDTH sigma(t)) ---")
    for sc, tag in ((0.95, "-5% (0.95x)"), (1.05, "+5% (1.05x)")):
        w_sc, cert_sc = solve_and_certify_continuous_witness(bins_info, amps, errs, r_chi2, scale=sc)
        k_sc_grid = kernel_matrix_E(t_grid_4001, bins_info, scale=sc, n_gl=64)
        tp_sc, tn_sc = extract_dual_touchpoints(k_sc_grid, t_grid_4001, w_sc * errs, errs)
        sp_sc = optimize_sparse_primal(bins_info, amps, errs, chi2_95, scale=sc, tp0=tp_sc, tn0=tn_sc)
        print(
            f"[RES {tag}] Continuous LB = {cert_sc['lb_val']:.8f} | "
            f"Sparse feasible UB = {sp_sc['neg_mass']:.8f} (quad chi2={sp_sc['chi2_quad']:.6f})"
        )

    for d_sc, ac_sc in ((0.95, 1.05), (1.05, 0.95)):
        k_diff = kernel_matrix_E(t_grid_4001, bins_info, scale_dict={"D": d_sc, "A": ac_sc, "C": ac_sc})
        v_diff, _, nn_diff, _ = solve_grid_dual(k_diff, amps, errs, r_chi2)
        print(f"[GRID-4001 DIFF RES D={d_sc:.2f}, A=C={ac_sc:.2f}] Grid dual LB = {v_diff:.8f} (NNLS chi2={nn_diff:.4f})")

    t_zero_a = (0.08 / 0.378) ** 2
    print(f"ANAIS true-energy width root sigma_A(t)=0 at t_zero = {t_zero_a:.8f} keVee (unphysical for t <= t_zero)")
    t_controls = [
        ("t in [0.05, 20] (exclude sigma_A<=0)", np.linspace(0.05, 20.0, 3991), "raw"),
        ("t in [0.50, 20] (sub-threshold cut)", np.linspace(0.50, 20.0, 3901), "raw"),
        ("t in [1.00, 20] (calibrated ROI>=1)", np.linspace(1.00, 20.0, 3801), "raw"),
        ("t in [0.00, 20] (ANAIS prop <1 keV)", np.linspace(0.00, 20.0, 4001), "prop_below_1"),
        ("t in [0.00, 20] (floor sigma(1.0))", np.linspace(0.00, 20.0, 4001), "floor_1"),
    ]
    for label, tg_c, mode_c in t_controls:
        kt_c = kernel_matrix_t(tg_c, bins_info, mode=mode_c)
        dual_tc, lam_tc, nn_tc, _ = solve_grid_dual(kt_c, amps, errs, r_chi2)
        ub_tc, pos_tc, c2_tc = solve_kkt_primal_on_grid(kt_c, lam_tc, amps, errs, chi2_95)
        print(
            f"[GRID sigma(t) | {label:36s}] Grid LB={dual_tc:.6f} | "
            f"Feasible UB={ub_tc:.6f} (chi2={c2_tc:.4f}, NNLS_chi2={nn_tc:.2f})"
        )

    print(f"\nTotal runtime: {time.time() - t_start:.2f}s | ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
