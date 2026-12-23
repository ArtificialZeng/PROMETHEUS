#!/usr/bin/env python3
"""
MT01 / 01 Standalone Verification Suite
Tests single-exponential compatibility of the 324 pooled parity dwell intervals
in Microsoft Quantum InAs-Pb tetron device (arXiv:2606.03884v2, Fig. 6e).
"""

import sys
import os
import math
import hashlib
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import beta, chi2

X0_CROP = 3340
X1_CROP = 4309
Y0_CROP = 995
Y1_CROP = 1689
N_TOTAL = 324
ALPHA_LOCK = 0.01
SEED_CONT = 20260603
SEED_GEOM = 20260604
SEED_CERT = 20261223


def parse_mt01_file(filepath):
    with open(filepath, "rb") as fb:
        raw_bytes = fb.read()
    sha_lf = hashlib.sha256(raw_bytes).hexdigest()
    sha_strip = hashlib.sha256(raw_bytes.rstrip(b"\r\n")).hexdigest()
    lines = raw_bytes.decode("utf-8").splitlines()
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    assert non_empty[0] == "BEGIN_MT01", "Missing BEGIN_MT01 header"
    assert non_empty[-1] == "END_MT01", "Missing END_MT01 trailer"
    pdf_sha = ""
    rgb_sha = ""
    w = X1_CROP - X0_CROP + 1
    h = Y1_CROP - Y0_CROP + 1
    mask_p = np.zeros((h, w), dtype=bool)
    mask_k = np.zeros((h, w), dtype=bool)
    active = None
    for ln in non_empty[1:-1]:
        if ln.startswith("PDF SHA256 "):
            pdf_sha = ln.split()[-1]
        elif ln.startswith("Decoded RGB bytes SHA256 "):
            rgb_sha = ln.split()[-1]
        elif ln == "MASK P":
            active = mask_p
        elif ln == "MASK K":
            active = mask_k
        else:
            assert active is not None, "Data row before MASK section"
            parts = ln.split()
            yr = parts[0]
            if "-" in yr:
                ys, ye = map(int, yr.split("-"))
            else:
                ys = int(yr)
                ye = ys
            for xp in parts[1:]:
                if "-" in xp:
                    xs, xe = map(int, xp.split("-"))
                else:
                    xs = int(xp)
                    xe = xs
                r0 = ys - Y0_CROP
                r1 = ye - Y0_CROP + 1
                c0 = xs - X0_CROP
                c1 = xe - X0_CROP + 1
                active[r0:r1, c0:c1] = True
    return {
        "bytes_len": len(raw_bytes),
        "sha256_file": sha_lf,
        "sha256_stripped": sha_strip,
        "pdf_sha256": pdf_sha,
        "rgb_sha256": rgb_sha,
        "mask_p": mask_p,
        "mask_k": mask_k,
    }


def calibrate_axes_and_bars(mask_p, mask_k):
    y_ticks = [
        (1, 1643, 1646, True),
        (2, 1561, 1565, False),
        (3, 1513, 1517, False),
        (4, 1479, 1483, False),
        (5, 1453, 1456, False),
        (6, 1431, 1435, False),
        (7, 1413, 1417, False),
        (8, 1397, 1401, False),
        (9, 1383, 1387, False),
        (10, 1371, 1374, True),
        (20, 1289, 1293, False),
        (30, 1241, 1245, False),
        (40, 1207, 1211, False),
        (50, 1181, 1184, False),
        (60, 1159, 1163, False),
        (70, 1141, 1145, False),
        (80, 1125, 1129, False),
        (90, 1111, 1115, False),
        (100, 1099, 1102, True),
    ]
    for val, y1, y2, is_maj in y_ticks:
        x_end = 3411 if is_maj else 3407
        sub = mask_k[y1 - Y0_CROP : y2 - Y0_CROP + 1, 3390 - X0_CROP : x_end - X0_CROP + 1]
        assert bool(sub.all()), f"Tick {val} missing black pixels"

    feas_y = []
    for y0 in np.linspace(1644.0, 1645.2, 241):
        for sc in np.linspace(271.5, 272.5, 201):
            maj_lo, maj_hi = 0.0, 10.0
            min_lo, min_hi = 0.0, 10.0
            ok = True
            for val, y1, y2, is_maj in y_ticks:
                yt = y0 - sc * math.log10(val)
                rlo = max(yt - y1, y2 - yt)
                rhi = min(yt - (y1 - 1), (y2 + 1) - yt)
                if rlo >= rhi:
                    ok = False
                    break
                if is_maj:
                    maj_lo = max(maj_lo, rlo)
                    maj_hi = min(maj_hi, rhi)
                else:
                    min_lo = max(min_lo, rlo)
                    min_hi = min(min_hi, rhi)
                if maj_lo >= maj_hi or min_lo >= min_hi:
                    ok = False
                    break
            if ok:
                feas_y.append((y0, sc, maj_lo, maj_hi))
    assert len(feas_y) > 0, "No exact raster solution for 19 Y-ticks"
    y0_min = min(t[0] for t in feas_y)
    y0_max = max(t[0] for t in feas_y)
    sc_min = min(t[1] for t in feas_y)
    sc_max = max(t[1] for t in feas_y)

    tick100 = mask_k[1632 - Y0_CROP : 1643 - Y0_CROP, 4010 - X0_CROP : 4014 - X0_CROP]
    assert bool(tick100.all()), "X=100s tick not verified"
    assert not bool(mask_k[1632 - Y0_CROP : 1643 - Y0_CROP, 3436 - X0_CROP].any()), "Unexpected black pixel at x=3436"

    mp_clean = mask_p.copy()
    mp_clean[1062 - Y0_CROP : 1104 - Y0_CROP, 3759 - X0_CROP : 3816 - X0_CROP] = False

    v_edges = [
        (3437, 3443), (3465, 3471), (3493, 3499), (3521, 3527), (3549, 3554),
        (3577, 3582), (3605, 3610), (3632, 3638), (3660, 3666), (3688, 3694),
        (3716, 3722), (3744, 3750), (3772, 3778), (3800, 3806), (3828, 3833),
        (3856, 3861), (3883, 3889), (3911, 3917), (3939, 3945), (3967, 3973),
        (3995, 4001), (4023, 4029), (4051, 4057), (4079, 4085), (4107, 4112),
        (4135, 4140), (4162, 4168), (4190, 4196), (4218, 4224), (4246, 4252),
        (4274, 4280),
    ]
    feas_x = []
    for xe0 in np.linspace(3439.8, 3440.2, 161):
        for wpx in np.linspace(27.88, 27.92, 161):
            lo_h, hi_h = 0.0, 10.0
            ok = True
            for idx, (xa, xb) in enumerate(v_edges):
                xt = xe0 + idx * wpx
                rlo = max(xt - xa, xb - xt)
                rhi = min(xt - (xa - 1), (xb + 1) - xt)
                lo_h = max(lo_h, rlo)
                hi_h = min(hi_h, rhi)
                if lo_h >= hi_h:
                    ok = False
                    break
            if ok:
                feas_x.append((xe0, wpx, lo_h, hi_h))
    assert len(feas_x) > 0, "No exact raster solution for 31 vertical histogram edges"
    xe0_rng = (min(t[0] for t in feas_x), max(t[0] for t in feas_x))
    wpx_rng = (min(t[1] for t in feas_x), max(t[1] for t in feas_x))

    bar_segments = []
    occluded_bins = {1, 2, 6, 7, 11, 16, 18}
    for b_idx in range(30):
        xl = v_edges[b_idx][1] + 1
        xr = v_edges[b_idx + 1][0] - 1
        sub = mp_clean[:, xl - X0_CROP : xr - X0_CROP + 1]
        col_w = xr - xl + 1
        row_counts = sub.sum(axis=1)
        ys_full = np.where(row_counts >= 10)[0] + Y0_CROP
        if len(ys_full) == 0:
            assert int(row_counts.sum()) == 0, f"Unexpected stray pixels in empty bin {b_idx}"
            if b_idx == 18:
                unocc_k = mask_k[1642 - Y0_CROP, 3946 - X0_CROP : 3963 - X0_CROP]
                unocc_p = mp_clean[1642 - Y0_CROP, 3946 - X0_CROP : 3963 - X0_CROP]
                assert not bool(unocc_k.any()) and not bool(unocc_p.any()), "Bin 18 unoccluded baseline not empty"
            bar_segments.append((b_idx, None, None, 0, b_idx in occluded_bins))
        elif len(ys_full) == 1 and int(ys_full[0]) == 1642:
            assert int(row_counts[1642 - Y0_CROP]) == col_w, f"Bin {b_idx} baseline bar incomplete"
            bar_segments.append((b_idx, 1642, 1642, 1, b_idx in occluded_bins))
        else:
            y_top = int(ys_full.min())
            y_bot = int(ys_full.max())
            bar_segments.append((b_idx, y_top, y_bot, None, b_idx in occluded_bins))

    return {
        "y0_exact_rng": (y0_min, y0_max),
        "sc_exact_rng": (sc_min, sc_max),
        "xe0_rng": xe0_rng,
        "wpx_rng": wpx_rng,
        "bar_segments": bar_segments,
    }


def enumerate_reconstructions(cal):
    segs = cal["bar_segments"]
    c_nom = []
    for b_idx, y1, y2, fixed_c, _ in segs:
        if fixed_c is not None:
            c_nom.append(fixed_c)
        else:
            ymid = 0.5 * (y1 + y2)
            val = int(round(10.0 ** ((1644.70 - ymid) / 272.00)))
            c_nom.append(val)

    def enum_joint(y0_grid, sc_grid, bar_tol, occ_extra):
        sols = set()
        for y0 in y0_grid:
            for sc in sc_grid:
                if abs((y0 - sc) - 1372.5) > 1.0:
                    continue
                per_bin = []
                ok = True
                for b_idx, y1, y2, fixed_c, is_occ in segs:
                    if fixed_c is not None:
                        per_bin.append([fixed_c])
                        continue
                    ymid = 0.5 * (y1 + y2)
                    tol = bar_tol + (occ_extra if is_occ else 0.0)
                    cands = []
                    lo_c = max(1, c_nom[b_idx] - 6)
                    hi_c = c_nom[b_idx] + 6
                    for c_try in range(lo_c, hi_c + 1):
                        yp = y0 - sc * math.log10(c_try)
                        if abs(yp - ymid) <= tol:
                            cands.append(c_try)
                    if not cands:
                        ok = False
                        break
                    per_bin.append(cands)
                if not ok:
                    continue
                vary_idx = [i for i in range(30) if len(per_bin[i]) > 1]
                fixed_sum = sum(per_bin[i][0] for i in range(30) if len(per_bin[i]) == 1)

                def backtrack(pos, chosen, running_sum):
                    if pos == len(vary_idx):
                        if running_sum <= N_TOTAL:
                            tail = N_TOTAL - running_sum
                            vec = tuple(chosen.get(i, per_bin[i][0]) for i in range(30)) + (tail,)
                            sols.add(vec)
                        return
                    bi = vary_idx[pos]
                    for v in per_bin[bi]:
                        chosen[bi] = v
                        backtrack(pos + 1, chosen, running_sum + v)
                    del chosen[bi]

                backtrack(0, {}, fixed_sum)
        return sorted(sols)

    y0_e = cal["y0_exact_rng"]
    sc_e = cal["sc_exact_rng"]
    recons_v1 = enum_joint(np.linspace(y0_e[0], y0_e[1], 25), np.linspace(sc_e[0], sc_e[1], 20), 1.5, 0.5)
    recons_v2 = enum_joint(np.linspace(1644.0, 1645.0, 41), np.linspace(271.5, 272.5, 41), 1.5, 0.5)
    recons_v3 = enum_joint(np.linspace(1643.5, 1645.5, 41), np.linspace(271.0, 273.0, 41), 2.0, 0.5)

    outer_box = []
    for c0 in range(79, 84):
        for c1 in range(48, 51):
            for c2 in range(37, 40):
                vec = list(c_nom)
                vec[0] = c0
                vec[1] = c1
                vec[2] = c2
                vis_sum = sum(vec)
                if vis_sum <= N_TOTAL:
                    outer_box.append(tuple(vec) + (N_TOTAL - vis_sum,))
    outer_box.sort()
    assert set(recons_v1).issubset(set(recons_v2)), "V1 not subset of V2"
    assert set(recons_v2).issubset(set(recons_v3)), "V2 not subset of V3"
    assert set(recons_v3).issubset(set(outer_box)), "V3 not subset of OuterBox"
    return {
        "c_nominal_30": c_nom,
        "V1_exact19": recons_v1,
        "V2_maj05": recons_v2,
        "V3_maj10": recons_v3,
        "OuterBox35": outer_box,
    }


def nlogn_scalar(x):
    return 0.0 if x == 0 else float(x) * math.log(float(x))


def build_partition_equivalence_classes(recons):
    best_as = {}
    best_n0as = {}
    min_n = [N_TOTAL] * 13
    max_n = [0] * 13

    for rec in recons:
        c = rec[:30]
        n_tail = rec[30]
        pure = [c[0] + c[1]] + [c[2 * j + 1] for j in range(1, 12)] + [sum(c[25:30]) + n_tail]
        strad = [c[2 * (j + 1)] for j in range(12)]
        min_n[0] = min(min_n[0], pure[0])
        max_n[0] = max(max_n[0], pure[0] + strad[0])
        for j in range(1, 12):
            min_n[j] = min(min_n[j], pure[j])
            max_n[j] = max(max_n[j], pure[j] + strad[j - 1] + strad[j])
        min_n[12] = min(min_n[12], pure[12])
        max_n[12] = max(max_n[12], pure[12] + strad[11])

        a_cnt = N_TOTAL - pure[12]
        meta = (c[0], c[1], c[2], n_tail)
        for s0 in range(strad[0] + 1):
            n0 = pure[0] + s0
            dp = {(s0, 0): nlogn_scalar(n0)}
            back = [{(s0, 0): None}]
            for j in range(1, 12):
                new_dp = {}
                stj = {}
                for (sp, s_prev), cp in dp.items():
                    bw = pure[j] + strad[j - 1] - sp
                    for sj in range(strad[j] + 1):
                        nj = bw + sj
                        sn = s_prev + j * nj
                        val = cp + nlogn_scalar(nj)
                        key = (sj, sn)
                        if key not in new_dp or val < new_dp[key]:
                            new_dp[key] = val
                            stj[key] = (sp, s_prev)
                dp = new_dp
                back.append(stj)
            for (s11, s_prev), cp in dp.items():
                n12 = pure[12] + strad[11] - s11
                s_tot = s_prev + 12 * n12
                tot_nl = cp + nlogn_scalar(n12)
                ll_sat = tot_nl - N_TOTAL * math.log(N_TOTAL)
                u_hat = s_tot / float(a_cnt + s_tot)
                ll_mod = a_cnt * math.log(1.0 - u_hat) + s_tot * math.log(u_hat)
                dev_c = 2.0 * (ll_sat - ll_mod)

                if (a_cnt, s_tot) not in best_as or dev_c < best_as[(a_cnt, s_tot)][0]:
                    s_seq = [0] * 12
                    cur = (s11, s_prev)
                    s_seq[11] = s11
                    for j in range(11, 0, -1):
                        cur = back[j][cur]
                        s_seq[j - 1] = cur[0]
                    n_rec = [pure[0] + s_seq[0]]
                    for j in range(1, 12):
                        n_rec.append(pure[j] + strad[j - 1] - s_seq[j - 1] + s_seq[j])
                    n_rec.append(n12)
                    assert sum(n_rec) == N_TOTAL, "DP sum conservation failed"
                    best_as[(a_cnt, s_tot)] = (dev_c, n_rec, meta)

                if (n0, a_cnt, s_tot) not in best_n0as or tot_nl < best_n0as[(n0, a_cnt, s_tot)][0]:
                    s_seq = [0] * 12
                    cur = (s11, s_prev)
                    s_seq[11] = s11
                    for j in range(11, 0, -1):
                        cur = back[j][cur]
                        s_seq[j - 1] = cur[0]
                    n_rec = [pure[0] + s_seq[0]]
                    for j in range(1, 12):
                        n_rec.append(pure[j] + strad[j - 1] - s_seq[j - 1] + s_seq[j])
                    n_rec.append(n12)
                    best_n0as[(n0, a_cnt, s_tot)] = (tot_nl, n_rec, meta)

    return best_as, best_n0as, min_n, max_n


def solve_geom_left_batch(n0_arr, a_arr, s_arr):
    k1 = n0_arr.astype(np.float64)
    k2 = (a_arr - n0_arr).astype(np.float64)
    k3 = 50.0 * s_arr.astype(np.float64) - (float(N_TOTAL) - k1)
    u_init = np.clip(s_arr / np.maximum(a_arr + s_arr, 1.0), 1e-8, 1.0 - 1e-8)
    x = -np.log(u_init) / 50.0
    for _ in range(8):
        e49 = np.exp(49.0 * x)
        e50 = np.exp(50.0 * x)
        d49 = np.maximum(e49 - 1.0, 1e-30)
        d50 = np.maximum(e50 - 1.0, 1e-30)
        f_val = k3 - 49.0 * k1 / d49 - 50.0 * k2 / d50
        fp_val = (49.0 ** 2) * k1 * e49 / (d49 ** 2) + (50.0 ** 2) * k2 * e50 / (d50 ** 2)
        x = np.clip(x - f_val / np.maximum(fp_val, 1e-30), 1e-8, 5.0)
    q = np.exp(-x)
    p0 = np.maximum(1.0 - q ** 49, 1e-300)
    p1 = np.maximum(1.0 - q ** 50, 1e-300)
    ll_mod = k1 * np.log(p0) + k2 * np.log(p1) - k3 * x
    return x, q, ll_mod


def clopper_pearson_99(k, b_draws):
    lo = 0.0 if k == 0 else float(beta.ppf(0.005, k, b_draws - k + 1))
    hi = 1.0 if k == b_draws else float(beta.ppf(0.995, k + 1, b_draws - k))
    return lo, hi


def run_direct_bootstrap_13(n_vec, model, b_draws, seed):
    n_arr = np.asarray(n_vec, dtype=np.int64)
    assert int(n_arr.sum()) == N_TOTAL
    lut = np.zeros(N_TOTAL + 1, dtype=np.float64)
    ks = np.arange(1, N_TOTAL + 1)
    lut[1:] = ks * np.log(ks / float(N_TOTAL))
    j_arr = np.arange(13, dtype=np.int64)
    ll_sat_obs = float(lut[n_arr].sum())

    a_obs = int(N_TOTAL - n_arr[12])
    s_obs = int((n_arr * j_arr).sum())

    if model in ("cont", "geom_right"):
        u0 = s_obs / float(a_obs + s_obs)
        tau_hat = -10.0 / math.log(u0)
        ll_mod_obs = a_obs * math.log(1.0 - u0) + s_obs * math.log(u0)
        d_obs = 2.0 * (ll_sat_obs - ll_mod_obs)
        u_22 = math.exp(-10.0 / 22.0)
        d_22 = 2.0 * (ll_sat_obs - (a_obs * math.log(1.0 - u_22) + s_obs * math.log(u_22)))
        p0 = np.empty(13, dtype=np.float64)
        p0[:12] = (1.0 - u0) * (u0 ** np.arange(12))
        p0[12] = u0 ** 12
        rng = np.random.default_rng(seed)
        samp = rng.multinomial(N_TOTAL, p0, size=b_draws)
        as_s = N_TOTAL - samp[:, 12]
        ss_s = samp @ j_arr
        us_s = np.clip(ss_s / np.maximum(as_s + ss_s, 1e-15), 1e-15, 1.0 - 1e-15)
        llm_s = as_s * np.log(1.0 - us_s) + ss_s * np.log(us_s)
        lls_s = lut[samp].sum(axis=1)
        d_sim = 2.0 * (lls_s - llm_s)
    elif model == "geom_left":
        x_arr, q_arr, llm_arr = solve_geom_left_batch(
            np.array([n_arr[0]]), np.array([a_obs]), np.array([s_obs])
        )
        x0 = float(x_arr[0])
        q0 = float(q_arr[0])
        tau_hat = 0.2 / x0
        d_obs = 2.0 * (ll_sat_obs - float(llm_arr[0]))
        q_22 = math.exp(-0.2 / 22.0)
        k1 = float(n_arr[0])
        k2 = float(a_obs - n_arr[0])
        k3 = 50.0 * s_obs - float(N_TOTAL - n_arr[0])
        llm_22 = k1 * math.log(1.0 - q_22 ** 49) + k2 * math.log(1.0 - q_22 ** 50) + k3 * math.log(q_22)
        d_22 = 2.0 * (ll_sat_obs - llm_22)
        p0 = np.empty(13, dtype=np.float64)
        p0[0] = 1.0 - q0 ** 49
        for j in range(1, 12):
            p0[j] = (q0 ** (50 * j - 1)) * (1.0 - q0 ** 50)
        p0[12] = q0 ** 599
        rng = np.random.default_rng(seed)
        samp = rng.multinomial(N_TOTAL, p0, size=b_draws)
        n0_s = samp[:, 0]
        as_s = N_TOTAL - samp[:, 12]
        ss_s = samp @ j_arr
        _, _, llm_s = solve_geom_left_batch(n0_s, as_s, ss_s)
        lls_s = lut[samp].sum(axis=1)
        d_sim = 2.0 * (lls_s - llm_s)
    else:
        raise ValueError("Unknown model")

    exceed = int(np.sum(d_sim >= d_obs - 1e-12))
    pval = exceed / float(b_draws)
    se = math.sqrt(pval * (1.0 - pval) / float(b_draws))
    ci_lo, ci_hi = clopper_pearson_99(exceed, b_draws)
    return {
        "tau_hat": tau_hat,
        "d_obs": d_obs,
        "d_fixed22": d_22,
        "exceed": exceed,
        "b_draws": b_draws,
        "pval": pval,
        "mc_se": se,
        "ci99_lo": ci_lo,
        "ci99_hi": ci_hi,
        "mean_d_sim": float(np.mean(d_sim)),
    }


def compute_simultaneous_certificate(best_as, best_n0as, b_per_comp=200000, seed=SEED_CERT):
    lut = np.zeros(N_TOTAL + 1, dtype=np.float64)
    ks = np.arange(1, N_TOTAL + 1)
    lut[1:] = ks * np.log(ks / float(N_TOTAL))
    j_arr = np.arange(13, dtype=np.int64)
    rng = np.random.default_rng(seed)

    u_vals = [s / float(a + s) for (a, s) in best_as.keys()]
    u_lo = min(u_vals)
    u_hi = max(u_vals)
    u_mid = 0.5 * (u_lo + u_hi)
    u_grid = np.array([u_lo, u_mid, u_hi], dtype=np.float64)

    all_a_dom = []
    all_s_dom = []
    for m12 in range(N_TOTAL + 1):
        a_v = N_TOTAL - m12
        s_min = 12 * m12
        s_max = 12 * m12 + 11 * a_v
        s_rng = np.arange(s_min, s_max + 1, dtype=np.float64)
        all_a_dom.append(np.full_like(s_rng, float(a_v)))
        all_s_dom.append(s_rng)
    dom_a = np.concatenate(all_a_dom)
    dom_s = np.concatenate(all_s_dom)
    lq_dom = np.outer(dom_a, np.log(1.0 - u_grid)) + np.outer(dom_s, np.log(u_grid))
    mx_dom = np.max(lq_dom, axis=1, keepdims=True)
    lqm_dom = mx_dom[:, 0] + np.log(np.mean(np.exp(lq_dom - mx_dom), axis=1))

    samps_c = []
    for ug in u_grid:
        pg = np.empty(13, dtype=np.float64)
        pg[:12] = (1.0 - ug) * (ug ** np.arange(12))
        pg[12] = ug ** 12
        samps_c.append(rng.multinomial(N_TOTAL, pg, size=b_per_comp))
    samp_c = np.vstack(samps_c)
    n_tot_c = samp_c.shape[0]
    as_c = (N_TOTAL - samp_c[:, 12]).astype(np.float64)
    ss_c = (samp_c @ j_arr).astype(np.float64)
    us_c = np.clip(ss_c / np.maximum(as_c + ss_c, 1e-15), 1e-15, 1.0 - 1e-15)
    ds_c = 2.0 * (lut[samp_c].sum(axis=1) - (as_c * np.log(1.0 - us_c) + ss_c * np.log(us_c)))
    lqc = np.outer(as_c, np.log(1.0 - u_grid)) + np.outer(ss_c, np.log(u_grid))
    mxc = np.max(lqc, axis=1, keepdims=True)
    lq_mix_c = mxc[:, 0] + np.log(np.mean(np.exp(lqc - mxc), axis=1))

    min_d_as = min(v[0] for v in best_as.values())
    tail_c = ds_c >= min_d_as - 1e-12
    as_c_t = as_c[tail_c]
    ss_c_t = ss_c[tail_c]
    ds_c_t = ds_c[tail_c]
    lqm_c_t = lq_mix_c[tail_c]

    delta_each_as = 0.005 / float(len(best_as))
    ln2d_as = math.log(2.0 / delta_each_as)
    max_ub_as = 0.0
    max_est_as = 0.0
    worst_as_info = None
    global_msup_as = 0.0

    for (a_v, s_v), (d_min, n_rec, meta) in best_as.items():
        u_v = s_v / float(a_v + s_v)
        lp_dom = dom_a * math.log(1.0 - u_v) + dom_s * math.log(u_v)
        m_sup = float(np.max(np.exp(lp_dom - lqm_dom)))
        global_msup_as = max(global_msup_as, m_sup)
        lp_t = as_c_t * math.log(1.0 - u_v) + ss_c_t * math.log(u_v)
        w_t = np.exp(lp_t - lqm_c_t)
        assert float(np.max(w_t)) <= m_sup + 1e-9, "Weight exceeded analytical supremum"
        z_t = w_t * (ds_c_t >= d_min - 1e-12)
        sum_z = float(np.sum(z_t))
        sum_z2 = float(np.sum(z_t * z_t))
        mean_z = sum_z / float(n_tot_c)
        var_z = max(0.0, (sum_z2 - float(n_tot_c) * (mean_z ** 2)) / float(n_tot_c - 1))
        ub = mean_z + math.sqrt(2.0 * var_z * ln2d_as / n_tot_c) + (7.0 * m_sup * ln2d_as) / (3.0 * (n_tot_c - 1.0))
        if ub > max_ub_as:
            max_ub_as = ub
            max_est_as = mean_z
            worst_as_info = (a_v, s_v, -10.0 / math.log(u_v), d_min, mean_z, ub, m_sup, meta, n_rec)

    keys_g = list(best_n0as.keys())
    n0_k = np.array([k[0] for k in keys_g], dtype=np.int64)
    a_k = np.array([k[1] for k in keys_g], dtype=np.int64)
    s_k = np.array([k[2] for k in keys_g], dtype=np.int64)
    nl_k = np.array([best_n0as[k][0] for k in keys_g], dtype=np.float64)
    x_k, q_k, llm_k = solve_geom_left_batch(n0_k, a_k, s_k)
    d_min_g = 2.0 * (nl_k - N_TOTAL * math.log(N_TOTAL) - llm_k)

    x_lo = float(np.min(x_k))
    x_hi = float(np.max(x_k))
    x_mid = 0.5 * (x_lo + x_hi)
    x_grid = np.array([x_lo, x_mid, x_hi], dtype=np.float64)
    q_grid = np.exp(-x_grid)

    samps_g = []
    for qg in q_grid:
        pg = np.empty(13, dtype=np.float64)
        pg[0] = 1.0 - qg ** 49
        for j in range(1, 12):
            pg[j] = (qg ** (50 * j - 1)) * (1.0 - qg ** 50)
        pg[12] = qg ** 599
        samps_g.append(rng.multinomial(N_TOTAL, pg, size=b_per_comp))
    samp_g = np.vstack(samps_g)
    n_tot_g = samp_g.shape[0]
    n0_sg = samp_g[:, 0].astype(np.int64)
    as_sg = (N_TOTAL - samp_g[:, 12]).astype(np.int64)
    ss_sg = (samp_g @ j_arr).astype(np.int64)
    _, _, llm_sg = solve_geom_left_batch(n0_sg, as_sg, ss_sg)
    ds_g = 2.0 * (lut[samp_g].sum(axis=1) - llm_sg)

    k1_sg = n0_sg.astype(np.float64)
    k2_sg = (as_sg - n0_sg).astype(np.float64)
    k3_sg = 50.0 * ss_sg.astype(np.float64) - (float(N_TOTAL) - k1_sg)
    lqg = (
        np.outer(k1_sg, np.log(1.0 - q_grid ** 49))
        + np.outer(k2_sg, np.log(1.0 - q_grid ** 50))
        - np.outer(k3_sg, x_grid)
    )
    mxg = np.max(lqg, axis=1, keepdims=True)
    lq_mix_g = mxg[:, 0] + np.log(np.mean(np.exp(lqg - mxg), axis=1))

    def exact_msup_geom_x(xv):
        qv = math.exp(-xv)
        a_49 = math.log(1.0 - qv ** 49)
        a_50 = math.log(1.0 - qv ** 50)
        g_49 = np.log(1.0 - q_grid ** 49)
        g_50 = np.log(1.0 - q_grid ** 50)
        best_ratio = 0.0
        for n0_v in range(N_TOTAL + 1):
            rem = N_TOTAL - n0_v
            m12_arr = np.arange(rem + 1, dtype=np.float64)
            k2_arr = rem - m12_arr
            s_min_arr = 12.0 * m12_arr + k2_arr
            s_max_arr = 12.0 * m12_arr + 11.0 * k2_arr
            for s_bnd in (s_min_arr, s_max_arr):
                k3_arr = 50.0 * s_bnd - float(rem)
                lp = n0_v * a_49 + k2_arr * a_50 - k3_arr * xv
                lqm = (
                    n0_v * g_49[None, :]
                    + k2_arr[:, None] * g_50[None, :]
                    - k3_arr[:, None] * x_grid[None, :]
                )
                mx = np.max(lqm, axis=1, keepdims=True)
                lq_m = mx[:, 0] + np.log(np.mean(np.exp(lqm - mx), axis=1))
                rmax = float(np.max(np.exp(lp - lq_m)))
                if rmax > best_ratio:
                    best_ratio = rmax
        return best_ratio

    x_check_grid = np.linspace(x_lo, x_hi, 25)
    msup_g_vals = [exact_msup_geom_x(float(xv)) for xv in x_check_grid]
    global_msup_g = max(msup_g_vals) * 1.002

    min_d_g_all = float(np.min(d_min_g))
    tail_g = ds_g >= min_d_g_all - 1e-12
    k1_t = k1_sg[tail_g]
    k2_t = k2_sg[tail_g]
    k3_t = k3_sg[tail_g]
    ds_g_t = ds_g[tail_g]
    lqm_g_t = lq_mix_g[tail_g]

    delta_each_g = 0.005 / float(len(keys_g))
    ln2d_g = math.log(2.0 / delta_each_g)
    max_ub_g = 0.0
    worst_g_info = None

    log1m_q49 = np.log(1.0 - q_k ** 49)
    log1m_q50 = np.log(1.0 - q_k ** 50)
    chunk_sz = 1024
    for start in range(0, len(keys_g), chunk_sz):
        end = min(len(keys_g), start + chunk_sz)
        lp_chunk = (
            np.outer(k1_t, log1m_q49[start:end])
            + np.outer(k2_t, log1m_q50[start:end])
            - np.outer(k3_t, x_k[start:end])
        )
        w_chunk = np.exp(lp_chunk - lqm_g_t[:, None])
        assert float(np.max(w_chunk)) <= global_msup_g, "Geom-Left weight exceeded M_sup"
        ind_chunk = ds_g_t[:, None] >= (d_min_g[None, start:end] - 1e-12)
        z_chunk = w_chunk * ind_chunk
        sum_z = np.sum(z_chunk, axis=0)
        sum_z2 = np.sum(z_chunk * z_chunk, axis=0)
        mean_z_arr = sum_z / float(n_tot_g)
        var_z_arr = np.maximum(0.0, (sum_z2 - float(n_tot_g) * (mean_z_arr ** 2)) / float(n_tot_g - 1))
        ub_arr = (
            mean_z_arr
            + np.sqrt(2.0 * var_z_arr * ln2d_g / float(n_tot_g))
            + (7.0 * global_msup_g * ln2d_g) / (3.0 * float(n_tot_g - 1))
        )
        loc_best = int(np.argmax(ub_arr))
        if float(ub_arr[loc_best]) > max_ub_g:
            max_ub_g = float(ub_arr[loc_best])
            g_idx = start + loc_best
            k = keys_g[g_idx]
            worst_g_info = (
                k,
                0.2 / float(x_k[g_idx]),
                float(d_min_g[g_idx]),
                float(mean_z_arr[loc_best]),
                max_ub_g,
                best_n0as[k][2],
                best_n0as[k][1],
            )

    return {
        "n_draws_cont": n_tot_c,
        "n_classes_as": len(best_as),
        "msup_as": global_msup_as,
        "max_p_est_as": max_est_as,
        "fwer99_ub_as": max_ub_as,
        "worst_as_info": worst_as_info,
        "n_draws_geomL": n_tot_g,
        "n_classes_n0as": len(keys_g),
        "msup_geomL": global_msup_g,
        "fwer99_ub_geomL": max_ub_g,
        "worst_g_info": worst_g_info,
        "simultaneous_99_fwer_ub_all": max(max_ub_as, max_ub_g),
    }


def run_sensitivity_and_counterexamples(c_nom):
    lut = np.zeros(N_TOTAL + 1, dtype=np.float64)
    ks = np.arange(1, N_TOTAL + 1)
    lut[1:] = ks * np.log(ks / float(N_TOTAL))

    c31 = np.array(list(c_nom) + [1], dtype=np.int64)
    w_nat = 4.8815
    idx31 = np.arange(31, dtype=np.int64)
    a31 = int(N_TOTAL - c31[30])
    s31 = int((c31 * idx31).sum())
    u31 = s31 / float(a31 + s31)
    tau31 = -w_nat / math.log(u31)
    d31_obs = 2.0 * (float(lut[c31].sum()) - (a31 * math.log(1.0 - u31) + s31 * math.log(u31)))
    p31 = np.empty(31, dtype=np.float64)
    p31[:30] = (1.0 - u31) * (u31 ** np.arange(30))
    p31[30] = u31 ** 30
    rng31 = np.random.default_rng(SEED_CONT)
    b_sens = 100000
    samp31 = rng31.multinomial(N_TOTAL, p31, size=b_sens)
    as31 = N_TOTAL - samp31[:, 30]
    ss31 = samp31 @ idx31
    us31 = np.clip(ss31 / np.maximum(as31 + ss31, 1e-15), 1e-15, 1.0 - 1e-15)
    ds31 = 2.0 * (lut[samp31].sum(axis=1) - (as31 * np.log(1.0 - us31) + ss31 * np.log(us31)))
    p_nat31 = int(np.sum(ds31 >= d31_obs - 1e-12)) / float(b_sens)

    n7_min = np.array([184, 69, 29, 14, 13, 6, 9], dtype=np.int64)
    idx7 = np.arange(7, dtype=np.int64)
    a7 = int(N_TOTAL - n7_min[6])
    s7 = int((n7_min * idx7).sum())
    u7 = s7 / float(a7 + s7)
    tau7 = -20.0 / math.log(u7)
    d7_obs = 2.0 * (float(lut[n7_min].sum()) - (a7 * math.log(1.0 - u7) + s7 * math.log(u7)))
    p7 = np.empty(7, dtype=np.float64)
    p7[:6] = (1.0 - u7) * (u7 ** np.arange(6))
    p7[6] = u7 ** 6
    samp7 = rng31.multinomial(N_TOTAL, p7, size=b_sens)
    as7 = N_TOTAL - samp7[:, 6]
    ss7 = samp7 @ idx7
    us7 = np.clip(ss7 / np.maximum(as7 + ss7, 1e-15), 1e-15, 1.0 - 1e-15)
    ds7 = 2.0 * (lut[samp7].sum(axis=1) - (as7 * np.log(1.0 - us7) + ss7 * np.log(us7)))
    p_wide7 = int(np.sum(ds7 >= d7_obs - 1e-12)) / float(b_sens)

    n_v1 = np.array([131, 56, 39, 27, 17, 12, 8, 6, 5, 6, 5, 3, 9], dtype=np.int64)
    n_prop = np.array([132, 54, 37, 31, 13, 14, 7, 5, 6, 6, 5, 3, 11], dtype=np.int64)
    edges13 = np.arange(0.0, 130.0, 10.0)
    ll_sat_v1 = float(lut[n_v1].sum())
    ll_sat_pr = float(lut[n_prop].sum())

    def nll_2state_alt(params):
        w1, t1, t2 = params
        p1 = np.empty(13)
        p2 = np.empty(13)
        p1[:12] = np.exp(-edges13[:-1] / t1) - np.exp(-edges13[1:] / t1)
        p1[12] = np.exp(-120.0 / t1)
        p2[:12] = np.exp(-edges13[:-1] / t2) - np.exp(-edges13[1:] / t2)
        p2[12] = np.exp(-120.0 / t2)
        pm = np.maximum(w1 * p1 + (1.0 - w1) * p2, 1e-300)
        return -float(np.sum(n_v1 * np.log(pm)))

    res_alt = minimize(
        nll_2state_alt,
        [0.5, 11.0, 43.0],
        bounds=[(157.5 / 324.0, 166.5 / 324.0), (1.0, 150.0), (5.0, 300.0)],
    )
    d_alt = 2.0 * (ll_sat_v1 + float(res_alt.fun))

    def nll_9trace(params):
        tf, ts = params
        if tf <= 0.5 or ts <= tf:
            return 1e18
        wf = (2.0 / tf) / (2.0 / tf + 7.0 / ts)
        p1 = np.empty(13)
        p2 = np.empty(13)
        p1[:12] = np.exp(-edges13[:-1] / tf) - np.exp(-edges13[1:] / tf)
        p1[12] = np.exp(-120.0 / tf)
        p2[:12] = np.exp(-edges13[:-1] / ts) - np.exp(-edges13[1:] / ts)
        p2[12] = np.exp(-120.0 / ts)
        pm = np.maximum(wf * p1 + (1.0 - wf) * p2, 1e-300)
        return -float(np.sum(n_prop * np.log(pm)))

    res_9tr = minimize(nll_9trace, [12.0, 47.0], method="Nelder-Mead")
    d_9tr = 2.0 * (ll_sat_pr + float(res_9tr.fun))

    return {
        "native31_tau": tau31,
        "native31_d": d31_obs,
        "native31_p": p_nat31,
        "wide7_tau": tau7,
        "wide7_d_min": d7_obs,
        "wide7_p": p_wide7,
        "alt2_params": tuple(float(v) for v in res_alt.x),
        "alt2_d": d_alt,
        "mix9_params": tuple(float(v) for v in res_9tr.x),
        "mix9_d": d_9tr,
    }


def run_self_checks(parsed, cal, recons, best_as, cert):
    assert parsed["pdf_sha256"] == "6fd9ebba3ef7ff8e502e7278034344c8a738954fb5b655b16e53d45bb1e4fbf5"
    assert parsed["rgb_sha256"] == "cc8cf2905553d9261b1908def65878759649e7746dfe0e8b287383b962829a1a"
    assert int(parsed["mask_p"].sum()) == 24788, "MASK P pixel count mismatch"
    assert int(parsed["mask_k"].sum()) == 12195, "MASK K pixel count mismatch"
    assert sum(recons["c_nominal_30"]) == 323, "Nominal 30 visible bins must sum to 323"
    assert len(recons["V1_exact19"]) == 6
    assert len(recons["V2_maj05"]) == 15
    assert len(recons["V3_maj10"]) == 19
    assert len(recons["OuterBox35"]) == 35

    w_t0 = 100.0 * 0.5 * sum(cal["wpx_rng"]) / (4011.5 - 0.5 * sum(cal["xe0_rng"]))
    assert 4.86 < w_t0 < 4.90, "Native bin width check failed"

    (a_t, s_t), (d_closed, n_t, _) = min(best_as.items(), key=lambda kv: kv[1][0])
    u_closed = s_t / float(a_t + s_t)
    tau_closed = -10.0 / math.log(u_closed)
    score_u = -a_t / (1.0 - u_closed) + s_t / u_closed
    assert abs(score_u) < 1e-11, "Analytical score equation residual too large"
    edges13 = np.arange(0.0, 130.0, 10.0)
    n_arr = np.array(n_t, dtype=np.float64)

    def nll_num(tau):
        p = np.empty(13)
        p[:12] = np.exp(-edges13[:-1] / tau) - np.exp(-edges13[1:] / tau)
        p[12] = np.exp(-120.0 / tau)
        return -float(np.sum(n_arr * np.log(np.maximum(p, 1e-300))))

    res_num = minimize_scalar(nll_num, bounds=(5.0, 100.0), method="bounded", options={"xatol": 1e-12})
    assert abs(res_num.x - tau_closed) < 1e-5, "Closed-form vs numerical MLE mismatch"
    m = n_arr > 0
    ll_sat = float(np.sum(n_arr[m] * np.log(n_arr[m] / float(N_TOTAL))))
    d_num = 2.0 * (ll_sat + float(res_num.fun))
    assert abs(d_num - d_closed) < 1e-10, "Closed-form vs numerical deviance mismatch"

    x_g, q_g, _ = solve_geom_left_batch(np.array([n_t[0]]), np.array([a_t]), np.array([s_t]))
    xv = float(x_g[0])
    grad = (50.0 * s_t - float(N_TOTAL - n_t[0])) - 49.0 * n_t[0] / (math.exp(49.0 * xv) - 1.0) - 50.0 * (a_t - n_t[0]) / (math.exp(50.0 * xv) - 1.0)
    assert abs(grad) < 1e-9, "Geom-Left Newton score residual too large"
    assert cert["simultaneous_99_fwer_ub_all"] < ALPHA_LOCK, "Simultaneous 99% FWER bound crossed 0.01"


def main():
    in_path = sys.argv[1] if len(sys.argv) > 1 else "mt01_raw.txt"
    with open(os.path.abspath(__file__), "rb") as fs:
        self_sha = hashlib.sha256(fs.read()).hexdigest()

    parsed = parse_mt01_file(in_path)
    cal = calibrate_axes_and_bars(parsed["mask_p"], parsed["mask_k"])
    recons = enumerate_reconstructions(cal)
    best_as, best_n0as, min_n, max_n = build_partition_equivalence_classes(recons["OuterBox35"])
    best_as_v1, _, _, _ = build_partition_equivalence_classes(recons["V1_exact19"])

    print("=== MT01 / 01 VERIFICATION SUITE CONSOLE LOG ===")
    print(f"Script SHA256           : {self_sha}")
    print(f"Input file              : {in_path} ({parsed['bytes_len']} bytes)")
    print(f"Input SHA256 (file)     : {parsed['sha256_file']}")
    print(f"Input SHA256 (stripped) : {parsed['sha256_stripped']}")
    print(f"Header PDF SHA256       : {parsed['pdf_sha256']}")
    print(f"Header RGB SHA256       : {parsed['rgb_sha256']}")
    print(f"MASK P / MASK K pixels  : {int(parsed['mask_p'].sum())} / {int(parsed['mask_k'].sum())}")

    xe0_mid = 0.5 * sum(cal["xe0_rng"])
    wpx_mid = 0.5 * sum(cal["wpx_rng"])
    w_sec_t0 = 100.0 * wpx_mid / (4011.5 - xe0_mid)
    print("\n--- GEOMETRIC CALIBRATION & NATIVE BIN DECODING ---")
    print(f"Y-axis 19-tick exact y0 : [{cal['y0_exact_rng'][0]:.3f}, {cal['y0_exact_rng'][1]:.3f}] px")
    print(f"Y-axis 19-tick exact S  : [{cal['sc_exact_rng'][0]:.3f}, {cal['sc_exact_rng'][1]:.3f}] px/decade")
    print(f"X-axis Edge0 center     : [{cal['xe0_rng'][0]:.4f}, {cal['xe0_rng'][1]:.4f}] px")
    print(f"Native bin width (px)   : [{cal['wpx_rng'][0]:.5f}, {cal['wpx_rng'][1]:.5f}] px")
    print(f"Native bin width (t0=0) : {w_sec_t0:.4f} s (Edge20={20*w_sec_t0:.2f} s < 100 s; Edge30={30*w_sec_t0:.2f} s)")
    print(f"Nominal 30 visible bins : {recons['c_nominal_30']} (sum={sum(recons['c_nominal_30'])})")
    print(f"Compatible 324-sum sets : V1={len(recons['V1_exact19'])}, V2={len(recons['V2_maj05'])}, V3={len(recons['V3_maj10'])}, OuterBox={len(recons['OuterBox35'])}")
    print(f"13-bin min counts       : {min_n}")
    print(f"13-bin max counts       : {max_n}")
    print(f"Equivalence classes     : {len(best_as)} (A,S) pairs; {len(best_n0as)} (n0,A,S) triples")

    n_prop = [132, 54, 37, 31, 13, 14, 7, 5, 6, 6, 5, 3, 11]
    _, (d_v1_min, n_v1_opt, meta_v1) = min(best_as_v1.items(), key=lambda kv: kv[1][0])
    _, (d_box_min, n_box_opt, meta_box) = min(best_as.items(), key=lambda kv: kv[1][0])

    print("\n--- DIRECT REFITTED PARAMETRIC BOOTSTRAPS (B = 200,000 EACH) ---")
    cases = [
        ("Nominal-Proportional (81,49,38,tail=1)", n_prop),
        (f"Strict-V1-MinDeviance {meta_v1}", n_v1_opt),
        (f"OuterBox-GlobalMinDev {meta_box}", n_box_opt),
    ]
    for label, nv in cases:
        print(f"Case: {label} -> n13={nv}")
        for mod, sd in [("cont", SEED_CONT), ("geom_right", SEED_CONT), ("geom_left", SEED_GEOM)]:
            res = run_direct_bootstrap_13(nv, mod, 200000, sd)
            print(
                f"  [{mod:10s} seed={sd}] tau_hat={res['tau_hat']:.4f}s | D_obs={res['d_obs']:.4f} "
                f"(D_22s={res['d_fixed22']:.4f}) | exceed={res['exceed']}/{res['b_draws']} | "
                f"p={res['pval']:.6f} +- {res['mc_se']:.6f} | 99% CI=[{res['ci99_lo']:.6f}, {res['ci99_hi']:.6f}]"
            )

    cert = compute_simultaneous_certificate(best_as, best_n0as, b_per_comp=200000, seed=SEED_CERT)
    w_as = cert["worst_as_info"]
    w_gl = cert["worst_g_info"]
    print("\n--- SIMULTANEOUS 99% FWER CERTIFICATE COVERING ALL RECONSTRUCTIONS & PARTITIONS ---")
    print(
        f"Cont & Geom-Right ({cert['n_classes_as']} classes, B_mix={cert['n_draws_cont']}, M_sup={cert['msup_as']:.4f}): "
        f"sup p_est={w_as[4]:.6f}, simultaneous 99.5% FWER upper={cert['fwer99_ub_as']:.6f} "
        f"[at A={w_as[0]}, S={w_as[1]}, tau={w_as[2]:.4f}s, D_min={w_as[3]:.4f}, meta={w_as[7]}]"
    )
    print(
        f"Geom-Left ({cert['n_classes_n0as']} classes, B_mix={cert['n_draws_geomL']}, M_sup={cert['msup_geomL']:.4f}): "
        f"sup p_est={w_gl[3]:.6f}, simultaneous 99.5% FWER upper={cert['fwer99_ub_geomL']:.6f} "
        f"[at key={w_gl[0]}, tau={w_gl[1]:.4f}s, D_min={w_gl[2]:.4f}, meta={w_gl[5]}]"
    )
    print(f"Combined 99.0% simultaneous FWER upper bound across ALL models & inputs: {cert['simultaneous_99_fwer_ub_all']:.6f} < {ALPHA_LOCK}")

    sens = run_sensitivity_and_counterexamples(recons["c_nominal_30"])
    print("\n--- SENSITIVITY & PHYSICAL COUNTEREXAMPLE SUMMARY ---")
    print(f"Native 31-bin (no rebinning, B=100,000): tau_hat={sens['native31_tau']:.4f}s, D_obs={sens['native31_d']:.4f}, p_boot={sens['native31_p']:.6f}")
    print(f"20s 7-bin min-deviance (B=100,000)     : tau_hat={sens['wide7_tau']:.4f}s, D_min={sens['wide7_d_min']:.4f}, p_boot={sens['wide7_p']:.6f}")
    print(f"Counterexample 1 (Alternating 2-state Markov, w={sens['alt2_params'][0]:.3f}): tau_+={sens['alt2_params'][1]:.2f}s, tau_-={sens['alt2_params'][2]:.2f}s -> D={sens['alt2_d']:.4f} (chi2_df10 p={chi2.sf(sens['alt2_d'], 10):.4f})")
    print(f"Counterexample 2 (9-trace equal-W Poisson mix, 2 fast + 7 slow)         : tau_f={sens['mix9_params'][0]:.2f}s, tau_s={sens['mix9_params'][1]:.2f}s -> D={sens['mix9_d']:.4f} (chi2_df10 p={chi2.sf(sens['mix9_d'], 10):.4f})")

    run_self_checks(parsed, cal, recons, best_as, cert)
    print("\n[SELF-CHECK] ALL ASSERTIONS PASSED.")
    print("[VERDICT] PASS (SINGLE-EXPONENTIAL I.I.D. COMPLETE-INTERVAL HYPOTHESIS REJECTED AT LOCKED THRESHOLD 0.01)")


if __name__ == "__main__":
    main()
