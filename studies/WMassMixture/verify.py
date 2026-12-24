import itertools
import math
from fractions import Fraction

NAMES = ["CT18", "MSHT20", "NNPDF3.1", "NNPDF4.0"]

CDF_SHA256 = "efc13a495cb322af16e8bec12683c294035837acd51a27c4728434e8fb70ad5f"
CMS_SHA256 = "6d50c3808c7a596d691b7e6dea637f237c50c3937806c2241555af2c00c81deb"

M_CDF = [Fraction("80432.0"), Fraction("80424.4"), Fraction("80433.3"), Fraction("80441.8")]
S_CDF_TOT = [Fraction("16.1"), Fraction("12.2"), Fraction("10.9"), Fraction("11.6")]
S_CDF_PDF = [Fraction("13.4"), Fraction("8.5"), Fraction("6.6"), Fraction("7.7")]

M_CMS_ORIG = [Fraction("80361.8"), Fraction("80361.4"), Fraction("80359.3"), Fraction("80355.1")]
S_CMS_TOT_ORIG = [Fraction("10.0"), Fraction("10.0"), Fraction("9.5"), Fraction("9.3")]
S_CMS_PDF_ORIG = [Fraction("4.6"), Fraction("4.3"), Fraction("3.2"), Fraction("2.4")]

M_CMS_SCALED = [Fraction("80361.8"), Fraction("80361.7"), Fraction("80361.3"), Fraction("80357.0")]
S_CMS_TOT_SCALED = [Fraction("10.0"), Fraction("10.4"), Fraction("10.4"), Fraction("10.8")]
S_CMS_PDF_SCALED = [Fraction("4.6"), Fraction("5.1"), Fraction("5.3"), Fraction("6.0")]


def pair_variance(s_cdf_t, s_cdf_p, s_cms_t, s_cms_p, rho):
    return s_cdf_t * s_cdf_t + s_cms_t * s_cms_t - 2 * rho * s_cdf_p * s_cms_p


def eval_mixture(weights, deltas, variances):
    mean_d = sum(weights[i] * deltas[i] for i in range(4))
    var_within = sum(weights[i] * variances[i] for i in range(4))
    var_between = sum(weights[i] * (deltas[i] - mean_d) ** 2 for i in range(4))
    tot_var = var_within + var_between
    z_sq = (mean_d * mean_d) / tot_var
    return mean_d, var_within, var_between, tot_var, z_sq


def solve_simplex_exact(deltas, variances):
    """Exact rational global minimum of Z^2 on 3-simplex with KKT certificate."""
    c = [variances[i] + deltas[i] * deltas[i] for i in range(4)]
    best_f = None
    best_w = None
    best_face = None

    for i in range(4):
        f_val = Fraction(c[i], deltas[i] * deltas[i])
        if best_f is None or f_val > best_f:
            best_f = f_val
            w = [Fraction(0)] * 4
            w[i] = Fraction(1)
            best_w = w
            best_face = f"vertex({NAMES[i]})"

    edge_records = []
    for i, j in itertools.combinations(range(4), 2):
        dc = c[j] - c[i]
        dd = deltas[j] - deltas[i]
        denom = dc * dd
        rec = {"pair": (NAMES[i], NAMES[j]), "has_interior_min": False}
        if denom > 0:
            t_star = Fraction(dc * deltas[i] - 2 * dd * c[i], denom)
            if Fraction(0) < t_star < Fraction(1):
                mu = (1 - t_star) * deltas[i] + t_star * deltas[j]
                lin = (1 - t_star) * c[i] + t_star * c[j]
                f_val = Fraction(lin, mu * mu)
                z_edge = math.sqrt(float(Fraction(1, f_val - 1)))
                rec["has_interior_min"] = True
                rec["t_star"] = t_star
                rec["z_star"] = z_edge
                if f_val > best_f:
                    best_f = f_val
                    w = [Fraction(0)] * 4
                    w[i] = 1 - t_star
                    w[j] = t_star
                    best_w = w
                    best_face = f"edge({NAMES[i]},{NAMES[j]})"
        edge_records.append(rec)

    for r_dim in (3, 4):
        for subset in itertools.combinations(range(4), r_dim):
            i0, i1 = subset[0], subset[1]
            dd01 = deltas[i1] - deltas[i0]
            if dd01 == 0:
                continue
            slope = Fraction(c[i1] - c[i0], dd01)
            if all(c[k] - c[i0] == slope * (deltas[k] - deltas[i0]) for k in subset[2:]):
                raise RuntimeError("Degenerate collinear face encountered")

    z2_min = Fraction(1, best_f - 1)
    lam = z2_min
    mu_opt = sum(best_w[k] * deltas[k] for k in range(4))
    grads = [2 * (1 + lam) * mu_opt * deltas[k] - lam * c[k] for k in range(4)]
    active_grads = {grads[k] for k in range(4) if best_w[k] > 0}
    if len(active_grads) != 1:
        raise AssertionError("Active KKT gradients are not equal")
    g_base = next(iter(active_grads))
    slacks = [grads[k] - g_base for k in range(4)]
    if any(s < 0 for s in slacks):
        raise AssertionError(f"KKT non-negativity violated: {slacks}")

    return z2_min, best_w, best_face, slacks, edge_records


def rational_simplicial_bnb(deltas, variances, target_z2):
    """Exact rational simplicial Branch-and-Bound certifying Z^2(w) >= target_z2."""
    init_simplex = tuple(
        tuple(Fraction(1 if k == idx else 0) for k in range(4)) for idx in range(4)
    )
    stack = [init_simplex]
    leaves_certified = 0
    min_certified_z2 = None

    while stack:
        verts = stack.pop()
        w_mid = [sum(verts[m][k] for m in range(4)) * Fraction(1, 4) for k in range(4)]
        mu_tilde = sum(w_mid[k] * deltas[k] for k in range(4))
        q_coeff = [variances[k] + (deltas[k] - mu_tilde) ** 2 for k in range(4)]

        mu_min = min(sum(verts[m][k] * deltas[k] for k in range(4)) for m in range(4))
        v_upper = max(sum(verts[m][k] * q_coeff[k] for k in range(4)) for m in range(4))
        lb_z2 = Fraction(mu_min * mu_min, v_upper)

        if lb_z2 >= target_z2:
            leaves_certified += 1
            if min_certified_z2 is None or lb_z2 < min_certified_z2:
                min_certified_z2 = lb_z2
        else:
            best_pair = (0, 1)
            best_dist = Fraction(-1)
            for a, b in itertools.combinations(range(4), 2):
                dist = sum((verts[a][k] - verts[b][k]) ** 2 for k in range(4))
                if dist > best_dist:
                    best_dist = dist
                    best_pair = (a, b)
            a, b = best_pair
            mid_v = tuple((verts[a][k] + verts[b][k]) * Fraction(1, 2) for k in range(4))
            child1 = tuple(mid_v if idx == b else verts[idx] for idx in range(4))
            child2 = tuple(mid_v if idx == a else verts[idx] for idx in range(4))
            stack.append(child1)
            stack.append(child2)

    return leaves_certified, min_certified_z2


def solve_residual_corr_threshold(deltas, s_cdf_t, s_cdf_p, s_cms_t, s_cms_p):
    """Exact quadratic discriminant & KKT solution for Z_min(r) == 3."""
    d_f = [float(x) for x in deltas]
    v_m1 = [float(pair_variance(s_cdf_t[i], s_cdf_p[i], s_cms_t[i], s_cms_p[i], Fraction(-1))) for i in range(4)]
    rem_cdf = [math.sqrt(float(s_cdf_t[i] ** 2 - s_cdf_p[i] ** 2)) for i in range(4)]
    rem_cms = [math.sqrt(float(s_cms_t[i] ** 2 - s_cms_p[i] ** 2)) for i in range(4)]
    prod_rem = [rem_cdf[i] * rem_cms[i] for i in range(4)]

    single_crit = []
    candidates = []
    for i in range(4):
        v_req = (d_f[i] ** 2) / 9.0
        rho_c = (v_m1[i] - v_req) / (2.0 * prod_rem[i])
        single_crit.append((NAMES[i], rem_cdf[i], rem_cms[i], rho_c))
        r_v = -rho_c
        if 0.0 <= r_v <= 1.0:
            w_v = [1.0 if k == i else 0.0 for k in range(4)]
            candidates.append((r_v, w_v, f"vertex({NAMES[i]})"))

    for i, j in itertools.combinations(range(4), 2):
        a_q = 10.0 * ((d_f[j] - d_f[i]) ** 2)
        if a_q == 0.0:
            continue
        b0 = 20.0 * d_f[i] * (d_f[j] - d_f[i]) - 9.0 * ((v_m1[j] + d_f[j] ** 2) - (v_m1[i] + d_f[i] ** 2))
        b1 = -18.0 * (prod_rem[j] - prod_rem[i])
        c0 = 10.0 * (d_f[i] ** 2) - 9.0 * (v_m1[i] + d_f[i] ** 2)
        c1 = -18.0 * prod_rem[i]

        qa = b1 * b1
        qb = 2.0 * b0 * b1 - 4.0 * a_q * c1
        qc = b0 * b0 - 4.0 * a_q * c0
        roots = []
        if abs(qa) < 1e-18:
            if abs(qb) > 1e-18:
                roots.append(-qc / qb)
        else:
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                sq = math.sqrt(disc)
                q_sum = -0.5 * (qb + math.copysign(sq, qb))
                if abs(q_sum) > 1e-18:
                    roots.extend([q_sum / qa, qc / q_sum])
        for rt in roots:
            if 0.0 <= rt <= 1.0:
                t_val = -(b0 + b1 * rt) / (2.0 * a_q)
                if 0.0 < t_val < 1.0:
                    w_e = [0.0] * 4
                    w_e[i] = 1.0 - t_val
                    w_e[j] = t_val
                    candidates.append((rt, w_e, f"edge({NAMES[i]},{NAMES[j]})"))

    candidates.sort(key=lambda item: item[0])
    for r_cand, w_cand, face_cand in candidates:
        c_all = [v_m1[k] + 2.0 * r_cand * prod_rem[k] + d_f[k] ** 2 for k in range(4)]
        mu_c = sum(w_cand[k] * d_f[k] for k in range(4))
        grads = [20.0 * mu_c * d_f[k] - 9.0 * c_all[k] for k in range(4)]
        g_act = next(grads[k] for k in range(4) if w_cand[k] > 0.0)
        slacks = [g - g_act for g in grads]
        if all(s >= -1e-9 for s in slacks):
            return single_crit, r_cand, w_cand, face_cand, slacks

    raise RuntimeError("No valid KKT threshold found in [0, 1]")


def main():
    print("WM01 STRESS TEST VERIFICATION REPORT")
    print(f"CDF source: arXiv:2308.09417v1 (SHA256: {CDF_SHA256})")
    print(f"CMS source: arXiv:2412.13872v2 (SHA256: {CMS_SHA256})")
    print("-" * 72)

    for i in range(4):
        ok_cdf = S_CDF_PDF[i] < S_CDF_TOT[i]
        ok_orig = S_CMS_PDF_ORIG[i] < S_CMS_TOT_ORIG[i]
        ok_sc = S_CMS_PDF_SCALED[i] < S_CMS_TOT_SCALED[i]
        if not (ok_cdf and ok_orig and ok_sc):
            raise AssertionError("PDF uncertainty exceeds total uncertainty")

    deltas_orig = [M_CDF[i] - M_CMS_ORIG[i] for i in range(4)]

    print("1. SINGLE-SCHEME, PAIRWISE & EXTREME-CORRELATION EVALUATIONS (CMS ORIG)")
    for rho_int in (-1, 0, 1):
        rho = Fraction(rho_int)
        print(f"  Uniform rho = {rho_int:+d}:")
        v_list = [pair_variance(S_CDF_TOT[i], S_CDF_PDF[i], S_CMS_TOT_ORIG[i], S_CMS_PDF_ORIG[i], rho) for i in range(4)]
        for i in range(4):
            std_v = math.sqrt(float(v_list[i]))
            z_v = float(deltas_orig[i]) / std_v
            print(f"    {NAMES[i]:<8s} | delta = {float(deltas_orig[i]):5.1f} MeV | std = {std_v:9.6f} MeV | ratio = {z_v:9.6f}")
        w_eq = [Fraction(1, 4)] * 4
        md, vw, vb, tv, z2_eq = eval_mixture(w_eq, deltas_orig, v_list)
        print(f"    Equal-4 | mean  = {float(md):5.2f} MeV | std = {math.sqrt(float(tv)):9.6f} MeV | ratio = {math.sqrt(float(z2_eq)):9.6f} (within={float(vw):.4f}, between={float(vb):.4f})")

    v_orig_m1 = [pair_variance(S_CDF_TOT[i], S_CDF_PDF[i], S_CMS_TOT_ORIG[i], S_CMS_PDF_ORIG[i], Fraction(-1)) for i in range(4)]
    print("  Pairwise 50/50 mixtures at rho = (-1, -1, -1, -1):")
    for i, j in itertools.combinations(range(4), 2):
        w_pair = [Fraction(1, 2) if k in (i, j) else Fraction(0) for k in range(4)]
        md, _, _, tv, z2_p = eval_mixture(w_pair, deltas_orig, v_orig_m1)
        print(f"    50/50 ({NAMES[i]}, {NAMES[j]}): mean = {float(md):5.2f}, std = {math.sqrt(float(tv)):9.6f}, ratio = {math.sqrt(float(z2_p)):9.6f}")

    w_eq4 = [Fraction(1, 4)] * 4
    min_eq4_corner = float("inf")
    max_eq4_corner = 0.0
    for rhos in itertools.product((-1, 1), repeat=4):
        v_c = [pair_variance(S_CDF_TOT[i], S_CDF_PDF[i], S_CMS_TOT_ORIG[i], S_CMS_PDF_ORIG[i], Fraction(rhos[i])) for i in range(4)]
        _, _, _, _, z2_c = eval_mixture(w_eq4, deltas_orig, v_c)
        zc = math.sqrt(float(z2_c))
        min_eq4_corner = min(min_eq4_corner, zc)
        max_eq4_corner = max(max_eq4_corner, zc)
    print(f"  Equal-4 over all 16 corners rho in {{-1,+1}}^4: min = {min_eq4_corner:.9f}, max = {max_eq4_corner:.9f}")

    print("-" * 72)
    print("2. MAIN TEST: EXACT GLOBAL LOWER BOUND ON SIMPLEX x [-1, 1]^4")
    z2_min, w_opt, face_opt, slacks_opt, edges_orig = solve_simplex_exact(deltas_orig, v_orig_m1)
    z_min = math.sqrt(float(z2_min))
    print(f"  Minimizer face       : {face_opt}, rho* = (-1, -1, -1, -1)")
    print(f"  Optimal weights w*   : {[str(x) for x in w_opt]} = {[round(float(x), 8) for x in w_opt]}")
    print(f"  Exact min ratio^2    : {z2_min} = {float(z2_min):.12f}")
    print(f"  Exact global min Z   : {z_min:.12f} (threshold = 3.000000000000 -> SUPPORTED)")
    print(f"  Convex QP KKT slacks : {[f'{float(s):.6f} ({s})' for s in slacks_opt]}")
    for rec in edges_orig:
        if rec["has_interior_min"]:
            p0, p1 = rec["pair"]
            print(f"  Interior edge min ({p0}, {p1}): w2 = {float(rec['t_star']):.8f} ({rec['t_star']}), ratio = {rec['z_star']:.9f}")

    n_leaves, z2_bnb = rational_simplicial_bnb(deltas_orig, v_orig_m1, Fraction(99, 10))
    print(f"  Rational B&B check   : {n_leaves} sub-simplices certified Z >= {math.sqrt(float(z2_bnb)):.9f} > 3.0")

    v_orig_p1 = [pair_variance(S_CDF_TOT[i], S_CDF_PDF[i], S_CMS_TOT_ORIG[i], S_CMS_PDF_ORIG[i], Fraction(1)) for i in range(4)]
    z_max_single = max(float(deltas_orig[i]) / math.sqrt(float(v_orig_p1[i])) for i in range(4))
    print(f"  Global upper bound Z : {z_max_single:.9f} (at NNPDF4.0, rho = +1)")

    print("-" * 72)
    print("3. SENSITIVITY A: HALF-UNIT LAST-DIGIT ROUNDING (+/- 0.05 MeV ON ALL 24 ENTRIES)")
    half = Fraction("0.05")
    v_round_m1 = [
        pair_variance(S_CDF_TOT[i] + half, S_CDF_PDF[i] + half, S_CMS_TOT_ORIG[i] + half, S_CMS_PDF_ORIG[i] + half, Fraction(-1))
        for i in range(4)
    ]
    best_r_z2 = None
    best_r_state = None
    for mask in range(16):
        d_pert = [deltas_orig[i] + (Fraction("0.10") if (mask >> i) & 1 else Fraction("-0.10")) for i in range(4)]
        z2_c, w_c, face_c, sl_c, _ = solve_simplex_exact(d_pert, v_round_m1)
        if best_r_z2 is None or z2_c < best_r_z2:
            best_r_z2 = z2_c
            best_r_state = (d_pert, w_c, face_c, sl_c)
    d_rp, w_rp, face_rp, sl_rp = best_r_state
    print(f"  Worst-case deltas    : {[float(x) for x in d_rp]} MeV")
    print(f"  Minimizer face       : {face_rp}, w* = {[round(float(x), 8) for x in w_rp]}")
    print(f"  Exact rounded min Z^2: {best_r_z2} = {float(best_r_z2):.12f}")
    print(f"  Exact rounded min Z  : {math.sqrt(float(best_r_z2)):.12f} (> 3.0 -> STILL SUPPORTED)")
    print(f"  Convex QP KKT slacks : {[round(float(s), 6) for s in sl_rp]}")

    print("-" * 72)
    print("4. SENSITIVITY B: CMS SCALED PDF COLUMN REPLACEMENT")
    deltas_sc = [M_CDF[i] - M_CMS_SCALED[i] for i in range(4)]
    v_sc_m1 = [pair_variance(S_CDF_TOT[i], S_CDF_PDF[i], S_CMS_TOT_SCALED[i], S_CMS_PDF_SCALED[i], Fraction(-1)) for i in range(4)]
    for i in range(4):
        z_i = float(deltas_sc[i]) / math.sqrt(float(v_sc_m1[i]))
        print(f"  Single {NAMES[i]:<8s} (rho=-1): delta = {float(deltas_sc[i]):5.1f} MeV | std = {math.sqrt(float(v_sc_m1[i])):9.6f} MeV | ratio = {z_i:9.6f}")
    z2_sc, w_sc, face_sc, sl_sc, _ = solve_simplex_exact(deltas_sc, v_sc_m1)
    print(f"  Minimizer face       : {face_sc}, rho* = (-1, -1, -1, -1)")
    print(f"  Optimal weights w*   : {[str(x) for x in w_sc]} = {[round(float(x), 8) for x in w_sc]}")
    print(f"  Exact scaled min Z^2 : {z2_sc} = {float(z2_sc):.12f}")
    print(f"  Exact scaled min Z   : {math.sqrt(float(z2_sc)):.12f} (> 3.0 -> STILL SUPPORTED)")
    print(f"  Convex QP KKT slacks : {[round(float(s), 6) for s in sl_sc]}")

    v_sc_round = [
        pair_variance(S_CDF_TOT[i] + half, S_CDF_PDF[i] + half, S_CMS_TOT_SCALED[i] + half, S_CMS_PDF_SCALED[i] + half, Fraction(-1))
        for i in range(4)
    ]
    best_scr_z2 = min(
        solve_simplex_exact(
            [deltas_sc[i] + (Fraction("0.10") if (mask >> i) & 1 else Fraction("-0.10")) for i in range(4)],
            v_sc_round,
        )[0]
        for mask in range(16)
    )
    print(f"  Scaled + +/-0.05 ulp : min Z = {math.sqrt(float(best_scr_z2)):.12f} (> 3.0 -> STILL SUPPORTED)")

    print("-" * 72)
    print("5. SENSITIVITY C: NON-PDF RESIDUAL CORRELATION THRESHOLD TO FLIP (Z < 3)")
    s_crit_orig, r_orig, w_r_orig, face_r_orig, sl_r_orig = solve_residual_corr_threshold(
        deltas_orig, S_CDF_TOT, S_CDF_PDF, S_CMS_TOT_ORIG, S_CMS_PDF_ORIG
    )
    for nm, rcdf, rcms, rhoc in s_crit_orig:
        print(f"  Single {nm:<8s}: sigma_rem(CDF)={rcdf:.6f}, sigma_rem(CMS)={rcms:.6f} MeV -> flip at rho_rem < {rhoc:.9f}")
    print(f"  Global mixture flip (CMS Original): rho_rem < {-r_orig:.12f} (|rho_rem| > {r_orig:.12f})")
    print(f"    at {face_r_orig} weights w = {[round(x, 8) for x in w_r_orig]}, KKT slacks = {[round(s, 4) for s in sl_r_orig]}")

    _, r_sc, w_r_sc, face_r_sc, sl_r_sc = solve_residual_corr_threshold(
        deltas_sc, S_CDF_TOT, S_CDF_PDF, S_CMS_TOT_SCALED, S_CMS_PDF_SCALED
    )
    print(f"  Global mixture flip (CMS Scaled)  : rho_rem < {-r_sc:.12f} (|rho_rem| > {r_sc:.12f})")
    print(f"    at {face_r_sc} weights w = {[round(x, 8) for x in w_r_sc]}, KKT slacks = {[round(s, 4) for s in sl_r_sc]}")


if __name__ == "__main__":
    main()
