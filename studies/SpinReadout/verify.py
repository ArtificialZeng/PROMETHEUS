#!/usr/bin/env python3
# Standalone exact rational verifier for Research QA02 / 01
# Dependencies: Python >= 3.9 standard library only (fractions, itertools, math)
from fractions import Fraction
import itertools
import math
#
RAW_TABLE_II = [
    ("square", 16, "1.21", "0.03", "1.04", "0.04", "0.16", "0.08"),
    ("square", 36, "1.42", "0.03", "1.47", "0.03", "0.21", "0.30"),
    ("square", 64, "1.52", "0.02", "1.61", "0.07", "0.16", "0.30"),
    ("square", 144, "1.62", "0.05", "2.39", "0.21", "0.10", "0.37"),
    ("square", 324, "1.72", "0.03", "2.39", "0.08", "0.06", "0.25"),
    ("cubic_dimer", 24, "1.26", "0.04", "1.12", "0.03", "0.12", "0.11"),
    ("cubic_dimer", 54, "1.59", "0.05", "1.47", "0.04", "0.18", "0.27"),
    ("cubic_dimer", 432, "1.99", "0.08", "2.73", "0.26", "0.07", "0.32"),
    ("diamond", 18, "1.21", "0.03", "1.14", "0.04", "0.17", "0.14"),
    ("diamond", 50, "1.51", "0.04", "1.44", "0.07", "0.22", "0.30"),
    ("diamond", 72, "1.71", "0.05", "1.62", "0.07", "0.23", "0.36"),
]
#
def build_cells():
    cells = []
    for lat, n_val, r7, e7, r20, e20, du7, du20 in RAW_TABLE_II:
        cells.append({
            "id": f"{lat}_N{n_val}_7ns",
            "lattice": lat,
            "N": n_val,
            "ta": 7,
            "r": Fraction(r7),
            "r_err": Fraction(e7),
            "du": Fraction(du7),
            "du_err": Fraction("0.04"),
        })
        cells.append({
            "id": f"{lat}_N{n_val}_20ns",
            "lattice": lat,
            "N": n_val,
            "ta": 20,
            "r": Fraction(r20),
            "r_err": Fraction(e20),
            "du": Fraction(du20),
            "du_err": Fraction("0.04"),
        })
    return cells
#
def post_flip_moments(m2: Fraction, m4: Fraction, n_val: int, p: Fraction):
    c = (1 - 2 * p) ** 2
    u = c * c
    m2_obs = u * m2 + Fraction(1 - u, n_val)
    lin_term = Fraction(6 * n_val - 8, n_val * n_val) * u * (1 - u) * m2
    const_term = (1 - u) * ((3 * n_val - 2) - 3 * (n_val - 2) * u) / Fraction(n_val ** 3)
    m4_obs = u * u * m4 + lin_term + const_term
    return m2_obs, m4_obs
#
def self_check_small_n():
    p_test = Fraction(1, 7)
    c_test = (1 - 2 * p_test) ** 2
    prob_plus = (1 + c_test) / 2
    prob_minus = (1 - c_test) / 2
    for n_val in (1, 2, 3, 4):
        for k_plus in range(n_val + 1):
            z_vec = [1] * k_plus + [-1] * (n_val - k_plus)
            q_orig = Fraction(sum(z_vec), n_val)
            m2_bf = Fraction(0)
            m4_bf = Fraction(0)
            for xi in itertools.product((-1, 1), repeat=n_val):
                prob = Fraction(1)
                acc = 0
                for idx in range(n_val):
                    prob *= prob_plus if xi[idx] == 1 else prob_minus
                    acc += xi[idx] * z_vec[idx]
                qt = Fraction(acc, n_val)
                m2_bf += prob * (qt ** 2)
                m4_bf += prob * (qt ** 4)
            m2_f, m4_f = post_flip_moments(q_orig ** 2, q_orig ** 4, n_val, p_test)
            if m2_bf != m2_f or m4_bf != m4_f:
                raise AssertionError(f"Moment formula mismatch at N={n_val}, k={k_plus}")
#
def is_u_feasible_disc(cell, u_f: Fraction, err_mult: Fraction, round_pad: Fraction) -> bool:
    n_val = cell["N"]
    r_lo = max(Fraction(1), cell["r"] - (err_mult * cell["r_err"] + round_pad))
    r_hi = cell["r"] + (err_mult * cell["r_err"] + round_pad)
    du_lo = cell["du"] - (err_mult * cell["du_err"] + round_pad)
    du_hi = cell["du"] + (err_mult * cell["du_err"] + round_pad)
    if u_f >= 1:
        return (r_lo <= 1 <= r_hi) and (du_lo <= 0 <= du_hi)
    r_max_u = Fraction(n_val, 1) / ((n_val - 1) * u_f + 1)
    if r_lo > r_max_u:
        return False
    r_eff_hi = min(r_hi, r_max_u)
    m2_a = r_lo * (1 - u_f) / (n_val * (1 - r_lo * u_f)) if r_lo * u_f < 1 else Fraction(1)
    m2_b = r_eff_hi * (1 - u_f) / (n_val * (1 - r_eff_hi * u_f)) if r_eff_hi * u_f < 1 else Fraction(1)
    c_term = (1 - u_f) * ((3 * n_val - 2) - 3 * (n_val - 2) * u_f) / Fraction(n_val ** 3)
    l_coeff = Fraction(6 * n_val - 8, n_val * n_val) * u_f * (1 - u_f)
    d_const = Fraction(1 - u_f, n_val)
    k_start = max(0, int(math.floor(n_val * math.sqrt(float(m2_a)) / 2.0)) - 1)
    k_end = min(n_val // 2 - 1, int(math.ceil(n_val * math.sqrt(float(m2_b)) / 2.0)) + 1)
    for k in range(k_start, k_end + 1):
        xk = Fraction(4 * k * k, n_val * n_val)
        xk1 = Fraction(4 * (k + 1) * (k + 1), n_val * n_val)
        seg_a = max(m2_a, xk)
        seg_b = min(m2_b, xk1)
        if seg_a > seg_b:
            continue
        s_val = xk + xk1
        p_val = xk * xk1
        cands = [seg_a, seg_b]
        if seg_b > seg_a:
            for j in range(1, 16):
                cands.append(seg_a + (seg_b - seg_a) * Fraction(j, 16))
        for m2_v in cands:
            if m2_v <= 0:
                continue
            m2_t = u_f * m2_v + d_const
            m4_lo = s_val * m2_v - p_val
            du_hi_v = Fraction(1, 2) * ((u_f * u_f * m4_lo + l_coeff * m2_v + c_term) / (m2_t * m2_t) - m4_lo / (m2_v * m2_v))
            du_lo_v = Fraction(1, 2) * ((u_f * u_f * m2_v + l_coeff * m2_v + c_term) / (m2_t * m2_t) - Fraction(1, 1) / m2_v)
            if du_hi_v >= du_lo and du_lo_v <= du_hi:
                return True
    return False
#
def compute_cell_p_min(cell, err_mult: Fraction, round_pad: Fraction) -> float:
    n_val = cell["N"]
    r_lo = max(Fraction(1), cell["r"] - (err_mult * cell["r_err"] + round_pad))
    du_lo = cell["du"] - (err_mult * cell["du_err"] + round_pad)
    du_hi = cell["du"] + (err_mult * cell["du_err"] + round_pad)
    if r_lo == 1 and du_lo <= 0 <= du_hi:
        return 0.0
    u_rb = Fraction(n_val - r_lo, (n_val - 1) * r_lo) if r_lo > 1 else Fraction(1)
    if is_u_feasible_disc(cell, u_rb, err_mult, round_pad):
        return 0.5 * (1.0 - (float(u_rb) ** 0.25))
    lo_f = Fraction(0)
    hi_f = u_rb
    for _ in range(64):
        mid = (lo_f + hi_f) / 2
        if is_u_feasible_disc(cell, mid, err_mult, round_pad):
            lo_f = mid
        else:
            hi_f = mid
    return 0.5 * (1.0 - (float(lo_f) ** 0.25))
#
def find_secant_bounds(m2: Fraction, n_val: int):
    m_half = n_val // 2
    if m2 == 1:
        return Fraction(1), Fraction(1)
    k_sec = min(m_half - 1, int(math.floor(n_val * math.sqrt(float(m2)) / 2.0)))
    while k_sec + 1 < m_half and Fraction(4 * (k_sec + 1) ** 2, n_val * n_val) <= m2:
        k_sec += 1
    while k_sec > 0 and Fraction(4 * k_sec * k_sec, n_val * n_val) > m2:
        k_sec -= 1
    xk = Fraction(4 * k_sec * k_sec, n_val * n_val)
    xk1 = Fraction(4 * (k_sec + 1) ** 2, n_val * n_val)
    return (xk + xk1) * m2 - xk * xk1, m2
#
def construct_witness(cell, p: Fraction, err_mult: Fraction, round_pad: Fraction):
    n_val = cell["N"]
    m_half = n_val // 2
    c = (1 - 2 * p) ** 2
    u = c * c
    r_lo = max(Fraction(1), cell["r"] - (err_mult * cell["r_err"] + round_pad))
    r_hi = cell["r"] + (err_mult * cell["r_err"] + round_pad)
    du_lo = cell["du"] - (err_mult * cell["du_err"] + round_pad)
    du_hi = cell["du"] + (err_mult * cell["du_err"] + round_pad)
    r_max_u = Fraction(n_val, 1) / ((n_val - 1) * u + 1)
    r_target = min(cell["r"], min(r_hi, r_max_u))
    if r_target < r_lo:
        raise ValueError(f"Infeasible r at p={p} for {cell['id']}")
    for cand_r in (r_target, (r_target + r_lo) / 2, r_lo):
        m2 = cand_r * (1 - u) / (n_val * (1 - cand_r * u))
        m2_t = u * m2 + Fraction(1 - u, n_val)
        lin_term = Fraction(6 * n_val - 8, n_val * n_val) * u * (1 - u) * m2
        const_term = (1 - u) * ((3 * n_val - 2) - 3 * (n_val - 2) * u) / Fraction(n_val ** 3)
        m4_min, m4_max = find_secant_bounds(m2, n_val)
        du_at_m4min = Fraction(1, 2) * ((u * u * m4_min + lin_term + const_term) / (m2_t ** 2) - m4_min / (m2 ** 2))
        du_at_m4max = Fraction(1, 2) * ((u * u * m4_max + lin_term + const_term) / (m2_t ** 2) - m4_max / (m2 ** 2))
        if du_at_m4min >= du_lo and du_at_m4max <= du_hi:
            break
    du_target = min(max(cell["du"], max(du_lo, du_at_m4max)), min(du_hi, du_at_m4min))
    coeff_m4 = Fraction(u * u, 1) / (m2_t ** 2) - Fraction(1, 1) / (m2 ** 2)
    rhs = 2 * du_target - (lin_term + const_term) / (m2_t ** 2)
    m4 = rhs / coeff_m4
    dist = {}
    if m2 == 1:
        dist[Fraction(-1)] = Fraction(1, 2)
        dist[Fraction(1)] = Fraction(1, 2)
    else:
        matched = False
        for j in range(m_half):
            xj = Fraction(4 * j * j, n_val * n_val)
            xj1 = Fraction(4 * (j + 1) * (j + 1), n_val * n_val)
            if j + 1 == m_half:
                if m4 == (xj + 1) * m2 - xj:
                    w0 = (1 - m2) / (1 - xj)
                    w2 = 1 - w0
                    w1 = Fraction(0)
                else:
                    continue
            else:
                w0 = (m4 - (xj1 + 1) * m2 + xj1) / ((xj - xj1) * (xj - 1))
                w1 = (m4 - (xj + 1) * m2 + xj) / ((xj1 - xj) * (xj1 - 1))
                w2 = (m4 - (xj + xj1) * m2 + xj * xj1) / ((1 - xj) * (1 - xj1))
            if w0 >= 0 and w1 >= 0 and w2 >= 0:
                for idx_q, w in ((j, w0), (j + 1, w1), (m_half, w2)):
                    if w == 0:
                        continue
                    q_abs = Fraction(2 * idx_q, n_val)
                    if q_abs == 0:
                        dist[Fraction(0)] = dist.get(Fraction(0), Fraction(0)) + w
                    else:
                        dist[-q_abs] = dist.get(-q_abs, Fraction(0)) + w / 2
                        dist[q_abs] = dist.get(q_abs, Fraction(0)) + w / 2
                matched = True
                break
        if not matched:
            raise AssertionError(f"Failed to triangulate (M2, M4) for {cell['id']}")
    if sum(dist.values()) != 1 or any(w < 0 for w in dist.values()):
        raise AssertionError("Invalid probability distribution")
    for q_pt in dist:
        scaled = q_pt * n_val
        if scaled.denominator != 1 or not (-n_val <= scaled.numerator <= n_val) or ((scaled.numerator - n_val) % 2 != 0):
            raise AssertionError("Support point outside Q_N")
    m1_chk = sum(q_pt * w for q_pt, w in dist.items())
    m2_chk = sum((q_pt ** 2) * w for q_pt, w in dist.items())
    m4_chk = sum((q_pt ** 4) * w for q_pt, w in dist.items())
    if m1_chk != 0 or m2_chk < Fraction(1, n_val):
        raise AssertionError("Violated symmetry or M2 >= 1/N")
    m2_obs, m4_obs = post_flip_moments(m2_chk, m4_chk, n_val, p)
    r_real = m2_chk / m2_obs
    u_orig = Fraction(1, 2) * (3 - m4_chk / (m2_chk ** 2))
    u_obs = Fraction(1, 2) * (3 - m4_obs / (m2_obs ** 2))
    du_real = u_orig - u_obs
    if not (r_lo <= r_real <= r_hi and du_lo <= du_real <= du_hi):
        raise AssertionError(f"Witness out of box for {cell['id']}")
    return m2_chk, m4_chk, r_real, du_real, dist
#
def format_q_label(q_pt: Fraction) -> str:
    if q_pt == 0:
        return "0"
    return f"+/-{q_pt}"
#
def main():
    self_check_small_n()
    print("SELF-CHECK PASSED: Exact finite-N moment transformation verified against brute force (N=1..4).")
    cells = build_cells()
    convs = [
        ("0x_nominal", Fraction(0), Fraction(0)),
        ("1x_baseline", Fraction(1), Fraction("0.005")),
        ("2x_stat_plus_pad", Fraction(2), Fraction("0.005")),
        ("2x_full_box", Fraction(2), Fraction("0.010")),
    ]
    p_table = {c["id"]: {} for c in cells}
    print("SUMMARY OF ALLOWED FLIP-RATE INTERVALS [p_min, 0.5]:")
    for cname, em, rp in convs:
        for c in cells:
            p_table[c["id"]][cname] = compute_cell_p_min(c, em, rp)
        p7 = max(p_table[c["id"]][cname] for c in cells if c["ta"] == 7)
        p20 = max(p_table[c["id"]][cname] for c in cells if c["ta"] == 20)
        psh = max(p7, p20)
        print(f"  {cname:<17} | 7ns: [{p7:.7f}, 0.5] | 20ns: [{p20:.7f}, 0.5] | shared: [{psh:.7f}, 0.5]")
    print("PER-CELL LOWER THRESHOLDS p_min_disc (p_max = 0.5000000 for all 22 cells):")
    for c in cells:
        cid = c["id"]
        row = p_table[cid]
        print(f"  {cid:<23} | 0x={row['0x_nominal']:.7f} | 1x={row['1x_baseline']:.7f} | 2xA={row['2x_stat_plus_pad']:.7f} | 2xB={row['2x_full_box']:.7f}")
    for label, p_wit in (("INTERIOR EXACT-CENTER WITNESS p = 3/20 = 0.15", Fraction(3, 20)), ("NEAR-THRESHOLD WITNESS p = 3/25 = 0.12", Fraction(3, 25))):
        print(f"VERIFYING {label}:")
        max_r_res = Fraction(0)
        max_du_res = Fraction(0)
        for c in cells:
            m2_w, m4_w, r_w, du_w, dist_w = construct_witness(c, p_wit, Fraction(1), Fraction("0.005"))
            max_r_res = max(max_r_res, abs(r_w - c["r"]))
            max_du_res = max(max_du_res, abs(du_w - c["du"]))
            pos_pts = sorted((q_pt, w) for q_pt, w in dist_w.items() if q_pt >= 0)
            pts_txt = ", ".join(f"{format_q_label(q_pt)}:{float(2 * w if q_pt > 0 else w):.6f}" for q_pt, w in pos_pts)
            print(f"  {c['id']:<23} | M2={float(m2_w):.6f} | r={float(r_w):.4f} | du={float(du_w):.4f} | |q|-weights: {pts_txt}")
        print(f"  Certified 22/22 cells in exact Fraction arithmetic; max |r - r_nom| = {float(max_r_res):.6f}, max |du - du_nom| = {float(max_du_res):.6f}")
    print("VERDICT: REFUTED (Conditional on Eq. S9 moment-averaged convention; 22/22 exact rational witnesses certified).")
#
if __name__ == "__main__":
    main()
