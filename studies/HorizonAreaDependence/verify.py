import sys
from fractions import Fraction

N_I = 8175
N_R = 4000
N_P = 2000
THRESHOLD = Fraction(99, 100)

PROVENANCE = {
    "zenodo_url": "https://zenodo.org/records/16877102",
    "inspiral": (
        "area_law_inspiral_data.hdf5",
        "time=-40, area_insp_7",
        "85a113aa4e9eb4056ebf03414a73298e1d25fa9b132a70c6268c014b5ea07d21",
    ),
    "ringdown": (
        "ringdown_areas/220_10.5M_final_mass_spin_area.hdf5",
        "Area_f",
        "0d64acd151c934146b35e628a39a0d405f088e60c971155d3be8cac5c73b2321",
    ),
    "pyring": (
        "remnant_area_pyring_reweighted.npy",
        "npy_1d_reweighted",
        "5486524aca5009d54c0beaa3645cfd7210b85d0a2ccd71c6d32f942c541bdb08",
    ),
}

RANK_TABLE = [
    (0, 0, 7979), (1, 0, 55), (2, 0, 19), (3, 0, 5), (4, 0, 7),
    (5, 0, 39), (5, 1, 8), (6, 1, 2), (8, 1, 7), (10, 1, 2),
    (10, 2, 9), (11, 2, 2), (13, 2, 1), (14, 2, 2), (15, 3, 2),
    (15, 4, 2), (16, 4, 1), (18, 4, 1), (20, 4, 1), (21, 4, 3),
    (22, 4, 2), (23, 4, 1), (24, 7, 1), (25, 7, 1), (27, 7, 1),
    (28, 7, 1), (34, 8, 1), (35, 9, 1), (36, 9, 1), (37, 10, 1),
    (39, 10, 1), (41, 10, 1), (42, 11, 1), (47, 11, 3), (58, 12, 1),
    (71, 14, 1), (77, 14, 1), (116, 21, 1), (127, 22, 1), (178, 31, 1),
    (192, 32, 1), (266, 53, 1), (394, 83, 1), (395, 84, 1), (501, 121, 1),
]

def validate_inputs(rows):
    if sum(c for _, _, c in rows) != N_I:
        raise ValueError("Initial sample count mismatch")
    for idx, (a, b, c) in enumerate(rows):
        if not (0 <= a <= N_R and 0 <= b <= N_P and c >= 1):
            raise ValueError(f"Row {idx} out of range")
        if idx > 0:
            pa, pb, _ = rows[idx - 1]
            if a < pa or b < pb or (a == pa and b == pb):
                raise ValueError(f"Non-monotone or duplicate rank pair at row {idx}")

def compute_independent_metrics(rows):
    viol_r = Fraction(sum(a * c for a, b, c in rows), N_I * N_R)
    viol_p = Fraction(sum(b * c for a, b, c in rows), N_I * N_P)
    viol_m = Fraction(1, 2) * viol_r + Fraction(1, 2) * viol_p
    return {
        "M": (1 - viol_m, viol_m),
        "R": (1 - viol_r, viol_r),
        "P": (1 - viol_p, viol_p),
    }

def solver_free_dual_bound(rows, weight_r, weight_p):
    best_diff = Fraction(0, 1)
    best_idx = -1
    cum_c = 0
    for g, (a, b, c) in enumerate(rows):
        cum_c += c
        f_x = Fraction(cum_c, N_I)
        f_y = weight_r * Fraction(a, N_R) + weight_p * Fraction(b, N_P)
        diff = f_x - f_y
        if diff > best_diff:
            best_diff = diff
            best_idx = g
    return best_diff, 1 - best_diff, best_idx

def build_block_witness(rows, weight_r, weight_p):
    m = len(rows)
    rem_x = [Fraction(rows[g][2], N_I) for g in range(m)]
    da = [rows[0][0]] + [rows[g][0] - rows[g - 1][0] for g in range(1, m)] + [N_R - rows[m - 1][0]]
    db = [rows[0][1]] + [rows[g][1] - rows[g - 1][1] for g in range(1, m)] + [N_P - rows[m - 1][1]]
    y_blocks = []
    for h in range(m + 1):
        if weight_r > 0 and da[h] > 0:
            y_blocks.append(["R", h, weight_r * Fraction(da[h], N_R)])
        if weight_p > 0 and db[h] > 0:
            y_blocks.append(["P", h, weight_p * Fraction(db[h], N_P)])
    edges = []
    ptr = 0
    active = []
    for g in range(m):
        while ptr < len(y_blocks) and y_blocks[ptr][1] <= g:
            active.append(y_blocks[ptr])
            ptr += 1
        while rem_x[g] > 0 and active:
            yb = active[0]
            take = min(rem_x[g], yb[2])
            edges.append((g, yb[0], yb[1], take, True))
            rem_x[g] -= take
            yb[2] -= take
            if yb[2] == 0:
                active.pop(0)
    leftover_y = [yb for yb in active if yb[2] > 0] + [yb for yb in y_blocks[ptr:] if yb[2] > 0]
    l_idx = 0
    for g in range(m):
        while rem_x[g] > 0:
            yb = leftover_y[l_idx]
            take = min(rem_x[g], yb[2])
            if yb[1] <= g:
                raise AssertionError("Unmatched violating pair remained")
            edges.append((g, yb[0], yb[1], take, False))
            rem_x[g] -= take
            yb[2] -= take
            if yb[2] == 0:
                l_idx += 1
    return edges, da, db

def verify_block_witness(rows, edges, da, db, weight_r, weight_p):
    m = len(rows)
    rec_x = [Fraction(0)] * m
    rec_r = [Fraction(0)] * (m + 1)
    rec_p = [Fraction(0)] * (m + 1)
    cond_r = [Fraction(0)] * m
    cond_p = [Fraction(0)] * m
    viol_mass = Fraction(0)
    inc_mass = Fraction(0)
    for g, src, h, mass, is_viol in edges:
        if mass <= 0 or is_viol != (h <= g):
            raise AssertionError("Invalid block witness edge")
        rec_x[g] += mass
        if src == "R":
            rec_r[h] += mass
            cond_r[g] += mass
        else:
            rec_p[h] += mass
            cond_p[g] += mass
        if is_viol:
            viol_mass += mass
        else:
            inc_mass += mass
    max_err_x = max(abs(rec_x[g] - Fraction(rows[g][2], N_I)) for g in range(m))
    max_err_r = max(abs(rec_r[h] - weight_r * Fraction(da[h], N_R)) for h in range(m + 1))
    max_err_p = max(abs(rec_p[h] - weight_p * Fraction(db[h], N_P)) for h in range(m + 1))
    if max_err_x != 0 or max_err_r != 0 or max_err_p != 0 or viol_mass + inc_mass != 1:
        raise AssertionError("Block witness marginal audit failed")
    tv_cond = Fraction(0)
    if weight_r > 0 and weight_p > 0:
        tv_cond = sum(abs(cond_r[g] / weight_r - cond_p[g] / weight_p) for g in range(m)) * Fraction(1, 2)
    return inc_mass, viol_mass, (max_err_x, max_err_r, max_err_p), tv_cond

def build_and_verify_atom_witness(rows, weight_r, weight_p, dump_path=None):
    i_atoms = []
    for g, (a, b, c) in enumerate(rows):
        for _ in range(c):
            i_atoms.append((g, a, b))
    m = len(rows)
    da = [rows[0][0]] + [rows[g][0] - rows[g - 1][0] for g in range(1, m)] + [N_R - rows[m - 1][0]]
    db = [rows[0][1]] + [rows[g][1] - rows[g - 1][1] for g in range(1, m)] + [N_P - rows[m - 1][1]]
    y_atoms = []
    r_cur = 0
    p_cur = 0
    for h in range(m + 1):
        if weight_r > 0:
            wr_u = weight_r * Fraction(1, N_R)
            for _ in range(da[h]):
                y_atoms.append(["R", r_cur, h, wr_u])
                r_cur += 1
        if weight_p > 0:
            wp_u = weight_p * Fraction(1, N_P)
            for _ in range(db[h]):
                y_atoms.append(["P", p_cur, h, wp_u])
                p_cur += 1
    rem_i = [Fraction(1, N_I)] * N_I
    atom_edges = []
    ptr = 0
    active = []
    for idx_i in range(N_I):
        g_i = i_atoms[idx_i][0]
        while ptr < len(y_atoms) and y_atoms[ptr][2] <= g_i:
            active.append(y_atoms[ptr])
            ptr += 1
        while rem_i[idx_i] > 0 and active:
            ya = active[0]
            take = min(rem_i[idx_i], ya[3])
            atom_edges.append((idx_i, ya[0], ya[1], take, True))
            rem_i[idx_i] -= take
            ya[3] -= take
            if ya[3] == 0:
                active.pop(0)
    leftover = [ya for ya in active if ya[3] > 0] + [ya for ya in y_atoms[ptr:] if ya[3] > 0]
    l_idx = 0
    for idx_i in range(N_I):
        while rem_i[idx_i] > 0:
            ya = leftover[l_idx]
            take = min(rem_i[idx_i], ya[3])
            atom_edges.append((idx_i, ya[0], ya[1], take, False))
            rem_i[idx_i] -= take
            ya[3] -= take
            if ya[3] == 0:
                l_idx += 1
    rec_i = [Fraction(0)] * N_I
    rec_r = [Fraction(0)] * N_R
    rec_p = [Fraction(0)] * N_P
    viol_sum = Fraction(0)
    inc_sum = Fraction(0)
    for idx_i, src, idx_y, mass, flag_v in atom_edges:
        _, a_i, b_i = i_atoms[idx_i]
        true_viol = (idx_y < a_i) if src == "R" else (idx_y < b_i)
        if true_viol != flag_v or mass <= 0:
            raise AssertionError("Atom-level witness order mismatch")
        rec_i[idx_i] += mass
        if src == "R":
            rec_r[idx_y] += mass
        else:
            rec_p[idx_y] += mass
        if true_viol:
            viol_sum += mass
        else:
            inc_sum += mass
    err_i = max(abs(x - Fraction(1, N_I)) for x in rec_i)
    err_r = max(abs(x - weight_r * Fraction(1, N_R)) for x in rec_r) if weight_r > 0 else Fraction(0)
    err_p = max(abs(x - weight_p * Fraction(1, N_P)) for x in rec_p) if weight_p > 0 else Fraction(0)
    if err_i != 0 or err_r != 0 or err_p != 0 or viol_sum + inc_sum != 1:
        raise AssertionError("Atom-level marginal verification failed")
    if dump_path is not None:
        with open(dump_path, "w", encoding="utf-8") as handle:
            handle.write("i_sorted_idx\tpipeline\ty_sorted_idx\tweight_fraction\tstrict_increase\n")
            for idx_i, src, idx_y, mass, flag_v in atom_edges:
                inc_flag = 0 if flag_v else 1
                handle.write(f"{idx_i}\t{src}\t{idx_y}\t{mass.numerator}/{mass.denominator}\t{inc_flag}\n")
    return len(atom_edges), inc_sum, viol_sum, (err_i, err_r, err_p)

def fmt_frac(q):
    return f"{q.numerator}/{q.denominator} ({float(q):.10f}, {float(q) * 100:.8f}%)"

def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    dump_path = None
    if len(argv) == 2 and argv[0] == "--write-atom-witness":
        dump_path = argv[1]
    validate_inputs(RANK_TABLE)
    print("=== GW250114 HAWKING AREA LAW ARBITRARY-DEPENDENCE VERIFICATION ===")
    print(f"Provenance record: {PROVENANCE['zenodo_url']}")
    print(f"Sample counts: nI={N_I}, nR={N_R}, nP={N_P}, aggregated_rank_groups={len(RANK_TABLE)}")
    ind = compute_independent_metrics(RANK_TABLE)
    print("--- 1. Exact Full-Sample Independent Pairing ---")
    print("Mixture M (0.5 R + 0.5 P) strict increase:", fmt_frac(ind["M"][0]))
    print("Mixture M (0.5 R + 0.5 P) non-increase   :", fmt_frac(ind["M"][1]))
    print("Ringdown R (220_10.5M)    strict increase:", fmt_frac(ind["R"][0]))
    print("Reweighted pyRing P       strict increase:", fmt_frac(ind["P"][0]))
    cases = [
        ("Primary Unconstrained Mixture M", Fraction(1, 2), Fraction(1, 2)),
        ("Ringdown R Alone (220_10.5M)", Fraction(1, 1), Fraction(0, 1)),
        ("Reweighted pyRing P Alone", Fraction(0, 1), Fraction(1, 1)),
    ]
    res = {}
    print("--- 2. Worst-Case Arbitrary-Dependence Bounds & Solver-Free Dual Certificates ---")
    for label, wr, wp in cases:
        dual_inc, dual_viol, g_star = solver_free_dual_bound(RANK_TABLE, wr, wp)
        edges, da, db = build_block_witness(RANK_TABLE, wr, wp)
        p_inc, p_viol, errs, tv_c = verify_block_witness(RANK_TABLE, edges, da, db, wr, wp)
        if p_inc != dual_inc or p_viol != dual_viol:
            raise AssertionError("Non-zero duality gap")
        res[label] = (p_inc, p_viol, g_star, edges, tv_c)
        a_s, b_s, c_s = RANK_TABLE[g_star]
        cum_s = sum(RANK_TABLE[k][2] for k in range(g_star + 1))
        print(f"Case: {label}")
        print(f"  Min strict increase P(Af > Ai) : {fmt_frac(p_inc)}")
        print(f"  Max non-increase    P(Af <= Ai): {fmt_frac(p_viol)}")
        print(f"  Dual bottleneck g*={g_star}, row=({a_s},{b_s},{c_s}), F_I(t*)={cum_s}/{N_I}")
        print(f"  Zero duality gap verified; block_edges={len(edges)}; max_marginal_err={errs}")
    inc_r = res["Ringdown R Alone (220_10.5M)"][0]
    inc_p = res["Reweighted pyRing P Alone"][0]
    inc_eq = Fraction(1, 2) * inc_r + Fraction(1, 2) * inc_p
    inc_m, viol_m, _, edges_m, tv_m = res["Primary Unconstrained Mixture M"]
    print("--- 3. Constrained Equal-Initial-Condition Mixture (X|R == X|P == I) ---")
    print("  Min strict increase P(Af > Ai) :", fmt_frac(inc_eq))
    print("  Max non-increase    P(Af <= Ai):", fmt_frac(1 - inc_eq))
    print("  Extra violation when unconstrained:", fmt_frac(inc_eq - inc_m))
    print("  TV(X|Z=R, X|Z=P) in primary witness:", fmt_frac(tv_m))
    n_ae, a_inc, a_viol, a_errs = build_and_verify_atom_witness(
        RANK_TABLE, Fraction(1, 2), Fraction(1, 2), dump_path=dump_path
    )
    if a_inc != inc_m or a_viol != viol_m:
        raise AssertionError("Atom-level objective mismatch")
    print("--- 4. Full Atom-Level (8175 x 6000) Mass-Splitting Witness Audit ---")
    print(f"  Nonzero atom-pair edges={n_ae}, exact strict increase={a_inc.numerator}/{a_inc.denominator}")
    print(f"  Atom-level max marginal residuals (I, R, P)={a_errs}")
    viol_edges = [e for e in edges_m if e[4]]
    print(f"--- 5. Primary Witness Violating Block Edges (Count={len(viol_edges)}, Mass={viol_m}) ---")
    for idx, (g, src, h, mass, _) in enumerate(viol_edges[:10]):
        print(f"  head {idx:02d}: I_group={g:02d} <- {src}_block={h:02d}, mass={mass.numerator}/{mass.denominator}")
    for idx in range(len(viol_edges) - 5, len(viol_edges)):
        g, src, h, mass, _ = viol_edges[idx]
        print(f"  tail {idx:02d}: I_group={g:02d} <- {src}_block={h:02d}, mass={mass.numerator}/{mass.denominator}")
    margin = inc_m - THRESHOLD
    verdict = "SUPPORTED" if inc_m > THRESHOLD else "REFUTED"
    print("--- 6. Frozen Hypothesis Decision ---")
    print(f"  Threshold: {THRESHOLD.numerator}/{THRESHOLD.denominator} (99.00000000%)")
    print(f"  Margin   : +{margin.numerator}/{margin.denominator} (+{float(margin) * 100:.8f} percentage points)")
    print(f"  VERDICT  : {verdict}")

if __name__ == "__main__":
    main()
