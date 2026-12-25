import hashlib
import os
from decimal import Decimal, getcontext

getcontext().prec = 70


def compute_pi():
    def atan_inv(n):
        n_sq = n * n
        term = Decimal(1) / Decimal(n)
        total = term
        k = 1
        while True:
            term = -term / Decimal(n_sq)
            step = term / Decimal(2 * k + 1)
            if abs(step) < Decimal("1e-68"):
                break
            total += step
            k += 1
        return total

    return Decimal(16) * atan_inv(5) - Decimal(4) * atan_inv(239)


def load_gw04(path):
    with open(path, "rb") as f:
        raw = f.read()
    size_bytes = len(raw)
    sha256_hex = hashlib.sha256(raw).hexdigest()
    single_lf = raw.endswith(b"\n") and not raw.endswith(b"\n\n") and b"\r" not in raw
    lines = raw.decode("utf-8").split("\n")[:-1]
    header = lines[0].split()
    expected_header = ["id", "stage", "units", "alert", "XPHM", "XPNR", "SEOB", "RIFT"]
    if header != expected_header:
        raise ValueError("Unexpected header: " + str(header))
    cols = ["alert", "XPHM", "XPNR", "SEOB", "RIFT"]
    groups = {}
    for line in lines[1:]:
        parts = line.split()
        eid = int(parts[0])
        stage = parts[1]
        units = int(parts[2])
        masses = {cols[i]: int(parts[3 + i]) for i in range(5)}
        groups.setdefault((eid, stage), []).append((units, masses))
    return size_bytes, sha256_hex, single_lf, len(lines), groups


def verify_groups(groups, n_total, unit_area):
    cols = ["alert", "XPHM", "XPNR", "SEOB", "RIFT"]
    scale = 10 ** 12
    max_abs_sum_err = 0
    all_units_ok = True
    all_mono_nom = True
    all_mono_worst = True
    half = Decimal("0.5")
    group_rows = []
    for key in sorted(groups.keys()):
        rows = groups[key]
        u_sum = sum(r[0] for r in rows)
        if u_sum != n_total:
            all_units_ok = False
        diffs = {}
        for c in cols:
            diff = sum(r[1][c] for r in rows) - scale
            diffs[c] = diff
            if abs(diff) > max_abs_sum_err:
                max_abs_sum_err = abs(diff)
            if abs(diff) > Decimal(len(rows)) * half:
                raise ValueError("Column sum exceeds rounding bound: " + str((key, c, diff)))
        mono_n = True
        mono_w = True
        for i in range(len(rows) - 1):
            u0, m0 = rows[i][0], Decimal(rows[i][1]["alert"])
            u1, m1 = rows[i + 1][0], Decimal(rows[i + 1][1]["alert"])
            if not (m0 / Decimal(u0) > m1 / Decimal(u1)):
                mono_n = False
                all_mono_nom = False
            if not ((m0 - half) / Decimal(u0) > (m1 + half) / Decimal(u1)):
                mono_w = False
                all_mono_worst = False
        group_rows.append((key[0], key[1], len(rows), u_sum, Decimal(u_sum) * unit_area, diffs, mono_n, mono_w))
    total_area_check = Decimal(n_total) * unit_area
    return {
        "group_count": len(groups),
        "all_units_ok": all_units_ok,
        "total_area_deg2": total_area_check,
        "max_abs_sum_err": max_abs_sum_err,
        "all_mono_nom": all_mono_nom,
        "all_mono_worst": all_mono_worst,
        "details": group_rows,
    }


def constrained_bounds(rows, col, crit_idx, frac):
    k_len = len(rows)
    scale = 10 ** 12
    delta_sum = Decimal(scale - sum(r[1][col] for r in rows))
    weights = []
    for i in range(k_len):
        if i < crit_idx:
            weights.append((Decimal(1), i))
        elif i == crit_idx:
            weights.append((frac, i))
        else:
            weights.append((Decimal(0), i))
    half = Decimal("0.5")

    def solve(maximize):
        deltas = [-half if maximize else half] * k_len
        rem = delta_sum - sum(deltas)
        ordered = sorted(weights, key=lambda x: x[0], reverse=maximize)
        for w, idx in ordered:
            if rem == 0:
                break
            if maximize:
                add = min(Decimal(1), rem)
                deltas[idx] += add
                rem -= add
            else:
                sub = min(Decimal(1), -rem)
                deltas[idx] -= sub
                rem += sub
        val = Decimal(0)
        for w, idx in weights:
            if w != 0:
                val += w * (Decimal(rows[idx][1][col]) + deltas[idx])
        return val / Decimal(10 ** 10)

    return solve(False), solve(True)


def evaluate_area(groups, area_deg2, unit_area):
    sols = ["XPHM", "XPNR", "SEOB", "RIFT"]
    target_units = Decimal(area_deg2) / unit_area
    half = Decimal("0.5")
    pp_div = Decimal(10 ** 10)
    stage_stats = {}
    for (eid, stage), rows in sorted(groups.items()):
        cum_u = 0
        crit_idx = None
        frac = None
        for idx, (u, masses) in enumerate(rows):
            if Decimal(cum_u + u) >= target_units:
                crit_idx = idx
                frac = (target_units - Decimal(cum_u)) / Decimal(u)
                break
            cum_u += u
        if crit_idx is None or crit_idx == len(rows) - 1 or not (Decimal(0) < frac < Decimal(1)):
            raise ValueError("Invalid critical band at area " + str(area_deg2))
        unc_err = (Decimal(crit_idx) * half + frac * half) / pp_div
        sol_info = {}
        for s in sols:
            pre_m = sum(rows[k][1][s] for k in range(crit_idx))
            crit_m = rows[crit_idx][1][s]
            exp_nom = (Decimal(pre_m) + frac * Decimal(crit_m)) / pp_div
            c_lo, c_hi = constrained_bounds(rows, s, crit_idx, frac)
            unc_lo = exp_nom - unc_err
            unc_hi = exp_nom + unc_err
            cons_lo = Decimal(pre_m) / pp_div
            cons_hi = Decimal(pre_m + crit_m) / pp_div
            cons_lo_w = (Decimal(pre_m) - Decimal(crit_idx) * half) / pp_div
            cons_hi_w = (Decimal(pre_m + crit_m) + Decimal(crit_idx + 1) * half) / pp_div
            sol_info[s] = {
                "exp": exp_nom,
                "c_lo": c_lo,
                "c_hi": c_hi,
                "unc_lo": unc_lo,
                "unc_hi": unc_hi,
                "cons_lo": cons_lo,
                "cons_hi": cons_hi,
                "cons_lo_w": cons_lo_w,
                "cons_hi_w": cons_hi_w,
            }
        stage_stats[(eid, stage)] = {
            "crit_idx": crit_idx,
            "crit_units": rows[crit_idx][0],
            "frac": frac,
            "unc_err": unc_err,
            "sols": sol_info,
        }

    events_out = {}
    for eid in range(1, 9):
        st_a = stage_stats[(eid, "A")]
        st_b = stage_stats[(eid, "B")]
        d_nom = {}
        d_lo = {}
        d_hi = {}
        dc_lo = {}
        dc_hi = {}
        arb = {}
        for s in sols:
            ia = st_a["sols"][s]
            ib = st_b["sols"][s]
            d_nom[s] = ib["exp"] - ia["exp"]
            d_lo[s] = ib["unc_lo"] - ia["unc_hi"]
            d_hi[s] = ib["unc_hi"] - ia["unc_lo"]
            dc_lo[s] = ib["c_lo"] - ia["c_hi"]
            dc_hi[s] = ib["c_hi"] - ia["c_lo"]
            arb_w = "UNDECIDED"
            if ib["cons_lo_w"] > ia["cons_hi_w"]:
                arb_w = "B>A"
            elif ia["cons_lo_w"] > ib["cons_hi_w"]:
                arb_w = "A>B"
            arb_n = "UNDECIDED"
            if ib["cons_lo"] > ia["cons_hi"]:
                arb_n = "B>A"
            elif ia["cons_lo"] > ib["cons_hi"]:
                arb_n = "A>B"
            if arb_w != arb_n:
                arb[s] = "UNDECIDED"
            else:
                arb[s] = arb_w
        hardest = min(sols, key=lambda k: d_nom[k])
        g_nom = min(d_nom[s] for s in sols)
        g_lo = min(d_lo[s] for s in sols)
        g_hi = min(d_hi[s] for s in sols)
        gc_lo = min(dc_lo[s] for s in sols)
        gc_hi = min(dc_hi[s] for s in sols)
        b_wins = sum(1 for s in sols if d_nom[s] > 0)
        improper = min(st_b["sols"][s]["exp"] for s in sols) - min(st_a["sols"][s]["exp"] for s in sols)
        events_out[eid] = {
            "A": st_a,
            "B": st_b,
            "d_nom": d_nom,
            "d_lo": d_lo,
            "d_hi": d_hi,
            "g_nom": g_nom,
            "g_lo": g_lo,
            "g_hi": g_hi,
            "gc_lo": gc_lo,
            "gc_hi": gc_hi,
            "hardest": hardest,
            "b_wins": b_wins,
            "arb": arb,
            "improper": improper,
        }

    pos_nom = sum(1 for e in range(1, 9) if events_out[e]["g_nom"] > 0)
    pos_lo = sum(1 for e in range(1, 9) if events_out[e]["g_lo"] > 0)
    pos_hi = sum(1 for e in range(1, 9) if events_out[e]["g_hi"] > 0)

    loo = {}
    for drop in range(1, 9):
        m_nom = sum(events_out[e]["g_nom"] for e in range(1, 9) if e != drop) / Decimal(7)
        m_lo = sum(events_out[e]["g_lo"] for e in range(1, 9) if e != drop) / Decimal(7)
        m_hi = sum(events_out[e]["g_hi"] for e in range(1, 9) if e != drop) / Decimal(7)
        loo[drop] = (m_nom, m_lo, m_hi)

    mean8_nom = sum(events_out[e]["g_nom"] for e in range(1, 9)) / Decimal(8)
    cond1_pass = pos_lo >= 7
    cond1_fail = pos_hi < 7
    cond2_pass = all(v[1] > 0 for v in loo.values())
    cond2_fail = any(v[2] <= 0 for v in loo.values())
    if cond1_pass and cond2_pass:
        verdict = "PASS"
    elif cond1_fail or cond2_fail:
        verdict = "REFUTED"
    else:
        verdict = "UNDECIDED"

    worst_eid = min(range(1, 9), key=lambda e: events_out[e]["g_nom"])
    return {
        "area": area_deg2,
        "target_units": target_units,
        "events": events_out,
        "pos_counts": (pos_nom, pos_lo, pos_hi),
        "loo": loo,
        "mean8_nom": mean8_nom,
        "verdict": verdict,
        "worst_eid": worst_eid,
    }


def fmt(val, digits=6):
    q = Decimal(10) ** (-digits)
    return str(val.quantize(q))


def print_area_report(res, label, is_primary):
    sols = ["XPHM", "XPNR", "SEOB", "RIFT"]
    print("=" * 78)
    print(label + " | Area = " + str(res["area"]) + " deg^2 | Target L12 units = " + fmt(res["target_units"], 9))
    print("=" * 78)
    for eid in range(1, 9):
        ev = res["events"][eid]
        st_a = ev["A"]
        st_b = ev["B"]
        print(
            "Event " + str(eid)
            + " | A_crit=(idx " + str(st_a["crit_idx"]) + ", u=" + str(st_a["crit_units"])
            + ", f=" + fmt(st_a["frac"], 6) + ")"
            + " | B_crit=(idx " + str(st_b["crit_idx"]) + ", u=" + str(st_b["crit_units"])
            + ", f=" + fmt(st_b["frac"], 6) + ")"
        )
        for s in sols:
            ia = st_a["sols"][s]
            ib = st_b["sols"][s]
            print(
                "  " + s.ljust(4)
                + " | A=" + fmt(ia["exp"], 6).rjust(10) + "% (" + fmt(ia["cons_lo"], 6) + ".." + fmt(ia["cons_hi"], 6) + ")"
                + " | B=" + fmt(ib["exp"], 6).rjust(10) + "% (" + fmt(ib["cons_lo"], 6) + ".." + fmt(ib["cons_hi"], 6) + ")"
                + " | d=" + fmt(ev["d_nom"][s], 6).rjust(10) + " pp"
                + " | arb=" + ev["arb"][s]
            )
        print(
            "  -> g(" + str(eid) + ")=" + fmt(ev["g_nom"], 6) + " pp"
            + " | worst_unc=(" + fmt(ev["g_lo"], 9) + ", " + fmt(ev["g_hi"], 9) + ")"
            + " | worst_con=(" + fmt(ev["gc_lo"], 9) + ", " + fmt(ev["gc_hi"], 9) + ")"
            + " | hardest=" + ev["hardest"]
            + " | B>A_count=" + str(ev["b_wins"]) + "/4"
            + " | minB-minA=" + fmt(ev["improper"], 6) + " pp"
        )
    p_nom, p_lo, p_hi = res["pos_counts"]
    print("-" * 78)
    print(
        "Summary " + str(res["area"]) + " deg^2:"
        + " g>0 count nominal=" + str(p_nom) + "/8"
        + " (worst_low=" + str(p_lo) + "/8, worst_high=" + str(p_hi) + "/8)"
        + " | mean8=" + fmt(res["mean8_nom"], 6) + " pp"
        + " | min_g_event=Event " + str(res["worst_eid"])
        + " (g=" + fmt(res["events"][res["worst_eid"]]["g_nom"], 6) + " pp)"
    )
    print("Leave-one-out 7-event arithmetic means of g(e):")
    for drop in range(1, 9):
        m_nom, m_lo, m_hi = res["loo"][drop]
        print(
            "  omit Event " + str(drop) + ": mean7=" + fmt(m_nom, 6) + " pp"
            + " | worst_round=(" + fmt(m_lo, 9) + ", " + fmt(m_hi, 9) + ")"
        )
    if is_primary:
        print("Primary Hypothesis Verdict at 4 deg^2: " + res["verdict"])
    else:
        print("Sensitivity Status at 40 deg^2 (non-adjudicative): " + res["verdict"] + " (does not override 4 deg^2 REFUTED)")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    gw04_path = os.path.join(base_dir, "GW04.txt")
    size_bytes, sha256_hex, single_lf, line_count, groups = load_gw04(gw04_path)
    pi_val = compute_pi()
    n_total = 12 * (4 ** 12)
    full_sky = Decimal(4 * 180 * 180) / pi_val
    unit_area = full_sky / Decimal(n_total)
    checks = verify_groups(groups, n_total, unit_area)

    print("GW04.txt Verification:")
    print("  bytes=" + str(size_bytes) + " | lines=" + str(line_count) + " | single_LF=" + str(single_lf))
    print("  sha256=" + sha256_hex)
    print("  pi(50d)=" + str(pi_val)[:52])
    print("  N_L12=" + str(n_total) + " | full_sky_deg2=" + str(checks["total_area_deg2"])[:37])
    print("  unit_area_deg2=" + str(unit_area)[:38])
    print(
        "  groups=" + str(checks["group_count"])
        + " | units_exact=" + str(checks["all_units_ok"])
        + " | max_mass_sum_diff=" + str(checks["max_abs_sum_err"])
        + " | density_mono_nom=" + str(checks["all_mono_nom"])
        + " | density_mono_worst=" + str(checks["all_mono_worst"])
    )
    print("Per-Group Self-Checks (units, area_deg2, mass_sum - 10^12, mono):")
    for eid, stg, nrows, usum, area_g, diffs, mn, mw in checks["details"]:
        d_str = (
            "alert:" + str(diffs["alert"])
            + ",XPHM:" + str(diffs["XPHM"])
            + ",XPNR:" + str(diffs["XPNR"])
            + ",SEOB:" + str(diffs["SEOB"])
            + ",RIFT:" + str(diffs["RIFT"])
        )
        print(
            "  (" + str(eid) + "," + stg + ") rows=" + str(nrows)
            + " units=" + str(usum)
            + " area=" + fmt(area_g, 6)
            + " diff=(" + d_str + ")"
            + " mono=" + str(mn) + "/" + str(mw)
        )

    res4 = evaluate_area(groups, 4, unit_area)
    print_area_report(res4, "PRIMARY ANALYSIS (FROZEN HYPOTHESIS)", True)
    res40 = evaluate_area(groups, 40, unit_area)
    print_area_report(res40, "SENSITIVITY ANALYSIS (PRESET 40 DEG^2)", False)


if __name__ == "__main__":
    main()
