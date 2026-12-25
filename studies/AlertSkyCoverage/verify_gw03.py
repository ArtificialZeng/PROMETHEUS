#!/usr/bin/env python3
"""Standalone high-precision verifier for GW03 (S250830bp / GW250830_102418)."""

from decimal import Decimal, getcontext
import hashlib
from pathlib import Path
import sys

EXPECTED_BYTES = 3745
EXPECTED_SHA256 = "593016059b430cfce2c3bf8a841ed4880c09783951d2b4cbdbe5cc2a58cd11bf"
STAGE_ORDER = ("A", "B", "C")
EXPECTED_COLUMNS = ("stage", "units", "alert", "XPHM", "XPNR", "SEOB", "RIFT")
CATALOG_MODELS = ("XPHM", "XPNR", "SEOB", "RIFT")
ALL_MODELS = ("alert", "XPHM", "XPNR", "SEOB", "RIFT")
PRESET_BUDGETS = (1, 2, 3, 4, 5, 6, 8, 11, 16, 24, 32, 64, 128)
HEALPIX_ORDER = 12
TOTAL_UNITS = 12 * (4 ** HEALPIX_ORDER)
MASS_SCALE_INT = 10 ** 12


def compute_pi(prec_digits=65):
    """Compute pi via Machin formula using pure standard-library Decimal."""
    getcontext().prec = prec_digits + 20

    def arctan_inv(denom_int):
        denom = Decimal(denom_int)
        denom_sq = denom * denom
        term = Decimal(1) / denom
        total = term
        step = 1
        tol = Decimal(10) ** (-(prec_digits + 15))
        while True:
            term = -term / denom_sq
            delta = term / Decimal(2 * step + 1)
            total += delta
            if abs(delta) < tol:
                break
            step += 1
        return total

    pi_val = Decimal(4) * (Decimal(4) * arctan_inv(5) - arctan_inv(239))
    getcontext().prec = prec_digits
    return +pi_val


def load_and_verify_input(filepath):
    """Read GW03.txt from the current directory and verify digest and format."""
    raw_bytes = filepath.read_bytes()
    byte_len = len(raw_bytes)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    ends_single_lf = raw_bytes.endswith(b"\n") and not raw_bytes.endswith(b"\n\n")
    has_crlf = b"\r" in raw_bytes

    if byte_len != EXPECTED_BYTES or sha256_hex != EXPECTED_SHA256:
        raise ValueError(
            f"Input digest mismatch: bytes={byte_len}, sha256={sha256_hex}"
        )
    if not ends_single_lf or has_crlf:
        raise ValueError("Input file must use LF line endings with single final LF.")

    lines = raw_bytes.decode("utf-8").split("\n")[:-1]
    header = tuple(lines[0].split())
    if header != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected header: {header}")

    stages = {st: [] for st in STAGE_ORDER}
    for line_no, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if len(parts) != 7:
            raise ValueError(f"Malformed row at line {line_no}: {line}")
        st = parts[0]
        if st not in stages:
            raise ValueError(f"Unknown stage {st} at line {line_no}")
        units = int(parts[1])
        masses = {col: int(val) for col, val in zip(ALL_MODELS, parts[2:])}
        if units <= 0 or any(v < 0 for v in masses.values()):
            raise ValueError(f"Invalid non-positive units or negative mass at {line_no}")
        stages[st].append({"units": units, "masses": masses})

    return byte_len, sha256_hex, stages


def run_self_checks(stages, unit_area):
    """Check total units, column normalization, and alert density monotonicity."""
    half = Decimal("0.5")
    report = {}
    for st in STAGE_ORDER:
        rows = stages[st]
        n_rows = len(rows)
        unit_sum = sum(r["units"] for r in rows)
        area_sum = Decimal(unit_sum) * unit_area
        max_col_err = Decimal(n_rows) * half

        col_sums = {}
        col_ok = {}
        for col in ALL_MODELS:
            s_val = sum(r["masses"][col] for r in rows)
            diff = Decimal(s_val - MASS_SCALE_INT)
            col_sums[col] = (s_val, int(diff))
            col_ok[col] = abs(diff) <= max_col_err

        raw_noninc = True
        round_ok = True
        tie_pairs = []
        for idx in range(n_rows - 1):
            u1 = Decimal(rows[idx]["units"])
            u2 = Decimal(rows[idx + 1]["units"])
            q1 = Decimal(rows[idx]["masses"]["alert"])
            q2 = Decimal(rows[idx + 1]["masses"]["alert"])
            if q1 / u1 < q2 / u2:
                raw_noninc = False
            if (q1 + half) / u1 < max(Decimal(0), q2 - half) / u2:
                round_ok = False
            if max(Decimal(0), q1 - half) / u1 <= (q2 + half) / u2:
                tie_pairs.append((idx + 1, idx + 2))

        if unit_sum != TOTAL_UNITS or not all(col_ok.values()) or not round_ok:
            raise ValueError(f"Self-check failed for stage {st}")

        report[st] = {
            "n_rows": n_rows,
            "unit_sum": unit_sum,
            "area_sum": area_sum,
            "max_col_err_ulp": max_col_err,
            "col_sums": col_sums,
            "raw_noninc": raw_noninc,
            "round_ok": round_ok,
            "tie_pairs": tie_pairs,
        }
    return report


def build_compressed_table(rows, unit_area):
    """Keep bands crossed by preset budgets separate; merge non-boundary bands."""
    presets_dec = [Decimal(b) for b in PRESET_BUDGETS]
    annotated = []
    cum_u = 0
    for idx, row in enumerate(rows, start=1):
        u = row["units"]
        a0 = Decimal(cum_u) * unit_area
        a1 = Decimal(cum_u + u) * unit_area
        crossed = [
            b for b, b_dec in zip(PRESET_BUDGETS, presets_dec)
            if a0 <= b_dec <= a1
        ]
        annotated.append({
            "src_start": idx,
            "src_end": idx,
            "units": u,
            "masses": dict(row["masses"]),
            "crossed": crossed,
        })
        cum_u += u

    compressed = []
    for item in annotated:
        if (
            compressed
            and not compressed[-1]["crossed"]
            and not item["crossed"]
        ):
            prev = compressed[-1]
            prev["src_end"] = item["src_end"]
            prev["units"] += item["units"]
            for col in ALL_MODELS:
                prev["masses"][col] += item["masses"][col]
        else:
            compressed.append(item)

    cum_u = 0
    for c_idx, item in enumerate(compressed, start=1):
        item["comp_row"] = c_idx
        item["area_start"] = Decimal(cum_u) * unit_area
        cum_u += item["units"]
        item["area_end"] = Decimal(cum_u) * unit_area
    return compressed


def simplex_extreme_sum(q_list, weights, maximize=True):
    """Exact worst-case weighted sum under |10^12 p_i - q_i| <= 0.5 and sum(p_i)=1."""
    scale = Decimal(MASS_SCALE_INT)
    half = Decimal("0.5")
    lo = [max(Decimal(0), Decimal(q) - half) for q in q_list]
    hi = [Decimal(q) + half for q in q_list]
    rem = scale - sum(lo)
    if rem < Decimal(0) or rem > sum(h - l for l, h in zip(lo, hi)):
        raise ValueError("Infeasible rounding simplex.")

    order = list(range(len(q_list)))
    order.sort(key=lambda i: weights[i], reverse=maximize)
    p_scaled = list(lo)
    for i in order:
        cap = hi[i] - lo[i]
        add = cap if rem >= cap else rem
        p_scaled[i] += add
        rem -= add
    return sum(weights[i] * p_scaled[i] for i in range(len(q_list))) / scale


def evaluate_stage_budgets(compressed_rows):
    """Evaluate expected coverage, conservative bounds, and rounding tolerances."""
    scale = Decimal(MASS_SCALE_INT)
    half_prob = Decimal("0.5") / scale
    n_rows = len(compressed_rows)
    results = {}

    for budget in PRESET_BUDGETS:
        b_dec = Decimal(budget)
        crit_idx = None
        for idx, row in enumerate(compressed_rows):
            if row["area_start"] <= b_dec <= row["area_end"]:
                crit_idx = idx
                break
        if crit_idx is None:
            raise ValueError(f"No critical band found for budget {budget}")

        crow = compressed_rows[crit_idx]
        band_area = crow["area_end"] - crow["area_start"]
        frac = (b_dec - crow["area_start"]) / band_area

        weights_exp = [
            Decimal(1) if i < crit_idx else (frac if i == crit_idx else Decimal(0))
            for i in range(n_rows)
        ]
        weights_lo = [
            Decimal(1) if i < crit_idx else Decimal(0)
            for i in range(n_rows)
        ]
        weights_hi = [
            Decimal(1) if i <= crit_idx else Decimal(0)
            for i in range(n_rows)
        ]

        add_err_exp = (Decimal(crit_idx) + frac) * half_prob
        add_err_lo = Decimal(crit_idx) * half_prob
        add_err_hi = Decimal(crit_idx + 1) * half_prob

        per_model = {}
        for col in ALL_MODELS:
            q_list = [r["masses"][col] for r in compressed_rows]
            full_q = sum(q_list[:crit_idx])
            crit_q = q_list[crit_idx]

            exp_val = (Decimal(full_q) + frac * Decimal(crit_q)) / scale
            lo_val = Decimal(full_q) / scale
            hi_val = Decimal(full_q + crit_q) / scale

            s_exp_min = simplex_extreme_sum(q_list, weights_exp, maximize=False)
            s_exp_max = simplex_extreme_sum(q_list, weights_exp, maximize=True)
            s_lo_min = simplex_extreme_sum(q_list, weights_lo, maximize=False)
            s_hi_max = simplex_extreme_sum(q_list, weights_hi, maximize=True)

            per_model[col] = {
                "exp": exp_val,
                "lo": lo_val,
                "hi": hi_val,
                "add_err_exp": add_err_exp,
                "add_err_lo": add_err_lo,
                "add_err_hi": add_err_hi,
                "simplex_exp_min": s_exp_min,
                "simplex_exp_max": s_exp_max,
                "simplex_lo_min": s_lo_min,
                "simplex_hi_max": s_hi_max,
            }

        cat_exps = {m: per_model[m]["exp"] for m in CATALOG_MODELS}
        cat_los = {m: per_model[m]["lo"] for m in CATALOG_MODELS}
        cat_his = {m: per_model[m]["hi"] for m in CATALOG_MODELS}
        min_m = min(CATALOG_MODELS, key=lambda m: cat_exps[m])
        max_m = max(CATALOG_MODELS, key=lambda m: cat_exps[m])

        results[budget] = {
            "crit_row": crow["comp_row"],
            "crit_units": crow["units"],
            "area_start": crow["area_start"],
            "area_end": crow["area_end"],
            "frac": frac,
            "models": per_model,
            "min4_exp": cat_exps[min_m],
            "min4_model": min_m,
            "max4_exp": cat_exps[max_m],
            "max4_model": max_m,
            "min4_lo": min(cat_los.values()),
            "min4_hi": min(cat_his.values()),
            "max4_lo": max(cat_los.values()),
            "max4_hi": max(cat_his.values()),
        }
    return results


def bracket_threshold(budget_results, threshold_str, metric_key="min4_exp"):
    """Find adjacent preset budget interval bracketing a given threshold."""
    thresh = Decimal(threshold_str)
    vals = [(b, budget_results[b][metric_key]) for b in PRESET_BUDGETS]
    if vals[0][1] >= thresh:
        return f"<= {vals[0][0]} deg^2 (already {vals[0][1] * 100:.4f}% at {vals[0][0]} deg^2)"
    for idx in range(len(vals) - 1):
        b0, v0 = vals[idx]
        b1, v1 = vals[idx + 1]
        if v0 < thresh <= v1:
            return (
                f"between {b0} and {b1} deg^2 "
                f"({v0 * 100:.4f}% at {b0} deg^2 -> {v1 * 100:.4f}% at {b1} deg^2)"
            )
    b_last, v_last = vals[-1]
    return f"> {b_last} deg^2 (only {v_last * 100:.4f}% at {b_last} deg^2)"


def pct(val, digits=6):
    """Format Decimal probability in [0, 1] as percentage string."""
    return f"{val * Decimal(100):.{digits}f}%"


def main():
    pi_val = compute_pi(65)
    total_sky_area = Decimal(4 * 180 * 180) / pi_val
    unit_area = total_sky_area / Decimal(TOTAL_UNITS)

    input_path = Path("GW03.txt")
    if not input_path.is_file():
        sys.stderr.write("ERROR: GW03.txt not found in current directory.\n")
        sys.exit(1)

    byte_len, sha256_hex, stages = load_and_verify_input(input_path)
    checks = run_self_checks(stages, unit_area)

    print("==============================================================================")
    print("GW03 VERIFICATION REPORT: S250830bp / GW250830_102418 EARLY-ALERT COVERAGE")
    print("==============================================================================")
    print(f"Input file           : {input_path.name}")
    print(f"UTF-8 byte count     : {byte_len} (expected {EXPECTED_BYTES})")
    print(f"SHA256 digest        : {sha256_hex}")
    print(f"Digest verified      : {byte_len == EXPECTED_BYTES and sha256_hex == EXPECTED_SHA256}")
    print(f"Decimal precision    : {getcontext().prec} significant digits")
    print(f"Pi (first 50 digits) : {str(pi_val)[:52]}")
    print(f"Order-12 pixel count : {TOTAL_UNITS}")
    print(f"Full-sky area (deg^2): {total_sky_area:.30f}")
    print(f"Order-12 unit (deg^2): {unit_area:.36f}")

    print("\n[1] STAGE NORMALIZATION AND ALERT DENSITY MONOTONICITY SELF-CHECKS")
    for st in STAGE_ORDER:
        chk = checks[st]
        print(
            f"  Stage {st}: rows={chk['n_rows']}, units_sum={chk['unit_sum']}, "
            f"area={chk['area_sum']:.12f} deg^2, "
            f"raw_nonincreasing={chk['raw_noninc']}, "
            f"monotonic_within_rounding={chk['round_ok']}, "
            f"zero_tail_rounding_ties={chk['tie_pairs']}"
        )
        sums_str = ", ".join(
            f"{col}={s_val} (diff {diff:+d})"
            for col, (s_val, diff) in chk["col_sums"].items()
        )
        print(f"    Column sums (x10^12, tol +-{chk['max_col_err_ulp']}): {sums_str}")

    compressed = {}
    evals = {}
    print("\n[2] COMPRESSED TABLE STRUCTURE FOR PRESET BUDGETS")
    for st in STAGE_ORDER:
        compressed[st] = build_compressed_table(stages[st], unit_area)
        evals[st] = evaluate_stage_budgets(compressed[st])
        print(
            f"  Stage {st}: input_rows={len(stages[st])} -> "
            f"compressed_rows={len(compressed[st])}"
        )
        for row in compressed[st]:
            tag = (
                "crosses={" + ",".join(str(x) for x in row["crossed"]) + "}"
                if row["crossed"]
                else "interior/tail (no preset boundary)"
            )
            print(
                f"    Row {row['comp_row']:2d} (Src {row['src_start']:2d}..{row['src_end']:2d}): "
                f"units={row['units']:9d}, "
                f"area=[{row['area_start']:11.5f}, {row['area_end']:11.5f}] deg^2 | {tag}"
            )

    print("\n[3] PRIMARY ADJUDICATION AT 4 SQUARE DEGREES (THRESHOLD = 50%)")
    half_thresh = Decimal("0.5")
    for st in STAGE_ORDER:
        r4 = evals[st][4]
        role = "PRIMARY TEST" if st in ("A", "B") else "COMPARISON ONLY (NON-ADJUDICATING)"
        print(
            f"  Stage {st} [{role}] | CritRow={r4['crit_row']}, "
            f"CritUnits={r4['crit_units']}, "
            f"Band=[{r4['area_start']:.6f}, {r4['area_end']:.6f}] deg^2, "
            f"AreaFraction={r4['frac']:.15f}"
        )
        for col in ALL_MODELS:
            m = r4["models"][col]
            print(
                f"    {col:5s}: Expected={pct(m['exp'], 10)} "
                f"(add_tol +-{m['add_err_exp'] * 100:.4e}%, "
                f"simplex=[{pct(m['simplex_exp_min'], 10)}, {pct(m['simplex_exp_max'], 10)}]) | "
                f"Conservative=[{pct(m['lo'], 10)}, {pct(m['hi'], 10)}]"
            )

    a4 = evals["A"][4]
    b4 = evals["B"][4]
    a_closest = a4["max4_model"]
    b_closest = b4["min4_model"]

    a_exp_strict_pass = all(
        a4["models"][m]["simplex_exp_max"] < half_thresh for m in CATALOG_MODELS
    )
    b_exp_strict_pass = all(
        b4["models"][m]["simplex_exp_min"] > half_thresh for m in CATALOG_MODELS
    )
    a_extreme_tie_pass = all(
        a4["models"][m]["simplex_hi_max"] < half_thresh for m in CATALOG_MODELS
    )
    b_extreme_tie_pass = all(
        b4["models"][m]["simplex_lo_min"] > half_thresh for m in CATALOG_MODELS
    )

    verdict = "CONFIRMED" if (a_exp_strict_pass and b_exp_strict_pass) else "REFUTED"
    print("\n  --- 4 deg^2 Hypothesis Verdict Summary ---")
    print(f"  Stage A all 4 expected < 50% (incl. rounding) : {a_exp_strict_pass}")
    print(
        f"    Closest Stage A model to 50% : {a_closest} at "
        f"{pct(a4['models'][a_closest]['exp'], 10)} "
        f"(margin below 50%: {pct(half_thresh - a4['models'][a_closest]['exp'], 10)})"
    )
    print(
        f"    Stage A adversarial upper tie-break + rounding max ({a_closest}): "
        f"{pct(a4['models'][a_closest]['simplex_hi_max'], 10)} "
        f"(all < 50%: {a_extreme_tie_pass})"
    )
    print(f"  Stage B all 4 expected > 50% (incl. rounding) : {b_exp_strict_pass}")
    print(
        f"    Closest Stage B model to 50% : {b_closest} at "
        f"{pct(b4['models'][b_closest]['exp'], 10)} "
        f"(margin above 50%: {pct(b4['models'][b_closest]['exp'] - half_thresh, 10)})"
    )
    print(
        f"    Stage B adversarial lower tie-break + rounding min ({b_closest}): "
        f"{pct(b4['models'][b_closest]['simplex_lo_min'], 10)} "
        f"(all > 50%: {b_extreme_tie_pass})"
    )
    print(f"  FINAL PRE-FROZEN HYPOTHESIS VERDICT           : {verdict}")
    print(
        f"  ROBUST TO EXTREME TIE-BREAKING + ROUNDING     : "
        f"{a_extreme_tie_pass and b_extreme_tie_pass}"
    )

    print("\n[4] COVERAGE SUMMARY ACROSS ALL 13 PRESET AREA BUDGETS")
    for st in STAGE_ORDER:
        print(f"  --- Stage {st} ---")
        print(
            "  Budg |Alert_Exp [Alert_Lo, Alert_Hi] | XPHM_Exp | XPNR_Exp | "
            "SEOB_Exp | RIFT_Exp | Min4_Exp (Mod) | Max4_Exp (Mod) | "
            "[Min4_Lo, Max4_Hi]"
        )
        for b in PRESET_BUDGETS:
            rb = evals[st][b]
            md = rb["models"]
            al_str = (
                f"{pct(md['alert']['exp'], 4):>8s} "
                f"[{pct(md['alert']['lo'], 4):>8s},{pct(md['alert']['hi'], 4):>8s}]"
            )
            env_str = f"[{pct(rb['min4_lo'], 4):>8s},{pct(rb['max4_hi'], 4):>8s}]"
            print(
                f"  {b:4d} |{al_str} |"
                f"{pct(md['XPHM']['exp'], 4):>9s} |"
                f"{pct(md['XPNR']['exp'], 4):>9s} |"
                f"{pct(md['SEOB']['exp'], 4):>9s} |"
                f"{pct(md['RIFT']['exp'], 4):>9s} | "
                f"{pct(rb['min4_exp'], 4):>8s} ({rb['min4_model']:4s}) | "
                f"{pct(rb['max4_exp'], 4):>8s} ({rb['max4_model']:4s}) | "
                f"{env_str}"
            )

    print("\n[5] SECONDARY WORST-CASE (MIN OF 4 CATALOG SOLUTIONS) BUDGET INTERVALS")
    for st in STAGE_ORDER:
        int50_exp = bracket_threshold(evals[st], "0.5", "min4_exp")
        int50_lo = bracket_threshold(evals[st], "0.5", "min4_lo")
        int50_hi = bracket_threshold(evals[st], "0.5", "min4_hi")
        int90_exp = bracket_threshold(evals[st], "0.9", "min4_exp")
        int90_lo = bracket_threshold(evals[st], "0.9", "min4_lo")
        int90_hi = bracket_threshold(evals[st], "0.9", "min4_hi")
        print(f"  Stage {st}:")
        print(f"    Worst-case Expected >= 50% : {int50_exp}")
        print(f"    Worst-case Lower    >= 50% : {int50_lo}")
        print(f"    Worst-case Upper    >= 50% : {int50_hi}")
        print(f"    Worst-case Expected >= 90% : {int90_exp}")
        print(f"    Worst-case Lower    >= 90% : {int90_lo}")
        print(f"    Worst-case Upper    >= 90% : {int90_hi}")


if __name__ == "__main__":
    main()
