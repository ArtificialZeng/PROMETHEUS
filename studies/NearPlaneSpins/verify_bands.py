#!/usr/bin/env python3
"""
GWTC-6.0 Near-Orbital-Plane Spin-Tilt Asymmetry Audit (Research GW06 / 01).
Standalone Python >= 3.8 script using only the Python standard library.
Reads bands.txt from the script directory (or current working directory).
"""

import hashlib
import math
from pathlib import Path

EXPECTED_BYTES = 40841
EXPECTED_SHA256 = "3e93ab5a2f0e3ed67ea4709d0fc7f00c4e89a8c979744856b3e9abec26ff9791"
EXPECTED_COUNTS = {"D": 2486, "P": 2000}
MODEL_NAMES = {"D": "Default BBH-6", "P": "PixelPop"}
SCALE = 2000


def locate_bands_file():
    if "__file__" in globals():
        candidate = Path(__file__).resolve().parent / "bands.txt"
        if candidate.is_file():
            return candidate
    fallback = Path("bands.txt")
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("bands.txt not found in script directory or current directory.")


def load_and_verify_bands(path):
    raw = path.read_bytes()
    byte_len = len(raw)
    sha256_hex = hashlib.sha256(raw).hexdigest()
    if byte_len != EXPECTED_BYTES:
        raise ValueError(f"Byte length mismatch: got {byte_len}, expected {EXPECTED_BYTES}")
    if sha256_hex != EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: got {sha256_hex}, expected {EXPECTED_SHA256}")
    if b"\r" in raw:
        raise ValueError("CR byte found; expected LF-only line endings.")
    if not raw.endswith(b"\n") or raw.endswith(b"\n\n"):
        raise ValueError("File must end with a single LF newline.")
    text = raw.decode("ascii")
    lines = text.split("\n")[:-1]
    if not lines or lines[0] != "@ D 2486":
        raise ValueError("File must start with header '@ D 2486'.")
    sections = {}
    order = []
    curr_tag = None
    curr_expected = None
    buf = []

    def flush_section():
        if curr_tag is None:
            return
        digits = "".join(buf)
        if not digits.isdigit():
            raise ValueError(f"Non-digit characters in section {curr_tag}.")
        if len(digits) != curr_expected * 9:
            raise ValueError(f"Section {curr_tag} digit count {len(digits)} != {curr_expected * 9}.")
        rows = []
        for idx in range(0, len(digits), 9):
            a = int(digits[idx:idx + 3])
            b = int(digits[idx + 3:idx + 6])
            h = int(digits[idx + 6:idx + 9])
            rows.append((a, b, h))
        sections[curr_tag] = rows
        order.append(curr_tag)

    for line in lines:
        if line.startswith("@ "):
            flush_section()
            parts = line.split(" ")
            if len(parts) != 3:
                raise ValueError(f"Malformed header line: {line!r}")
            curr_tag = parts[1]
            curr_expected = int(parts[2])
            if curr_tag in sections:
                raise ValueError(f"Duplicate section tag: {curr_tag}")
            buf = []
        else:
            buf.append(line)
    flush_section()
    if order != ["D", "P"]:
        raise ValueError(f"Unexpected section order: {order}")
    for tag, exp_n in EXPECTED_COUNTS.items():
        if len(sections[tag]) != exp_n:
            raise ValueError(f"Row count mismatch for {tag}: {len(sections[tag])} != {exp_n}")
    return byte_len, sha256_hex, sections


def quantile_type7(sorted_vals, p):
    n = len(sorted_vals)
    pos = p * (n - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = int(math.ceil(pos))
    frac = pos - lo_idx
    return sorted_vals[lo_idx] * (1.0 - frac) + sorted_vals[hi_idx] * frac


def quantile_type1(sorted_vals, p):
    n = len(sorted_vals)
    if p <= 0.0:
        return sorted_vals[0]
    idx = int(math.ceil(p * n)) - 1
    return sorted_vals[max(0, min(n - 1, idx))]


def row_feasible_bounds(a, b, h):
    a_lo = max(0, 2 * a - 1)
    a_hi = min(SCALE, 2 * a + 1)
    b_lo = max(0, 2 * b - 1)
    b_hi = min(SCALE, 2 * b + 1)
    h_lo = max(0, 2 * h - 1)
    h_hi = min(SCALE, 2 * h + 1)
    nom_ok = (0 <= a <= h <= 1000) and (0 <= b <= 1000 - h <= 1000) and (a + b <= 1000)
    h_eff_lo = max(h_lo, a_lo)
    h_eff_hi = min(h_hi, SCALE - b_lo)
    if h_eff_lo > h_eff_hi:
        raise ValueError(f"Infeasible row interval: ({a}, {b}, {h})")
    a_eff_lo = a_lo
    a_eff_hi = min(a_hi, h_eff_hi)
    b_eff_lo = b_lo
    b_eff_hi = min(b_hi, SCALE - h_eff_lo)
    box_inside_interior = (a_hi < h_lo) and (b_hi < SCALE - h_hi) and (a_lo > 0) and (b_lo > 0)
    d_lo = a_eff_lo - b_eff_hi
    d_hi = a_eff_hi - b_eff_lo
    d_nom = 2 * (a - b)
    return {
        "nom_ok": nom_ok,
        "box_inside_interior": box_inside_interior,
        "a_lo": a_eff_lo,
        "a_hi": a_eff_hi,
        "b_lo": b_eff_lo,
        "b_hi": b_eff_hi,
        "h_lo": h_eff_lo,
        "h_hi": h_eff_hi,
        "d_lo": d_lo,
        "d_nom": d_nom,
        "d_hi": d_hi,
        "polar_pro_slack": h_lo - a_hi,
        "polar_ret_slack": SCALE - h_hi - b_hi,
        "sum_ab_slack": SCALE - a_hi - b_hi,
    }


def analyze_model(tag, rows):
    n = len(rows)
    req_95 = int(math.ceil(0.95 * n))
    nom_violations = 0
    non_interior_rows = 0
    min_pro_slack = SCALE
    min_ret_slack = SCALE
    min_ab_slack = SCALE

    d_lo_list, d_nom_list, d_hi_list = [], [], []
    h_lo_list, h_nom_list, h_hi_list = [], [], []
    w3_lo_list, w3_nom_list, w3_hi_list = [], [], []

    c_ge002_lo, c_ge002_nom, c_ge002_hi = 0, 0, 0
    c_gt002_lo, c_gt002_nom, c_gt002_hi = 0, 0, 0
    c_gt0_lo, c_gt0_nom, c_gt0_hi = 0, 0, 0
    c_ge0_lo, c_ge0_nom, c_ge0_hi = 0, 0, 0
    c_hgt05_lo, c_hgt05_nom, c_hgt05_hi = 0, 0, 0
    c_joint_lo, c_joint_nom_s, c_joint_nom_ns, c_joint_hi = 0, 0, 0, 0
    c_joint_ns_lo, c_joint_ns_hi = 0, 0
    c_w3_ge002_lo, c_w3_ge002_nom, c_w3_ge002_hi = 0, 0, 0

    prograde_hemi_retro_plane_guar = []
    prograde_hemi_sym_plane = []
    high_hemi_low_plane = []
    all_indexed = []

    for idx1, (a, b, h) in enumerate(rows, start=1):
        fb = row_feasible_bounds(a, b, h)
        if not fb["nom_ok"]:
            nom_violations += 1
        if not fb["box_inside_interior"]:
            non_interior_rows += 1
        min_pro_slack = min(min_pro_slack, fb["polar_pro_slack"])
        min_ret_slack = min(min_ret_slack, fb["polar_ret_slack"])
        min_ab_slack = min(min_ab_slack, fb["sum_ab_slack"])

        d_lo, d_nom, d_hi = fb["d_lo"], fb["d_nom"], fb["d_hi"]
        h_lo, h_nom, h_hi = fb["h_lo"], 2 * h, fb["h_hi"]

        d_lo_list.append(d_lo / SCALE)
        d_nom_list.append(d_nom / SCALE)
        d_hi_list.append(d_hi / SCALE)

        h_lo_list.append(h_lo / SCALE)
        h_nom_list.append(h_nom / SCALE)
        h_hi_list.append(h_hi / SCALE)

        if d_lo <= 0 <= d_hi:
            w3_lo = 0
        else:
            w3_lo = min(abs(d_lo), abs(d_hi))
        w3_nom = abs(d_nom)
        w3_hi = max(abs(d_lo), abs(d_hi))
        w3_lo_list.append(w3_lo / SCALE)
        w3_nom_list.append(w3_nom / SCALE)
        w3_hi_list.append(w3_hi / SCALE)

        if d_lo >= 40:
            c_ge002_lo += 1
        if d_nom >= 40:
            c_ge002_nom += 1
        if d_hi >= 40:
            c_ge002_hi += 1

        if d_lo > 40:
            c_gt002_lo += 1
        if d_nom > 40:
            c_gt002_nom += 1
        if d_hi > 40:
            c_gt002_hi += 1

        if d_lo > 0:
            c_gt0_lo += 1
        if d_nom > 0:
            c_gt0_nom += 1
        if d_hi > 0:
            c_gt0_hi += 1

        if d_lo >= 0:
            c_ge0_lo += 1
        if d_nom >= 0:
            c_ge0_nom += 1
        if d_hi >= 0:
            c_ge0_hi += 1

        if h_lo > 1000:
            c_hgt05_lo += 1
        if h_nom > 1000:
            c_hgt05_nom += 1
        if h_hi > 1000:
            c_hgt05_hi += 1

        if (h_lo > 1000) and (d_lo > h_hi - 1000):
            c_joint_lo += 1
        if (h_lo > 1000) and (d_lo >= h_hi - 1000):
            c_joint_ns_lo += 1
        if (h_nom > 1000) and (d_nom > h_nom - 1000):
            c_joint_nom_s += 1
        if (h_nom > 1000) and (d_nom >= h_nom - 1000):
            c_joint_nom_ns += 1
        h_cand_lo = max(fb["h_lo"], fb["a_hi"])
        h_cand_hi = min(fb["h_hi"], SCALE - fb["b_lo"])
        open_lo = 1000
        open_hi = 1000 + d_hi
        if (h_cand_lo <= h_cand_hi) and (open_lo < open_hi) and (h_cand_lo < open_hi) and (open_lo < h_cand_hi):
            c_joint_hi += 1
        if (h_cand_lo <= h_cand_hi) and (open_lo < open_hi) and (h_cand_lo <= open_hi) and (open_lo < h_cand_hi):
            c_joint_ns_hi += 1

        if w3_lo >= 40:
            c_w3_ge002_lo += 1
        if w3_nom >= 40:
            c_w3_ge002_nom += 1
        if w3_hi >= 40:
            c_w3_ge002_hi += 1

        rec = (idx1, a, b, h, d_lo, d_nom, d_hi, w3_lo, w3_hi)
        all_indexed.append(rec)
        if (h_lo > 1000) and (d_hi < 0):
            prograde_hemi_retro_plane_guar.append(rec)
        if (h_lo > 1000) and (a == b):
            prograde_hemi_sym_plane.append(rec)
        if (h_lo > 1000) and (d_hi < 40):
            high_hemi_low_plane.append(rec)

    d_lo_s = sorted(d_lo_list)
    d_nom_s = sorted(d_nom_list)
    d_hi_s = sorted(d_hi_list)
    h_lo_s = sorted(h_lo_list)
    h_nom_s = sorted(h_nom_list)
    h_hi_s = sorted(h_hi_list)
    w3_lo_s = sorted(w3_lo_list)
    w3_nom_s = sorted(w3_nom_list)
    w3_hi_s = sorted(w3_hi_list)

    all_indexed.sort(key=lambda x: (x[5], -x[3], x[0]))
    prograde_hemi_retro_plane_guar.sort(key=lambda x: (x[5], -x[3], x[0]))
    prograde_hemi_sym_plane.sort(key=lambda x: (-x[3], x[0]))
    high_hemi_low_plane.sort(key=lambda x: (-x[3], x[5], x[0]))

    return {
        "tag": tag,
        "name": MODEL_NAMES[tag],
        "n": n,
        "req_95": req_95,
        "nom_violations": nom_violations,
        "non_interior_rows": non_interior_rows,
        "min_pro_slack": min_pro_slack / SCALE,
        "min_ret_slack": min_ret_slack / SCALE,
        "min_ab_slack": min_ab_slack / SCALE,
        "c_ge002": (c_ge002_lo, c_ge002_nom, c_ge002_hi),
        "c_gt002": (c_gt002_lo, c_gt002_nom, c_gt002_hi),
        "c_gt0": (c_gt0_lo, c_gt0_nom, c_gt0_hi),
        "c_ge0": (c_ge0_lo, c_ge0_nom, c_ge0_hi),
        "c_hgt05": (c_hgt05_lo, c_hgt05_nom, c_hgt05_hi),
        "c_joint": (c_joint_lo, c_joint_nom_s, c_joint_nom_ns, c_joint_hi, c_joint_ns_lo, c_joint_ns_hi),
        "c_w3_ge002": (c_w3_ge002_lo, c_w3_ge002_nom, c_w3_ge002_hi),
        "q_d_t7": {p: (quantile_type7(d_lo_s, p), quantile_type7(d_nom_s, p), quantile_type7(d_hi_s, p)) for p in (0.05, 0.50, 0.95)},
        "q_d_t1": {p: (quantile_type1(d_lo_s, p), quantile_type1(d_nom_s, p), quantile_type1(d_hi_s, p)) for p in (0.05, 0.50, 0.95)},
        "q_h_t7": {p: (quantile_type7(h_lo_s, p), quantile_type7(h_nom_s, p), quantile_type7(h_hi_s, p)) for p in (0.05, 0.50, 0.95)},
        "q_w3_t7": {p: (quantile_type7(w3_lo_s, p), quantile_type7(w3_nom_s, p), quantile_type7(w3_hi_s, p)) for p in (0.05, 0.50, 0.95)},
        "most_neg": all_indexed[:5],
        "pro_hemi_retro_plane": prograde_hemi_retro_plane_guar,
        "pro_hemi_sym_plane": prograde_hemi_sym_plane,
        "high_hemi_low_plane": high_hemi_low_plane[:5],
    }


def fmt_share(cnt, n):
    return f"{cnt}/{n} ({100.0 * cnt / n:.4f}%)"


def main():
    path = locate_bands_file()
    byte_len, sha256_hex, sections = load_and_verify_bands(path)
    print("=== GW06/01 NEAR-ORBITAL-PLANE SPIN-TILT ASYMMETRY AUDIT ===")
    print(f"Input file       : {path.name}")
    print(f"UTF-8 byte count : {byte_len} (expected {EXPECTED_BYTES}) -> OK")
    print(f"SHA256           : {sha256_hex} -> OK")
    print(f"Row counts       : D={len(sections['D'])}, P={len(sections['P'])} -> OK")

    results = {tag: analyze_model(tag, sections[tag]) for tag in ("D", "P")}

    for tag in ("D", "P"):
        res = results[tag]
        n = res["n"]
        print("")
        print(f"--- Model {tag}: {res['name']} (N = {n}, 95% threshold = {res['req_95']} rows) ---")
        print(
            f"Feasibility check: nominal_violations={res['nom_violations']}, "
            f"non_interior_boxes={res['non_interior_rows']}, "
            f"min_slack(H-A)={res['min_pro_slack']:.4f}, "
            f"min_slack(1-H-B)={res['min_ret_slack']:.4f}, "
            f"min_slack(1-A-B)={res['min_ab_slack']:.4f}"
        )

        lo2, nom2, hi2 = res["c_ge002"]
        lo2s, nom2s, hi2s = res["c_gt002"]
        print(
            f"Primary P(A-B >= 0.02) [worst-case bounds]: [{fmt_share(lo2, n)}, {fmt_share(hi2, n)}] "
            f"| nominal={fmt_share(nom2, n)}"
        )
        print(
            f"Strict  P(A-B >  0.02) [boundary check]   : [{fmt_share(lo2s, n)}, {fmt_share(hi2s, n)}] "
            f"| nominal={fmt_share(nom2s, n)}"
        )
        print(
            f"Margin vs 95% ({res['req_95']} rows): lower={lo2 - res['req_95']:+d} rows ({100.0 * lo2 / n - 95.0:+.4f} pp), "
            f"upper={hi2 - res['req_95']:+d} rows ({100.0 * hi2 / n - 95.0:+.4f} pp)"
        )

        lo0, nom0, hi0 = res["c_gt0"]
        lo0n, nom0n, hi0n = res["c_ge0"]
        print(
            f"Zero-cross P(A-B >  0) [strict]           : [{fmt_share(lo0, n)}, {fmt_share(hi0, n)}] "
            f"| nominal={fmt_share(nom0, n)}"
        )
        print(
            f"Zero-cross P(A-B >= 0) [non-strict]       : [{fmt_share(lo0n, n)}, {fmt_share(hi0n, n)}] "
            f"| nominal={fmt_share(nom0n, n)}"
        )

        qd7 = res["q_d_t7"]
        qd1 = res["q_d_t1"]
        print("A-B quantiles (Type-7 linear interpolation, pos = p*(N-1)):")
        for p, lbl in ((0.05, "05%"), (0.50, "50%"), (0.95, "95%")):
            qlo, qnom, qhi = qd7[p]
            q1lo, q1nom, q1hi = qd1[p]
            print(
                f"  Q_{lbl}: worst-case [{qlo:+.6f}, {qhi:+.6f}] (nominal {qnom:+.6f}) "
                f"| Type-1 inverse-ECDF [{q1lo:+.6f}, {q1hi:+.6f}] (nominal {q1nom:+.6f})"
            )

        hlo, hnom, hhi = res["c_hgt05"]
        qh = res["q_h_t7"]
        print(
            f"Control P(H > 0.5)                        : [{fmt_share(hlo, n)}, {fmt_share(hhi, n)}] "
            f"| nominal={fmt_share(hnom, n)}"
        )
        print(
            f"Control H quantiles (Type-7)              : "
            f"5%=[{qh[0.05][0]:.4f}, {qh[0.05][2]:.4f}] (nom {qh[0.05][1]:.4f}), "
            f"50%=[{qh[0.50][0]:.4f}, {qh[0.50][2]:.4f}] (nom {qh[0.50][1]:.4f}), "
            f"95%=[{qh[0.95][0]:.4f}, {qh[0.95][2]:.4f}] (nom {qh[0.95][1]:.4f})"
        )

        jlo, jnoms, jnomns, jhi, jnslo, jnshi = res["c_joint"]
        print(
            f"Joint P(2H-1 > 0 & A-B >  (2H-1)/2)       : [{fmt_share(jlo, n)}, {fmt_share(jhi, n)}] "
            f"| nominal={fmt_share(jnoms, n)}"
        )
        print(
            f"Joint P(2H-1 > 0 & A-B >= (2H-1)/2)       : [{fmt_share(jnslo, n)}, {fmt_share(jnshi, n)}] "
            f"| nominal={fmt_share(jnomns, n)}"
        )

        wlo, wnom, whi = res["c_w3_ge002"]
        qw = res["q_w3_t7"]
        print(
            f"Min 3rd-comp mass w3_min = |A-B| (Type-7) : "
            f"5%=[{qw[0.05][0]:.6f}, {qw[0.05][2]:.6f}] (nom {qw[0.05][1]:.6f}), "
            f"50%=[{qw[0.50][0]:.6f}, {qw[0.50][2]:.6f}] (nom {qw[0.50][1]:.6f}), "
            f"95%=[{qw[0.95][0]:.6f}, {qw[0.95][2]:.6f}] (nom {qw[0.95][1]:.6f})"
        )
        print(
            f"Max 2-class explainable 1-|A-B| (Type-7)  : "
            f"5%=[{1.0 - qw[0.95][2]:.6f}, {1.0 - qw[0.95][0]:.6f}] (nom {1.0 - qw[0.95][1]:.6f}), "
            f"50%=[{1.0 - qw[0.50][2]:.6f}, {1.0 - qw[0.50][0]:.6f}] (nom {1.0 - qw[0.50][1]:.6f}), "
            f"95%=[{1.0 - qw[0.05][2]:.6f}, {1.0 - qw[0.05][0]:.6f}] (nom {1.0 - qw[0.05][1]:.6f})"
        )
        print(
            f"Folded P(|A-B| >= 0.02) [contrast only]   : [{fmt_share(wlo, n)}, {fmt_share(whi, n)}] "
            f"| nominal={fmt_share(wnom, n)}"
        )

        print("Key counterexamples (most negative A-B):")
        for idx1, a, b, h, dlo, dnom, dhi, w3l, w3h in res["most_neg"][:3]:
            print(
                f"  row {idx1:4d}: A={a/1000:.3f}, B={b/1000:.3f}, H={h/1000:.3f}, "
                f"A-B in [{dlo/SCALE:+.4f}, {dhi/SCALE:+.4f}] (nom {dnom/SCALE:+.3f}), "
                f"w3_min in [{w3l/SCALE:.4f}, {w3h/SCALE:.4f}]"
            )
        phr = res["pro_hemi_retro_plane"]
        print(f"Guaranteed H > 0.5 & A < B rows: count = {len(phr)}")
        for idx1, a, b, h, dlo, dnom, dhi, w3l, w3h in phr[:3]:
            print(
                f"  row {idx1:4d}: A={a/1000:.3f}, B={b/1000:.3f}, H={h/1000:.3f}, "
                f"A-B in [{dlo/SCALE:+.4f}, {dhi/SCALE:+.4f}] (nom {dnom/SCALE:+.3f}), "
                f"P++={(h-a)/1000:.3f}, P--={(1000-h-b)/1000:.3f}"
            )
        phs = res["pro_hemi_sym_plane"]
        print(f"Guaranteed H > 0.5 & nominal A == B rows: count = {len(phs)}")
        for idx1, a, b, h, dlo, dnom, dhi, w3l, w3h in phs[:3]:
            print(
                f"  row {idx1:4d}: A={a/1000:.3f}, B={b/1000:.3f}, H={h/1000:.3f}, "
                f"A-B in [{dlo/SCALE:+.4f}, {dhi/SCALE:+.4f}], w3_min in [{w3l/SCALE:.4f}, {w3h/SCALE:.4f}]"
            )
        print("Highest-H rows with guaranteed A-B < 0.02 (H > 0.5):")
        for idx1, a, b, h, dlo, dnom, dhi, w3l, w3h in res["high_hemi_low_plane"][:3]:
            print(
                f"  row {idx1:4d}: A={a/1000:.3f}, B={b/1000:.3f}, H={h/1000:.3f}, "
                f"A-B in [{dlo/SCALE:+.4f}, {dhi/SCALE:+.4f}] (nom {dnom/SCALE:+.3f})"
            )

    d_hi_share = results["D"]["c_ge002"][2] / results["D"]["n"]
    p_hi_share = results["P"]["c_ge002"][2] / results["P"]["n"]
    d_lo_share = results["D"]["c_ge002"][0] / results["D"]["n"]
    p_lo_share = results["P"]["c_ge002"][0] / results["P"]["n"]
    if d_hi_share < 0.95 or p_hi_share < 0.95:
        verdict = "REFUTED (upper bound < 0.95 in at least one model; BOTH models < 0.95)"
    elif d_lo_share >= 0.95 and p_lo_share >= 0.95:
        verdict = "PASSED (lower bound >= 0.95 in both models)"
    else:
        verdict = "INCONCLUSIVE (interval straddles 0.95)"

    weakest = "D" if d_hi_share <= p_hi_share else "P"
    closest_95 = "D" if abs(d_hi_share - 0.95) <= abs(p_hi_share - 0.95) else "P"
    d_gt0_lo = results["D"]["c_gt0"][0] / results["D"]["n"]
    p_gt0_lo = results["P"]["c_gt0"][0] / results["P"]["n"]
    closest_gt0 = "D" if d_gt0_lo <= p_gt0_lo else "P"
    print("")
    print("=== PRE-REGISTERED HYPOTHESIS VERDICT ===")
    print(f"Decision                : {verdict}")
    print(
        f"Lowest 0.02 support     : Model {weakest} ({MODEL_NAMES[weakest]}), "
        f"upper bound = {100.0 * results[weakest]['c_ge002'][2] / results[weakest]['n']:.4f}%"
    )
    print(
        f"Closest to 95% (0.02)   : Model {closest_95} ({MODEL_NAMES[closest_95]}), "
        f"upper bound = {100.0 * results[closest_95]['c_ge002'][2] / results[closest_95]['n']:.4f}%"
    )
    print(
        f"Closest to 95% (A-B>0)  : Model {closest_gt0} ({MODEL_NAMES[closest_gt0]}), "
        f"strict lower bound = {100.0 * results[closest_gt0]['c_gt0'][0] / results[closest_gt0]['n']:.4f}%"
    )


if __name__ == "__main__":
    main()
