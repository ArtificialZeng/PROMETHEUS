#!/usr/bin/env python3
"""GW05/01 exact joint component-spin sign verifier (Python 3 stdlib only)."""
import hashlib
import math
import sys
EXPECTED_BYTES = 2163
EXPECTED_SHA256 = "9add81a2286329187115a711196efe484b2c5d9cf9afaadeb3ef040ca80cf3d0"
PRIMARY_FIT = "C00:IMRPhenomXPHM-SpinTaylor:Bilby"
VALID_CHARS = set("mpzx")
def is_physically_feasible(c, s1, s2):
    if s1 == "z" and s2 == "z":
        return c == "z"
    if s1 in ("m", "z") and s2 in ("m", "z"):
        return c == "m"
    if s1 in ("p", "z") and s2 in ("p", "z"):
        return c == "p"
    return c in ("m", "p", "z")
FEASIBLE_TRIPLES = tuple(
    (c, s1, s2)
    for c in ("m", "p", "z")
    for s1 in ("m", "p", "z")
    for s2 in ("m", "p", "z")
    if is_physically_feasible(c, s1, s2)
)
def row_bounds(c, s1, s2):
    compat = [
        t for t in FEASIBLE_TRIPLES
        if (c == "x" or c == t[0])
        and (s1 == "x" or s1 == t[1])
        and (s2 == "x" or s2 == t[2])
    ]
    if not compat:
        return (1, 0), (0, 0)
    def score(t):
        neg = 1 if t[0] == "m" else 0
        opp = 1 if (t[0] == "m" and (t[1] + t[2]) in ("mp", "pm")) else 0
        return 3 * opp - neg, neg, opp
    scored = [score(t) for t in compat]
    lo = min(scored, key=lambda x: x[0])
    hi = max(scored, key=lambda x: x[0])
    return (lo[1], lo[2]), (hi[1], hi[2])
def parse_signs(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    n_bytes = len(raw)
    sha256 = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    groups = []
    cur = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("@ "):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError("Malformed header: " + line)
            cur = {
                "event": parts[1],
                "fit": parts[2],
                "declared": int(parts[3]),
                "pats": {},
            }
            groups.append(cur)
        else:
            parts = line.split()
            if cur is None or len(parts) != 2 or len(parts[0]) != 6:
                raise ValueError("Malformed pattern row: " + line)
            pat = parts[0]
            if not set(pat).issubset(VALID_CHARS):
                raise ValueError("Invalid symbol in pattern: " + pat)
            if pat in cur["pats"]:
                raise ValueError("Duplicate pattern in group: " + pat)
            cur["pats"][pat] = int(parts[1])
    return n_bytes, sha256, groups
def analyze_stage(pats, idx):
    ic, i1, i2 = idx
    n_neg = 0
    quads = {"mp": 0, "pm": 0, "mm": 0, "pp": 0, "z_bound": 0, "x_unk": 0}
    n_z_any = 0
    n_x_any = 0
    unphys = 0
    n_neg_cons = 0
    n_opp_cons = 0
    n_neg_lib = 0
    n_opp_lib = 0
    for pat, cnt in pats.items():
        c = pat[ic]
        s1 = pat[i1]
        s2 = pat[i2]
        if "z" in (c, s1, s2):
            n_z_any += cnt
        if "x" in (c, s1, s2):
            n_x_any += cnt
        if "x" not in (c, s1, s2) and not is_physically_feasible(c, s1, s2):
            unphys += cnt
        if c == "m":
            n_neg += cnt
            pair = s1 + s2
            if pair in ("mp", "pm", "mm", "pp"):
                quads[pair] += cnt
            elif "x" in pair:
                quads["x_unk"] += cnt
            else:
                quads["z_bound"] += cnt
        (neg_lo, opp_lo), (neg_hi, opp_hi) = row_bounds(c, s1, s2)
        n_neg_cons += cnt * neg_lo
        n_opp_cons += cnt * opp_lo
        n_neg_lib += cnt * neg_hi
        n_opp_lib += cnt * opp_hi
    n_opp = quads["mp"] + quads["pm"]
    margin = 3 * n_opp - n_neg
    margin_cons = 3 * n_opp_cons - n_neg_cons
    margin_lib = 3 * n_opp_lib - n_neg_lib
    s1_neg_all = sum(cnt for pat, cnt in pats.items() if pat[i1] == "m")
    s2_neg_all = sum(cnt for pat, cnt in pats.items() if pat[i2] == "m")
    s1_neg_cond = quads["mm"] + quads["mp"]
    s2_neg_cond = quads["mm"] + quads["pm"]
    return {
        "n_neg": n_neg,
        "quads": quads,
        "n_opp": n_opp,
        "margin": margin,
        "margin_cons": margin_cons,
        "margin_lib": margin_lib,
        "n_z_any": n_z_any,
        "n_x_any": n_x_any,
        "unphys": unphys,
        "s1_neg_all": s1_neg_all,
        "s2_neg_all": s2_neg_all,
        "s1_neg_cond": s1_neg_cond,
        "s2_neg_cond": s2_neg_cond,
    }
def analyze_transitions(pats):
    m_to_nonm = sum(cnt for pat, cnt in pats.items() if pat[0] == "m" and pat[3] != "m")
    nonm_to_m = sum(cnt for pat, cnt in pats.items() if pat[0] != "m" and pat[3] == "m")
    flip_pats = sorted((pat, cnt) for pat, cnt in pats.items() if pat[0] != pat[3])
    cats = ("mp", "pm", "mm")
    mat = {r: {c: 0 for c in cats} for r in cats}
    both_neg = 0
    bound_or_pp = 0
    chg_s1_only = 0
    chg_s2_only = 0
    chg_both = 0
    for pat, cnt in pats.items():
        if pat[0] == "m" and pat[3] == "m":
            both_neg += cnt
            qr = pat[1:3]
            qi = pat[4:6]
            if qr in cats and qi in cats:
                mat[qr][qi] += cnt
            else:
                bound_or_pp += cnt
            c1 = pat[1] != pat[4]
            c2 = pat[2] != pat[5]
            if c1 and not c2:
                chg_s1_only += cnt
            elif c2 and not c1:
                chg_s2_only += cnt
            elif c1 and c2:
                chg_both += cnt
    mm_to_opp = mat["mm"]["mp"] + mat["mm"]["pm"]
    opp_to_mm = mat["mp"]["mm"] + mat["pm"]["mm"]
    return {
        "m_to_nonm": m_to_nonm,
        "nonm_to_m": nonm_to_m,
        "flip_pats": flip_pats,
        "both_neg": both_neg,
        "mat": mat,
        "bound_or_pp": bound_or_pp,
        "chg_s1_only": chg_s1_only,
        "chg_s2_only": chg_s2_only,
        "chg_both": chg_both,
        "chg_any": chg_s1_only + chg_s2_only + chg_both,
        "mm_to_opp": mm_to_opp,
        "opp_to_mm": opp_to_mm,
        "net_mm_to_opp": mm_to_opp - opp_to_mm,
    }
def prior_closed_form(q):
    p_pm = q * (2.0 - math.log(q)) / 8.0
    p_mp = 0.5 - p_pm
    return p_mp, p_pm, 0.5 + p_mp, 0.5 + p_pm
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "signs.txt"
    n_bytes, sha256, groups = parse_signs(path)
    print("=== 1. INPUT INTEGRITY & COMPLETENESS AUDIT ===")
    print("file=" + path + " bytes=" + str(n_bytes) + " expected_bytes=" + str(EXPECTED_BYTES))
    print("sha256=" + sha256)
    print("sha256_match=" + str(n_bytes == EXPECTED_BYTES and sha256 == EXPECTED_SHA256))
    total_rows = 0
    for g in groups:
        obs = sum(g["pats"].values())
        if obs != g["declared"]:
            raise ValueError("Row sum mismatch in " + g["event"] + " " + g["fit"])
        total_rows += obs
    print("groups=" + str(len(groups)) + " total_posterior_rows=" + str(total_rows) + " all_row_sums_exact=True")
    ordered = [g for g in groups if g["fit"] == PRIMARY_FIT] + [g for g in groups if g["fit"] != PRIMARY_FIT]
    print("=== 2. JOINT QUADRANT COUNTS & 1/3 THRESHOLD TEST (PRIMARY FIRST, THEN ROBUSTNESS) ===")
    all_records = []
    for g in ordered:
        role = "PRIMARY" if g["fit"] == PRIMARY_FIT else "ROBUST"
        tot = g["declared"]
        for stage, idx in (("ref", (0, 1, 2)), ("inf", (3, 4, 5))):
            res = analyze_stage(g["pats"], idx)
            n_neg = res["n_neg"]
            n_opp = res["n_opp"]
            q = res["quads"]
            f_neg = n_neg / tot
            f_opp = n_opp / n_neg
            odds = n_opp / (n_neg - n_opp)
            buf = res["margin"] // 3
            status = "PASS" if res["margin_cons"] >= 0 else ("UNDETERMINED" if res["margin_lib"] >= 0 else "FAIL")
            rec = (f_opp, res["margin"], g["event"], g["fit"], stage, n_opp, n_neg)
            all_records.append(rec)
            print(
                "[" + role + "] " + g["event"] + " | " + g["fit"] + " | " + stage
                + " | N=" + str(tot)
                + " | N_neg=" + str(n_neg) + " (" + format(f_neg, ".4f") + ")"
                + " | mp=" + str(q["mp"]) + " (" + format(q["mp"] / n_neg, ".4f") + ")"
                + " pm=" + str(q["pm"]) + " (" + format(q["pm"] / n_neg, ".4f") + ")"
                + " mm=" + str(q["mm"]) + " (" + format(q["mm"] / n_neg, ".4f") + ")"
                + " pp=" + str(q["pp"]) + " zx=" + str(q["z_bound"] + q["x_unk"]) + " unphys=" + str(res["unphys"])
                + " | N_opp=" + str(n_opp) + " (" + format(f_opp, ".6f") + ")"
                + " | 3*N_opp-N_neg=" + format(res["margin"], "+d")
                + " [cons=" + format(res["margin_cons"], "+d") + ",lib=" + format(res["margin_lib"], "+d") + "]"
                + " | flip_buf=" + str(buf)
                + " | post_odds=" + format(odds, ".4f") + " vs_prior_odds=1.0000"
                + " | P(s1<0)=" + format(res["s1_neg_all"] / tot, ".4f")
                + " P(s2<0)=" + format(res["s2_neg_all"] / tot, ".4f")
                + " P(s1<0|m)=" + format(res["s1_neg_cond"] / n_neg, ".4f")
                + " P(s2<0|m)=" + format(res["s2_neg_cond"] / n_neg, ".4f")
                + " | " + status
            )
    worst = min(all_records, key=lambda x: x[0])
    all_pass = all(r[1] >= 0 for r in all_records)
    print("GLOBAL_VERDICT=" + ("PASS_ALL_18_GROUPS" if all_pass else "FALSIFIED"))
    print(
        "STRONGEST_COUNTEREXAMPLE=" + worst[2] + " | " + worst[3] + " | " + worst[4]
        + " | N_opp/N_neg=" + str(worst[5]) + "/" + str(worst[6])
        + " (" + format(worst[0], ".6f") + ") | 3*N_opp-N_neg=" + format(worst[1], "+d")
        + " | flips_to_fail=" + str((worst[1] // 3) + 1)
    )
    for ev in ("GW250813_021200", "GW250818_020858"):
        w_ev = min((r for r in all_records if r[2] == ev), key=lambda x: x[0])
        print(
            "EVENT_MIN[" + ev + "]=" + w_ev[3] + " | " + w_ev[4]
            + " | N_opp/N_neg=" + str(w_ev[5]) + "/" + str(w_ev[6])
            + " (" + format(w_ev[0], ".6f") + ") | 3*N_opp-N_neg=" + format(w_ev[1], "+d")
        )
    print("=== 3. PAIRED TRANSITION AUDIT (REF -> INFINITY ON BOTH-NEGATIVE ROWS) ===")
    max_instab = None
    min_net = None
    for g in ordered:
        tr = analyze_transitions(g["pats"])
        bn = tr["both_neg"]
        m = tr["mat"]
        f_chg = tr["chg_any"] / bn
        if max_instab is None or f_chg > max_instab[0]:
            max_instab = (f_chg, g["event"], g["fit"], tr["chg_any"], bn)
        if min_net is None or tr["net_mm_to_opp"] < min_net[0]:
            min_net = (tr["net_mm_to_opp"], g["event"], g["fit"], tr["mm_to_opp"], tr["opp_to_mm"])
        fp_str = ",".join(p + ":" + str(c) for p, c in tr["flip_pats"]) if tr["flip_pats"] else "none"
        print(
            g["event"] + " | " + g["fit"]
            + " | chi_flip(m->nonm=" + str(tr["m_to_nonm"]) + ",nonm->m=" + str(tr["nonm_to_m"]) + ",pats=" + fp_str + ")"
            + " | both_neg=" + str(bn) + " bound_pp=" + str(tr["bound_or_pp"])
        )
        print(
            "- 3x3[ref->inf]: mp->(mp=" + str(m["mp"]["mp"]) + ",pm=" + str(m["mp"]["pm"]) + ",mm=" + str(m["mp"]["mm"]) + ")"
            + " | pm->(mp=" + str(m["pm"]["mp"]) + ",pm=" + str(m["pm"]["pm"]) + ",mm=" + str(m["pm"]["mm"]) + ")"
            + " | mm->(mp=" + str(m["mm"]["mp"]) + ",pm=" + str(m["mm"]["pm"]) + ",mm=" + str(m["mm"]["mm"]) + ")"
        )
        print(
            "- comp_sign_chg=" + str(tr["chg_any"]) + "/" + str(bn) + " (" + format(f_chg, ".6f") + ")"
            + " [s1_only=" + str(tr["chg_s1_only"]) + ",s2_only=" + str(tr["chg_s2_only"]) + ",both=" + str(tr["chg_both"]) + "]"
            + " | mm->opp=" + str(tr["mm_to_opp"]) + " opp->mm=" + str(tr["opp_to_mm"])
            + " net=" + format(tr["net_mm_to_opp"], "+d")
        )
    print(
        "MAX_ROW_SIGN_CHANGE=" + max_instab[1] + " | " + max_instab[2]
        + " | " + str(max_instab[3]) + "/" + str(max_instab[4]) + " (" + format(max_instab[0], ".6f") + ")"
    )
    print(
        "MOST_NEGATIVE_NET_SHIFT=" + min_net[1] + " | " + min_net[2]
        + " | net=" + format(min_net[0], "+d") + " (mm->opp=" + str(min_net[3]) + ",opp->mm=" + str(min_net[4]) + ")"
    )
    print("=== 4. SYMMETRIC ISOTROPIC PRIOR BENCHMARK (CONDITIONAL ON CHI_EFF < 0) ===")
    print("Exact distribution-free prior: P_prior(opp | chi_eff<0) = 1/2 = 0.500000, Odds_prior = 1.0000")
    for label, q_val in (("equal_mass_q=1.0000", 1.0), ("GW250813_q=28.8/34.2", 28.8 / 34.2), ("GW250818_q=9.1/18.6", 9.1 / 18.6)):
        p_mp, p_pm, p_s1m, p_s2m = prior_closed_form(q_val)
        print(
            "- " + label + ": P_prior(mp|m)=" + format(p_mp, ".6f")
            + " P_prior(pm|m)=" + format(p_pm, ".6f")
            + " P_prior(s1<0|m)=" + format(p_s1m, ".6f")
            + " P_prior(s2<0|m)=" + format(p_s2m, ".6f")
        )
if __name__ == "__main__":
    main()
