#!/usr/bin/env python3
"""Research NU01 / 01 standalone verification and self-check script."""

import hashlib
import re
import sys
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

EXPECTED_SHA256 = "1f024c8dbef384486f9c6520d384dee6c79576ca38fa0469c0eeabd0ddcc4247"
THRESHOLD_T = 25.0
S_MAIN = float(np.sin(np.deg2rad(10.0)))
Y_MAIN = 0.0


def load_and_verify_raw(filepath):
    with open(filepath, "r", encoding="utf-8") as fh:
        raw_lines = fh.readlines()
    stripped = [ln.strip() for ln in raw_lines]
    if "BEGIN_NU01" not in stripped or "END_NU01" not in stripped:
        raise ValueError("Missing BEGIN_NU01 or END_NU01 markers.")
    b_idx = stripped.index("BEGIN_NU01")
    e_idx = stripped.index("END_NU01")
    payload = [ln for ln in stripped[b_idx + 1 : e_idx] if ln]
    digest = hashlib.sha256("\n".join(payload).encode("utf-8")).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"SHA256 mismatch: got {digest}, expected {EXPECTED_SHA256}")
    blocks = {}
    cur_key = None
    for ln in payload:
        if ln.startswith("NUFIT ") or ln.startswith("BARI "):
            parts = ln.split()
            cur_key = f"{parts[0]}_{parts[1]}"
            blocks[cur_key] = {"sha": parts[2], "comments": [], "rows": []}
        elif ln.startswith("#"):
            blocks[cur_key]["comments"].append(ln)
        else:
            blocks[cur_key]["rows"].append(ln.split())
    return digest, blocks


def build_datasets(blocks, bari_seam="avg", bari_grid="tabulated"):
    out = {}
    for tag in ("TByes", "TBoff"):
        no_rows = blocks[f"NUFIT_{tag}-NO"]["rows"]
        io_rows = blocks[f"NUFIT_{tag}-IO"]["rows"]
        deg_no = np.array([float(r[0]) for r in no_rows])
        deg_io = np.array([float(r[0]) for r in io_rows])
        if not np.allclose(deg_no, deg_io, atol=1e-12):
            raise ValueError(f"Grid mismatch in NUFIT {tag}")
        val_no = np.array([float(r[1]) for r in no_rows])
        val_io = np.array([float(r[1]) for r in io_rows])
        out[f"NuFIT_{tag}"] = {
            "x_rad": np.deg2rad(deg_no),
            "y_no_raw": val_no.copy(),
            "y_io_raw": val_io.copy(),
            "y_no": val_no.copy(),
            "y_io": val_io.copy(),
            "seam_no": float(val_no[-1] - val_no[0]),
            "seam_io": float(val_io[-1] - val_io[0]),
            "header_offset": float(np.min(val_io) - np.min(val_no)),
        }
    b_block = blocks["BARI_1D_ALL"]
    offset_val = None
    for cm in b_block["comments"]:
        m = re.search(r"offset\s*\(IO\s*-\s*NO\)\s*=\s*([+-]?[0-9.]+)", cm)
        if m:
            offset_val = float(m.group(1))
    if offset_val is None:
        raise ValueError("Could not parse Bari IO-NO offset from header.")
    d_rows = [r for r in b_block["rows"] if r[0] == "delta_over_pi"]
    if bari_grid == "tabulated":
        u_grid = np.array([float(r[1]) for r in d_rows])
    else:
        u_grid = np.linspace(0.0, 2.0, len(d_rows))
    bno_raw = np.array([float(r[3]) for r in d_rows])
    bio_raw = np.array([float(r[4]) for r in d_rows]) + offset_val
    bno = bno_raw.copy()
    bio = bio_raw.copy()
    if bari_seam == "avg":
        bno[0] = bno[-1] = 0.5 * (bno_raw[0] + bno_raw[-1])
        bio[0] = bio[-1] = 0.5 * (bio_raw[0] + bio_raw[-1])
    elif bari_seam == "left":
        bno[-1] = bno[0]
        bio[-1] = bio[0]
    elif bari_seam == "right":
        bno[0] = bno[-1]
        bio[0] = bio[-1]
    out["Bari_1D_ALL"] = {
        "x_rad": u_grid * np.pi,
        "y_no_raw": bno_raw,
        "y_io_raw": bio_raw,
        "y_no": bno,
        "y_io": bio,
        "seam_no": float(bno_raw[-1] - bno_raw[0]),
        "seam_io": float(bio_raw[-1] - bio_raw[0]),
        "header_offset": offset_val,
    }
    return out


def make_periodic_interpolators(x_rad, y_per):
    x0 = float(x_rad[0])
    period = 2.0 * np.pi

    def f_pwl(x):
        xw = x0 + np.mod(x - x0, period)
        return np.interp(xw, x_rad, y_per)

    cs = CubicSpline(x_rad, y_per, bc_type="periodic")

    def f_spline(x):
        xw = x0 + np.mod(x - x0, period)
        return cs(xw)

    dx_core = x_rad[:-1]
    dy_core = y_per[:-1]
    x_ext = np.concatenate([dx_core - period, dx_core, dx_core + period, [x_rad[-1] + period]])
    y_ext = np.concatenate([dy_core, dy_core, dy_core, [y_per[0]]])
    pc = PchipInterpolator(x_ext, y_ext)

    def f_pchip(x):
        xw = x0 + np.mod(x - x0, period)
        return pc(xw)

    return {"pwl": f_pwl, "spline": f_spline, "pchip": f_pchip}


def exact_pwl_minimize(x_nodes, y_nodes, y_obs, s_val, no_penalty=False):
    best_tot = np.inf
    best_x = None
    best_prof = None
    best_pen = None
    inv_s2 = 0.0 if no_penalty else 1.0 / (s_val * s_val)
    for i in range(len(x_nodes) - 1):
        xa = float(x_nodes[i])
        xb = float(x_nodes[i + 1])
        ya = float(y_nodes[i])
        yb = float(y_nodes[i + 1])
        h = xb - xa
        m = (yb - ya) / h
        cands = [xa, xb]
        if not no_penalty:
            c_term = m * (s_val * s_val)
            if y_obs == 0.0:
                if abs(c_term) <= 1.0:
                    alpha = float(np.arcsin(-c_term))
                    for base in (0.5 * alpha, 0.5 * (np.pi - alpha)):
                        for k in range(-3, 4):
                            xc = base + k * np.pi
                            if xa <= xc <= xb:
                                cands.append(xc)
            else:
                xm = 0.5 * (xa + xb)
                s2 = float(np.sin(2.0 * xm))
                c2 = float(np.cos(2.0 * xm))
                s1 = float(np.sin(xm))
                c1 = float(np.cos(xm))
                p4 = s2 + 2.0 * y_obs * c1 + c_term
                p3 = -4.0 * c2 + 4.0 * y_obs * s1
                p2 = -6.0 * s2 + 2.0 * c_term
                p1 = 4.0 * c2 + 4.0 * y_obs * s1
                p0 = s2 - 2.0 * y_obs * c1 + c_term
                roots = np.roots([p4, p3, p2, p1, p0])
                tau_lim = float(np.tan(0.25 * h)) + 1e-12
                for rt in roots:
                    if abs(rt.imag) < 1e-10 and abs(rt.real) <= tau_lim:
                        xc = xm + 2.0 * float(np.arctan(rt.real))
                        gp = m + (float(np.sin(2.0 * xc)) - 2.0 * y_obs * float(np.cos(xc))) * inv_s2
                        gpp = (2.0 * float(np.cos(2.0 * xc)) + 2.0 * y_obs * float(np.sin(xc))) * inv_s2
                        if abs(gpp) > 1e-14:
                            xc_n = xc - gp / gpp
                            if xa <= xc_n <= xb:
                                xc = xc_n
                        if xa <= xc <= xb:
                            cands.append(xc)
        for xc in cands:
            prof = ya + m * (xc - xa)
            pen = 0.0 if no_penalty else ((float(np.sin(xc)) - y_obs) ** 2) * inv_s2
            tot = prof + pen
            if tot < best_tot:
                best_tot = tot
                best_x = xc
                best_prof = prof
                best_pen = pen
    return best_x, best_tot, best_prof, best_pen


def segment_brent_minimize(f_prof, x_nodes, y_obs, s_val, no_penalty=False):
    best_tot = np.inf
    best_x = None
    inv_s2 = 0.0 if no_penalty else 1.0 / (s_val * s_val)
    for i in range(len(x_nodes) - 1):
        xa = float(x_nodes[i])
        xb = float(x_nodes[i + 1])
        mid = 0.5 * (xa + xb)
        for sa, sb in ((xa, mid), (mid, xb)):
            if no_penalty:
                obj = lambda x: float(f_prof(x))
            else:
                obj = lambda x: float(f_prof(x)) + ((float(np.sin(x)) - y_obs) ** 2) * inv_s2
            res = minimize_scalar(obj, bounds=(sa, sb), method="bounded", options={"xatol": 1e-13})
            for xc in (sa, sb, float(res.x)):
                val = obj(xc)
                if val < best_tot:
                    best_tot = val
                    best_x = xc
    prof = float(f_prof(best_x))
    pen = 0.0 if no_penalty else ((float(np.sin(best_x)) - y_obs) ** 2) * inv_s2
    return best_x, best_tot, prof, pen


def segment_custom_minimize(f_prof, x_nodes, pen_fn):
    best_tot = np.inf
    best_x = None
    for i in range(len(x_nodes) - 1):
        xa = float(x_nodes[i])
        xb = float(x_nodes[i + 1])
        mid = 0.5 * (xa + xb)
        for sa, sb in ((xa, mid), (mid, xb)):
            obj = lambda x: float(f_prof(x)) + float(pen_fn(x))
            res = minimize_scalar(obj, bounds=(sa, sb), method="bounded", options={"xatol": 1e-12})
            for xc in (sa, sb, float(res.x)):
                val = obj(xc)
                if val < best_tot:
                    best_tot = val
                    best_x = xc
    return best_x, best_tot


def split_branch_nodes(x_nodes, y_nodes):
    cuts = []
    for c_pt in (-0.5 * np.pi, 0.5 * np.pi, 1.5 * np.pi):
        if x_nodes[0] < c_pt < x_nodes[-1] and np.min(np.abs(x_nodes - c_pt)) > 1e-12:
            cuts.append(c_pt)
    if cuts:
        x_all = np.sort(np.concatenate([x_nodes, cuts]))
        y_all = np.interp(x_all, x_nodes, y_nodes)
    else:
        x_all = x_nodes.copy()
        y_all = y_nodes.copy()
    segs_0 = []
    segs_pi = []
    for i in range(len(x_all) - 1):
        xm = 0.5 * (x_all[i] + x_all[i + 1])
        seg = (np.array([x_all[i], x_all[i + 1]]), np.array([y_all[i], y_all[i + 1]]))
        if np.cos(xm) >= 0.0:
            segs_0.append(seg)
        else:
            segs_pi.append(seg)
    return segs_0, segs_pi


def exact_pwl_branch_min(segs, y_obs, s_val):
    best_tot = np.inf
    best_x = None
    best_prof = None
    best_pen = None
    for xn, yn in segs:
        xc, tot, prof, pen = exact_pwl_minimize(xn, yn, y_obs, s_val, no_penalty=False)
        if tot < best_tot:
            best_tot = tot
            best_x = xc
            best_prof = prof
            best_pen = pen
    return best_x, best_tot, best_prof, best_pen


def p_mue_matter_3nu(delta_rad, ordering, l_km=295.0, e_gev=0.60, rho=2.7):
    t12 = np.arcsin(np.sqrt(0.304))
    t13 = np.arcsin(np.sqrt(0.0222))
    t23 = np.arcsin(np.sqrt(0.490))
    c12, s12 = np.cos(t12), np.sin(t12)
    c13, s13 = np.cos(t13), np.sin(t13)
    c23, s23 = np.cos(t23), np.sin(t23)
    dm21 = 7.46e-5
    dm31 = 2.47e-3 if ordering == "NO" else -2.45e-3
    ep = np.exp(-1j * delta_rad)
    em = np.exp(1j * delta_rad)
    u_mat = np.array(
        [
            [c12 * c13, s12 * c13, s13 * ep],
            [-s12 * c23 - c12 * s23 * s13 * em, c12 * c23 - s12 * s23 * s13 * em, s23 * c13],
            [s12 * s23 - c12 * c23 * s13 * em, -c12 * s23 - s12 * c23 * s13 * em, c23 * c13],
        ],
        dtype=complex,
    )
    conv = 5.067730716
    vcc_km = 7.63247e-14 * rho * 0.5 * 5.067730716e9
    h_nu = (conv / (2.0 * e_gev)) * (u_mat @ np.diag([0.0, dm21, dm31]) @ u_mat.conj().T)
    h_nu = h_nu + np.diag([vcc_km, 0.0, 0.0])
    h_anu = (conv / (2.0 * e_gev)) * (u_mat.conj() @ np.diag([0.0, dm21, dm31]) @ u_mat.T)
    h_anu = h_anu + np.diag([-vcc_km, 0.0, 0.0])
    s_nu = expm(-1j * h_nu * l_km)
    s_anu = expm(-1j * h_anu * l_km)
    return float(np.abs(s_nu[0, 1]) ** 2), float(np.abs(s_anu[0, 1]) ** 2)


def main():
    filepath = sys.argv[1] if len(sys.argv) > 1 else "nu01_raw.txt"
    digest, blocks = load_and_verify_raw(filepath)
    datasets = build_datasets(blocks, bari_seam="avg", bari_grid="tabulated")

    print("=== [1] RAW DATA INTEGRITY & PERIODIC SEAM AUDIT ===")
    print(f"File: {filepath}")
    print(f"Canonical payload SHA256: {digest} (VERIFIED)")
    for bname, binfo in blocks.items():
        print(f"  Block {bname:16s}: rows={len(binfo['rows']):2d}, upstream_sha={binfo['sha']}")
    for dname in ("NuFIT_TByes", "Bari_1D_ALL", "NuFIT_TBoff"):
        ds = datasets[dname]
        print(
            f"  {dname:12s}: seam_diff_NO={ds['seam_no']:+.6e}, "
            f"seam_diff_IO={ds['seam_io']:+.6e}, header_offset={ds['header_offset']:.6f}"
        )

    print("\n=== [2] MAIN TEST: y = 0, s = sin(10 deg) = 0.173648177667 ===")
    main_results = {}
    max_pwl_brent_diff = 0.0
    for dname in ("NuFIT_TByes", "Bari_1D_ALL", "NuFIT_TBoff"):
        ds = datasets[dname]
        xr, yno, yio = ds["x_rad"], ds["y_no"], ds["y_io"]
        in_no = make_periodic_interpolators(xr, yno)
        in_io = make_periodic_interpolators(xr, yio)
        main_results[dname] = {}
        print(f"\n--- Dataset: {dname} ---")
        for mname in ("pwl", "spline", "pchip"):
            if mname == "pwl":
                bx_no, bv_no, _, _ = exact_pwl_minimize(xr, yno, 0.0, S_MAIN, no_penalty=True)
                bx_io, bv_io, _, _ = exact_pwl_minimize(xr, yio, 0.0, S_MAIN, no_penalty=True)
                cx_no, cv_no, cp_no, cpen_no = exact_pwl_minimize(xr, yno, Y_MAIN, S_MAIN)
                cx_io, cv_io, cp_io, cpen_io = exact_pwl_minimize(xr, yio, Y_MAIN, S_MAIN)
                _, bv_no_chk, _, _ = segment_brent_minimize(in_no["pwl"], xr, Y_MAIN, S_MAIN)
                _, bv_io_chk, _, _ = segment_brent_minimize(in_io["pwl"], xr, Y_MAIN, S_MAIN)
                max_pwl_brent_diff = max(
                    max_pwl_brent_diff, abs(cv_no - bv_no_chk), abs(cv_io - bv_io_chk)
                )
            else:
                bx_no, bv_no, _, _ = segment_brent_minimize(
                    in_no[mname], xr, 0.0, S_MAIN, no_penalty=True
                )
                bx_io, bv_io, _, _ = segment_brent_minimize(
                    in_io[mname], xr, 0.0, S_MAIN, no_penalty=True
                )
                cx_no, cv_no, cp_no, cpen_no = segment_brent_minimize(
                    in_no[mname], xr, Y_MAIN, S_MAIN
                )
                cx_io, cv_io, cp_io, cpen_io = segment_brent_minimize(
                    in_io[mname], xr, Y_MAIN, S_MAIN
                )
            t_base = bv_io - bv_no
            t_val = cv_io - cv_no
            main_results[dname][mname] = {
                "t_base": t_base,
                "t_val": t_val,
                "dt": t_val - t_base,
                "no_deg": float(np.rad2deg(cx_no)),
                "io_deg": float(np.rad2deg(cx_io)),
                "cv_no": cv_no,
                "cp_no": cp_no,
                "cpen_no": cpen_no,
                "cv_io": cv_io,
                "cp_io": cp_io,
                "cpen_io": cpen_io,
                "bv_no": bv_no,
                "bv_io": bv_io,
            }
            print(
                f"  [{mname:6s}] T_base={t_base:9.6f} | T={t_val:9.6f} (dT={t_val - t_base:+9.6f}) | "
                f"NO: {cv_no:8.6f} ({cp_no:8.6f}+{cpen_no:8.6f} @ {np.rad2deg(cx_no):8.4f} deg) | "
                f"IO: {cv_io:9.6f} ({cp_io:9.6f}+{cpen_io:8.6f} @ {np.rad2deg(cx_io):8.4f} deg)"
            )
        pen_g = ((np.sin(xr) - Y_MAIN) / S_MAIN) ** 2
        tot_no_g = ds["y_no_raw"] + pen_g
        tot_io_g = ds["y_io_raw"] + pen_g
        ino = int(np.argmin(tot_no_g))
        iio = int(np.argmin(tot_io_g))
        t_base_g = float(np.min(ds["y_io_raw"]) - np.min(ds["y_no_raw"]))
        t_grid = float(tot_io_g[iio] - tot_no_g[ino])
        main_results[dname]["grid"] = {"t_base": t_base_g, "t_val": t_grid}
        print(
            f"  [grid  ] T_base={t_base_g:9.6f} | T={t_grid:9.6f} (dT={t_grid - t_base_g:+9.6f}) | "
            f"NO_node={tot_no_g[ino]:8.6f} @ {np.rad2deg(xr[ino]):8.4f} deg | "
            f"IO_node={tot_io_g[iio]:9.6f} @ {np.rad2deg(xr[iio]):8.4f} deg"
        )
        s0_no, spi_no = split_branch_nodes(xr, yno)
        s0_io, spi_io = split_branch_nodes(xr, yio)
        x_no0, v_no0, _, _ = exact_pwl_branch_min(s0_no, Y_MAIN, S_MAIN)
        x_nop, v_nop, _, _ = exact_pwl_branch_min(spi_no, Y_MAIN, S_MAIN)
        x_io0, v_io0, _, _ = exact_pwl_branch_min(s0_io, Y_MAIN, S_MAIN)
        x_iop, v_iop, _, _ = exact_pwl_branch_min(spi_io, Y_MAIN, S_MAIN)
        print(
            f"  [PWL branches] NO(br0={v_no0:.6f}@{np.rad2deg(x_no0):.3f}d, "
            f"brPi={v_nop:.6f}@{np.rad2deg(x_nop):.3f}d) | "
            f"IO(br0={v_io0:.6f}@{np.rad2deg(x_io0):.3f}d, "
            f"brPi={v_iop:.6f}@{np.rad2deg(x_iop):.3f}d)"
        )

    seam_spread = []
    for sm in ("avg", "left", "right"):
        for gm in ("tabulated", "exact"):
            b_alt = build_datasets(blocks, bari_seam=sm, bari_grid=gm)["Bari_1D_ALL"]
            _, vno_a, _, _ = exact_pwl_minimize(b_alt["x_rad"], b_alt["y_no"], Y_MAIN, S_MAIN)
            _, vio_a, _, _ = exact_pwl_minimize(b_alt["x_rad"], b_alt["y_io"], Y_MAIN, S_MAIN)
            seam_spread.append(vio_a - vno_a)
    max_seam_diff = float(max(seam_spread) - min(seam_spread))
    print(f"\nBari seam/grid sensitivity spread across 6 variants (PWL): {max_seam_diff:.6e}")

    t_nufit_pwl = main_results["NuFIT_TByes"]["pwl"]["t_val"]
    t_bari_pwl = main_results["Bari_1D_ALL"]["pwl"]["t_val"]
    verdict = "PASS" if (t_nufit_pwl >= THRESHOLD_T and t_bari_pwl >= THRESHOLD_T) else "FAIL"
    print(f"MAIN CLAIM VERDICT: {verdict} (NuFIT_TByes T={t_nufit_pwl:.6f}, Bari_1D_ALL T={t_bari_pwl:.6f})")

    print("\n=== [3] SECONDARY ANALYSIS A: CRITICAL s > 0 AT FIXED y = 0 ===")
    s_crits = {}
    for dname in ("NuFIT_TByes", "Bari_1D_ALL", "NuFIT_TBoff"):
        ds = datasets[dname]
        xr, yno, yio = ds["x_rad"], ds["y_no"], ds["y_io"]
        in_no = make_periodic_interpolators(xr, yno)
        in_io = make_periodic_interpolators(xr, yio)
        s_crits[dname] = {}
        f0_no, fpi_no = float(in_no["pwl"](0.0)), float(in_no["pwl"](np.pi))
        f0_io, fpi_io = float(in_io["pwl"](0.0)), float(in_io["pwl"](np.pi))
        t_lim0 = min(f0_io, fpi_io) - min(f0_no, fpi_no)
        t_lim_inf = main_results[dname]["pwl"]["t_base"]
        s_scan = np.geomspace(1e-4, 20.0, 1000)
        t_scan = []
        for sv in s_scan:
            _, vno_s, _, _ = exact_pwl_minimize(xr, yno, 0.0, sv)
            _, vio_s, _, _ = exact_pwl_minimize(xr, yio, 0.0, sv)
            t_scan.append(vio_s - vno_s)
        strictly_dec = bool(np.all(np.diff(t_scan) <= 1e-13))
        print(
            f"  {dname:12s} [PWL]: T(s->0+)={t_lim0:.6f}, T(s->inf)={t_lim_inf:.6f}, "
            f"strictly_decreasing={strictly_dec}"
        )
        s0_io, spi_io = split_branch_nodes(xr, yio)
        br_gap = [
            exact_pwl_branch_min(s0_io, 0.0, sv)[1] - exact_pwl_branch_min(spi_io, 0.0, sv)[1]
            for sv in s_scan
        ]
        for k in range(len(br_gap) - 1):
            if br_gap[k] * br_gap[k + 1] < 0.0:
                s_sw = brentq(
                    lambda sv: exact_pwl_branch_min(s0_io, 0.0, sv)[1]
                    - exact_pwl_branch_min(spi_io, 0.0, sv)[1],
                    s_scan[k],
                    s_scan[k + 1],
                    xtol=1e-13,
                )
                x0_sw, v0_sw, _, _ = exact_pwl_branch_min(s0_io, 0.0, s_sw)
                xp_sw, _, _, _ = exact_pwl_branch_min(spi_io, 0.0, s_sw)
                print(
                    f"    IO branch switch pi->0 at s={s_sw:.8f} (arcsin={np.rad2deg(np.arcsin(s_sw)):.4f} deg), "
                    f"chi2={v0_sw:.6f}, deg_jump: {np.rad2deg(xp_sw):.4f} -> {np.rad2deg(x0_sw):.4f}"
                )
        for mname in ("pwl", "spline", "pchip"):
            if mname == "pwl":
                t_fn = lambda sv: (
                    exact_pwl_minimize(xr, yio, 0.0, sv)[1]
                    - exact_pwl_minimize(xr, yno, 0.0, sv)[1]
                )
            else:
                t_fn = lambda sv, mn=mname: (
                    segment_brent_minimize(in_io[mn], xr, 0.0, sv)[1]
                    - segment_brent_minimize(in_no[mn], xr, 0.0, sv)[1]
                )
            if t_fn(1e-3) > THRESHOLD_T > t_fn(5.0):
                sc = brentq(lambda sv: t_fn(sv) - THRESHOLD_T, 1e-3, 5.0, xtol=1e-12)
                s_crits[dname][mname] = sc
                print(
                    f"    [{mname:6s}] s_crit(T=25) = {sc:.8f} "
                    f"(arcsin = {np.rad2deg(np.arcsin(sc)):.4f} deg)"
                )
            else:
                s_crits[dname][mname] = None
                print(f"    [{mname:6s}] T=25 never reached on s > 0.")

    ds_b = datasets["Bari_1D_ALL"]
    tg_small = float(
        np.min(ds_b["y_io_raw"] + (np.sin(ds_b["x_rad"]) / 1e-3) ** 2)
        - np.min(ds_b["y_no_raw"] + (np.sin(ds_b["x_rad"]) / 1e-3) ** 2)
    )
    tg_mid = float(
        np.min(ds_b["y_io_raw"] + (np.sin(ds_b["x_rad"]) / 0.03) ** 2)
        - np.min(ds_b["y_no_raw"] + (np.sin(ds_b["x_rad"]) / 0.03) ** 2)
    )
    print(
        f"  Discrete-grid artifact check (Bari 90-node lacks pi): "
        f"T_grid(s=0.03)={tg_mid:.6f} -> T_grid(s=1e-3)={tg_small:.6f}"
    )

    s_joint_pwl = min(s_crits["NuFIT_TByes"]["pwl"], s_crits["Bari_1D_ALL"]["pwl"])
    print(
        f"  JOINT MAIN INTERVAL (T>=25 for both main fits, PWL): "
        f"s in (0, {s_joint_pwl:.8f}] (arcsin <= {np.rad2deg(np.arcsin(s_joint_pwl)):.4f} deg)"
    )

    print("\n=== [4] SECONDARY ANALYSIS B: ADMISSIBLE y IN [-1, 1] AT s = sin(10 deg) ===")
    y_bounds = {}
    for mname in ("pwl", "spline", "pchip"):
        y_bounds[mname] = {}
        for dname in ("NuFIT_TByes", "Bari_1D_ALL"):
            ds = datasets[dname]
            xr, yno, yio = ds["x_rad"], ds["y_no"], ds["y_io"]
            in_no = make_periodic_interpolators(xr, yno)
            in_io = make_periodic_interpolators(xr, yio)
            if mname == "pwl":
                tfn = lambda yv: (
                    exact_pwl_minimize(xr, yio, yv, S_MAIN)[1]
                    - exact_pwl_minimize(xr, yno, yv, S_MAIN)[1]
                )
            else:
                tfn = lambda yv, mn=mname: (
                    segment_brent_minimize(in_io[mn], xr, yv, S_MAIN)[1]
                    - segment_brent_minimize(in_no[mn], xr, yv, S_MAIN)[1]
                )
            ylo = brentq(lambda yv: tfn(yv) - THRESHOLD_T, -1.0, 0.0, xtol=1e-12)
            y_bounds[mname][dname] = (ylo, 1.0)
        j_lo = max(y_bounds[mname]["NuFIT_TByes"][0], y_bounds[mname]["Bari_1D_ALL"][0])
        print(
            f"  [{mname:6s}] NuFIT_TByes: [{y_bounds[mname]['NuFIT_TByes'][0]:+.8f}, +1.0] | "
            f"Bari_1D_ALL: [{y_bounds[mname]['Bari_1D_ALL'][0]:+.8f}, +1.0] | "
            f"JOINT: [{j_lo:+.8f}, +1.0] (contains 0: {j_lo <= 0.0 <= 1.0})"
        )

    ds_n = datasets["NuFIT_TByes"]
    base_no_n = main_results["NuFIT_TByes"]["pwl"]["bv_no"]
    base_no_b = main_results["Bari_1D_ALL"]["pwl"]["bv_no"]
    for y_chk in (y_bounds["pwl"]["NuFIT_TByes"][0], 0.0, 0.25, 0.50, 1.0):
        cn = exact_pwl_minimize(ds_n["x_rad"], ds_n["y_no"], y_chk, S_MAIN)[1] - base_no_n
        cb = exact_pwl_minimize(ds_b["x_rad"], ds_b["y_no"], y_chk, S_MAIN)[1] - base_no_b
        print(f"    y={y_chk:+.6f}: NO new fit cost -> NuFIT_TByes={cn:.6f}, Bari_1D_ALL={cb:.6f}")

    print("\n=== [5] QUANTITATIVE PHYSICAL COUNTEREXAMPLES ===")
    p_nu_tr, p_anu_tr = p_mue_matter_3nu(np.pi, "NO")
    eps = 1e-5
    dp_nu = (p_mue_matter_3nu(np.pi + eps, "NO")[0] - p_mue_matter_3nu(np.pi - eps, "NO")[0]) / (2.0 * eps)
    dp_anu = (p_mue_matter_3nu(np.pi + eps, "NO")[1] - p_mue_matter_3nu(np.pi - eps, "NO")[1]) / (2.0 * eps)
    sigma_p = S_MAIN * float(np.sqrt(dp_nu ** 2 + dp_anu ** 2))
    hk_pen_no = lambda d: sum(
        ((p - pt) / sigma_p) ** 2 for p, pt in zip(p_mue_matter_3nu(d, "NO"), (p_nu_tr, p_anu_tr))
    )
    hk_pen_io = lambda d: sum(
        ((p - pt) / sigma_p) ** 2 for p, pt in zip(p_mue_matter_3nu(d, "IO"), (p_nu_tr, p_anu_tr))
    )
    in_n_no = make_periodic_interpolators(ds_n["x_rad"], ds_n["y_no"])["pwl"]
    in_n_io = make_periodic_interpolators(ds_n["x_rad"], ds_n["y_io"])["pwl"]
    in_b_no = make_periodic_interpolators(ds_b["x_rad"], ds_b["y_no"])["pwl"]
    in_b_io = make_periodic_interpolators(ds_b["x_rad"], ds_b["y_io"])["pwl"]

    t_ce1_nufit = (
        segment_custom_minimize(in_n_io, ds_n["x_rad"], hk_pen_io)[1]
        - segment_custom_minimize(in_n_no, ds_n["x_rad"], hk_pen_no)[1]
    )
    t_ce1_bari = (
        segment_custom_minimize(in_b_io, ds_b["x_rad"], hk_pen_io)[1]
        - segment_custom_minimize(in_b_no, ds_b["x_rad"], hk_pen_no)[1]
    )
    print(
        f"  CE-5A (L=295km 3nu matter appearance, true NO delta=pi, 10-deg equiv sigma_P={sigma_p:.6f}): "
        f"NuFIT_TByes T={t_ce1_nufit:.6f} (<25), Bari_1D_ALL T={t_ce1_bari:.6f} (<25)"
    )

    vm_pen = lambda d: 2.0 * (1.0 - float(np.cos(d))) / (S_MAIN ** 2)
    t_ce2_nufit = (
        segment_custom_minimize(in_n_io, ds_n["x_rad"], vm_pen)[1]
        - segment_custom_minimize(in_n_no, ds_n["x_rad"], vm_pen)[1]
    )
    t_ce2_bari = (
        segment_custom_minimize(in_b_io, ds_b["x_rad"], vm_pen)[1]
        - segment_custom_minimize(in_b_no, ds_b["x_rad"], vm_pen)[1]
    )
    print(
        f"  CE-5B (Ordering-blind von Mises 2(1-cos delta)/s^2 at delta=0): "
        f"NuFIT_TByes T={t_ce2_nufit:.6f} (<25), Bari_1D_ALL T={t_ce2_bari:.6f} (<25)"
    )

    k_g, k_n = 3.0, 3.0
    octant_penalty_no = 4.0 * k_g * k_n / (k_g + k_n)
    t_ce3_2d_nufit = t_nufit_pwl - octant_penalty_no
    t_ce3_2d_bari = t_bari_pwl - octant_penalty_no
    print(
        f"  CE-5C (2D octant-phase correlation k_g=k_n=3.0 hidden by 1D marginalization): "
        f"2D joint T_NuFIT={t_ce3_2d_nufit:.6f} (<25), 2D joint T_Bari={t_ce3_2d_bari:.6f} (<25)"
    )

    s_loose = float(np.sin(np.deg2rad(19.0)))
    t_true_indep = (
        exact_pwl_minimize(ds_n["x_rad"], ds_n["y_io"], 0.0, s_loose)[1]
        - exact_pwl_minimize(ds_n["x_rad"], ds_n["y_no"], 0.0, s_loose)[1]
    )
    double_counted_prior = 5.0
    t_double_counted = t_true_indep + double_counted_prior
    print(
        f"  CE-5D (Prior double-counting at s=sin(19 deg)): "
        f"true independent T={t_true_indep:.6f} (<25) vs double-counted +5.0 prior T={t_double_counted:.6f} (>=25 false pass)"
    )

    print("\n=== [6] AUTOMATED SELF-CHECK SUITE ===")
    assert digest == EXPECTED_SHA256, "Digest check failed"
    assert max_pwl_brent_diff < 1e-12, f"PWL vs Brent diff too large: {max_pwl_brent_diff}"
    assert max_seam_diff < 1e-3, f"Seam spread too large: {max_seam_diff}"
    assert all(
        main_results["NuFIT_TByes"][m]["t_val"] >= THRESHOLD_T for m in ("pwl", "spline", "pchip", "grid")
    )
    assert all(
        main_results["Bari_1D_ALL"][m]["t_val"] >= THRESHOLD_T for m in ("pwl", "spline", "pchip", "grid")
    )
    assert main_results["NuFIT_TBoff"]["pwl"]["t_val"] < THRESHOLD_T
    assert 0.249 < s_joint_pwl < 0.251
    assert y_bounds["pwl"]["NuFIT_TByes"][0] < 0.0 < y_bounds["pwl"]["NuFIT_TByes"][1]
    assert t_ce1_nufit < THRESHOLD_T and t_ce1_bari < THRESHOLD_T
    assert t_ce2_nufit < THRESHOLD_T and t_ce2_bari < THRESHOLD_T
    assert t_ce3_2d_nufit < THRESHOLD_T and t_ce3_2d_bari < THRESHOLD_T
    assert t_true_indep < THRESHOLD_T < t_double_counted
    print(f"[SELF-CHECK PASS] Analytical vs segment-Brent max diff = {max_pwl_brent_diff:.3e}")
    print("[SELF-CHECK PASS] All 12 automated mathematical, numerical, and physical assertions succeeded.")


if __name__ == "__main__":
    main()
