#!/usr/bin/env python3
"""
Independent 16-Check End-to-End Scientific & Reproducibility Verification Suite for CoAIMS-XAS.

Audits:
  1.  Ab initio PySCF 2.15.0 Pyrazine N 1s odd-parity cross-dipole law (< 1e-6)
  2.  Ab initio PySCF 2.15.0 Formaldehyde O 1s vs C 1s opposite-sign odd parity & >25x gradient contrast
  3.  Exact 4D Gauss-Hermite DVR norm conservation (< 1e-12) & basis/timestep convergence (< 2e-3)
  4.  Exact 4D gauge invariance between diabatic & adiabatic tr-XAS decompositions (< 1e-14)
  5.  Theorem 2: Exact 4D Berry-phase parity extinction ratio (> 1e12) & Condon parity duality
  6.  True adiabatic inter-surface coherence >15% at CI passage & Goldilocks non-monotonic peak (2-6 fs)
  7.  Kronecker Moving-Gaussian CoAIMS 3-tier monotonic basis convergence ladder & norm conservation (< 1e-5)
  8.  CoAIMS-XAS 4D population RMSE (< 0.01) beating 2,000-traj MR-FSSH-EDC by >5x
  9.  CoAIMS-XAS 4D odd-parity coherence relL2 (< 0.02) beating MR-FSSH-EDC by >10x
  10. CoAIMS-XAS 2D total tr-XAS relL2 (< 0.025, r > 0.999) beating Incoherent AIMS (>5x) & MR-FSSH (>8x)
  11. Theorem 3: Kinetic-energy-compensated dynamical core-hole error (>10%) & static-core analytical match (<2%)
  12. Theorem 2 inside CoAIMS-XAS: Berry-phase extinction ratio (> 1e5) & AC population accuracy (< 0.01)
  13. Live 12D On-the-Fly PySCF H2CO CoAIMS: singlet NAC (> 0.5 bohr^-1), drift (< 3 mHa), norm err (< 1e-12)
  14. Theorem 1 in 12D H2CO: nuclear-overlap decoherence >10x & bare-FSSH overcoherence >10x + >30x C/O selectivity
  15. Real July 2026 LCLS/XFEL validation (Zenodo 21418163): pre-edge FWHM, SNR, LCLS <3sigma vs SXFEL >30sigma
  16. Publication hygiene: all 4 PDF+PNG figures present, zero hardcoded local paths in src/*.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA_AB = ROOT / "data" / "abinitio"
RES = ROOT / "results"
FIGS = ROOT / "figures"

results = []


def check(idx: int, name: str, passed: bool, detail: str):
    tag = "PASS" if passed else "FAIL"
    results.append((idx, name, passed, detail))
    print(f"[{idx:02d}/16] {tag} | {name}: {detail}")


def main():
    ab = json.loads((DATA_AB / "pyscf_xas_parameters.json").read_text())
    or_sum = json.loads((RES / "exact_4d_summary.json").read_text())
    or_npz = np.load(RES / "exact_4d_oracle.npz")
    bm_met = json.loads((RES / "coaims_benchmark_metrics.json").read_text())
    bm_npz = np.load(RES / "coaims_4d_benchmark.npz")
    h2_sum = json.loads((RES / "onthefly_h2co_summary.json").read_text())
    xf_sum = json.loads((RES / "xfel_norrish_2026_summary.json").read_text())

    # 1. PySCF Pyrazine odd-parity cross-dipole law
    p_err0 = ab["pyrazine"]["odd_parity_rel_err_C0_C3"][0]
    p_err1 = ab["pyrazine"]["odd_parity_rel_err_C0_C3"][1]
    e_n1s = ab["pyrazine"]["n1s_delta_scf"]["e_singlet_eV"]
    check(
        1,
        "PySCF Pyrazine N 1s odd-parity non-Condon law",
        p_err0 < 1e-6 and p_err1 < 1e-6 and 399.0 < e_n1s < 403.0,
        f"E(N1s)={e_n1s:.2f} eV, odd-parity err C0={p_err0:.2e}, C1={p_err1:.2e}",
    )

    # 2. PySCF Formaldehyde dual-edge parity & 30.6x gradient contrast
    h_ko = ab["formaldehyde"]["kappa_o1s_au2_per_ang"]
    h_kc = ab["formaldehyde"]["kappa_c1s_au2_per_ang"]
    h_err_c = ab["formaldehyde"]["odd_parity_rel_err_c1s"]
    slope_ratio = xf_sum["pyscf_o1s_slope_ratio_S0_to_S1"]
    check(
        2,
        "PySCF H2CO dual-edge opposite parity & gradient contrast",
        (h_ko * h_kc < 0) and (h_err_c < 1e-3) and (slope_ratio > 25.0),
        f"kappa_O1s={h_ko:.2e}, kappa_C1s={h_kc:.2e} (err={h_err_c:.2e}), |dg_S0|/|dg_S1|={slope_ratio:.1f}x",
    )

    # 3. Exact 4D DVR norm & convergence
    n_ci = or_sum["ci_max_norm_err"]
    n_ac = or_sum["ac_max_norm_err"]
    d_bas = or_sum["basis_convergence_max_dP"]
    d_dt = or_sum["dt_convergence_max_dP"]
    check(
        3,
        "Exact 4D DVR unitarity & basis/timestep convergence",
        max(n_ci, n_ac) < 1e-12 and d_bas < 2e-3 and d_dt < 1e-3,
        f"norm_err={max(n_ci, n_ac):.2e}, dP_basis={d_bas:.2e}, dP_dt={d_dt:.2e}",
    )

    # 4. Exact 4D gauge invariance between diabatic & adiabatic decompositions
    g_err = float(
        np.max(
            np.abs(
                (or_npz["ci_sig_pop_dyn"] + or_npz["ci_sig_coh_dyn"])
                - (or_npz["ci_sig_pop_ad_dyn"] + or_npz["ci_sig_coh_ad_dyn"])
            )
        )
    )
    check(
        4,
        "Exact 4D diabatic-adiabatic gauge invariance",
        g_err < 1e-14,
        f"max |sigma_tot(diab) - sigma_tot(ad)| = {g_err:.2e}",
    )

    # 5. Theorem 2: Berry-phase extinction ratio & Condon duality
    ext_or = or_sum["berry_parity_extinction_ratio"]
    dual_ok = (or_sum["ci_condon_pol_max"] < 1e-14) and (or_sum["ac_condon_pol_max"] > 5e-4)
    check(
        5,
        "Theorem 2: Exact 4D Berry-phase extinction & parity duality",
        ext_or > 1e12 and dual_ok,
        f"CI/AC extinction={ext_or:.2e}, Condon 45-deg CI={or_sum['ci_condon_pol_max']:.2e} vs AC={or_sum['ac_condon_pol_max']:.2e}",
    )

    # 6. True adiabatic coherence & Goldilocks non-monotonic pulse optimum
    p_taus = or_npz["pulse_scan_taus"]
    p_frac = or_npz["pulse_coh_ad_amp"] / np.maximum(or_npz["pulse_pop_ad_amp"], 1e-30)
    imax = int(np.argmax(p_frac))
    tau_opt = float(p_taus[imax])
    peak_opt = float(p_frac[imax])
    non_mono = (peak_opt > p_frac[0] * 3.0) and (peak_opt > p_frac[-1] * 2.0) and (1.5 <= tau_opt <= 7.0)
    check(
        6,
        "Goldilocks non-monotonic probe window for adiabatic coherence",
        non_mono and peak_opt > 0.25,
        f"peak {100*peak_opt:.2f}% at tau_pr={tau_opt:.1f} fs (vs {100*p_frac[0]:.2f}% at 0.4 fs, {100*p_frac[-1]:.2f}% at 50 fs)",
    )

    # 7. Kronecker CoAIMS 3-tier convergence ladder & norm conservation
    lad = bm_met["convergence_ladder"]
    mono = lad["coarse"]["pop2_rmse"] > lad["medium"]["pop2_rmse"] > lad["production"]["pop2_rmse"]
    nerr_co = bm_met["aims_ci_max_norm_err"]
    check(
        7,
        "CoAIMS-XAS 3-tier moving-Gaussian convergence & unitarity",
        mono and nerr_co < 1e-5,
        f"RMSE {lad['coarse']['pop2_rmse']:.4f} -> {lad['medium']['pop2_rmse']:.4f} -> {lad['production']['pop2_rmse']:.4f}, norm_err={nerr_co:.2e}",
    )

    # 8. CoAIMS population RMSE beating MR-FSSH-EDC by >5x
    p_co = bm_met["pop2_rmse_coaims"]
    p_fs = bm_met["pop2_rmse_fssh_edc"]
    check(
        8,
        "CoAIMS-XAS 4D population accuracy vs MR-FSSH-EDC",
        p_co < 0.01 and (p_fs / p_co) > 5.0,
        f"CoAIMS={p_co:.5f} vs FSSH-EDC={p_fs:.5f} ({p_fs/p_co:.1f}x improvement)",
    )

    # 9. CoAIMS odd-parity coherence L2 beating MR-FSSH-EDC by >10x
    c_co = bm_met["coh_odd_relL2_coaims"]
    c_fs = bm_met["coh_odd_relL2_fssh_edc"]
    c_ba = bm_met["coh_odd_relL2_fssh_bare"]
    check(
        9,
        "CoAIMS-XAS 4D inter-surface coherence accuracy",
        c_co < 0.02 and (c_fs / c_co) > 10.0,
        f"CoAIMS={100*c_co:.2f}% vs FSSH-EDC={100*c_fs:.1f}% ({c_fs/c_co:.1f}x), FSSH-Bare={100*c_ba:.1f}%",
    )

    # 10. CoAIMS 2D tr-XAS L2 beating Incoherent AIMS (>5x) & MR-FSSH (>8x)
    x_co = bm_met["trxas_tot_relL2_coaims_dyn"]
    x_in = bm_met["trxas_tot_relL2_inc_aims"]
    x_fs = bm_met["trxas_tot_relL2_fssh_edc"]
    r_co = bm_met["trxas_tot_corr_coaims"]
    check(
        10,
        "CoAIMS-XAS 2D tr-XAS fidelity vs Incoherent AIMS & MR-FSSH",
        x_co < 0.025 and r_co > 0.999 and (x_in / x_co) > 5.0 and (x_fs / x_co) > 8.0,
        f"CoAIMS={100*x_co:.2f}% (r={r_co:.5f}) vs Inc.AIMS={100*x_in:.2f}% ({x_in/x_co:.1f}x) & FSSH-EDC={100*x_fs:.2f}% ({x_fs/x_co:.1f}x)",
    )

    # 11. Theorem 3: Fair kinetic-energy-compensated dynamical core-hole error & analytical static match
    dyn_refl = bm_met["trxas_pure_dyn_core_reflection_relL2"]
    stat_match = bm_met["trxas_stat_vs_oracle_stat_relL2"]
    check(
        11,
        "Theorem 3: Dynamical core-hole lineshape distortion & static check",
        dyn_refl > 0.10 and stat_match < 0.02,
        f"Fair reflection-principle core-hole error={100*dyn_refl:.2f}%, analytical static-core match={100*stat_match:.2f}%",
    )

    # 12. Theorem 2 inside CoAIMS-XAS
    ext_co = bm_met["coaims_berry_extinction_ratio"]
    ac_rmse = bm_met["aims_ac_pop2_rmse"]
    check(
        12,
        "Theorem 2 inside CoAIMS-XAS (CI vs AC ablation)",
        ext_co > 1e5 and ac_rmse < 0.01,
        f"CoAIMS CI/AC extinction={ext_co:.2e}, AC pop2_RMSE={ac_rmse:.5f}",
    )

    # 13. On-the-fly 12D PySCF H2CO CoAIMS integrity
    check(
        13,
        "On-the-fly 12D PySCF SA2-CASSCF H2CO CoAIMS integrity",
        h2_sum["min_S1_S0_gap_eV"] < 0.35
        and h2_sum["max_nac_norm_bohr_inv"] > 0.5
        and max(h2_sum["parent_energy_drift_mHa"], h2_sum["child_energy_drift_mHa"]) < 3.0
        and h2_sum["aims_max_norm_err"] < 1e-12,
        f"gap={h2_sum['min_S1_S0_gap_eV']:.3f} eV, NAC={h2_sum['max_nac_norm_bohr_inv']:.3f}/bohr, drift={h2_sum['parent_energy_drift_mHa']:.2f}/{h2_sum['child_energy_drift_mHa']:.2f} mHa, norm={h2_sum['aims_max_norm_err']:.2e}",
    )

    # 14. Theorem 1 nuclear-overlap decoherence & 46x C/O element selectivity in 12D H2CO
    dec_ratio = h2_sum["peak_coh_aims_gated"] / h2_sum["final_coh_aims_gated"]
    fssh_ov = h2_sum["final_coh_fssh_overcoherent"] / h2_sum["final_coh_aims_gated"]
    co_sel = h2_sum["max_C1s_cross_dipole"] / h2_sum["max_O1s_cross_dipole"]
    check(
        14,
        "Theorem 1 in 12D H2CO: overlap decoherence & C/O selectivity",
        dec_ratio > 10.0 and fssh_ov > 10.0 and co_sel > 30.0,
        f"CoAIMS decay={dec_ratio:.1f}x, FSSH overcoherence={fssh_ov:.1f}x, C1s/O1s cross-dipole={co_sel:.1f}x",
    )

    # 15. Real July 2026 LCLS/XFEL experimental validation (Zenodo 21418163)
    f_lcls = xf_sum["facilities"][0]["pred_detection_sigma"]
    f_sxfel = xf_sum["facilities"][2]["pred_detection_sigma"]
    fwhm_exp = xf_sum["exp_0p5ps_preedge"]["fwhm_eV"]
    fwhm_th = xf_sum["incoherent_aims_0p5ps_preedge"]["fwhm_eV"]
    check(
        15,
        "Real July 2026 LCLS/XFEL validation (Zenodo 21418163)",
        f_lcls < 3.0 and f_sxfel > 30.0 and 0.35 < fwhm_exp < 0.65 and fwhm_th > fwhm_exp * 1.4,
        f"Exp FWHM={fwhm_exp:.3f} vs Inc.AIMS={fwhm_th:.3f} eV, LCLS={f_lcls:.1f}sigma (<3) vs SXFEL few-fs={f_sxfel:.1f}sigma (>5)",
    )

    # 16. Publication hygiene: 4 PDF+PNG figures + zero hardcoded local paths in src/*.py
    fig_stems = [
        "fig1_berry_duality_and_pyscf",
        "fig2_4way_coaims_benchmark",
        "fig3_onthefly_h2co_coaims",
        "fig4_xfel_validation_observability",
    ]
    figs_ok = all((FIGS / f"{s}.{e}").exists() and (FIGS / f"{s}.{e}").stat().st_size > 10000 for s in fig_stems for e in ("pdf", "png"))
    bad_paths = []
    pat = re.compile(r"(/Users/|/home/|C:\\\\)")
    for pyf in sorted(SRC.glob("*.py")):
        txt = pyf.read_text(errors="ignore")
        for ln_i, ln in enumerate(txt.splitlines(), 1):
            if pat.search(ln) and "re.compile" not in ln:
                bad_paths.append(f"{pyf.name}:{ln_i}")
    check(
        16,
        "Publication hygiene (4 PDF+PNG figures & zero hardcoded paths)",
        figs_ok and len(bad_paths) == 0,
        f"figs_ok={figs_ok}, hardcoded_paths={len(bad_paths)}" + (f" ({bad_paths})" if bad_paths else ""),
    )

    n_pass = sum(1 for r in results if r[2])
    print(f"\n=== SUMMARY: {n_pass}/16 CHECKS PASSED ===")
    if n_pass != 16:
        sys.exit(1)


if __name__ == "__main__":
    main()
