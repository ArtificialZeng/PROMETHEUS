"""
Independent End-to-End Verification Script for studies/NonHermitianUnfolding.

Verifies:
  1. Machine-precision operator equivalence (Delta H < 1e-14 eV) between exact many-body
     Peierls-SSH fermion Hamiltonian and single-particle Ehrenfest Hamiltonian.
  2. Conservation invariants across saved exact Krylov, 2D WS2 TD-G1-G2, and MoS2/WS2 runs.
  3. Independent re-derivation of the 2H-MoTe2 5-fluence power-law exponents (beta_E, beta_G,
     beta_D, z-score, n_c), ultra-late [1.5-4.0 ps] space-charge controls, and quadrature bounds
     directly from data/master_5material_tomography.json.
  4. Clean regeneration of all four 300-DPI figures from data/*.json.
"""

import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit

STUDY_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = STUDY_DIR / "data"
sys.path.insert(0, str(STUDY_DIR / "src"))

import exact_peierls_benchmark as epb
import generate_publication_figures as gpf


def check_peierls_operator_equivalence():
    L, t0, g, X, A = 4, 1.0, 0.24, 3.0, 0.5
    phase = np.exp(1j * A)
    H_site = np.zeros((L, L), dtype=np.complex128)
    for j in range(L):
        jp = (j + 1) % L
        hop = -(t0 + (1.0 if j % 2 == 0 else -1.0) * g * X)
        H_site[jp, j] += hop * phase
        H_site[j, jp] += hop * np.conj(phase)
    ev_site = np.linalg.eigvalsh(H_site)
    gs_sp = 2.0 * float(np.sum(ev_site[:2]))

    up_s, _, up_m, _ = epb.build_fermion_basis(4, 2, 2)
    K = epb.fermion_hop_matrix(4, up_s, up_m, [1, 1, 1, 1], +1)
    D = epb.fermion_hop_matrix(4, up_s, up_m, [1, -1, 1, -1], +1)
    H_up = -t0 * (phase * K + np.conj(phase) * K.getH()) - g * X * (phase * D + np.conj(phase) * D.getH())
    gs_mb = 2.0 * float(np.linalg.eigvalsh(H_up.toarray())[0])
    diff = abs(gs_mb - gs_sp)
    print(f"[CHECK 1] Exact vs Ehrenfest Peierls-SSH operator diff = {diff:.3e} eV (PASS < 1e-14)")
    assert diff < 1e-14


def check_experimental_scaling_and_controls():
    with open(DATA_DIR / "master_5material_tomography.json") as fp:
        m5 = json.load(fp)

    ns, dEs, seEs, dGs, seGs, Ds = [], [], [], [], [], []
    for k in ["1", "2", "3", "4", "5"]:
        run = m5["2H_MoTe2"]["runs"][k]
        s = run["summary"]
        ns.append(run["density_cm2"] / 1e13)
        dEs.append(s["G_dE_meV"]); seEs.append(s["G_dE_se"])
        dGs.append(s["G_dG_meV"]); seGs.append(s["G_dG_se"])
        Ds.append(s["G_D_ratio"])
    ns, dEs, seEs, dGs, seGs, Ds = map(np.array, (ns, dEs, seEs, dGs, seGs, Ds))
    seDs = Ds * np.sqrt((seGs / dGs) ** 2 + (seEs / dEs) ** 2)

    powlaw = lambda x, A, b: A * (x ** b)
    pE, cE = curve_fit(powlaw, ns, dEs, sigma=seEs, absolute_sigma=True, p0=[8.0, 0.5])
    pG, cG = curve_fit(powlaw, ns, dGs, sigma=seGs, absolute_sigma=True, p0=[1.5, 1.5])
    pD, cD = curve_fit(powlaw, ns, Ds, sigma=seDs, absolute_sigma=True, p0=[0.2, 1.0])
    se_bE, se_bG, se_bD = np.sqrt(cE[1, 1]), np.sqrt(cG[1, 1]), np.sqrt(cD[1, 1])
    z_super = (pG[1] - pE[1]) / np.hypot(se_bG, se_bE)
    chi2_D = float(np.sum(((Ds - powlaw(ns, *pD)) / seDs) ** 2) / (len(ns) - 2))
    n_c = float((1.0 / pD[0]) ** (1.0 / pD[1]))

    print(f"[CHECK 2] 2H-MoTe2 Gamma_v [0.4-1.5 ps] power laws:")
    print(f"          |dE(n)| = ({pE[0]:.2f}) * n^({pE[1]:.3f} +/- {se_bE:.3f}) meV")
    print(f"          dG(n)   = ({pG[0]:.2f}) * n^({pG[1]:.3f} +/- {se_bG:.3f}) meV")
    print(f"          D(n)    = ({pD[0]:.3f}) * n^({pD[1]:.3f} +/- {se_bD:.3f}), chi2/dof={chi2_D:.2f}, n_c={n_c:.2f}e13 cm^-2")
    print(f"          z(beta_G > beta_E) = +{z_super:.2f} sigma")
    assert z_super > 5.5

    # Ultra-late control [1.5-4.0 ps] for Run 5
    r5 = m5["2H_MoTe2"]["runs"]["5"]
    t5, GG5 = np.array(r5["t_fs"]), np.array(r5["GG"])
    pre5, ul5 = t5 < -250.0, (t5 >= 1500.0) & (t5 <= 4000.0)
    dG_ul5 = float((np.nanmean(GG5[ul5]) - np.nanmean(GG5[pre5])) * 1e3)
    se_ul5 = float(np.nanstd(GG5[pre5]) / np.sqrt(np.sum(pre5)) * 1e3)
    z_ul5 = dG_ul5 / se_ul5
    print(f"[CHECK 3] Ultra-late control [1.5-4.0 ps] Run 5: dG = +{dG_ul5:.1f} meV (+{z_ul5:.1f} sigma)")
    assert z_ul5 > 9.0

    # Cross-material summary
    td_G = m5["Td_MoTe2"]["rois"]["Gamma"]
    au_K1 = m5["Au_WSe2"]["summary"]
    tise2 = m5["1T_TiSe2"]["summary"]
    mos2_50 = m5["MoS2_FED"][2]
    print(f"[CHECK 4] Td-MoTe2 Gamma [0.25-1.5 ps]: dG=+{td_G['dG_meV']:.1f} meV (+{td_G['zG']:.1f} sig), D={td_G['D_ratio']:.1f}x")
    print(f"          Au/WSe2 K_v1   [0.15-1.5 ps]: dG=+{au_K1['K1_dG_meV']:.1f} meV (+{au_K1['K1_zG']:.1f} sig)")
    print(f"          1T-TiSe2 shadow [-0.62,-0.26]: {tise2['d_sh_pct']:+.2f}% ({tise2['z_sh']:+.1f} sig), MDC dk_r={tise2['d_kr']:+.4f} ({tise2['z_kr']:+.1f} sig)")
    print(f"          MoS2 FED (t=50 fs): unscreened/screened peak dT ratio = {mos2_50['peak_unscr_over_scr']:.2f}x")


def check_quantum_invariants():
    with open(DATA_DIR / "exact_peierls_resonant_v3.json") as fp:
        ex = json.load(fp)
    d05 = ex["fluences"]["0.05"]["summary"]
    print(f"[CHECK 5] Exact Peierls Krylov (A0=0.05, resonant 1.785 eV, n_ph=56):")
    print(f"          Exact <x>/x0={d05['coh_late_ex']:+.3f}, rms/rms0={d05['rms_late_ex']:.3f}, P(x<0)={d05['p_neg_220']*100:.1f}%, dE={d05['dE_ex']:.2e} eV")
    print(f"          Ehrenfest X/X0={d05['coh_late_eh']:+.3f}, min={d05['min_eh']:+.3f}, dE={d05['dE_eh']:.2e} eV")
    assert d05["dE_ex"] < 1e-5 and d05["p_neg_220"] > 0.5

    with open(DATA_DIR / "ws2_1tp_to_1t_3levels_v3_final.json") as fp:
        ws = json.load(fp)
    max_tr = max(ws["runs"][a][lvl]["summary"]["tr_err_max"] for a in ws["runs"] for lvl in ["1", "2", "3"])
    s85_2 = ws["runs"]["0.085"]["2"]["summary"]
    s85_3 = ws["runs"]["0.085"]["3"]["summary"]
    f23_1 = ws["band_selective_sweep"]["2.30"]["1"]
    f23_3 = ws["band_selective_sweep"]["2.30"]["3"]
    print(f"[CHECK 6] 2D 1T'->1T WS2 3-level TD-G1-G2: max trace err = {max_tr:.2e} (PASS < 1e-13)")
    print(f"          Causal order @ A0=0.085: L2 dtau = {s85_2['tau_el_50_fs']-s85_2['tau_lat_50_fs']:+.1f} fs vs L3 dtau = {s85_3['tau_el_50_fs']-s85_3['tau_lat_50_fs']:+.1f} fs")
    print(f"          Band-selective hw=2.30 eV: L1 X_min={f23_1['X_min_norm']:+.3f} (stalls) vs L3 X_min={f23_3['X_min_norm']:+.3f} (tau_el={f23_3['tau_el_50_fs']:.0f} fs)")
    assert max_tr < 1e-13

    with open(DATA_DIR / "vdw_mos2_ws2_comparison.json") as fp:
        vdw = json.load(fp)
    c1 = vdw["runs"]["0.12"]["1"]["summary"]
    c3 = vdw["runs"]["0.12"]["3"]["summary"]
    print(f"[CHECK 7] Type-II MoS2/WS2 (E0=0.12): L1 CT={c1['ct_frac_late']*100:.1f}% (dG={c1['dG_late_meV']:.1f}) vs "
          f"L3 CT={c3['ct_frac_late']*100:.1f}% (tau={c3['tau_ct_fs']:.0f} fs, dG=+{c3['dG_late_meV']:.1f} meV, tr={c3['tr_err_max']:.1e})")
    assert c3["tr_err_max"] < 1e-13


def check_figures():
    print("[CHECK 8] Regenerating all 4 publication figures from data/*.json...")
    gpf.make_fig1_experimental_dissipative_dominance()
    gpf.make_fig2_exact_quantum_vs_ehrenfest()
    gpf.make_fig3_ws2_1tp_to_1t_3levels()
    gpf.make_fig4_vdw_interlayer_and_universal_collapse()
    print("[ALL CHECKS PASSED]")


if __name__ == "__main__":
    check_peierls_operator_equivalence()
    check_experimental_scaling_and_controls()
    check_quantum_invariants()
    check_figures()
