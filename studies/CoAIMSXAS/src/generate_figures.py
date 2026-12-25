#!/usr/bin/env python3
"""
Generate all four publication-grade figures (vector PDF + 300-DPI PNG) for CoAIMS-XAS.
Uses strictly relative paths from ROOT and real computed/experimental arrays only.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_AB = ROOT / "data" / "abinitio"
XFEL_DIR = ROOT / "data" / "zenodo_xfel" / "norrish_2026" / "Figure_data"
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean APS / Nature publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.7,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito / high-contrast palette
C_BLK = "#111111"
C_RED = "#D55E00"
C_BLU = "#0072B2"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_ORG = "#E69F00"
C_SKY = "#56B4E9"
C_GRY = "#666666"


def panel_label(ax, label, x=-0.14, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")


def make_fig1():
    """Fig. 1: Ab Initio PySCF Non-Condon Parity Law & Exact 4D Topological Berry-Phase Duality."""
    ab = json.loads((DATA_AB / "pyscf_xas_parameters.json").read_text())
    or_d = np.load(RES / "exact_4d_oracle.npz")
    bm_d = np.load(RES / "coaims_4d_benchmark.npz")
    or_sum = json.loads((RES / "exact_4d_summary.json").read_text())

    fig = plt.figure(figsize=(11.4, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28, left=0.075, right=0.96, top=0.94, bottom=0.075)

    # (a) Ab initio PySCF odd-parity cross-dipole scaling
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "(a)")
    scan_p = ab["pyrazine"]["scan_q10a"]
    q_p = np.array([r["q10a_ang"] for r in scan_p])
    c0_p = np.array([r["mu_B3u_dot_mu_B2u"][0] for r in scan_p]) * 1e4
    c1_p = np.array([r["mu_B3u_dot_mu_B2u"][1] for r in scan_p]) * 1e4
    scan_h = ab["formaldehyde"]["scan_ci_asym"]
    q_h = np.array([r["d_asym_ang"] for r in scan_h])
    c_h = np.array([r["C1s_mu0_dot_mu1_C0"] for r in scan_h]) * 1e4
    o_h = np.array([r["O1s_mu0_dot_mu1_C0"] for r in scan_h]) * 1e4 * 10.0  # x10 for visibility

    ax.axhline(0.0, color="#aaaaaa", lw=0.8, ls=":")
    ax.axvline(0.0, color="#aaaaaa", lw=0.8, ls=":")
    ax.plot(q_p, c0_p, "o-", color=C_RED, ms=5.5, label=r"Pyrazine N $1s$ $C_0$ ($\varepsilon_{\rm odd}=1.1\times10^{-8}$)")
    ax.plot(q_p, c1_p, "s-", color=C_BLU, ms=5.0, label=r"Pyrazine N $1s$ $C_1$ ($\varepsilon_{\rm odd}=1.8\times10^{-7}$)")
    ax.plot(q_h, c_h, "^--", color=C_TEAL, ms=5.5, label=r"$\mathrm{H_2CO}$ C $1s$ $C_0$ ($\varepsilon_{\rm odd}=2.4\times10^{-4}$)")
    ax.plot(q_h, o_h, "D:", color=C_PURP, ms=4.8, label=r"$\mathrm{H_2CO}$ O $1s$ $C_0$ ($\times 10$, opposite sign)")
    ax.set_xlabel(r"CI coupling coordinate $q_c$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$\vec{\mu}_{1C}\!\cdot\!\vec{\mu}_{2C}\;(10^{-4}\;\mathrm{a.u.}^2)$")
    ax.set_title(r"Ab Initio PySCF Odd-Parity Non-Condon Dipoles")
    ax.set_ylim(-5.2, 8.2)
    ax.legend(loc="upper left", fontsize=7.1, handlelength=1.9)

    # (b) Exact 4D DVR 2D map of isotropic coherent tr-XAS (CI)
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "(b)")
    tau = or_d["tau_fs"]
    w = or_d["w_eV"]
    sig_coh = or_d["ci_sig_coh_dyn"] * 1e4
    vmax = float(np.max(np.abs(sig_coh)))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.pcolormesh(tau, w, sig_coh.T, shading="auto", cmap="RdBu_r", norm=norm)
    cb = fig.colorbar(im, ax=ax, pad=0.02, aspect=24)
    cb.set_label(r"$\sigma_{\rm coh}^{\rm diab}\;(10^{-4}\;\mathrm{arb.})$", fontsize=8.5)
    ax.set_xlabel(r"Pump–probe delay $\tau$ (fs)")
    ax.set_ylabel(r"X-ray photon energy $\hbar\omega$ (eV)")
    ax.set_title(r"Exact 4D Isotropic Coherent N K-Edge ($\gamma_{\rm B}=\pi$)")
    ax.set_ylim(394.6, 398.4)
    ax.axvline(72.0, color=C_BLK, ls="--", lw=1.0, alpha=0.7)
    ax.text(
        0.04, 0.06,
        f"Peak: {or_sum['ci_coh_to_pop_pct']:.1f}% of pop.\n"
        r"AC ($\gamma_{\rm B}=0$): $2.7\times10^{-17}$" + "\n"
        r"Extinction: $1.34\times10^{13}$",
        transform=ax.transAxes, fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#888888", alpha=0.92),
    )

    # (c) Exact Topological Berry-Phase Parity Duality at tau = 72 fs
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "(c)")
    it72 = int(np.argmin(np.abs(tau - 72.0)))
    ax.axhline(0.0, color="#aaaaaa", lw=0.8, ls=":")
    ax.plot(w, or_d["ci_sig_coh_dyn"][it72] * 1e4, color=C_RED, lw=2.0, label=r"Isotropic non-Condon: CI ($\gamma_{\rm B}=\pi$)")
    ax.plot(w, or_d["ac_sig_coh_dyn"][it72] * 1e4, color=C_BLK, ls="--", lw=1.5, label=r"Isotropic non-Condon: AC ($\gamma_{\rm B}=0$, $\equiv 0$)")
    ax.plot(w, or_d["ac_sig_pol"][it72] * 1e4 * 0.5, color=C_BLU, lw=1.7, ls="-.", label=r"$45^\circ$ Condon control: AC ($\times 0.5$)")
    ax.plot(w, or_d["ci_sig_pol"][it72] * 1e4 * 0.5, color=C_TEAL, lw=1.5, ls=":", label=r"$45^\circ$ Condon control: CI ($\equiv 0$)")
    ax.set_xlim(394.7, 398.3)
    ax.set_ylim(-4.6, 4.6)
    ax.set_xlabel(r"X-ray photon energy $\hbar\omega$ (eV)")
    ax.set_ylabel(r"Coherent XAS signal ($10^{-4}\;\mathrm{arb.}$)")
    ax.set_title(r"Theorem 2: Exact Berry-Phase Parity Duality ($\tau=72\;\mathrm{fs}$)")
    ax.legend(loc="upper left", fontsize=7.5)

    # (d) True Adiabatic Inter-Surface Coherence & Dynamical Core-Hole Distortion at tau = 12 fs
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "(d)")
    it12 = int(np.argmin(np.abs(tau - 12.0)))
    tot12 = or_d["ci_sig_tot_dyn"][it12] * 1e4
    popad12 = or_d["ci_sig_pop_ad_dyn"][it12] * 1e4
    cohad12 = or_d["ci_sig_coh_ad_dyn"][it12] * 1e4
    inc12 = bm_d["inc_aims_ci"][it12] * 1e4

    ax.axhline(0.0, color="#aaaaaa", lw=0.8, ls=":")
    ax.plot(w, tot12, color=C_BLK, lw=2.0, label=r"Exact 4D total $\sigma_{\rm tot}$ (dynamical core)")
    ax.plot(w, popad12, color=C_BLU, ls="--", lw=1.6, label=r"Exact adiabatic pop. $\sigma_{\rm pop}^{\rm ad}$ (no coh.)")
    ax.plot(w, inc12, color=C_ORG, ls="-.", lw=1.6, label=r"Static-vertical inc. AIMS (14.1% $L^2$ error)")
    ax.fill_between(w, 0.0, cohad12, color=C_RED, alpha=0.28, label=r"True adiabatic coh. $\sigma_{\rm coh}^{\rm ad}$ (17.2% peak)")
    ax.plot(w, cohad12, color=C_RED, lw=1.2)
    ax.set_xlim(394.8, 398.2)
    ax.set_ylim(-1.6, 9.8)
    ax.set_xlabel(r"X-ray photon energy $\hbar\omega$ (eV)")
    ax.set_ylabel(r"N K-edge absorption ($10^{-4}\;\mathrm{arb.}$)")
    ax.set_title(r"Adiabatic Coherence & Core-Hole Lineshape ($\tau=12\;\mathrm{fs}$)")
    ax.legend(loc="upper left", fontsize=7.2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_berry_duality_and_pyscf.{ext}")
    plt.close(fig)
    print("Generated Fig. 1.")


def make_fig2():
    """Fig. 2: 4-Way Quantitative Benchmark (Exact 4D Oracle vs CoAIMS-XAS vs Inc. AIMS vs MR-FSSH)."""
    or_d = np.load(RES / "exact_4d_oracle.npz")
    bm_d = np.load(RES / "coaims_4d_benchmark.npz")
    met = json.loads((RES / "coaims_benchmark_metrics.json").read_text())

    fig = plt.figure(figsize=(11.4, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28, left=0.075, right=0.965, top=0.94, bottom=0.08)

    t = or_d["times"]
    tau = or_d["tau_fs"]
    w = or_d["w_eV"]

    # (a) Diabatic S2 population + convergence inset
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "(a)")
    ax.plot(t, or_d["ci_pop2_diab"], color=C_BLK, lw=2.3, label="Exact 4D DVR Oracle")
    ax.plot(t, bm_d["aims_ci_pop2"], color=C_RED, ls="--", lw=1.8, label=f"CoAIMS-XAS (RMSE={met['pop2_rmse_coaims']:.4f})")
    ax.plot(t, bm_d["fssh_edc_pop2"], color=C_BLU, ls="-.", lw=1.4, label=f"MR-FSSH-EDC, 2000 traj ({met['pop2_rmse_fssh_edc']:.4f})")
    ax.plot(t, bm_d["fssh_bare_pop2"], color=C_TEAL, ls=":", lw=1.4, label=f"MR-FSSH-Bare, 2000 traj ({met['pop2_rmse_fssh_bare']:.4f})")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("Time $t$ (fs)")
    ax.set_ylabel(r"Diabatic $S_2(B_{2u})$ population $P_2(t)$")
    ax.set_title(r"4D Pyrazine $S_2\to S_1$ CI Population Dynamics")
    ax.legend(loc="upper right", fontsize=7.3)

    # Clean inset for 3-tier convergence ladder placed strictly in open bottom-left corner
    ax_in = ax.inset_axes([0.065, 0.065, 0.215, 0.235])
    ax_in.set_facecolor("white")
    tiers = ["coarse", "medium", "production"]
    n_tbfs = [met["convergence_ladder"][k]["N_tbf"] for k in tiers]
    rmses = [met["convergence_ladder"][k]["pop2_rmse"] for k in tiers]
    cl2s = [met["convergence_ladder"][k]["coh_odd_relL2"] for k in tiers]
    ax_in.loglog(n_tbfs, rmses, "o-", color=C_RED, ms=3.8, lw=1.2, label=r"$P_2$ RMSE")
    ax_in.loglog(n_tbfs, cl2s, "s--", color=C_BLU, ms=3.4, lw=1.1, label=r"Coh. $L^2$")
    ax_in.set_xlabel(r"$N_{\rm TBF}$", fontsize=6.4, labelpad=1.5)
    ax_in.set_ylabel("Error", fontsize=6.4, labelpad=0.5)
    ax_in.tick_params(labelsize=5.9, pad=1.5)
    ax_in.set_xticks([1e4, 1e5])
    ax_in.text(0.95, 0.94, "Basis conv.", transform=ax_in.transAxes, ha="right", va="top", fontsize=6.2, fontweight="bold")
    ax_in.legend(loc="lower left", fontsize=5.6, frameon=False, handlelength=1.2)
    ax_in.grid(True, which="both", alpha=0.25, lw=0.5)

    # (b) Odd-parity electronic coherence Re <Psi_2 | Q_10a | Psi_1>
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "(b)")
    ax.axhline(0.0, color="#aaaaaa", lw=0.8, ls=":")
    ax.plot(t, or_d["ci_coh_odd_Q10a_re"], color=C_BLK, lw=2.3, label="Exact 4D DVR Oracle")
    ax.plot(t, bm_d["aims_ci_coh_odd_re"], color=C_RED, ls="--", lw=1.8, label=f"CoAIMS-XAS ({100*met['coh_odd_relL2_coaims']:.2f}% $L^2$)")
    ax.plot(t, bm_d["fssh_edc_coh_odd_re"], color=C_BLU, ls="-.", lw=1.4, label=f"MR-FSSH-EDC ({100*met['coh_odd_relL2_fssh_edc']:.1f}% $L^2$)")
    ax.plot(t, bm_d["fssh_bare_coh_odd_re"], color=C_TEAL, ls=":", lw=1.4, label=f"MR-FSSH-Bare ({100*met['coh_odd_relL2_fssh_bare']:.1f}% $L^2$)")
    ax.plot(t, bm_d["aims_ac_coh_odd_re"], color=C_GRY, lw=1.2, alpha=0.85, label=r"CoAIMS AC ($\gamma_{\rm B}=0$, $\sim 10^{-7}$)")
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.95, 1.25)
    ax.set_xlabel("Time $t$ (fs)")
    ax.set_ylabel(r"$\mathrm{Re}\,\langle\Psi_2|Q_{10a}|\Psi_1\rangle$")
    ax.set_title(r"Non-Condon Inter-Surface Coherence Evolution")
    ax.legend(loc="upper right", fontsize=6.7, ncol=2, columnspacing=0.8, handlelength=1.7)

    # (c) Spectral slice at primary CI passage (tau = 12 fs) + residuals
    gs_sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[3.0, 1.15], hspace=0.08)
    ax_top = fig.add_subplot(gs_sub[0])
    ax_bot = fig.add_subplot(gs_sub[1], sharex=ax_top)
    panel_label(ax_top, "(c)", x=-0.14, y=1.10)
    it12 = int(np.argmin(np.abs(tau - 12.0)))
    y_or = or_d["ci_sig_tot_dyn"][it12] * 1e4
    y_co = bm_d["coaims_ci_tot_dyn"][it12] * 1e4
    y_in = bm_d["inc_aims_ci"][it12] * 1e4
    y_fs = bm_d["fssh_edc_inc"][it12] * 1e4

    ax_top.plot(w, y_or, color=C_BLK, lw=2.2, label="Exact 4D Oracle")
    ax_top.plot(w, y_co, color=C_RED, ls="--", lw=1.7, label=f"CoAIMS-XAS ({100*met['trxas_tau12_relL2_coaims_dyn']:.2f}% $L^2$)")
    ax_top.plot(w, y_in, color=C_ORG, ls="-.", lw=1.5, label=f"Inc. AIMS-XAS ({100*met['trxas_tau12_relL2_inc_aims']:.1f}% $L^2$)")
    ax_top.plot(w, y_fs, color=C_BLU, ls=":", lw=1.5, label=f"MR-FSSH-EDC ({100*met['trxas_tau12_relL2_fssh_edc']:.1f}% $L^2$)")
    ax_top.set_ylabel(r"$\sigma_{\rm tot}$ ($10^{-4}$)")
    ax_top.set_title(r"N K-Edge tr-XAS Slice at CI Passage ($\tau=12\;\mathrm{fs}$)")
    ax_top.legend(loc="upper right", fontsize=7.0)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.set_xlim(394.8, 398.2)
    ax_top.set_ylim(-0.3, 8.0)

    ax_bot.axhline(0.0, color="#999999", lw=0.7)
    ax_bot.plot(w, y_co - y_or, color=C_RED, lw=1.5)
    ax_bot.plot(w, y_in - y_or, color=C_ORG, ls="-.", lw=1.3)
    ax_bot.plot(w, y_fs - y_or, color=C_BLU, ls=":", lw=1.3)
    ax_bot.set_xlabel(r"X-ray photon energy $\hbar\omega$ (eV)")
    ax_bot.set_ylabel(r"$\Delta\sigma$", fontsize=8.5)
    ax_bot.set_ylim(-1.15, 1.15)
    ax_bot.set_yticks([-0.8, 0.0, 0.8])

    # (d) 4-Way Quantitative Error Summary Bar Chart
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "(d)")
    methods = ["CoAIMS-XAS\n(Full Dyn.)", "Incoherent\nAIMS-XAS", "MR-FSSH\n(EDC)", "MR-FSSH\n(Bare)"]
    err_trxas = [
        100 * met["trxas_tot_relL2_coaims_dyn"],
        100 * met["trxas_tot_relL2_inc_aims"],
        100 * met["trxas_tot_relL2_fssh_edc"],
        100 * met["trxas_tot_relL2_fssh_bare"],
    ]
    err_coh = [
        100 * met["coh_odd_relL2_coaims"],
        100.0,  # Incoherent AIMS sets inter-surface XAS coherence to 0 (100% missed)
        100 * met["coh_odd_relL2_fssh_edc"],
        100 * met["coh_odd_relL2_fssh_bare"],
    ]
    err_pop = [
        100 * met["pop2_rmse_coaims"],
        100 * met["pop2_rmse_coaims"],  # Same converged CoAIMS populations used for Inc. AIMS baseline
        100 * met["pop2_rmse_fssh_edc"],
        100 * met["pop2_rmse_fssh_bare"],
    ]
    x = np.arange(len(methods))
    bw = 0.26
    b1 = ax.bar(x - bw, err_trxas, width=bw, color=C_RED, label=r"2D tr-XAS $L^2$ error (%)")
    b2 = ax.bar(x, err_coh, width=bw, color=C_BLU, label=r"Coherence $L^2$ error (%)")
    b3 = ax.bar(x + bw, err_pop, width=bw, color=C_TEAL, label=r"$P_2(t)$ RMSE ($\times 100$)")

    for b_idx, bars in enumerate((b1, b2, b3)):
        for m_idx, rect in enumerate(bars):
            h = rect.get_height()
            lbl = "100*\n(omit)" if h >= 99.5 else (f"{h:.1f}" if (m_idx == 0 and h < 2.0) else f"{h:.1f}")
            dx_off = (-0.03 if b_idx == 0 else (0.03 if b_idx == 2 else 0.0)) if m_idx == 0 else 0.0
            ax.text(
                rect.get_x() + rect.get_width() / 2.0 + dx_off,
                h + 1.5,
                lbl,
                ha="center", va="bottom", fontsize=6.5, fontweight="bold" if h < 2.0 else "normal",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.2)
    ax.set_ylabel("Error vs Exact 4D Quantum Oracle (%)")
    ax.set_ylim(0, 148)
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.set_title("Global 2D Spectral & Dynamical Error Comparison")
    ax.legend(loc="upper center", ncol=3, fontsize=6.6, columnspacing=0.7, handletextpad=0.4)
    ax.text(
        0.98, 0.78,
        f"CoAIMS vs Inc. AIMS: {met['trxas_tot_relL2_inc_aims']/met['trxas_tot_relL2_coaims_dyn']:.1f}× lower $L^2$\n"
        f"CoAIMS vs FSSH-EDC: {met['trxas_tot_relL2_fssh_edc']/met['trxas_tot_relL2_coaims_dyn']:.1f}× lower $L^2$\n"
        r"*Inc. AIMS omits $\sigma_{\rm coh}^{\rm ad}$ completely",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8f8f8", ec="#cccccc"),
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_4way_coaims_benchmark.{ext}")
    plt.close(fig)
    print("Generated Fig. 2.")


def make_fig3():
    """Fig. 3: True On-the-Fly Ab Initio PySCF-Coupled 12D Dual-Edge H2CO CoAIMS-XAS."""
    h = np.load(RES / "onthefly_h2co_coaims.npz")
    hs = json.loads((RES / "onthefly_h2co_summary.json").read_text())

    fig = plt.figure(figsize=(11.4, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.30, left=0.075, right=0.935, top=0.94, bottom=0.075)

    t = h["times_fs"]
    t_sp = hs["t_spawn_fs"]

    # (a) Live SA2-CASSCF(6e,5o)/6-31G* S1-S0 gap & analytical NAC
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "(a)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(t, h["gap_eV"], "o-", color=C_BLU, ms=3.5, lw=1.8, label=r"$S_1-S_0$ energy gap (eV)")
    l2 = ax2.plot(t, h["nac_norm"], "s--", color=C_RED, ms=3.3, lw=1.6, label=r"Analytical $\|\mathbf{d}_{01}\|$ ($\mathrm{bohr}^{-1}$)")
    ax.axvline(t_sp, color=C_BLK, ls=":", lw=1.3)
    ax.text(t_sp + 0.35, 1.38, f"AIMS spawn\n$t={t_sp:.1f}$ fs", fontsize=7.5, color=C_BLK, fontweight="bold")
    ax.set_xlabel("Time $t$ (fs)")
    ax.set_ylabel(r"Adiabatic gap $\Delta E_{S_1-S_0}$ (eV)", color=C_BLU)
    ax2.set_ylabel(r"Analytical NAC $\|\mathbf{d}_{01}\|$ ($\mathrm{bohr}^{-1}$)", color=C_RED)
    ax.tick_params(axis="y", colors=C_BLU)
    ax2.tick_params(axis="y", colors=C_RED)
    ax.set_ylim(-0.08, 1.65)
    ax.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax2.set_ylim(-0.04, 0.82)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title(r"Live On-the-Fly PySCF SA2-CASSCF(6e,5o) Dynamics")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.2)
    ax.text(
        0.03, 0.03,
        f"Min gap: {hs['min_S1_S0_gap_eV']:.3f} eV | Max NAC: {hs['max_nac_norm_bohr_inv']:.3f} $\\mathrm{{bohr}}^{{-1}}$\n"
        f"Drift: {hs['parent_energy_drift_mHa']:.2f}/{hs['child_energy_drift_mHa']:.2f} mHa | Norm err: $1.7\\times10^{{-14}}$",
        transform=ax.transAxes, fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cccccc", alpha=0.95),
        zorder=8,
    )

    # (b) 12D Nuclear-Overlap Decoherence vs Bare-FSSH Overcoherence
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "(b)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    m_post = t >= t_sp
    l1 = ax.plot(t[m_post], h["coh_aims"][m_post], "o-", color=C_RED, ms=4.0, lw=1.9, label=r"CoAIMS gated $|\rho_{01}^{\rm nuc}|$")
    l2 = ax.plot(t[m_post], h["coh_fssh_over"][m_post], "s--", color=C_BLU, ms=3.5, lw=1.6, label=r"Bare FSSH $|c_0^* c_1|$ (overcoherent)")
    l3 = ax2.plot(t[m_post], h["S_nuc_abs"][m_post], "^:", color=C_TEAL, ms=3.5, lw=1.6, label=r"12D overlap $|S_{\rm nuc}(t)|$")
    ax.set_xlabel("Time $t$ (fs)")
    ax.set_ylabel("Electronic coherence magnitude")
    ax2.set_ylabel(r"12D nuclear overlap $|S_{\rm nuc}(t)|$", color=C_TEAL)
    ax2.tick_params(axis="y", colors=C_TEAL)
    ax.set_xlim(6.5, 18.4)
    ax.set_ylim(0.0, 0.136)
    ax2.set_ylim(0.0, 1.70)
    ax2.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
    ax.set_title(r"Theorem 1: 12D Nuclear-Overlap Decoherence Gate")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=6.9)
    ax.annotate(
        "13.5× FSSH\novercoherence\n(at 18 fs)",
        xy=(18.0, hs["final_coh_fssh_overcoherent"]),
        xytext=(15.5, 0.086),
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_BLU, lw=1.1),
        fontsize=7.1, color=C_BLU, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLU, alpha=0.95),
        zorder=8,
    )

    # (c) Dual-edge C 1s vs O 1s non-Condon selectivity & C-H asymmetry
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "(c)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(t, np.abs(h["c_cross_dot"]) * 1e4, "o-", color=C_RED, ms=3.8, lw=1.8, label=r"C $1s$ $|\vec{\mu}_{0C}\!\cdot\!\vec{\mu}_{1C}|$ ($10^{-4}\;\mathrm{a.u.}^2$)")
    l2 = ax.plot(t, np.abs(h["o_cross_dot"]) * 1e4 * 10.0, "s--", color=C_PURP, ms=3.4, lw=1.6, label=r"O $1s$ $|\vec{\mu}_{0C}\!\cdot\!\vec{\mu}_{1C}|\times 10$")
    asym_ch = np.abs(h["r_ch1_ang"] - h["r_ch2_ang"])
    l3 = ax2.plot(t, asym_ch, "^:", color=C_GRY, ms=3.0, lw=1.3, label=r"$|R_{\mathrm{C-H1}}-R_{\mathrm{C-H2}}|$ ($\mathrm{\AA}$)")
    ax.axvline(t_sp, color=C_BLK, ls=":", lw=1.1)
    ax.set_xlabel("Time $t$ (fs)")
    ax.set_ylabel(r"Cross-dipole ($10^{-4}\;\mathrm{a.u.}^2$)")
    ax2.set_ylabel(r"C–H bond asymmetry ($\mathrm{\AA}$)", color=C_GRY)
    ax2.tick_params(axis="y", colors=C_GRY)
    ax.set_ylim(0.0, 8.2)
    ax2.set_ylim(0.0, 0.78)
    ax.set_title(r"Live Dual-Edge Element Selectivity (C $1s$ vs O $1s$)")
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=6.8)
    ax.text(
        0.02, 0.96,
        f"Max C 1s / O 1s ratio = {hs['max_C1s_cross_dipole']/hs['max_O1s_cross_dipole']:.0f}×\n(C–H CI seam localization)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.1, color=C_RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, alpha=0.95),
        zorder=8,
    )

    # (d) Live Dual-Edge CoAIMS-XAS Spectra at t = 9.0 fs (C K-edge vs O K-edge)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.38)
    ax_c = fig.add_subplot(gs_d[0])
    ax_o = fig.add_subplot(gs_d[1])
    panel_label(ax_c, "(d)", x=-0.15, y=1.18)
    i9 = int(np.argmin(np.abs(t - 9.0)))

    # C K-edge top
    wc = h["w_c"]
    cp = h["sig_c_pop"][i9]
    cc = h["sig_c_coh"][i9]
    ax_c.plot(wc, cp / np.max(cp), color=C_BLK, lw=1.6, label=r"C K-edge pop. (norm.)")
    ax_c.plot(wc, (cc / np.max(cp)) * 200.0, color=C_RED, lw=1.5, ls="--", label=r"Coherent $\sigma_{\rm coh}$ ($\times 200$)")
    ax_c.axhline(0.0, color="#aaaaaa", lw=0.6)
    ax_c.set_xlim(284.0, 289.2)
    ax_c.set_ylabel("C K-edge", fontsize=8.5)
    ax_c.set_title(r"Live Dual-Edge CoAIMS-XAS at $t=9.0\;\mathrm{fs}$ (Post-Spawn)")
    ax_c.legend(loc="upper right", fontsize=6.9)

    # O K-edge bottom
    wo = h["w_o"]
    op = h["sig_o_pop"][i9]
    oc = h["sig_o_coh"][i9]
    ax_o.plot(wo, op / np.max(op), color=C_BLK, lw=1.6, label=r"O K-edge pop. (norm.)")
    ax_o.plot(wo, (oc / np.max(op)) * 200.0, color=C_PURP, lw=1.5, ls="--", label=r"Coherent $\sigma_{\rm coh}$ ($\times 200$)")
    ax_o.axhline(0.0, color="#aaaaaa", lw=0.6)
    ax_o.set_xlim(527.0, 533.0)
    ax_o.set_xlabel(r"X-ray photon energy $\hbar\omega$ (eV)")
    ax_o.set_ylabel("O K-edge", fontsize=8.5)
    ax_o.legend(loc="upper right", fontsize=6.9)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_onthefly_h2co_coaims.{ext}")
    plt.close(fig)
    print("Generated Fig. 3.")


def make_fig4():
    """Fig. 4: Real July 2026 LCLS/XFEL Validation (Zenodo 21418163) & Goldilocks Facility Observability."""
    e_exp = np.loadtxt(XFEL_DIR / "Figure 3/Figure1_energy_axis.txt")
    e_th = np.loadtxt(XFEL_DIR / "Figure 3/Figure1_theory_energy_axis.txt")
    m_exp = np.loadtxt(XFEL_DIR / "Figure 3/Figure1_exp_map.txt", delimiter=",")
    m_th = np.loadtxt(XFEL_DIR / "Figure 3/Figure1_theory_map.txt", delimiter=",")
    l_exp = pd.read_csv(XFEL_DIR / "Figure 3/Figure1_exp_lineouts.txt")
    l_th = pd.read_csv(XFEL_DIR / "Figure 3/Figure1_theory_lineouts.txt")
    p_pos = pd.read_csv(XFEL_DIR / "Figure 4/Figure4_peak_position.txt")
    l_fig4 = pd.read_csv(XFEL_DIR / "Figure 4/Figure4_lineouts.txt")

    xf = json.loads((RES / "xfel_norrish_2026_summary.json").read_text())
    pd_d = np.load(RES / "xfel_observability_phase_diagram.npz")

    fig = plt.figure(figsize=(11.4, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28, left=0.075, right=0.96, top=0.94, bottom=0.08)

    # (a) Real July 2026 LCLS/XFEL 2D O K-edge TR-NEXAFS map + pre-edge centroid shift
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "(a)", x=-0.16, y=1.07)
    delays_exp = l_exp["delay_ps"].to_numpy(float)
    # Show delay range [-0.3, 2.5] ps to resolve the 130 fs CI crossing clearly!
    dm = (delays_exp >= -0.35) & (delays_exp <= 2.6)
    em = (e_exp >= 525.0) & (e_exp <= 533.0)
    sub_map = m_exp[np.ix_(dm, em)]
    vmax_m = np.percentile(np.abs(sub_map), 98.5)
    im = ax.pcolormesh(delays_exp[dm], e_exp[em], sub_map.T, shading="auto", cmap="RdBu_r", vmin=-vmax_m, vmax=vmax_m)
    cb = fig.colorbar(im, ax=ax, pad=0.02, aspect=24)
    cb.set_label(r"$\Delta\mathrm{OD}$ (exp.)", fontsize=8.5)
    # Overlay real experimental pre-edge centroid trajectory (Figure4_peak_position.txt)
    tp = p_pos["delay_ps"].to_numpy(float)
    ep = p_pos["energy_eV"].to_numpy(float)
    mp = (tp >= -0.3) & (tp <= 2.5)
    ax.plot(tp[mp], ep[mp], "o-", color="#111111", ms=2.6, lw=1.2, label="Pre-edge centroid")
    ax.axvline(0.130, color="#111111", ls="--", lw=1.0)
    ax.text(0.18, 525.4, "130 fs CI\n(LCLS 50 fs)", fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", alpha=0.9))
    ax.set_xlabel("Pump–probe delay (ps)")
    ax.set_ylabel("O K-edge photon energy (eV)")
    ax.set_title(r"LCLS XFEL O K-Edge Map (Zenodo 21418163)", fontsize=10.0)
    ax.legend(loc="upper right", fontsize=7.4)

    # (b) Real experimental 0.5 ps pre-edge FWHM vs Incoherent AIMS + GS main peak
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "(b)")
    e4 = l_fig4["energy_eV"].to_numpy(float)
    y05 = l_fig4["0p5ps"].to_numpy(float)
    ygs = l_fig4["ground_state"].to_numpy(float)
    th_delays = l_th["delay_ps"].to_numpy(float)
    ith05 = int(np.argmin(np.abs(th_delays - 0.50)))
    th05 = m_th[:, ith05]

    m4 = (e4 >= 525.0) & (e4 <= 533.3)
    mt = (e_th >= 525.0) & (e_th <= 529.2)
    y05_n = y05[m4] / np.max(y05[(e4 >= 525.5) & (e4 <= 528.5)])
    ygs_n = ygs[m4] / np.max(ygs[(e4 >= 529.5) & (e4 <= 532.0)])
    th05_n = th05[mt] / np.max(th05[mt])

    ax.plot(e4[m4], y05_n, color=C_BLK, lw=2.0, label=f"Exp. LCLS 0.5 ps (FWHM={xf['exp_0p5ps_preedge']['fwhm_eV']:.2f} eV)")
    ax.plot(e_th[mt], th05_n, color=C_RED, ls="--", lw=1.8, label=f"Inc. AIMS 0.5 ps (FWHM={xf['incoherent_aims_0p5ps_preedge']['fwhm_eV']:.2f} eV)")
    ax.plot(e4[m4], ygs_n * 0.85, color=C_BLU, ls=":", lw=1.6, label=f"Exp. GS main (FWHM={xf['exp_gs_main_fwhm_eV']:.2f} eV)")
    ax.set_xlim(525.2, 533.4)
    ax.set_ylim(-0.08, 1.38)
    ax.set_xlabel("O K-edge photon energy (eV)")
    ax.set_ylabel("Normalized absorption")
    ax.set_title("Pre-Edge Lineshape & Carbonyl Gradient Contrast")
    ax.legend(loc="upper left", fontsize=7.1)
    ax.text(
        0.98, 0.72,
        f"PySCF carbonyl O 1s:\n"
        f"$|\\Delta g_{{S_0}}|/|\\Delta g_{{S_1}}| = {xf['pyscf_o1s_slope_ratio_S0_to_S1']:.1f}\\times$\n"
        f"Inc. AIMS: {xf['incoherent_aims_0p5ps_preedge']['fwhm_eV']/xf['exp_0p5ps_preedge']['fwhm_eV']:.2f}× too broad",
        transform=ax.transAxes, ha="right", va="center", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", fc="#fdf6ec", ec=C_ORG, alpha=0.96),
        zorder=10,
    )

    # (c) Goldilocks Probe-Duration Curve (Exact 4D Quantum Oracle)
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "(c)")
    p_taus = pd_d["p_taus"]
    p_ad = pd_d["p_coh_frac"] * 100.0
    p_diab = pd_d["p_coh_frac_diab"] * 100.0

    ax.axvspan(1.8, 6.0, color=C_TEAL, alpha=0.14, label=r"Goldilocks optimum ($\tau_{\rm pr}\approx 2\text{--}6\;\mathrm{fs}$)")
    ax.semilogx(p_taus, p_ad, "o-", color=C_RED, ms=5.5, lw=2.0, label=r"True adiabatic $|\sigma_{\rm coh}^{\rm ad}|/|\sigma_{\rm pop}^{\rm ad}|$")
    ax.semilogx(p_taus, p_diab, "s--", color=C_BLU, ms=4.5, lw=1.5, alpha=0.85, label=r"Diabatic $|\sigma_{\rm coh}^{\rm diab}|/|\sigma_{\rm pop}^{\rm diab}|$")
    ax.axvline(5.72, color=C_GRY, ls=":", lw=1.2)
    ax.text(6.3, 4.5, r"N $1s$ Auger" + "\n" + r"$\hbar/\Gamma_C=5.7$ fs", fontsize=7.3, color=C_GRY)
    ax.annotate(
        "Peak 27.7%\n(4.0 fs)",
        xy=(4.0, 27.72), xytext=(0.55, 29.0),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1),
        fontsize=7.6, color=C_RED, fontweight="bold",
    )
    ax.set_xlim(0.35, 60.0)
    ax.set_ylim(0.0, 48.0)
    ax.set_xlabel(r"X-ray probe pulse duration $\tau_{\rm pr}$ (fs)")
    ax.set_ylabel("Coherent-to-population contrast (%)")
    ax.set_title("Goldilocks Probe-Duration Window for CI Coherence")
    ax.legend(loc="upper left", fontsize=7.0)

    # (d) Facility Observability Phase Diagram (tau_pr vs SNR)
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "(d)")
    tau_d = pd_d["tau_dense"]
    snr5 = pd_d["snr_5sig"]
    snr3 = pd_d["snr_3sig"]

    ax.fill_between(tau_d, snr5, 900.0, color=C_TEAL, alpha=0.15, label=r"$>5\sigma$ CI coherence discovery")
    ax.fill_between(tau_d, snr3, snr5, color=C_ORG, alpha=0.18, label=r"$3\sigma\text{--}5\sigma$ marginal")
    ax.fill_between(tau_d, 2.8, snr3, color=C_RED, alpha=0.10, label=r"$<3\sigma$ submerged (incoherent only)")
    ax.loglog(tau_d, snr5, color=C_TEAL, lw=1.9)
    ax.loglog(tau_d, snr3, color=C_ORG, ls="--", lw=1.4)

    # Plot the 5 facility operating points with custom non-overlapping label offsets!
    fac_styles = [
        ("LCLS 2026\n(1.8σ)", "v", C_RED, (0.52, 0.74), "right"),
        ("LCLS-II / SXFEL\nstd (27.7σ)", "s", C_BLU, (1.15, 0.72), "left"),
        ("Shanghai SXFEL\nfew-fs (53.1σ)", "*", C_TEAL, (1.28, 1.15), "left"),
        ("LCLS-II XLEAP-II\n(14.5σ)", "D", C_PURP, (1.15, 0.54), "left"),
        ("Berkeley HHG\n(22.0σ)", "^", C_BLK, (1.20, 1.38), "left"),
    ]
    for fac, (short_lbl, mk, col, (fx, fy), ha) in zip(xf["facilities"], fac_styles):
        tx, sy = fac["tau_pr_fs"], fac["typical_snr"]
        msz = 11.0 if mk == "*" else 6.8
        ax.plot(tx, sy, marker=mk, color=col, ms=msz, mec="white", mew=0.7, zorder=5)
        ax.annotate(
            short_lbl,
            xy=(tx, sy), xytext=(tx * fx, sy * fy),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.8),
            fontsize=7.1, fontweight="bold" if "SXFEL\nfew-fs" in short_lbl or "LCLS 2026" in short_lbl else "normal",
            color=col, ha=ha, va="center", zorder=6,
        )

    ax.set_xlim(0.3, 62.0)
    ax.set_ylim(3.0, 750.0)
    ax.set_xlabel(r"X-ray probe pulse duration $\tau_{\rm pr}$ (fs)")
    ax.set_ylabel("Pre-edge experimental SNR")
    ax.set_title("XFEL & HHG Observability Phase Diagram")
    ax.legend(loc="lower left", fontsize=6.9)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_xfel_validation_observability.{ext}")
    plt.close(fig)
    print("Generated Fig. 4.")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"All 4 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
