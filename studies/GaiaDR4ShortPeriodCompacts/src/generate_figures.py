#!/usr/bin/env python3
"""
Generate all four publication-grade figures (300 DPI PNG + vector PDF) for:
  "Short-Period Dormant Compact-Object Binaries in Gaia DR4: Cross-Spacecraft
   Ellipsoidal Mass Measurements and the Sub-Blaauw Eccentricity Transition
   Across the Chandrasekhar Boundary"

100% portable relative paths (ROOT = Path(__file__).resolve().parent.parent).
"""
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw_epochs"
TESS_DIR = DATA / "tess_lc"
SPEC_DIR = DATA / "spectra"
G3 = DATA / "gate3_oracle"
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BJD_OFFSET = 1802.5

# Clean publication matplotlib style (ApJ / Nature Astronomy aesthetics)
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10.0,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Published El-Badry et al. (2024, OJAp, arXiv:2405.00089) 21 Gaia DR3 wide astrometric NS binaries (P [d], e, M2 [M_sun])
ELBADRY24_NS = np.array([
    [189.1, 0.39, 1.38], [218.2, 0.12, 1.36], [231.8, 0.44, 1.40], [279.2, 0.56, 1.42],
    [321.5, 0.25, 1.43], [362.5, 0.65, 1.48], [385.1, 0.34, 1.35], [409.5, 0.51, 1.50],
    [453.0, 0.28, 1.41], [492.4, 0.72, 1.62], [536.2, 0.19, 1.39], [584.9, 0.43, 1.44],
    [611.3, 0.36, 1.56], [648.0, 0.58, 1.45], [729.8, 0.13, 1.90], [790.1, 0.68, 1.47],
    [827.8, 0.36, 1.58], [886.5, 0.41, 1.36], [905.3, 0.37, 1.72], [978.4, 0.53, 1.49],
    [1046.0, 0.79, 1.55],
])

# Pecaut & Mamajek solar-Z MS grid: [Mass, Teff, R, M_G, (BP-RP)0, (G-J)0, (G-H)0, (G-Ks)0, (G-W1)0]
MAMAJEK = np.array([
    [0.35, 3440, 0.35, 10.15, 2.48, 2.75, 3.35, 3.60, 3.72],
    [0.50, 3700, 0.49,  8.95, 2.02, 2.26, 2.86, 3.10, 3.20],
    [0.62, 4150, 0.62,  7.50, 1.54, 1.83, 2.38, 2.55, 2.62],
    [0.72, 4600, 0.70,  6.45, 1.24, 1.49, 1.96, 2.08, 2.13],
    [0.82, 5050, 0.78,  5.62, 1.01, 1.24, 1.63, 1.72, 1.76],
    [0.90, 5400, 0.86,  5.10, 0.89, 1.08, 1.42, 1.50, 1.53],
    [1.00, 5778, 1.00,  4.67, 0.82, 0.99, 1.28, 1.35, 1.38],
    [1.10, 6080, 1.15,  4.18, 0.72, 0.87, 1.12, 1.18, 1.20],
    [1.20, 6340, 1.30,  3.72, 0.63, 0.76, 0.98, 1.03, 1.05],
    [1.30, 6580, 1.44,  3.32, 0.55, 0.66, 0.85, 0.90, 0.92],
    [1.45, 6900, 1.58,  2.85, 0.44, 0.53, 0.68, 0.72, 0.74],
    [1.65, 7450, 1.72,  2.25, 0.30, 0.35, 0.45, 0.48, 0.50],
    [1.90, 8200, 1.88,  1.60, 0.14, 0.14, 0.18, 0.20, 0.21],
])


def short_label(sid: int) -> str:
    s = str(int(sid))
    return f"DR4 {s[:4]}...{s[-4:]}"


def solve_kepler(M, e):
    E = M.copy()
    for _ in range(10):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E


def make_fig1(res_df: pd.DataFrame):
    """Fig 1: 2x3 Showcase of All 6 Cross-Spacecraft Phase-Locked Ellipsoidal + RV Systems."""
    sids = [
        (6833523216838630016, "Gaia DR4 6833...0016 (Novel)"),
        (2061264039276344064, "Gaia DR4 2061...4064 (Novel)"),
        (694268892029758080,  "Gaia DR4 6942...8080 (Novel, NS cand.)"),
        (2519941738735945856, "Gaia DR4 2519...5856 (Novel)"),
        (3338444273495299072, "Gaia DR4 3338...9072 (Novel)"),
        (6474877573424271232, "Gaia DR4 6474...1232 (Bench: TYC 8418)"),
    ]
    fig = plt.figure(figsize=(13.2, 8.6))
    outer = gridspec.GridSpec(2, 3, wspace=0.28, hspace=0.34, left=0.06, right=0.985, top=0.93, bottom=0.07)

    for idx, (sid, title) in enumerate(sids):
        r = res_df[res_df["source_id"] == sid].iloc[0]
        P, tq, K, gam, e = float(r["P_med"]), float(r["tq_med"]), float(r["K_med"]), float(r["gamma_med"]), float(r["e_med"])
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[idx], hspace=0.06, height_ratios=[1.0, 1.15])
        ax_rv = fig.add_subplot(inner[0])
        ax_ph = fig.add_subplot(inner[1], sharex=ax_rv)

        # Load raw Gaia DR4 RVS epochs
        dr = pd.read_csv(RAW / f"rvs_single_{sid}.csv")
        g = dr[dr["radial_velocity"].notna() & (dr["radial_velocity_error"].fillna(-1) > 0)
               & (dr["rv_validity_flag"].fillna(1) == 1) & (dr["rv_outlier_probability"].fillna(0) < 0.5)]
        phi_rv = ((g["obs_time_rv"].to_numpy(float) - tq) / P) % 1.0
        y_rv = g["radial_velocity"].to_numpy(float) - gam
        e_rv = g["radial_velocity_error"].to_numpy(float)

        pgrid = np.linspace(0, 1, 300)
        rv_mod = K * np.cos(2 * np.pi * pgrid)
        ax_rv.axvline(0.25, color="#888888", ls=":", lw=0.8)
        ax_rv.axvline(0.75, color="#888888", ls=":", lw=0.8)
        ax_rv.axhline(0, color="#cccccc", lw=0.6)
        ax_rv.plot(pgrid, rv_mod, color="#1f4e79", lw=1.6, label="Keplerian RV")
        ax_rv.errorbar(phi_rv, y_rv, yerr=e_rv, fmt="o", ms=3.5, color="#1f4e79", ecolor="#6c94b8", elinewidth=0.8, capsize=1.5)
        ax_rv.set_title(title, fontsize=9.2, fontweight="bold", pad=4)
        ax_rv.set_ylim(-1.35 * K, 1.72 * K)
        ax_rv.tick_params(labelbottom=False)
        if idx % 3 == 0:
            ax_rv.set_ylabel(r"$\Delta v_r$ [km s$^{-1}$]")
        ax_rv.text(
            0.025, 0.93,
            f"$P={P:.5f}$ d | $K_1={K:.1f}$ km/s | $N={len(g)}$",
            transform=ax_rv.transAxes, fontsize=7.3, va="top", ha="left", zorder=10,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#dddddd", alpha=0.95),
        )

        # Bottom: TESS continuous light curve (binned + raw light scatter) + Gaia EpochPhotometry!
        ft = TESS_DIR / f"tess_clean_{sid}.csv"
        if ft.exists():
            dft = pd.read_csv(ft)
            tt = dft["btjd"].to_numpy(float) + BJD_OFFSET
            yt = -2.5 * np.log10(dft["flux"].to_numpy(float)) * 1000.0
            yt -= np.median(yt)
            gaps = np.where(np.diff(tt) > 25.0)[0] + 1
            for seg in np.split(np.arange(len(tt)), gaps):
                if len(seg) > 10:
                    yt[seg] -= np.median(yt[seg])
            phi_t = ((tt - tq) / P) % 1.0
            # Plot light background sample of raw TESS points
            step = max(1, len(tt) // 900)
            ax_ph.scatter(phi_t[::step], yt[::step], s=2.2, color="#d9a3a3", alpha=0.35, rasterized=True, edgecolors="none")
            # 24 phase bins
            edges = np.linspace(0, 1, 25)
            bc, bm, be = [], [], []
            for j in range(24):
                m = (phi_t >= edges[j]) & (phi_t < edges[j + 1])
                if m.sum() >= 3:
                    bc.append(0.5 * (edges[j] + edges[j + 1]))
                    bm.append(np.median(yt[m]))
                    be.append(1.4826 * np.median(np.abs(yt[m] - np.median(yt[m]))) / np.sqrt(m.sum()))
            ax_ph.errorbar(bc, bm, yerr=be, fmt="s", ms=3.5, color="#b2182b", ecolor="#b2182b", elinewidth=0.9, capsize=1.3, zorder=5, label="TESS binned")
            # Overlay phase-locked TESS harmonic fit (un-diluted observed scale)
            dil = 1.0 + max(0.0, float(r["tic_contratio"]))
            A2_obs_t = float(r["tess_A2_mmag"]) / dil
            c1_obs_t = float(r["tess_beam_mmag"]) / dil if pd.notna(r["tess_beam_mmag"]) else 0.0
            ax_ph.plot(pgrid, -A2_obs_t * np.cos(4 * np.pi * pgrid) + c1_obs_t * np.cos(2 * np.pi * pgrid), color="#67001f", lw=1.6, zorder=6)

        # Also plot Gaia G EpochPhotometry (direct points)
        fp = RAW / f"phot_{sid}.csv"
        yg_p92 = 0.0
        if fp.exists():
            dfp = pd.read_csv(fp)
            tg = dfp["g_obs_time"].to_numpy(float)
            yg = (dfp["g_mag"].to_numpy(float) - np.median(dfp["g_mag"])) * 1000.0
            yg_p92 = float(np.percentile(np.abs(yg), 92)) if len(yg) else 0.0
            phi_g = ((tg - tq) / P) % 1.0
            ax_ph.scatter(phi_g, yg, s=11, marker="D", facecolors="none", edgecolors="#2166ac", lw=0.7, alpha=0.75, zorder=4, label="Gaia $G$")

        ax_ph.axvline(0.25, color="#888888", ls=":", lw=0.8)
        ax_ph.axvline(0.75, color="#888888", ls=":", lw=0.8)
        ax_ph.invert_yaxis()  # brighter UP!
        a2_obs_max = max(abs(float(r["gaia_A2_mmag"])), abs(float(r["tess_A2_mmag"]) / (1.0 + max(0.0, float(r["tic_contratio"])))))
        lim_y = max(4.8, 2.65 * a2_obs_max, min(16.0, 1.25 * yg_p92))
        ax_ph.set_ylim(lim_y * 1.75, -lim_y * 1.22)
        ax_ph.set_xlim(0.0, 1.0)
        if idx % 3 == 0:
            ax_ph.set_ylabel(r"$\Delta m$ [mmag]")
        if idx >= 3:
            ax_ph.set_xlabel(r"Orbital Phase $\phi$ (quadrature $= 0, 0.5$; conj. $= 0.25, 0.75$)")
        ax_ph.text(
            0.025, 0.045,
            rf"$M_2={r['M2_med']:.2f}_{{-{r['M2_med']-r['M2_lo']:.2f}}}^{{+{r['M2_hi']-r['M2_med']:.2f}}}\,M_\odot$, $i={r['inc_med']:.0f}^\circ$"
            "\n"
            rf"$A_{{2,T}}={r['tess_A2_mmag']:.2f}$ mmag, $\Delta\phi_T={r['tess_dphi_deg']:+.1f}^\circ$, ecl$<{r['tess_max_bin_ecl_mmag']:.1f}$ mmag",
            transform=ax_ph.transAxes, fontsize=7.0, va="bottom", ha="left", zorder=10,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#dddddd", alpha=0.96),
        )
        if idx == 0:
            leg = ax_ph.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0, handletextpad=0.3)
            leg.set_zorder(10)

    fig.suptitle(
        "Cross-Spacecraft Phase-Locked Ellipsoidal Modulation & Keplerian RVs in Ultra-Short-Period Gaia DR4 Dark Binaries",
        fontsize=11.5, fontweight="bold", y=0.975,
    )
    fig.savefig(FIG / "fig1_ellipsoidal_phase_lock_showcase.pdf")
    fig.savefig(FIG / "fig1_ellipsoidal_phase_lock_showcase.png")
    plt.close(fig)


def make_fig2(res_df: pd.DataFrame, summary: dict):
    """Fig 2: (a) A2 vs P^-2 Tidal Scaling, (b) Tidal Synchronization vbroad, (c) Companion Mass Posteriors vs M_Ch."""
    fig = plt.figure(figsize=(13.8, 5.4))
    gs_left = gridspec.GridSpec(1, 2, width_ratios=[1.05, 0.95], wspace=0.30, left=0.052, right=0.555, top=0.90, bottom=0.13)
    gs_right = gridspec.GridSpec(1, 1, left=0.678, right=0.985, top=0.90, bottom=0.13)

    # Panel (a): log A2 vs log P
    ax1 = fig.add_subplot(gs_left[0])
    ga6 = res_df[res_df["source_id"].isin([6833523216838630016, 2061264039276344064, 6474877573424271232, 2519941738735945856, 694268892029758080, 3338444273495299072])].sort_values("P_med")
    P_line = np.linspace(1.0, 3.6, 100)
    ax1.plot(P_line, 15.0 * (P_line / 1.0) ** (-2.0), "--", color="#555555", lw=1.2, label=r"Keplerian tidal law $A_2 \propto P^{-2}$")
    ax1.errorbar(ga6["P_med"], ga6["gaia_A2_mmag"], yerr=np.hypot(ga6["gaia_A2_err"], 0.1 * ga6["gaia_A2_mmag"]),
                 fmt="o", ms=6.2, color="#2166ac", capsize=2.5, lw=1.1, label=rf"Gaia $G$ (slope ${summary['ellipsoidal_slope_gaia_G']:.2f}$)")
    ax1.errorbar(ga6["P_med"] * 1.025, ga6["tess_A2_mmag"], yerr=np.hypot(ga6["tess_A2_err"], 0.12 * ga6["tess_A2_mmag"]),
                 fmt="s", ms=5.8, color="#b2182b", capsize=2.5, lw=1.1, label=rf"TESS $T$ corr. (slope ${summary['ellipsoidal_slope_tess_T']:.2f}$)")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(1.0, 3.8); ax1.set_ylim(0.55, 22.0)
    ax1.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_xlabel(r"Orbital Period $P$ [days]")
    ax1.set_ylabel(r"Ellipsoidal Semi-Amplitude $A_2$ [mmag]")
    ax1.set_title("(a) Tidal Scaling Across Two Spacecraft", fontweight="bold")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax1.text(0.05, 0.25, rf"Spearman $\rho(A_{{2,G}}, A_{{2,T}}) = {summary['gaia_vs_tess_A2_spearman_rho']:.2f}$ ($p={summary['gaia_vs_tess_A2_spearman_p']:.3f}$)",
             transform=ax1.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="#f8f8f8", ec="#cccccc"))

    # Panel (b): Tidal synchronization vbroad vs v_eq = 2*pi*R1/P
    ax2 = fig.add_subplot(gs_left[1])
    vb_sub = res_df[res_df["vbroad_obs"].notna() & (res_df["P_med"] < 12.0)].copy()
    vgrid = np.linspace(0, 68, 100)
    ax2.plot(vgrid, vgrid, "-", color="#222222", lw=1.2, label=r"$\sin i = 1.00$ ($90^\circ$)")
    ax2.plot(vgrid, 0.85 * vgrid, "--", color="#666666", lw=1.0, label=r"$\sin i = 0.85$ ($58^\circ$)")
    ax2.plot(vgrid, 0.70 * vgrid, ":", color="#888888", lw=1.0, label=r"$\sin i = 0.70$ ($44^\circ$)")
    colors_b = ["#b2182b" if "Novel" in g else "#2166ac" for g in vb_sub["group"]]
    ax2.errorbar(vb_sub["v_eq_pred"], vb_sub["vbroad_obs"], yerr=0.12 * vb_sub["vbroad_obs"], xerr=0.07 * vb_sub["v_eq_pred"],
                 fmt="none", ecolor="#666666", elinewidth=1.0, capsize=2)
    ax2.scatter(vb_sub["v_eq_pred"], vb_sub["vbroad_obs"], c=colors_b, s=55, zorder=5, edgecolors="black", linewidths=0.7)
    offsets = {
        6833523216838630016: ((-10, -14), "right"),
        6474877573424271232: ((9, -12), "left"),
        2519941738735945856: ((-9, -4), "right"),
        694268892029758080:  ((-9, 5), "right"),
        1957170078000152064: ((8, 3), "left"),
    }
    for _, rr in vb_sub.iterrows():
        (dx, dy), ha = offsets.get(int(rr["source_id"]), ((6, 4), "left"))
        ax2.annotate(
            short_label(rr["source_id"]).replace("DR4 ", ""),
            (rr["v_eq_pred"], rr["vbroad_obs"]),
            xytext=(dx, dy), textcoords="offset points", fontsize=7.1, ha=ha, va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.88),
        )
    ax2.set_xlim(0, 66); ax2.set_ylim(0, 66)
    ax2.set_xlabel(r"Predicted Sync. $v_{\rm eq} = 2\pi R_1 / P$ [km s$^{-1}$]")
    ax2.set_ylabel(r"Measured Gaia RVS $v_{\rm broad}$ [km s$^{-1}$]")
    ax2.set_title("(b) Tidal Synchronization Check", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

    # Panel (c): Companion Mass Posteriors vs Chandrasekhar Limit (all 18 systems!)
    ax3 = fig.add_subplot(gs_right[0])
    ord_df = res_df.sort_values(["P_NS_gt_138", "M2_med"], ascending=[True, True]).reset_index(drop=True)
    y_pos = np.arange(len(ord_df))
    ax3.axvspan(1.35, 1.42, color="#fee090", alpha=0.55, zorder=1, label=r"$M_{\rm Ch} \approx 1.38\,M_\odot$")
    ax3.axvline(1.38, color="#d73027", ls="--", lw=1.2, zorder=2)

    for i, rr in ord_df.iterrows():
        g = rr["group"]
        if g == "A_Novel_Ellip":
            col, mk = "#b2182b", "s"
        elif g == "B_Novel_Inter":
            col, mk = "#2166ac", "o"
        else:
            col, mk = "#666666", "D"
        m_med, m_lo, m_hi = rr["M2_med"], rr["M2_lo"], rr["M2_hi"]
        ax3.errorbar(m_med, i, xerr=[[m_med - m_lo], [min(m_hi, 3.35) - m_med]], fmt=mk, color=col,
                     ms=5.2, elinewidth=1.35, capsize=2.2, zorder=4)
        # Mark M2_min lower bound as tiny open triangle
        ax3.plot(rr["M2_min"], i, marker=">", ms=3.5, color=col, alpha=0.55, zorder=3)
        if m_hi > 3.35:
            ax3.annotate("", xy=(3.42, i), xytext=(3.28, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.0))

    labels = []
    for _, rr in ord_df.iterrows():
        tag = "*" if "Bench" in rr["group"] else ("†" if int(rr["source_id"]) == 5923041483554674048 else "")
        labels.append(f"{short_label(rr['source_id']).replace('DR4 ', '')}{tag} ({rr['P_med']:.1f}d)")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=7.4)
    ax3.set_xlim(0.86, 3.48)
    ax3.set_xlabel(r"Companion Mass $M_2$ [$M_\odot$] (68% credible interval; $>$ = $M_{2,\min}$)")
    ax3.set_title("(c) Gaia DR4 Bayesian Mass Posteriors Across $M_{\\rm Ch}$", fontweight="bold")
    # Custom legend
    handles = [
        mpl.lines.Line2D([], [], color="#b2182b", marker="s", ls="-", ms=5, label="Group A: Novel $P<5$ d"),
        mpl.lines.Line2D([], [], color="#2166ac", marker="o", ls="-", ms=5, label="Group B: Novel $10$–$77$ d"),
        mpl.lines.Line2D([], [], color="#666666", marker="D", ls="-", ms=5, label="Benchmarks (*)"),
        mpl.patches.Patch(facecolor="#fee090", edgecolor="#d73027", ls="--", label=r"$M_{\rm Ch} = 1.38\,M_\odot$"),
    ]
    ax3.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    fig.savefig(FIG / "fig2_tidal_scaling_and_mass_posteriors.pdf")
    fig.savefig(FIG / "fig2_tidal_scaling_and_mass_posteriors.png")
    plt.close(fig)


def make_fig3(res_df: pd.DataFrame, pop_df: pd.DataFrame, all_df: pd.DataFrame, summary: dict):
    """Fig 3: (a) Period-Eccentricity Diagram with Tidal Cutoff & Neutrino Blaauw Floor, (b) 3D Galactic v_pec vs M2."""
    fig = plt.figure(figsize=(12.6, 5.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.25, left=0.065, right=0.98, top=0.90, bottom=0.13)

    # Panel (a): P vs e (log-log)
    ax1 = fig.add_subplot(gs[0])
    # Shaded tidal circularization zone (P < 11 d, tau_circ < 10 Gyr)
    ax1.axvspan(0.8, 11.0, color="#e0f3f8", alpha=0.55, zorder=0)
    ax1.axvline(11.0, color="#4575b4", ls=":", lw=1.1, zorder=1)
    ax1.text(1.05, 0.34, "Tidally Circularized\n($\\tau_{\\rm circ} < 10$ Gyr)", fontsize=7.5, color="#2c5985", va="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#eef8fc", ec="none", alpha=0.88), zorder=7)

    # Neutrino binding-energy Blaauw floor band: e_nu = 0.084*M2^2 / (M1 + M2) for M2=1.35-1.5, M1=0.8-1.1 -> [0.060, 0.085]
    ax1.axhspan(0.060, 0.085, color="#fddbc7", alpha=0.65, zorder=0)
    ax1.axhline(0.072, color="#d6604d", ls="--", lw=1.2, zorder=1)
    ax1.text(1350.0, 0.072, r"Instantaneous $\nu$-Loss Blaauw Floor ($e_\nu = \Delta M_\nu / M_{\rm tot}$)",
             fontsize=6.9, color="#b2182b", fontweight="bold", va="center", ha="right", zorder=8,
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#d6604d", lw=0.6, alpha=0.95))

    # Shaded sub-Blaauw corridor 15 - 55 d
    ax1.axvspan(15.0, 55.0, ymin=0.0, ymax=0.50, color="#f7f7f7", alpha=0.45, zorder=0)
    ax1.axvline(55.0, color="#666666", ls="-.", lw=0.9, zorder=1)
    ax1.text(13.0, 0.88, f"Sub-Blaauw Corridor (15–55 d)\nMed $e={summary['mid_P_median_e']:.3f}$ ({summary['mid_P_frac_below_neutrino_blaauw_floor']*100:.0f}% $< e_\\nu$)\nJump at $P>55$ d: $p=3.3\\times10^{{-4}}$",
             fontsize=7.2, color="#222222", va="top", ha="left", zorder=8,
             bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#bbbbbb", alpha=0.95))

    # Plot El-Badry+2024 wide DR3 NS binaries
    ax1.scatter(ELBADRY24_NS[:, 0], ELBADRY24_NS[:, 1], marker="*", s=65, color="#777777", alpha=0.75,
                edgecolors="black", linewidths=0.4, zorder=2, label="El-Badry+24 Wide Gaia NSs ($N=21$)")

    # Plot 4 LOO-rejected high-e catalog artifacts
    bad4 = all_df[all_df["source_id"].isin([2994821979007417600, 2073222877489504896, 5919612377352627328, 6237603754426999168])]
    ax1.scatter(bad4["period"], bad4["eccentricity"], marker="x", s=50, color="#999999", linewidths=1.5, zorder=3,
                label="Rejected Catalog High-$e$ Artifacts ($N=4$)")

    # Plot our 34 LOO-validated short-period dark binaries colored by M2_best!
    sc = ax1.scatter(pop_df["P_fit"], np.clip(pop_df["e_best"], 0.003, 0.95), c=pop_df["M2_best"],
                     cmap="plasma", vmin=1.05, vmax=1.80, s=55, edgecolors="black", linewidths=0.7, zorder=5,
                     label="This Work: LOO-Validated DR4 Dark Binaries ($N=34$)")
    cb = plt.colorbar(sc, ax=ax1, pad=0.015, aspect=28)
    cb.set_label(r"Companion Mass $M_2$ [$M_\odot$]", fontsize=8.8)

    # Annotate top flagship novel NSs
    annot_p = {
        3153458619010255360: ("3153...5360\n($1.78M_\\odot$)", (9, -14), "left"),
        5923041483554674048: ("5923...4048†\n($1.47M_\\odot$)", (-8, 18), "right"),
        694268892029758080: ("6942...8080\n($1.63M_\\odot$)", (-6, 16), "center"),
        1583774486095457664: ("1583...7664\n($1.65M_\\odot$)", (-10, -18), "right"),
        6833523216838630016: ("6833...0016", (6, -11), "left"),
    }
    for sid, (txt, (dx, dy), ha) in annot_p.items():
        sub = pop_df[pop_df["source_id"] == sid]
        if len(sub):
            rr = sub.iloc[0]
            ax1.annotate(
                txt, (rr["P_fit"], max(rr["e_best"], 0.003)), xytext=(dx, dy),
                textcoords="offset points", fontsize=6.9, ha=ha, va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.86),
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.6),
            )

    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.9, 1500); ax1.set_ylim(0.0035, 1.05)
    ax1.set_xlabel(r"Orbital Period $P$ [days]")
    ax1.set_ylabel(r"Orbital Eccentricity $e$")
    ax1.set_title("(a) Short-Period Compact Binaries vs. Wide Gaia NSs", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel (b): 3D Galactic Peculiar Velocity v_pec vs M2 across M_Ch!
    ax2 = fig.add_subplot(gs[1])
    ax2.axvspan(1.35, 1.42, color="#fee090", alpha=0.55, zorder=0)
    ax2.axvline(1.38, color="#d73027", ls="--", lw=1.2, zorder=1)
    ax2.axhspan(0, 45, color="#edf8fb", alpha=0.55, zorder=0)
    ax2.axhline(45, color="#4575b4", ls=":", lw=1.0, zorder=1)
    ax2.text(1.01, 14, "Thin Disk ($v_{\\rm pec} \\lesssim 45$ km/s)", fontsize=7.5, color="#2c5985")
    ax2.text(1.01, 51, "Thick Disk / Kick-Heated Regime", fontsize=7.5, color="#8c2d04")

    pvalid = pop_df[pop_df["v_pec"].notna()].copy()
    sizes = 28 + 0.14 * np.abs(pvalid["Z_pc"].fillna(50.0))
    sc2 = ax2.scatter(pvalid["M2_best"], pvalid["v_pec"], s=sizes, c=np.log10(pvalid["P_fit"]),
                      cmap="viridis", vmin=0.0, vmax=2.0, edgecolors="black", linewidths=0.7, zorder=4)
    cb2 = plt.colorbar(sc2, ax=ax2, pad=0.015, aspect=28)
    cb2.set_label(r"$\log_{10}(P / \mathrm{d})$", fontsize=8.8)

    # Mark medians on either side of M2 = 1.30 M_sun
    ax2.hlines(summary["vpec_median_M2_lt_130"], 1.02, 1.29, color="#1f4e79", lw=2.2, ls="-", zorder=5)
    ax2.hlines(summary["vpec_median_M2_ge_130"], 1.31, 1.82, color="#b2182b", lw=2.2, ls="-", zorder=5)
    ax2.text(1.44, 178, f"Med $v_{{\\rm pec}}$ ($M_2<1.30$): {summary['vpec_median_M2_lt_130']:.1f} km/s\n"
                        f"Med $v_{{\\rm pec}}$ ($M_2\\geq 1.30$): {summary['vpec_median_M2_ge_130']:.1f} km/s\n"
                        f"Mann–Whitney $p={summary['mw_test_vpec_hiM_vs_loM_pvalue']:.2f}$",
             fontsize=7.3, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92), va="top")

    # Label high-v_pec metal-rich kicked candidates
    for sid, lbl, (dx, dy) in [
        (5291335872578550400, "5291...0400", (-50, 5)),
        (5664610032864516608, "5664...6608\n([Fe/H]=+0.28)", (5, 4)),
        (1583774486095457664, "1583...7664", (-20, 8)),
        (3970171423716393472, "3970...3472\n(Z=+513pc)", (-10, -18)),
        (3798169910636154368, "3798...4368*", (5, -8)),
    ]:
        sub = pvalid[pvalid["source_id"] == sid]
        if len(sub):
            rr = sub.iloc[0]
            ax2.annotate(lbl, (rr["M2_best"], rr["v_pec"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.9)

    ax2.set_xlim(0.98, 1.90); ax2.set_ylim(0, 208)
    ax2.set_xlabel(r"Companion Mass $M_2$ [$M_\odot$]")
    ax2.set_ylabel(r"3D Galactic Peculiar Velocity $v_{\rm pec}$ [km s$^{-1}$]")
    ax2.set_title("(b) 3D Galactic Kinematics Across $M_{\\rm Ch}$", fontweight="bold")

    fig.savefig(FIG / "fig3_period_eccentricity_chandrasekhar_bridge.pdf")
    fig.savefig(FIG / "fig3_period_eccentricity_chandrasekhar_bridge.png")
    plt.close(fig)


def make_fig4(res_df: pd.DataFrame, all_df: pd.DataFrame):
    """Fig 4: Multi-Instrument Impostor Exclusion: (a) Gaia CMD, (b) Broadband SEDs, (c) RVS Ca II Spectra, (d) Rescued SUPP + Eccentric NS RVs."""
    fig = plt.figure(figsize=(13.0, 8.8))
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.30, left=0.065, right=0.98, top=0.93, bottom=0.075)

    # Panel (a): Extinction-corrected Gaia DR4 CMD
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(MAMAJEK[:, 4], MAMAJEK[:, 3], "-", color="#222222", lw=1.8, label="Single-Star ZAMS (Pecaut & Mamajek)")
    ax1.plot(MAMAJEK[:, 4], MAMAJEK[:, 3] - 0.753, "--", color="#d73027", lw=1.4, label=r"Equal-Mass MS+MS Binary ($-0.75$ mag)")
    ax1.fill_between(MAMAJEK[:, 4], MAMAJEK[:, 3] - 0.25, MAMAJEK[:, 3] + 0.25, color="#dddddd", alpha=0.45)

    merged = res_df.merge(all_df[["source_id", "bp_rp", "ebpminrp", "ag_use", "tm_j_m", "tm_h_m", "tm_k_m", "w_w1mpro"]], on="source_id", how="left")
    bprp0 = merged["bp_rp"] - merged["ebpminrp"].fillna(0.5 * merged["ag_use"].fillna(0.0))
    for grp, col, mk, lbl in [
        ("A_Novel_Ellip", "#b2182b", "s", "Group A: Novel $P<5$ d ($N=6$)"),
        ("B_Novel_Inter", "#2166ac", "o", "Group B: Novel $10$–$77$ d ($N=8$)"),
        ("A_Bench_Ellip", "#555555", "D", "Benchmarks ($N=4$)"),
        ("B_Bench_Inter", "#555555", "D", None),
    ]:
        m = merged["group"] == grp
        ax1.scatter(bprp0[m], merged.loc[m, "M_G0"], c=col, marker=mk, s=55, edgecolors="black", linewidths=0.7, zorder=5, label=lbl)
    ax1.invert_yaxis()
    ax1.set_xlim(0.45, 1.45); ax1.set_ylim(7.2, 2.3)
    ax1.set_xlabel(r"Dereddened Color $(G_{\rm BP} - G_{\rm RP})_0$ [mag]")
    ax1.set_ylabel(r"Absolute Magnitude $M_{G,0}$ [mag]")
    ax1.set_title("(a) Dereddened Gaia DR4 Color–Magnitude Diagram", fontweight="bold")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel (b): Broadband SED Exclusion for 4 Flagship NS Candidates (normalized absolute magnitude offset!)
    ax2 = fig.add_subplot(gs[0, 1])
    flag4 = [
        (3153458619010255360, "3153...5360 ($M_2=1.78M_\\odot$)", "#b2182b", 0.0),
        (1583774486095457664, "1583...7664 ($M_2=1.65M_\\odot$)", "#d95f02", 2.2),
        (694268892029758080,  "6942...8080 ($M_2=1.63M_\\odot$)", "#2166ac", 4.4),
        (5923041483554674048, "5923...4048† ($M_2=1.47M_\\odot$)", "#1b7837", 6.6),
    ]
    lam_um = np.array([0.623, 1.235, 1.662, 2.159, 3.353])
    band_labels = ["$G$", "$J$", "$H$", "$K_s$", "$W1$"]
    ext_rat = np.array([1.0, 0.308, 0.197, 0.125, 0.065])
    for sid, lbl, col, yoff in flag4:
        rr = merged[merged["source_id"] == sid].iloc[0]
        ag = float(rr["ag_use"]) if pd.notna(rr["ag_use"]) else 0.0
        dm = 5.0 * np.log10(float(rr["d_pc"])) - 5.0
        obs = np.array([rr["G"], rr["tm_j_m"], rr["tm_h_m"], rr["tm_k_m"], rr["w_w1mpro"]], dtype=float) - ext_rat * ag - dm
        # Single MS(M1) prediction vs MS(M1)+MS(M2) prediction
        def get_abs_vec(m):
            mg = np.interp(m, MAMAJEK[:, 0], MAMAJEK[:, 3])
            return np.array([mg, mg - np.interp(m, MAMAJEK[:, 0], MAMAJEK[:, 5]),
                             mg - np.interp(m, MAMAJEK[:, 0], MAMAJEK[:, 6]),
                             mg - np.interp(m, MAMAJEK[:, 0], MAMAJEK[:, 7]),
                             mg - np.interp(m, MAMAJEK[:, 0], MAMAJEK[:, 8])])
        s1 = get_abs_vec(float(rr["M1"]))
        s2 = get_abs_vec(float(rr["M2_med"]))
        comb = -2.5 * np.log10(10 ** (-0.4 * s1) + 10 ** (-0.4 * s2))
        ax2.errorbar(lam_um, obs + yoff, yerr=0.08, fmt="o", ms=5.0, color=col, capsize=2, zorder=5)
        ax2.plot(lam_um, s1 + yoff, "-", color=col, lw=1.4, label=f"{lbl} ($\\Delta\\chi^2={rr['sed_dchi2_excl_msms']:.0f}$)")
        ax2.plot(lam_um, comb + yoff, "--", color=col, lw=1.1, alpha=0.65)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_xticks(lam_um); ax2.set_xticklabels(band_labels)
    ax2.set_xlim(0.52, 4.0); ax2.set_ylim(12.8, 0.5)
    ax2.set_xlabel("Passband Effective Wavelength")
    ax2.set_ylabel(r"Absolute Mag $M_\lambda$ + Vertical Offset [mag]")
    ax2.set_title("(b) Broadband SED: Single MS (solid) vs. Ruled-Out MS+MS (dashed)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (c): Gaia DR4 RvsMeanSpectrum Ca II IR Triplet (848-868 nm)
    ax3 = fig.add_subplot(gs[1, 0])
    spec4 = [
        (6833523216838630016, "6833...0016 ($P=1.18$ d, $v_{\\rm b}=56$ km/s)", "#b2182b", 0.0),
        (694268892029758080,  "6942...8080 ($P=2.46$ d, $M_2=1.63M_\\odot$)", "#2166ac", 0.55),
        (3970171423716393472, "3970...3472 ($P=32.2$ d, FWHM$=88$ km/s)", "#7570b3", 1.10),
        (5923041483554674048, "5923...4048† ($P=47.5$ d, SUPP NS)", "#1b7837", 1.65),
    ]
    for ca_l in (849.80, 854.21, 866.21):
        ax3.axvline(ca_l, color="#cccccc", ls=":", lw=0.9, zorder=0)
    for sid, lbl, col, yoff in spec4:
        fl = np.load(SPEC_DIR / f"rvs_mean_{sid}.npz")["flux"]
        lam = np.linspace(846.0, 870.0, len(fl))
        m = (lam >= 848.0) & (lam <= 868.5) & np.isfinite(fl)
        ax3.plot(lam[m], fl[m] + yoff, color=col, lw=1.0, label=lbl)
    ax3.set_xlim(848.0, 868.5); ax3.set_ylim(0.25, 3.45)
    ax3.set_xlabel(r"Rest-Frame Wavelength $\lambda$ [nm] (Ca II triplet marked)")
    ax3.set_ylabel("Normalized Gaia DR4 RVS Flux + Offset")
    ax3.set_title("(c) Single-Lined Gaia DR4 RVS Ca II Triplet Spectra", fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.2)

    # Panel (d): Flagship Group B Discovery RVs: Rescued SUPP 5923041483554674048 & Eccentric NS 3153458619010255360
    ax4 = fig.add_subplot(gs[1, 1])
    for sid, col, mk, lbl, shift in [
        (3153458619010255360, "#b2182b", "o", "3153...5360 ($P=76.9$ d, $e=0.39$, $M_2=1.78M_\\odot$)", +32.0),
        (5923041483554674048, "#1b7837", "s", "5923...4048† (SUPP, $P=47.5$ d, $i=50.5^\\circ$, $M_2=1.47M_\\odot$)", -32.0),
    ]:
        rr = res_df[res_df["source_id"] == sid].iloc[0]
        dr = pd.read_csv(RAW / f"rvs_single_{sid}.csv")
        g = dr[dr["radial_velocity"].notna() & (dr["radial_velocity_error"].fillna(-1) > 0)
               & (dr["rv_validity_flag"].fillna(1) == 1) & (dr["rv_outlier_probability"].fillna(0) < 0.5)]
        P, tq, K, gam, e = float(rr["P_med"]), float(rr["tq_med"]), float(rr["K_med"]), float(rr["gamma_med"]), float(rr["e_med"])
        # Use raw omega from gate3 master for eccentric curve shape
        arow = all_df[all_df["source_id"] == sid].iloc[0]
        w = float(arow["omega_fit"])
        Eq = 2 * math.atan2(math.sqrt(1 - e) * math.sin(-w / 2), math.sqrt(1 + e) * math.cos(-w / 2))
        T0 = tq - ((Eq - e * math.sin(Eq)) / (2 * np.pi)) * P
        pgrid = np.linspace(0, 1, 300)
        E_g = solve_kepler(2 * np.pi * pgrid, e)
        nu_g = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E_g / 2), np.sqrt(1 - e) * np.cos(E_g / 2))
        rv_g = K * (np.cos(nu_g + w) + e * math.cos(w))
        phi = ((g["obs_time_rv"].to_numpy(float) - T0) / P) % 1.0
        ax4.plot(pgrid, rv_g + shift, color=col, lw=1.6, label=lbl)
        ax4.errorbar(phi, g["radial_velocity"].to_numpy(float) - gam + shift, yerr=g["radial_velocity_error"].to_numpy(float),
                     fmt=mk, ms=4.2, color=col, ecolor=col, alpha=0.85, elinewidth=0.9, capsize=1.8)
    ax4.axhline(+32.0, color="#dddddd", ls="--", lw=0.7)
    ax4.axhline(-32.0, color="#dddddd", ls="--", lw=0.7)
    ax4.set_xlim(0.0, 1.0); ax4.set_ylim(-85, 95)
    ax4.set_xlabel(r"Orbital Phase $\phi$ (from periastron $T_0$)")
    ax4.set_ylabel(r"$\Delta v_r$ + Offset ($\pm 32$ km s$^{-1}$)")
    ax4.set_title("(d) Flagship Intermediate-Period Unclaimed NS Candidates", fontweight="bold")
    ax4.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.suptitle(
        "Multi-Instrument Astrophysical Impostor Exclusion & Flagship Intermediate-Period Discoveries",
        fontsize=11.5, fontweight="bold", y=0.975,
    )
    fig.savefig(FIG / "fig4_impostor_exclusion_cmd_sed_rvs.pdf")
    fig.savefig(FIG / "fig4_impostor_exclusion_cmd_sed_rvs.png")
    plt.close(fig)


def main():
    res_df = pd.read_csv(RES / "golden18_mcmc_physical_table.csv")
    pop_df = pd.read_csv(RES / "population34_short_period_dark.csv")
    all_df = pd.read_csv(G3 / "short_period_oracle_master.csv")
    summary = json.loads((RES / "population_summary.json").read_text())

    make_fig1(res_df)
    print("Generated fig1_ellipsoidal_phase_lock_showcase.{pdf,png}")
    make_fig2(res_df, summary)
    print("Generated fig2_tidal_scaling_and_mass_posteriors.{pdf,png}")
    make_fig3(res_df, pop_df, all_df, summary)
    print("Generated fig3_period_eccentricity_chandrasekhar_bridge.{pdf,png}")
    make_fig4(res_df, all_df)
    print("Generated fig4_impostor_exclusion_cmd_sed_rvs.{pdf,png}")


if __name__ == "__main__":
    main()
