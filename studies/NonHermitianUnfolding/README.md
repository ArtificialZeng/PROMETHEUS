# Spectral Identifiability Limits and Non-Equilibrium Many-Body Dynamics of Photoinduced Structural Transitions in Layered Quantum Materials

[English](README.md) · [中文](README.zh-CN.md)

**Evidence Class:** Exact analytical & statistical bounds, Fock- and time-step-converged $G_1$–$G_2$ benchmarks, and provenance-audited open experimental data analysis  
**Manuscript:** [RevTeX 4.2 PDF (`manuscript.pdf`)](manuscript.pdf) · [LaTeX Source (`manuscript.tex`)](manuscript.tex) · [Markdown (`manuscript.md`)](manuscript.md)  
**Verification:** `python3 src/verify_study.py` (14/14 independent symbolic, convergence, positivity, ablation, experimental, and portability checks; recorded in [`reported-output.txt`](reported-output.txt))

---

## Core Findings (v3 — Converged & Externally Audited)

1. **Non-Equilibrium Spectral Observability & Exact Closed-Form KL Degeneracy:**
   - Applies the exact asymmetric peak-merging condition $(\Delta_{\mathrm{coh}}/g_1)^2 = r^3/(2r+1)$ (established for cuprate pseudogaps by Norman *et al.* [*PRB* **76**, 174501 (2007)] at $r=1$ and Ren *et al.* [*Sci. Rep.* **2**, 248 (2012)] Eqs. (8), (11) for general $r=g_2/g_1$) to non-equilibrium band unfolding and compares it directly against the non-Hermitian exceptional point $|g_1 - g_2| = 2\Delta_{\mathrm{coh}}$: shadow-band broadening asymmetry ($r>1$) lowers peak merging strictly below $\sqrt{3}\,\Delta_{\mathrm{coh}}$ and *before* the EP.
   - Derives the exact closed-form minimized Kullback–Leibler divergence on $\mathbb{R}$ ($g_{\mathrm{eff}}^* = g\sqrt{1+d^2}$, $d = \Delta_{\mathrm{coh}}/g$),
     $$D_{\mathrm{KL}}^{\min}(d) = \ln\!\frac{(1+\sqrt{1+d^2})^2}{4\sqrt{1+d^2}} = \frac{d^4}{16} - \frac{d^6}{16} + \mathcal{O}(d^8),$$
     verified against adaptive quadrature to $<6\times 10^{-11}$ relative error. On the symmetric-mean finite window $[-6\bar{g}, +6\bar{g}]$ at $N = 10^3$ counts/EDC, the Wilks likelihood-ratio scale $2 N D_{\mathrm{KL}} = 9$ lies at $\Delta_{\mathrm{coh}}/\bar{g} = 0.537$ ($r=0.4$), $0.591$ ($r=1.0$), and $0.589$ ($r=2.5$), where 40,000-trial Monte Carlo LRTs yield $51.9\%$ detection power at $\alpha=0.00135$ (reflecting non-regular boundary behavior at $\Delta_{\mathrm{coh}}=0$; Self & Liang 1987).
   - Within the three-parameter effective-width summary model $O_1 = \gamma + (M_{\mathrm{coh}}+M_{\mathrm{fluc}})/\gamma$, $O_2 = c_B M_{\mathrm{coh}}$, $O_3 = c_D M_{\mathrm{fluc}}$ (consistent in derivation and code), symbolic Jacobian analysis verifies exact nullspace $(-\gamma/(\gamma^2-M), 0, 1)^T$ for $(O_1, O_2)$ and local invertibility of the three-observable triad on $\gamma^2 > M_{\mathrm{coh}} + M_{\mathrm{fluc}}$.

2. **Fock- and Time-Step-Converged $G_1$–$G_2$ Quantum Kinetics & Transparent Positivity Audit:**
   - **Fock-Basis-Converged Peierls–SSH Benchmark ($L=4, U=V=0$):** Exact 9D symmetry-reduced Krylov propagation (operator leakage $7.3\times 10^{-15}$) converges across $N_{\mathrm{ph}} = 56, 80, 112, 160, 224$ ($A_0=0.05$: $\mathrm{rms}/\mathrm{rms}_0 = 0.8360$ vs. $0.8361$; $A_0=0.16$: $E_{\mathrm{abs}} = 3.593$ vs. $3.563\;\mathrm{eV}$, $\langle x_Q\rangle/x_0 = -0.096$ vs. $-0.104$, $\mathrm{rms}/\mathrm{rms}_0 = 1.059$ vs. $1.052$). Conserving $G_1$–$G_2$ accurately tracks exact energy absorption and mean order collapse across $A_0=0.08$–$0.20$ while exposing Gaussian-cumulant underestimation ($\sim 18$–$22\%$) of strongly non-Gaussian double-well RMS broadening ($0.862$ vs. $1.059$ at $A_0=0.16$).
   - **2D Monolayer $1T'\to 1T$ $\mathrm{WS}_2$ (72 dynamic $q$-modes):** Exact zero-pump equilibrium verified ($|\Delta X/X_0| \le 3.3\times 10^{-4}$, $|\Delta E| = 3.8\times 10^{-7}\;\mathrm{eV}$). Explicitly separates pure microscopic $e$-ph broadening ($t_{\mathrm{merge}} = 131.5$–$86.8\;\mathrm{fs} > t_{\mathrm{lat50}} = 95.2$–$70.0\;\mathrm{fs}$) from an added parameterized asymmetric $e$–$e$ channel ($t_{\mathrm{merge}} = 86.8$–$47.6\;\mathrm{fs} < t_{\mathrm{lat50}}$), demonstrating transparently that pre-lattice merging requires strong asymmetric carrier–carrier scattering beyond the pure $e$-ph kernel.
   - **Converged ($\Delta t = 0.0625\;\mathrm{fs}$) Decoupled $\mathrm{MoS}_2/\mathrm{WS}_2$ Ablations (96 intralayer modes):** Time-step convergence ($\Delta t = 0.25\to 0.125\to 0.0625\;\mathrm{fs}$) yields $\mathrm{CT}_{\mathrm{late}} = 32.08\%\to 50.21\%\to 51.06\%$ (peak $67.75\%$, $\tau_{50}=142.0\;\mathrm{fs}$). Decoupled 7-case ablations verify $t_\perp=0\implies 0.00\%$ (exact machine zero), no $\Sigma,\Gamma\implies 2.15\%$, no $\Sigma$ only $\implies 6.55\%$, Ehrenfest $\implies 11.27\%$, no $\Gamma$ only $\implies 15.89\%$, and full $\Sigma+\Gamma$ $G_1$–$G_2 \implies 51.06\%$.
   - **Explicit GKBA Positivity Audit:** Logged without artificial clipping across every model: $L=4$ $[0, 1]$, $L=16$ $[-0.057, 1.057]$, 2D $\mathrm{WS}_2$ $[-0.090, 1.082]$, $\mathrm{MoS}_2/\mathrm{WS}_2$ $[-0.041, 1.040]$.

3. **Provenance-Audited Multi-Probe Experimental Confrontation:**
   - **$\mathrm{Au/WSe}_2$ (`10.5281/zenodo.7441232`):** Cross-probe comparison between bulk $\mathrm{Au/WSe}_2$ tr-ARPES ($\Delta\Gamma_\Gamma$ peaks at $+139.8\;\mathrm{meV}$ at $t=141\;\mathrm{fs}$) and thin freestanding $\mathrm{Au/WSe}_2$ flake FED ($\sim 300\;\mathrm{fs}$ resolution, $\tau_{\mathrm{MSD}} = 1188 \pm 32\;\mathrm{fs}$, interpolated to $11.8\%$ at $141\;\mathrm{fs}$).
   - **Raw Experimental $2H\text{-MoS}_2$ FED (`measurement_1.hdf5`, `10.5281/zenodo.14971881`):** Separated strictly from companion TDBE simulations, showing $\tau_K = 0.44\;\mathrm{ps}$ ($\chi^2/\nu = 3.33$), $\tau_M = 0.47\;\mathrm{ps}$ ($\chi^2/\nu = 2.08$), $\tau_\Lambda = 0.93\;\mathrm{ps}$ ($\chi^2/\nu = 0.60$), $\tau_\Gamma = 4.29\;\mathrm{ps}$ ($\chi^2/\nu = 0.35$), and raw Bragg Debye–Waller $\tau_{\mathrm{DW}} = 2.06\pm 0.16\;\mathrm{ps}$.
   - **Five-Fluence Bulk $2H\text{-MoTe}_2$ tr-ARPES (`10.5281/zenodo.15791674`):** Reports elevated single-power-law $\chi^2/\nu$ ($4.66, 3.14$ in $0.4$–$1.5\;\mathrm{ps}$) and delay-window relaxation honestly alongside monotonic ratio growth $\mathcal{D}(n,t) = \Delta\Gamma/|\Delta E|$ ($\chi^2/\nu = 1.02$, Spearman $\rho_S = 1.00$ across $0.0$–$4.0\;\mathrm{ps}$, $z_{\mathrm{PDG}} = 2.91\sigma$, $100\%$ $\pm 10\%$ fluence-jitter MC).

---

## Scope & Limitations

- Extended multi-mode GKBA $G_1$–$G_2$ simulations exhibit up to $\sim 9\%$ density-matrix eigenvalue excursions outside $[0,1]$ under strong pumping, reflecting known strong-coupling GKBA $N$-representability limits.
- Pre-lattice peak merging in 2D $\mathrm{WS}_2$ is not generated by the pure $e$-ph kernel alone and requires strong asymmetric $e$–$e$ scattering, motivating explicit microscopic $GW$/second-Born $e$–$e$ self-energies.
- All 2D models employ effective tight-binding parameters rather than full *ab initio* DFT + Wannier90 + cDFPT electron–phonon matrix elements.
- Theorem 2 applies strictly to the three-parameter effective-width summary reduction rather than arbitrary full $(\omega, \mathbf{k}, t)$ spectral datacubes, and $\mathrm{Au/WSe}_2$ tr-ARPES (bulk) and FED (thin flake) are distinct specimens from the same heterostructure family.

---

## Quick Verification & Full Reproduction

```bash
# 1. Deterministic 14-point verification (~2 s, requires numpy, scipy, sympy)
python3 src/verify_study.py

# 2. Check file integrity
shasum -a 256 -c SHA256SUMS

# 3. Optional: re-run all symbolic proofs, converged G1-G2 quantum engines, and figures locally
python3 src/observability_theorems.py
python3 src/true_g1g2_peierls_benchmark.py
python3 src/ws2_1tp_to_1t_g1g2.py
python3 src/vdw_heterostructure_g1g2.py
python3 src/generate_publication_figures.py
```
