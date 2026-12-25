# Spectral Identifiability Limits and Non-Equilibrium Many-Body Dynamics of Photoinduced Structural Transitions in Layered Quantum Materials

[English](README.md) · [中文](README.zh-CN.md)

**Evidence Class:** Exact analytical theorems, conserving quantum kinetic benchmarks, and paired multi-probe experimental archive analysis  
**Manuscript:** [RevTeX 4.2 PDF (`manuscript.pdf`)](manuscript.pdf) · [LaTeX Source (`manuscript.tex`)](manuscript.tex) · [Markdown (`manuscript.md`)](manuscript.md)  
**Verification:** `python3 src/verify_study.py` (12/12 independent symbolic, conservation, ablation, and experimental checks; recorded in [`reported-output.txt`](reported-output.txt))

---

## Core Findings (v2)

1. **Exact Non-Equilibrium Spectral Observability & Identifiability Theory (Theorems 1A, 1B, and 2):**
   - For the unfolded Dyson retarded Green's function $G^R_{\mathrm{unfold}}(\mathbf{k},\omega) = (\omega + i g_2)/[(\omega+i g_1)(\omega+i g_2)-\Delta_{\mathrm{coh}}^2]$ with scattering asymmetry $r = g_2/g_1$, the exact peak-merging boundary $\partial_\omega^2 A_{\mathrm{unfold}}|_{\omega=0}=0$ is $(\Delta_{\mathrm{coh}}/g_1)^2 = r^3/(2r+1)$, recovering $g = \sqrt{3}\,\Delta_{\mathrm{coh}}$ identically at $r=1$ while proving that shadow-band asymmetry ($r>1$) accelerates peak merging strictly below $\sqrt{3}\,\Delta_{\mathrm{coh}}$ and *before* the non-Hermitian exceptional point $|g_1-g_2|=2\Delta_{\mathrm{coh}}$.
   - Against the optimal symmetry-restored single Lorentzian ($g_{\mathrm{eff}}^* = g[1+\frac{1}{2}(\Delta_{\mathrm{coh}}/g)^2]$), the minimized Kullback–Leibler divergence obeys an exact quartic law $D_{\mathrm{KL}} = \frac{1}{16}(\Delta_{\mathrm{coh}}/g)^4$ on $\mathbb{R}$ ($0.0451(\Delta_{\mathrm{coh}}/\bar{g})^{3.95}$ on $[-6\bar{g},6\bar{g}]$), producing a slow $N_{\mathrm{counts}}^{-1/4}$ Cramér–Rao $3\sigma$ unidentifiability threshold: at $N = 10^3$ counts/EDC, hidden gaps up to $\Delta_{\mathrm{coh}}/\bar{g} = 0.591$ ($r=1$) or $0.670$ ($r=2.5$) are $<3\sigma$ indistinguishable from $\Delta_{\mathrm{coh}} = 0$.
   - Symbolic Jacobian rank analysis proves that separating electronic scattering $\gamma_{\mathrm{neq}}$, coherent order $M_{\mathrm{coh}} = g_{\mathbf{Q}}^2\langle X_{\mathbf{Q}}\rangle^2$, and local lattice fluctuations $M_{\mathrm{fluc}} = g_{\mathbf{Q}}^2\langle\delta X_{\mathbf{Q}}^2\rangle$ requires a **Minimal Triad** combining tr-ARPES, superlattice Bragg diffraction, and momentum-resolved diffuse scattering ($\mathrm{rank}\,J = 1/3 \to 2/3 \to 3/3$, $\det J = c_B c_D [1-(M_{\mathrm{coh}}+M_{\mathrm{fluc}})/\gamma_{\mathrm{neq}}^2] > 0$).

2. **Conserving Time-Linear $G_1$–$G_2$ Quantum Kinetics (Karlsson–Stefanucci Formalism):**
   - **Three-Tier Peierls–SSH Benchmark ($L=4, U=V=0$):** Benchmarks exact many-body Krylov (time-step converged across $\Delta t = 0.50 \to 0.0625\;\mathrm{fs}$), genuine conserving $G_1$–$G_2$ (exact zero-pump drift $|\Delta X| = 7.55\times 10^{-12}$, $|\Delta E| = 1.60\times 10^{-14}\;\mathrm{eV}$, strict positivity $\mathrm{eig}(\rho)\in[0,1]$ without clipping, post-pump $|\Delta E| \le 1.4\times 10^{-6}\;\mathrm{eV}$), and adiabatic Ehrenfest dynamics. True $G_1$–$G_2$ reproduces local RMS dimerization ($0.802$ vs.\ exact $0.801$ at $A_0=0.05$; $0.862$ vs.\ exact $0.857$ at $A_0=0.16$) via spontaneous phonon emission, while exact Krylov isolates non-Gaussian bimodal wavepacket splitting ($P(x_Q<0) = 37.1\%$–$57.3\%$). Scales $O(N_t)$ to $L=16$ (4 $q$-modes, $\dim > 10^{25}$) in $2.4\;\mathrm{s}$.
   - **2D Monolayer $1T'\to 1T$ $\mathrm{WS}_2$ (72 dynamic $q$-modes):** Exact zero-pump equilibrium verified ($|\Delta X/X_0| \le 3.3\times 10^{-4}$, $|\Delta E| = 3.8\times 10^{-7}\;\mathrm{eV}$). Reports all six distinct observability timestamps without metric conflation: $t_{\mathrm{C50}} < t_{\mathrm{merge}} < t_{\mathrm{CR}}(10^3) \le t_{\mathrm{lat50}} < t_{\mathrm{CR}}(10^4) \le t_{\mathrm{EP}}$ across $A_0\in[0.045,0.110]$ (e.g., at $A_0=0.085, r=1.76$: $39.2 < 56.0 < 67.2 < 75.6 < 78.4 < 81.2\;\mathrm{fs}$).
   - **Type-II $\mathrm{MoS}_2/\mathrm{WS}_2$ Layer-Selection-Rule-Exact Ablation (96 intralayer modes):** Strictly layer-diagonal phonon operators ($\hat{P}_W, \hat{P}_M$) pass all five controlled ablations: zero-pump $\Delta E = 8.9\times 10^{-16}\;\mathrm{eV}$; $t_\perp=0 \implies 1.36\times 10^{-26}\%$ (exact machine zero); no $\Sigma$-valley boost $\implies 2.34\%$; Ehrenfest $\implies 10.23\%$ ($\Delta\Gamma=0$); full $\Sigma$-valley + true $G_1$–$G_2 \implies 32.08\%$ (peak $48.24\%$, $\Delta\Gamma_{\mathrm{VB}} = +49.6\;\mathrm{meV}$, $\Delta E_{\mathrm{post}} = 6.8\times 10^{-9}\;\mathrm{eV}$).

3. **Paired Multi-Probe Experimental Confrontation (Strict Provenance Separation):**
   - **Paired Real tr-ARPES + Real FED on $\mathrm{Au/WSe}_2$ (`10.5281/zenodo.7441232`):** Real tr-ARPES broadening peaks at $+139.8\;\mathrm{meV}$ at $t = 141\;\mathrm{fs}$, when real FED $\mathrm{WSe}_2$ atomic MSD has reached only $11.8\%$ of its plateau ($\tau_{\mathrm{MSD}} = 1188 \pm 32\;\mathrm{fs}$).
   - **Real Experimental $2H\text{-MoS}_2$ FED (`measurement_1.hdf5`, `10.5281/zenodo.14971881`):** Cleanly separated from companion TDBE simulations. Raw diffuse scattering rises $9.8\times$ faster at zone-boundary $K/M$ ($\tau_K = 0.44\pm0.03\;\mathrm{ps}$, $\tau_M = 0.47\pm0.03\;\mathrm{ps}$) than near $\Gamma$ ($\tau_\Gamma = 4.29\pm0.20\;\mathrm{ps}$), while raw Bragg Debye–Waller decay lags at $\tau_{\mathrm{DW}} = 2.06\pm0.16\;\mathrm{ps}$.
   - **Five-Fluence $2H\text{-MoTe}_2$ tr-ARPES (`10.5281/zenodo.15791674`):** Full delay-window ($0.0$–$5.5\;\mathrm{ps}$) and goodness-of-fit audit reports individual $\chi^2/\nu = 4.66$ ($p=0.003$) and $3.14$ ($p=0.024$) honestly while verifying the monotonic ratio $\mathcal{D}(n,t)=\Delta\Gamma/|\Delta E|$ ($\chi^2/\nu=1.02, p=0.381$, Spearman $\rho_S=1.00$ across $0.0$–$4.0\;\mathrm{ps}$, $z_{\mathrm{PDG}}=2.91\sigma$, $100\%$ sign persistence under $\pm 10\%$ fluence Monte Carlo jitter).

---

## Scope & Limitations

- The 2D $\mathrm{WS}_2$ and $\mathrm{MoS}_2/\mathrm{WS}_2$ $G_1$–$G_2$ simulations use ab-initio-parameterized tight-binding Hamiltonians and simplified deformation-potential electron–phonon vertices rather than full first-principles DFT + Wannier90 + cDFPT matrix elements $g_{mn\nu}(\mathbf{k},\mathbf{q})$.
- Gaussian $G_1$–$G_2$ cumulants capture incoherent phonon variance $D_{xx}(t)$ and spontaneous emission but do not represent non-Gaussian bimodal nuclear wavepacket splitting (isolated explicitly in the exact $L=4$ Krylov benchmark).
- Individual power-law exponents in $2H\text{-MoTe}_2$ exhibit elevated reduced $\chi^2/\nu$ and explicit delay-window relaxation; no universal cross-material power-law exponent is claimed.

---

## Quick Verification & Full Reproduction

```bash
# 1. Deterministic 12-point verification (~3 s, requires numpy, scipy, sympy)
python3 src/verify_study.py

# 2. Check file integrity
shasum -a 256 -c SHA256SUMS

# 3. Optional: re-run all symbolic proofs, G1-G2 quantum engines, and figures locally
python3 src/observability_theorems.py
python3 src/true_g1g2_peierls_benchmark.py
python3 src/ws2_1tp_to_1t_g1g2.py
python3 src/vdw_heterostructure_g1g2.py
# (Download ~35.5 GB raw Zenodo archives via src/download_zenodo_data.py to re-run tomography)
```
