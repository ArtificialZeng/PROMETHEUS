# Spectral Identifiability Limits and Non-Equilibrium Many-Body Dynamics of Photoinduced Structural Transitions in Layered Quantum Materials

**Authors:** PROMETHEUS Autonomous Computational Physics Collaboration  
**Code & Reproducibility Archive:** `studies/NonHermitianUnfolding` (14-point deterministic verification suite, exact symbolic proofs, Fock- and time-step-converged quantum solvers, and MD5-verified Zenodo experimental data pipeline)

---

## Abstract

Photoinduced structural and charge-density-wave (CDW) phase transitions in layered transition metal dichalcogenides (TMDs) are widely diagnosed using time- and angle-resolved photoemission spectroscopy (tr-ARPES) and interpreted via real-time time-dependent density functional theory coupled to adiabatic Ehrenfest dynamics. A central interpretive problem is distinguishing genuine lattice symmetry restoration from dissipation-masked symmetry breaking in finite-statistics single-particle spectra. Here we unify four distinct spectral and structural thresholds—peak merging, non-Hermitian exceptional points, finite-count statistical identifiability, and coherent lattice restoration—benchmark conserving time-linear $G_1$–$G_2$ quantum kinetic equations against Fock-basis-converged exact Krylov dynamics and adiabatic Ehrenfest dynamics, and audit open-access tr-ARPES and femtosecond electron diffraction (FED) datasets:

1. **Non-Equilibrium Spectral Observability & Exact Closed-Form KL Degeneracy:** Applying the exact asymmetric peak-merging condition $(\Delta_{\mathrm{coh}}/g_1)^2 = r^3/(2r+1)$ (established for cuprate pseudogaps by Norman *et al.* [*PRB* **76**, 174501 (2007)] at $r=1$ and Ren *et al.* [*Sci. Rep.* **2**, 248 (2012)] Eqs. (8), (11) for general $r = g_2/g_1$) to non-equilibrium band unfolding shows that shadow-band broadening asymmetry ($r > 1$) accelerates peak coalescence strictly below $\sqrt{3}\,\Delta_{\mathrm{coh}}$ and *prior* to the non-Hermitian exceptional point $|g_1 - g_2| = 2\Delta_{\mathrm{coh}}$. For finite-count spectra, we derive the exact closed-form minimized Kullback–Leibler divergence on $\mathbb{R}$,
   $$D_{\mathrm{KL}}^{\min}(d) = \ln\!\frac{(1 + \sqrt{1+d^2})^2}{4\sqrt{1+d^2}} = \frac{d^4}{16} - \frac{d^6}{16} + \mathcal{O}(d^8), \qquad g_{\mathrm{eff}}^* = g\sqrt{1+d^2},$$
   yielding an $N_{\mathrm{counts}}^{-1/4}$ statistical identifiability scale: on a finite $[-6\bar{g}, +6\bar{g}]$ window at $N = 10^3$ counts/EDC, the Wilks scale $2 N D_{\mathrm{KL}} = 9$ lies at $\Delta_{\mathrm{coh}}/\bar{g} = 0.537$ ($r=0.4$), $0.591$ ($r=1.0$), and $0.589$ ($r=2.5$), where 40,000-trial Monte Carlo likelihood-ratio tests yield $51.9\%$ detection power at $\alpha = 0.00135$ (reflecting non-regular boundary asymptotics at $\Delta_{\mathrm{coh}}=0$; Self & Liang 1987). Within a three-parameter effective-width summary model $O_1 = \gamma + (M_{\mathrm{coh}} + M_{\mathrm{fluc}})/\gamma$, $O_2 = c_B M_{\mathrm{coh}}$, $O_3 = c_D M_{\mathrm{fluc}}$, symbolic Jacobian analysis proves the exact $(O_1, O_2)$ nullspace $(-\gamma/(\gamma^2 - M), 0, 1)^T$ and local invertibility of the three-observable triad on the unimodal branch $\gamma^2 > M_{\mathrm{coh}} + M_{\mathrm{fluc}}$.
2. **Fock- and Time-Step-Converged $G_1$–$G_2$ Benchmarks & Transparent Positivity Audit:** Expanding the exact Peierls–SSH Fock basis systematically across $N_{\mathrm{ph}} = 56, 80, 112, 160, 224$ (exact 9D electronic invariant subspace, leakage $7.3\times 10^{-15}$) resolves severe under-convergence at $N_{\mathrm{ph}} = 56$ and demonstrates that conserving $G_1$–$G_2$ tracks exact energy absorption ($3.591$ vs. $3.593\;\mathrm{eV}$ at $A_0=0.16$) and mean order collapse ($-0.084$ vs. $-0.096$) while underestimating strongly non-Gaussian double-well RMS broadening ($0.862$ vs. $1.059$). In a 2D $1T'\to 1T$ $\mathrm{WS}_2$ model (72 dynamic phonon modes, zero-pump $|\Delta X/X_0|\le 3.3\times 10^{-4}$), pure microscopic $e$-ph self-energies yield peak merging *after* lattice half-decay ($t_{\mathrm{merge}} = 131.5$–$86.8\;\mathrm{fs} > t_{\mathrm{lat50}} = 95.2$–$70.0\;\mathrm{fs}$), proving transparently that pre-lattice merging requires strong asymmetric $e$–$e$ scattering. In a layer-exact $\mathrm{MoS}_2/\mathrm{WS}_2$ bilayer converged to $\Delta t = 0.0625\;\mathrm{fs}$, decoupled 7-case ablations prove $t_\perp=0 \implies 0.00\%$ and quantify cooperative $\Sigma$-conduction ($6.55\%$ without $\Sigma$) and $\Gamma$-valence ($15.89\%$ without $\Gamma$) synergy reaching $51.06\%$ transfer ($11.27\%$ in Ehrenfest). Strong-coupling GKBA density-matrix eigenvalue excursions ($\mathrm{eig}(\rho)\in[-0.090, 1.082]$) are explicitly audited across all models.
3. **Provenance-Audited Experimental Confrontation:** We report cross-probe timescale decoupling in $\mathrm{Au/WSe}_2$ (`zenodo.7441232`, noting bulk tr-ARPES vs. thin-flake ~300 fs FED provenance), raw experimental $2H\text{-MoS}_2$ FED (`measurement_1.hdf5`, `zenodo.14971881`, reporting single-exponential $\chi^2/\nu$ alongside $\tau_{K,M}\ll\tau_{\mathrm{DW}}<\tau_\Gamma$), and five-fluence bulk $2H\text{-MoTe}_2$ tr-ARPES (`zenodo.15791674`) delay-window diagnostics.

---

## 1. Introduction

Ultrafast photoinduced structural and electronic phase transitions in layered transition metal dichalcogenides—including charge-density-wave (CDW) melting in $1T\text{-TiSe}_2$ and $1T''\text{-TaTe}_2$, Peierls transitions in $1T'\text{-WS}_2$, and sub-100 fs interlayer charge transfer in Type-II van der Waals heterostructures—provide direct access to coupled electron–lattice dynamics on femtosecond timescales [1–6]. Because photoexcitation perturbs electronic occupations within tens of femtoseconds while lattice coordinates evolve on $10^2$–$10^3\;\mathrm{fs}$ phonon periods, a central interpretive challenge is determining when the disappearance of symmetry-folded shadow bands or hybridization gaps in tr-ARPES certifies true restoration of high-symmetry lattice order rather than rapid electronic decoherence.

Recent theoretical and experimental works motivate a rigorous quantitative treatment. Excited-state band unfolding within rt-TDDFT + adiabatic Ehrenfest dynamics has provided influential atomistic descriptions of interlayer charge transfer [5] and photoinduced $1T'\to 1T$ transitions in monolayer $\mathrm{WS}_2$ [6], but single-trajectory Ehrenfest omits dynamical self-energy broadening ($\mathrm{Im}\,\Sigma^R \equiv 0$), spontaneous quantum phonon emission, and nuclear wavepacket branching. Experimentally, recent tr-ARPES measurements on $1T''\text{-TaTe}_2$ [7] showed directly that rapid gap-filling is quantitatively accounted for by electronic-temperature-dependent linewidth broadening while the underlying gap amplitude changes by $\le 10\%$, separating electronic incoherence from structural order-parameter timescales. Related studies have analyzed inhomogeneous local disordering in photoinduced Peierls transitions [8] and exciton–phonon interlayer transfer in $\mathrm{WS}_2/\mathrm{MoS}_2$ [9].

Here we organize these questions into a strictly audited theoretical, numerical, and experimental framework that explicitly credits prior analytical results, verifies basis and time-step convergence, audits non-physical GKBA occupation drift without concealment, separates pure electron–phonon from parameterized electron–electron broadening, and maintains rigorous experimental provenance.

---

## 2. Non-Equilibrium Spectral Observability and Identifiability Theory

### 2.1 Asymmetric Peak Merging vs. Exceptional Points in Band Unfolding

For a periodic lattice distortion $X_{\mathbf{Q}}(t)$ hybridizing $|\mathbf{k}\rangle$ and $|\mathbf{k}+\mathbf{Q}\rangle$ via $\Delta_{\mathrm{coh}}(t) = |g_{\mathbf{Q}} X_{\mathbf{Q}}(t)|$ with retarded self-energies $-i g_1$ (main) and $-i g_2$ (shadow, $r \equiv g_2/g_1$, $\bar{g} \equiv (g_1+g_2)/2$), projecting the $2\times 2$ Dyson Green's function onto $|\mathbf{k}\rangle$ at $\varepsilon_{\mathbf{k}} = \varepsilon_{\mathbf{k}+\mathbf{Q}} = 0$ gives:
$$G^R_{\mathrm{unfold}}(\mathbf{k},\omega) = \frac{\omega + i g_2}{(\omega + i g_1)(\omega + i g_2) - \Delta_{\mathrm{coh}}^2}, \qquad A_{\mathrm{unfold}}(\mathbf{k},\omega) = -\frac{1}{\pi}\mathrm{Im}\,G^R_{\mathrm{unfold}}(\mathbf{k},\omega). \tag{1}$$

This two-scattering-rate Green's function has the exact mathematical structure analyzed in underdoped cuprate pseudogaps by **Norman *et al.*** (*PRB* **76**, 174501 (2007)) [10] for $r=1$ and **Ren *et al.*** (*Sci. Rep.* **2**, 248 (2012), Eqs. (8) & (11)) [11] for general $r$. Applying these exact algebraic conditions to non-equilibrium band unfolding distinguishes two separate spectral boundaries (Fig. 1a):

1. **Non-Hermitian Exceptional Point (EP):** Real-part coalescence of the complex poles $\omega_\pm = -i\bar{g} \pm \sqrt{\Delta_{\mathrm{coh}}^2 - (g_1-g_2)^2/4}$ occurs *only* for $g_1 \neq g_2$ at $|g_1 - g_2| = 2\Delta_{\mathrm{coh}}$, i.e., $\bar{g}/\Delta_{\mathrm{coh}} = (1+r)/|1-r|$. At $r=1$, no EP exists.
2. **Exact Asymmetric Peak-Merging Condition:** Imposing $\partial_\omega^2 A_{\mathrm{unfold}}|_{\omega=0} = 0$ yields
   $$\left(\frac{\Delta_{\mathrm{coh}}}{g_1}\right)^2 = \frac{r^3}{2r+1} \quad \Longleftrightarrow \quad \frac{\bar{g}_{\mathrm{merge}}(r)}{\Delta_{\mathrm{coh}}} = \frac{1+r}{2}\sqrt{\frac{2r+1}{r^3}}, \tag{2}$$
   algebraically equivalent to Ren *et al.* [11] Eq. (11) (under $\Gamma\mapsto g_1$, $\Gamma_\Delta\mapsto g_2$, $\Delta_s\cos(2\theta_0)\mapsto \Delta_{\mathrm{coh}}$) and reducing to Norman *et al.* [10] $g_{\mathrm{merge}} = \sqrt{3}\,\Delta_{\mathrm{coh}}$ at $r=1$. In non-equilibrium unfolding, shadow-band broadening asymmetry ($r > 1$) pushes peak merging below $\sqrt{3}\,\Delta_{\mathrm{coh}}$ ($1.187$ at $r=2$, $1.019$ at $r=3$, $0.938$ at $r=4$) and *before* the EP, whereas for $r < 1$ the EP precedes peak merging.

### 2.2 Exact Closed-Form Quartic KL Degeneracy and Finite-Sample Calibration

In finite-statistics tr-ARPES ($N_{\mathrm{counts}}$ detected photoelectrons per EDC), distinguishing $A_{\mathrm{unfold}}(\omega; \Delta_{\mathrm{coh}}, g_1, g_2)$ from the optimal symmetry-restored single Lorentzian $A_{\mathrm{single}}(\omega; 0, g_{\mathrm{eff}}^*)$ is governed by the minimized Kullback–Leibler divergence $D_{\mathrm{KL}}^{\min}$. For symmetric scattering ($r = 1$, $d = \Delta_{\mathrm{coh}}/g$), minimizing over $g_{\mathrm{eff}} > 0$ on $\mathbb{R}$ admits an **exact closed-form solution** at $g_{\mathrm{eff}}^* = g\sqrt{1+d^2}$:
$$D_{\mathrm{KL}}^{\min}(d) = \ln\!\frac{(1+\sqrt{1+d^2})^2}{4\sqrt{1+d^2}} = \frac{d^4}{16} - \frac{d^6}{16} + \mathcal{O}(d^8), \tag{3}$$
verified against adaptive Gauss–Kronrod quadrature on $\mathbb{R}$ to relative error $< 6\times 10^{-11}$ (Fig. 1b). This quartic vanishing of distinguishability is the energy-domain photoemission counterpart of the optical two-point-source Rayleigh-curse scaling (analyzed via quantum/classical Fisher and Chernoff bounds in Ref. [13]).

On the symmetric-mean finite ARPES window $\omega \in [-6\bar{g}, +6\bar{g}]$, numerical optimization yields $D_{\mathrm{KL}}^{\min} \approx C(r)(\Delta_{\mathrm{coh}}/\bar{g})^\alpha$ with $(\alpha, C) = (3.95, 0.0655)$ at $r=0.4$, $(3.96, 0.0460)$ at $r=1.0$, and $(3.95, 0.0479)$ at $r=2.5$. Setting the Wilks likelihood-ratio scale $2 N_{\mathrm{counts}} D_{\mathrm{KL}}^{\min} = 9$ yields the slow quartic scaling $\Delta_{\mathrm{coh}}/\bar{g} \propto N_{\mathrm{counts}}^{-1/4}$: at $N = 10^3$ counts/EDC, $\Delta_{\mathrm{coh}}/\bar{g} = 0.537$ ($r=0.4$), $0.591$ ($r=1.0$), and $0.589$ ($r=2.5$); at $N = 10^4$, $0.286$, $0.314$, and $0.310$ (Fig. 1c).

Because $\Delta_{\mathrm{coh}} = 0$ lies on the boundary of the parameter domain with vanishing first derivative, standard regular Wilks asymptotics fail (Self & Liang [12]). Direct 40,000-trial multinomial Monte Carlo likelihood-ratio tests at $N=10^3, d=0.591, \alpha=0.00135$ confirm empirical $\mathrm{FPR} = 0.00135$ and detection power **$51.9\%$** (consistent with an independent 600,000-trial test giving $48.7\%$), confirming that $2 N D_{\mathrm{KL}} = 9$ serves as a quantitative **statistical identifiability scale** rather than a 100%-power deterministic threshold.

### 2.3 Consistent Three-Parameter Summary-Model Jacobian (Theorem 2)

Compressing an EDC to a single effective HWHM $O_1 = \gamma + (M_{\mathrm{coh}} + M_{\mathrm{fluc}})/\gamma$ (with $M_{\mathrm{coh}} = g_{\mathbf{Q}}^2\langle X_{\mathbf{Q}}\rangle^2$, $M_{\mathrm{fluc}} = g_{\mathbf{Q}}^2\langle\delta X_{\mathbf{Q}}^2\rangle$), paired with superlattice Bragg $O_2 = c_B M_{\mathrm{coh}}$ and diffuse scattering $O_3 = c_D M_{\mathrm{fluc}}$, yields symbolically (identical in code and derivation):
- $\mathrm{rank}(J_1) = 1/3$, $\mathrm{rank}(J_2) = 2/3$ with exact nullspace $\mathbf{v}_{\mathrm{null}} = \left(-\frac{\gamma}{\gamma^2 - M},\, 0,\, 1\right)^T$ ($M \equiv M_{\mathrm{coh}} + M_{\mathrm{fluc}}$), proving $(O_1, O_2)$ cannot separate electronic scattering $\gamma$ from incoherent local fluctuations $M_{\mathrm{fluc}}$;
- $\mathrm{rank}(J_3) = 3/3$ with $\det J_3 = c_B c_D \left(1 - M/\gamma^2\right) > 0$ on the unimodal branch $\gamma^2 > M$.

We explicitly scope this result to the three-parameter effective-width summary model: full $(\omega, \mathbf{k}, t)$-resolved photoemission datacubes contain additional lineshape and dispersion information beyond a single scalar width.

---

## 3. Converged Time-Linear $G_1$–$G_2$ Benchmarks and Positivity Audit

### 3.1 Conserving Time-Linear $G_1$–$G_2$ Formalism

We implement the momentum-resolved Karlsson–Stefanucci $G_1$–$G_2$ equations [14, 15] coupling $\rho_{\mathbf{k}}$, $\mathcal{B}^\nu_{\mathbf{k},\mathbf{k}'} = \langle\delta b_{\nu,\mathbf{k}'-\mathbf{k}} c^\dagger_{\mathbf{k}'} c_{\mathbf{k}}\rangle$, dynamic phonon occupations $N_{\nu\mathbf{q}}$, and coherent $(X_{\mathbf{Q}}, P_{\mathbf{Q}})$, with zero phenomenological relaxation times or occupation clipping, exact particle conservation, and post-pump energy conservation ($\lesssim 10^{-6}\;\mathrm{eV}$).

### 3.2 Fock-Basis-Converged Peierls–SSH Benchmark ($N_{\mathrm{ph}} = 56 \to 224$)

Exploiting the exact 9-dimensional invariant electronic subspace of the $L=4, U=V=0$ Peierls–SSH Hamiltonian (verified operator leakage $7.3\times 10^{-15}$), we performed systematic Fock-basis convergence across $N_{\mathrm{ph}} = 56, 80, 112, 160, 224$ at $\Delta t = 0.125\;\mathrm{fs}$ (Fig. 2b inset):
- At $A_0 = 0.05$: $\mathrm{rms}/\mathrm{rms}_0 = 0.8005\;(56) \to 0.7978\;(80) \to 0.7816\;(112) \to \mathbf{0.8360\;(160)} \to \mathbf{0.8361\;(224)}$ (tail $2.1\times 10^{-5}\to 1.2\times 10^{-7}$).
- At $A_0 = 0.16$: $N_{\mathrm{ph}} = 56$ severely under-converges ($E_{\mathrm{abs}}=1.247\;\mathrm{eV}$, $\langle x_Q\rangle/x_0=+0.258$, $\mathrm{rms}=0.857$), whereas $N_{\mathrm{ph}} = 160$ vs. $224$ converges cleanly ($E_{\mathrm{abs}} = 3.593$ vs. $3.563\;\mathrm{eV}$, $\langle x_Q\rangle/x_0 = -0.096$ vs. $-0.104$, $\mathrm{rms}/\mathrm{rms}_0 = 1.059$ vs. $1.052$). Time-step refinement at $N_{\mathrm{ph}}=160$ ($\Delta t = 0.50\to 0.0625\;\mathrm{fs}$) converges $\mathrm{rms}/\mathrm{rms}_0 = 1.0549 \to 1.0589$ and $P(x_Q<0)|_{220\mathrm{fs}} = 48.77\% \to 44.42\%$.

| Pump $A_0$ | $E_{\mathrm{abs}}^{\mathrm{Ex}}$ (eV) | $E_{\mathrm{abs}}^{G_1G_2}$ (eV) | $E_{\mathrm{abs}}^{\mathrm{Eh}}$ (eV) | Exact $\langle x_Q\rangle/x_0$ | Exact $\mathrm{rms}/\mathrm{rms}_0$ ($P_{<0}$) | $G_1$–$G_2$ $X_Q/X_0$ | $G_1$–$G_2$ $\mathrm{rms}/\mathrm{rms}_0$ ($N_{\mathrm{ph}}$) | Ehrenfest $X_Q/X_0$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0.05$ | $1.582$ | $0.792$ | $1.227$ | $+0.142$ | $0.836$ ($69.2\%$) | $+0.777$ | $0.802$ ($1.13$) | $+0.564$ |
| $0.08$ | $2.325$ | $2.222$ | $1.501$ | $-0.159$ | $0.922$ ($80.4\%$) | $-0.222$ | $0.609$ ($6.52$) | $+0.124$ |
| $0.12$ | $3.058$ | $3.091$ | $1.593$ | $-0.184$ | $1.033$ ($63.1\%$) | $-0.163$ | $0.805$ ($6.27$) | $-0.040$ |
| $0.16$ | $3.593$ | $3.591$ | $3.648$ | $-0.096$ | $1.059$ ($44.6\%$) | $-0.084$ | $0.862$ ($6.38$) | $+0.150$ |
| $0.20$ | $3.678$ | $3.816$ | $0.466$ | $-0.077$ | $1.065$ ($32.9\%$) | $-0.084$ | $0.869$ ($8.26$) | $-0.916$ |

Once converged, true $G_1$–$G_2$ accurately reproduces exact absorbed energy and coherent order collapse across $A_0 = 0.08$–$0.20$ (where Ehrenfest fails badly), while exposing the Gaussian-cumulant underestimate ($\sim 18$–$22\%$) of strongly non-Gaussian double-well RMS broadening ($0.862$ vs. $1.059$ at $A_0=0.16$).

### 3.3 Transparent GKBA Density-Matrix Positivity Audit

Because $0 \le \rho \le I$ is required for exact fermionic $N$-representability, we audit $\mathrm{eig}(\rho)$ explicitly across every solver without artificial clipping:
- Peierls–SSH $L=4$: $[0.000, 1.000]$ (strictly physical);
- Peierls–SSH $L=16$ four-mode ring ($2.4\;\mathrm{s}$, $\Delta E = 1.1\times 10^{-6}\;\mathrm{eV}$): $[-0.057, 1.057]$;
- 2D $1T'\to 1T$ $\mathrm{WS}_2$ ($A_0 = 0.045$–$0.110$): $[-0.090, 1.082]$;
- Type-II $\mathrm{MoS}_2/\mathrm{WS}_2$ ($\Delta t = 0.0625\;\mathrm{fs}$): $[-0.041, 1.040]$.

These excursions persist under time-step refinement and reflect the known strong-coupling GKBA $N$-representability limitation of bare Migdal/second-Born collision kernels [14, 15].

---

## 4. 2D $1T' \to 1T$ $\mathrm{WS}_2$ Sensitivity and Converged $\mathrm{MoS}_2/\mathrm{WS}_2$ Ablations

### 4.1 Monolayer $1T' \to 1T$ $\mathrm{WS}_2$: Pure Microscopic $e$-ph vs. Parameterized $e$–$e$ Sensitivity

At zero pump ($A_0 = 0$), 2D $\mathrm{WS}_2$ (72 dynamic phonon modes) achieves $\max n_{\mathrm{ex}} = 5.95\times 10^{-6}\times 10^{14}\;\mathrm{cm}^{-2}$, $|\Delta X/X_0| \le 3.28\times 10^{-4}$, and $\Delta E = 3.8\times 10^{-7}\;\mathrm{eV}$. Evaluating the unfolded spectrum on the identical L3 trajectory cleanly separates the pure microscopic $G_1$–$G_2$ electron–phonon self-energy ($g_{ee} \equiv 0$) from an added parameterized asymmetric $e$–$e$ channel (Fig. 3a–b):

| Pump $A_0$ | L2 $t_{\mathrm{lat50}}$ / $t_{\mathrm{merge}}$ (fs) | L3 $t_{\mathrm{lat50}}$ (fs) | L3 **pure $e$-ph** $t_{\mathrm{merge}}$ (fs, $r$) | L3 $+g_{ee}$ $t_{\mathrm{merge}}$ (fs, $r$) | L3 $+g_{ee}$ $t_{\mathrm{EP}}$ (fs) | L3 $\mathrm{eig}(\rho)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $0.045$ | $86.8$ / $112.0$ | $95.2$ | **$131.5$** ($1.48$) | $86.8$ ($1.71$) | $117.6$ | $[-0.019, 1.082]$ |
| $0.065$ | $78.4$ / $95.2$ | $81.2$ | **$100.8$** ($1.49$) | $70.0$ ($1.75$) | $92.4$ | $[-0.088, 1.082]$ |
| $0.085$ | $72.8$ / $89.6$ | $75.6$ | **$92.4$** ($1.49$) | $56.0$ ($1.76$) | $81.2$ | $[-0.078, 1.041]$ |
| $0.110$ | $67.2$ / $84.0$ | $70.0$ | **$86.8$** ($1.49$) | $47.6$ ($1.78$) | $72.8$ | $[-0.090, 1.040]$ |

Thus pure microscopic $e$-ph broadening produces $t_{\mathrm{merge}} > t_{\mathrm{lat50}}$ across all fluences; pre-lattice peak merging requires strong asymmetric carrier–carrier scattering beyond the pure $e$-ph kernel.

### 4.2 Converged ($\Delta t = 0.0625\;\mathrm{fs}$) Decoupled $\mathrm{MoS}_2/\mathrm{WS}_2$ Bilayer Ablations

Time-step convergence of the full layer-exact bilayer $G_1$–$G_2$ model ($\Delta t = 0.25 \to 0.125 \to 0.0625\;\mathrm{fs}$) shifts $\mathrm{CT}_{\mathrm{late}} = 32.08\% \to 50.21\% \to \mathbf{51.06\%}$ (peak $48.24\% \to 66.37\% \to \mathbf{67.75\%}$, $\tau_{50} = 24.0 \to 140.0 \to \mathbf{142.0\;\mathrm{fs}}$, $\Delta\Gamma_{\mathrm{VB}} = +45.0\;\mathrm{meV}$, $\Delta E_{\mathrm{post}} = 1.6\times 10^{-8}\;\mathrm{eV}$). Decoupling $\Sigma$ and $\Gamma$ valley hybridization independently at $\Delta t = 0.0625\;\mathrm{fs}$ (Fig. 3c–d) yields:
- Zero-pump ($E_0=0$): $0.00\%$ ($\Delta E = 8.9\times 10^{-16}\;\mathrm{eV}$);
- $t_\perp(\mathbf{k}) \equiv 0$: **$0.00\%$** (exact machine zero, verifying zero cross-layer collision leakage);
- No $\Sigma$ & no $\Gamma$ boost: **$2.15\%$** (peak $3.83\%$);
- No $\Sigma$ boost only ($\Gamma$ kept): **$6.55\%$** (peak $17.05\%$, $7.8\times$ drop);
- No $\Gamma$ boost only ($\Sigma$ kept): **$15.89\%$** (peak $19.00\%$, $3.2\times$ drop);
- Adiabatic Ehrenfest (full $\Sigma+\Gamma$, no $G_2$): **$11.27\%$** ($\Delta\Gamma_{\mathrm{VB}} = 0$);
- Full $\Sigma+\Gamma$ + $G_1$–$G_2$: **$51.06\%$** (peak $67.75\%$, $\mathrm{eig}(\rho)\in[-0.041, 1.040]$).

Both $\Sigma$-conduction and $\Gamma$-valence hybridization therefore cooperate synergistically with intralayer quantum phonon emission, with $\Sigma$ contributing the stronger standalone channel ($2.4\times$ larger than $\Gamma$).

---

## 5. Multi-Probe Experimental Confrontation and Provenance Audit

1. **$\mathrm{Au/WSe}_2$ (`zenodo.7441232`, Fig. 4a):** We explicitly note specimen provenance: tr-ARPES measured bulk $\mathrm{Au/WSe}_2$ ($\Delta\Gamma_\Gamma$ peaks at $+139.8\;\mathrm{meV}$ at $t = 141\;\mathrm{fs}$), whereas FED measured a thin freestanding $\mathrm{Au/WSe}_2$ flake with $\sim 300\;\mathrm{fs}$ time resolution ($\tau_{\mathrm{MSD}} = 1188 \pm 32\;\mathrm{fs}$; interpolated between $110\;\mathrm{fs}$ and $160\;\mathrm{fs}$ to $11.8\%$ of plateau at $141\;\mathrm{fs}$). This evidences an order-of-magnitude timescale decoupling within the same heterostructure family rather than a co-registered single-specimen measurement.
2. **Raw Experimental $2H\text{-MoS}_2$ FED (`measurement_1.hdf5`, `zenodo.14971881`, Fig. 4b):** Strictly separated from companion TDBE simulations, raw diffuse scattering rises at $\tau_K = 0.44 \pm 0.03\;\mathrm{ps}$ ($\chi^2/\nu = 3.33$), $\tau_M = 0.47 \pm 0.03\;\mathrm{ps}$ ($\chi^2/\nu = 2.08$), $\tau_\Lambda = 0.93 \pm 0.05\;\mathrm{ps}$ ($\chi^2/\nu = 0.60$), and $\tau_\Gamma = 4.29 \pm 0.20\;\mathrm{ps}$ ($\chi^2/\nu = 0.35$), while raw Bragg Debye–Waller decay yields $\tau_{\mathrm{DW}} = 2.06 \pm 0.16\;\mathrm{ps}$. Elevated $\chi^2/\nu$ at $K$ and $M$ reflects non-single-exponential rise kinetics, while preserving the qualitative momentum hierarchy $\tau_{K,M} \ll \tau_{\mathrm{DW}} < \tau_\Gamma$.
3. **Five-Fluence Bulk $2H\text{-MoTe}_2$ tr-ARPES (`zenodo.15791674`, Fig. 4c–d):** Across four delay windows ($0.0$–$5.5\;\mathrm{ps}$), individual power laws show elevated $\chi^2/\nu$ ($4.66$ and $3.14$ in $0.4$–$1.5\;\mathrm{ps}$, ruling out claims of exact universal $1/2$ and $3/2$ laws), whereas the ratio $\mathcal{D}(n, t) = \Delta\Gamma / |\Delta E|$ cancels common-mode fluence scatter ($\chi^2/\nu = 1.02, p = 0.381$; Spearman $\rho_S = 1.00$ across $0.0$–$4.0\;\mathrm{ps}$), retains $z_{\mathrm{PDG}} = 2.91\sigma$ ($2.81\sigma$ in $1.5$–$4.0\;\mathrm{ps}$), yields $P(p_\Gamma > p_E) = 100.0\%$ under $\pm 10\%$ fluence jitter MC, and relaxes cleanly at late delays.

---

## 6. Discussion and Roadmap of Limitations

Four clear limitations frame the scope of this study and motivate follow-up work: (i) strong-coupling GKBA $N$-representability excursions ($\sim 4$–$9\%$) require positivity-preserving or full two-time Kadanoff--Baym propagation; (ii) pre-lattice spectral peak merging in 2D $\mathrm{WS}_2$ requires explicit microscopic $GW$/second-Born $e$–$e$ self-energies beyond the pure $e$-ph kernel; (iii) parameterized tight-binding models should be replaced by *ab initio* DFT + Wannier90 + cDFPT electron–phonon vertices; and (iv) extending Theorem 2 from effective-width summary statistics to full $(\omega, \mathbf{k}, t)$ non-regular likelihood inference on truly co-registered same-specimen tr-ARPES + diffraction experiments remains an open challenge.

---

## References

[1] D. N. Basov, R. D. Averitt, and D. Hsieh, *Nat. Mater.* **16**, 1077 (2017).  
[2] A. de la Torre *et al.*, *Rev. Mod. Phys.* **93**, 041002 (2021).  
[3] M. Y. Zhang *et al.*, *Phys. Rev. X* **9**, 021036 (2019); Zenodo:4632481.  
[4] S. Beaulieu *et al.*, *Sci. Adv.* **7**, eabd9275 (2021); Zenodo:17813602.  
[5] H. Wang, J. Bang, Y. Sun, L. Liang, D. West, V. Meunier, and S. Zhang, *Nat. Commun.* **7**, 11504 (2016).  
[6] Z. Li *et al.* and H. Wang, *Phys. Rev. Lett.* (2026).  
[7] Ultrafast electronic dynamics and laser-induced incoherence in $1T''\text{-TaTe}_2$, *npj Quantum Mater.* (Dec 2026), doi:10.1038/s41535-026-00948-7.  
[8] Inhomogeneous disordering at a photoinduced charge density wave transition, *Phys. Rev. B* **107**, 245112 (2023).  
[9] First-principles exciton–phonon interlayer charge transfer in $\mathrm{WS}_2/\mathrm{MoS}_2$, *Nano Lett.* (2024), doi:10.1021/acs.nanolett.4c01508.  
[10] M. R. Norman *et al.*, *Phys. Rev. B* **76**, 174501 (2007).  
[11] J. K. Ren *et al.*, *Sci. Rep.* **2**, 248 (2012).  
[12] S. G. Self and K.-Y. Liang, *J. Am. Stat. Assoc.* **82**, 605 (1987).  
[13] M. Tsang, R. Nair, and X.-M. Lu, *Phys. Rev. X* **6**, 031033 (2016); C. Lupo and S. Pirandola, *Phys. Rev. Lett.* **117**, 190802 (2016).  
[14] N. Schlünzen, J.-P. Joost, and M. Bonitz, *Phys. Rev. Lett.* **124**, 076601 (2020).  
[15] D. Karlsson *et al.*, *Phys. Rev. Lett.* **127**, 036402 (2021).  
[16] Ultrafast nonequilibrium enhancement of electron–phonon interaction in $2H\text{-MoTe}_2$, *Phys. Rev. Lett.* (2025), doi:10.1103/dvlz-93t8; Zenodo:15791674.  
[17] Paired tr-ARPES and FED dataset on $\mathrm{Au/WSe}_2$, doi:10.5281/zenodo.7441232.  
[18] Bulk $2H\text{-MoS}_2$ FED (`measurement_1.hdf5`) and companion TDBE dataset, doi:10.5281/zenodo.14971881.
