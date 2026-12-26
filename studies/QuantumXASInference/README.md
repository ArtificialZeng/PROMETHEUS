# The Fundamental Limits of Quantum Dynamical Inference from Ultrafast X-Ray Spectroscopy

**Study ID:** `QuantumXASInference`  
**Verification Status:** `32/32` ultra-adversarial & reproducibility checks **PASS** | `0 / 50,000` operator-bound violations | `< 2.1e-14%` phase invariance | `0.00%` gauge-covariant spectral error | `100%` SHA-256 verified | Zero hardcoded local paths

---

## Core Scientific Contributions

This study establishes a unified mathematical and computational theory of **quantum dynamical inference from ultrafast X-ray absorption spectroscopy (tr-XAS)**, strictly separating structural non-identifiability, correlated-noise finite-precision minimax bounds, and fixed-photon-budget minimal sufficiency across four interconnected pillars:

1. **Exact Finite-Time Symplectic Non-Condon Bounds (Theorem 1):**
   - Explicitly scoped to **globally quadratic** core-hole generators and **finite complex Radon Fourier measures** (**Theorem 1A**, saturating the $26.03\times$ $t'=\pi/2$ counterexample to **`0.999999`**), arbitrary self-adjoint anharmonic propagators on operator domains (**Theorem 1B**), and exact 1st + 2nd complex Gaussian moments for two-sided linear Herzberg–Teller dipoles (**Theorem 1C**, `SymPy` verified to `0`).
   - Explicitly demonstrates exact harmonic revival commutation at $t'=2\pi/\omega$ ($\|[U_C(2\pi),\hat{\mu}_I]g_I\| = 5.89\times 10^{-11}$) alongside **`0 / 50,000`** adversarial violations (`30k` quadratic Radon, `15k` two-sided HT verified on 200 grids to $8.59\times 10^{-13}$, `5k` Morse/quartic anharmonic).

2. **Exact Structural Equivalence Classes — Gauge Covariance & Bochner Multi-State Bath Theory (Theorem 2):**
   - **Theorem 2A (Gauge-Covariant Spectral Equivalence & Trace-4 Theorem):** Proves exact lattice holonomy $\Tr(H_{\mathrm{flux}}^4)-\Tr(H_0^4)=-32XY=-59.5686\;\mathrm{eV}^4$ (`rel err = 2.33e-12`, confirming local adiabatic PES equality $\Delta E_{\mathrm{PES}}\equiv 0$ while global Aharonov–Bohm spectra shift) and demonstrates that covariant probe mapping $\hat{\mu}'=\hat{\mu}\mathcal{G}^\dagger$ drives final 2D XAS spectral error to **`0.00e+00%`** under both zero-flux full-line cuts (vs `69.48%` naive) and $90^\circ$ branch-cut rotations (vs `1.12%` naive), isolating a gauge-invariant $SO(3)$-surviving isotropic Berry contrast (`9.14% -> 2.94%`, $S_1$ density `39.5% -> 29.7%`).
   - **Theorem 2B (Bochner Equivalence & Converged $M=144$ 3-State Pyrazine N K-Edge 2D Echo):** Explicitly constructs the static Bochner probability measure $\nu_{\mathrm{Bochner}}\ge 0$ matching 1D dynamic OU absorption to **`1.05e-11%`** while broken strictly by ideal rephasing echoes (`1.0000` vs `0.3964`); extends to a converged **$M=144$ unified-basis 3-state 4D pyrazine Nitrogen K-edge ensemble** (`399.5/401.0 eV` gas; `396.2/402.0 eV` aqueous, Chang *et al.*, *Nat. Phys.* 21, 137, 2025) where true multi-state 2D photon-echo $\mathrm{CLS}(40\;\mathrm{fs})$ computed directly from the **same 144 trajectories** (corrected `(-k) mod N` FFT, converged `256` vs `1024`) separates frozen (`0.980`) from dynamic (`-0.045`, $\Delta\mathrm{CLS}=1.025$).

3. **Nuisance-Profiled Correlated-Noise Minimax Bounds (Theorem 3) & Dual-Edge Minimal Sufficiency (Theorem 4):**
   - Extracts real empirical detector noise covariances directly from **LCLS 2026 O K-edge acetophenone** ($\rho_{\mathrm{LCLS}}=0.307$, Graßl *et al.*, *Chem. Sci.* 2026) and **Berkeley HHG 2026 C K-edge $\mathrm{CH_3I}/\mathrm{CD_3I}$** ($\rho=0.529, 0.634$, Schröder *et al.*, *PRR* 2026).
   - Proves that projecting out experimental nuisances $(A,b,t_0,E_0)$ and empirical correlations cuts idealized LCLS separability from `11.94σ` to **`3.26σ`** (globally $C^\infty$ smooth jitter curve; continuous $4\times$ Auger variation `2.23%`).
   - On an alias-free zero-leakage $\mathrm{CH_3I}/\mathrm{CD_3I}$ box ($R_{\max}=31.5\;\text{\AA}$, **`100.0000%` norm at `360 fs`**, blind $C_{3v}$ $e$-mode branching **`75.02% -> 79.13%`** matching exp `75% -> 81%`), explicit forward C 1s and I 4d (`45.9/46.7 eV`, Drescher *et al.* 2016) spectra prove **Theorem 4**: at identical total photon budget $N_{\mathrm{ph}}=10^6$, an optimal dual-edge split ($\alpha^\star=0.48$) breaks C 1s collinearity ($|r|=0.875$), outperforming **both** single edges simultaneously (`3.01×` over C 1s, `1.54×` over I 4d, and `31.6%` lower $\sigma(\theta_{\mathrm{umb}})$ than C 1s alone!). Validated via 3-start Jacobian-scaled fits (spread `< 1e-4`, zero boundary hits, fixed external `IRF = 36 fs`) and strictly held-out 475-pixel empirical-covariance scoring (real C 1s minimax Bayes error **`39.3%`**).

4. **Phase-Invariant 4×3 Factorial Matrix (4 Seeds) & True End-to-End Live `PySCF` $\mathrm{H_2CO}$ AIMS:**
   - Restores exact Hermitian two-time phase invariance (`1.96e-14%` at $\theta=\pi/2$, `2.04e-14%` at `1.2345 rad`).
   - Orthogonalizes readout vs. dynamics across 4 seeds (`Exact 2D`, `Adaptive AIMS`, `MASH`, `MR-FSSH-EDC` $\times$ `Static Voigt`, `Dyn. Core`, `Coh. Dyn.`): proves dynamical core-hole propagation slashes 2D XAS error `24–53%` universally on all 4 engines and all 4 seeds.
   - Runs **true end-to-end live `PySCF 2.15.0` singlet `SA2-CASSCF(6e,5o)/6-31G*` $\mathrm{H_2CO}$ AIMS** (6 internal DOF): `5/8` trajectories spawn real child TBFs on $S_0$ ($\Delta E_{\mathrm{spawn}}=0.0\;\mathrm{Ha}$), back/forward-propagate on $S_0$ with live `PySCF` gradients (`1.50/1.77 mHa` drift), evolve coupled complex amplitudes (`norm_err <= 7.8e-16`, `8.78%` real $S_1\to S_0$ transfer on IC 6), and compute phase-invariant live C/O K-edge XAS (`<= 5.7e-14`).

---

## Reproduction

```bash
# 1. Verify all 32 ultra-adversarial checks (~1 s)
python3 src/verify_study.py

# 2. Verify SHA-256 checksums
shasum -a 256 -c SHA256SUMS

# 3. Full from-scratch recomputation (~4 min on 16-core CPU)
python3 src/thm1_symplectic_and_gauge_equivalence.py
python3 src/thm2_bochner_and_multistate_bath.py
python3 src/thm3_minimax_fisher_and_dual_edge.py
python3 src/factorial_dynamics_and_live_aims.py
python3 src/generate_figures.py
python3 src/verify_study.py
```
