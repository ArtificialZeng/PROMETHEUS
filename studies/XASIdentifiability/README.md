# Fundamental Quantum Identifiability Limits, Symplectic Non-Condon Bounds, and Minimal Witness Protocols in Ultrafast X-Ray Absorption Spectroscopy

**Study ID:** `XASIdentifiability`  
**Verification Status:** `24/24` adversarial & reproducibility checks **PASS** | `0 / 50,000` operator-bound violations | `100%` SHA-256 verified | Zero hardcoded local paths

---

## Scientific Overview

Time-resolved X-ray absorption spectroscopy (tr-XAS) at XFEL and HHG facilities provides atomic-site-specific sensitivity to photochemical dynamics, yet linear 1D tr-XAS suffers from severe inverse-problem degeneracies. This study establishes a unified mathematical and computational theory of **quantum identifiability in ultrafast tr-XAS**, proving exact finite-time non-commuting operator bounds, three spectroscopic No-Go theorems, and their quantitatively validated minimal experimental witness protocols:

1. **Exact Finite-Time Symplectic Non-Condon Bounds (Theorem 1A & 1B):**
   - Demonstrates that equal-time/commuting nuclear-overlap bounds fail by **$26.03\times$** at quarter-period core-hole propagation ($t'=\pi/2$) because $[U_C(t'), \hat{\mu}_I(\mathbf{R})] \neq 0$.
   - Proves the exact finite-time symplectic Fourier bound **Theorem 1A** (saturating the quarter-period counterexample to **$0.999999$**) and universal anharmonic Hilbert bound **Theorem 1B**, verified with **`0 / 50,000`** violations across quadratic symplectic (`30,000`), finite-time Herzberg–Teller (`15,000`, grid error $1.70\times 10^{-12}$), and anharmonic Morse/quartic split-operator (`5,000`) propagators.
   - Proves explicitly that symplectic core-hole recoherence is **probe-operator overlap amplification**, not recovery of reduced valence electronic purity.

2. **Exact $SO(3)$ Dichroism No-Go (No-Go 2B) & Isospectral Mead–Truhlar Berry-Phase Witness (Theorem 2):**
   - Symbolically proves in `SymPy` that isotropic 4th-order $SO(3)$ averaging kills molecular-frame $\pm 45^\circ$ linear dichroism identically ($\sigma_{+45^\circ}-\sigma_{-45^\circ}\equiv 0$; $R_\parallel=+2/5, R_\perp=-1/5$), and shows that even when aligned, shared-state $2\to 2$ non-Condon interference contaminates dichroism by **$67.8\%\text{–}139.9\%$**.
   - Introduces **exact isospectral Mead–Truhlar $\mathbb{Z}_2$ Peierls lattice gauge switching** ($\gamma_B=\pi \leftrightarrow 0$ at strictly identical adiabatic PESs, $\Delta E_{\mathrm{PES}}\equiv 0.0\;\mathrm{eV}$), verified by zero-flux pure-gauge invariance (`0.00e+00` error) and $90^\circ$ branch-cut rotation invariance (`0.06%` vs `41.52%` Berry density signal, **$700\times$** separation).
   - Demonstrates an **isotropic, $SO(3)$-surviving Berry-phase tr-XAS witness** with **`20.03% -> 6.01%`** 2D $L^2$ contrast across symmetry-breaking biases $\varepsilon=0\text{–}0.20\;\mathrm{eV}$.

3. **Bath Dephasing No-Go (No-Go 2A) & Strictly $C^\infty$-Continuous Cramér–Rao Fisher Theory (Theorem 3):**
   - In 3-state 4D pyrazine (`M=36` ensemble), frozen static disorder suppresses 1D C K-edge beats by **`12.48×`** versus **`8.18×`** for a dynamic Ornstein–Uhlenbeck bath (and gas-phase `68.8 fs` beats persist at `69.2 fs` even without coherent readout), proving **No-Go 2A**.
   - Proves that **2D soft-X-ray photon-echo Center-Line Slope at $T=40\;\mathrm{fs}$** separates dynamic OU (`0.0830`) from frozen static disorder (`0.9674`) by **`11.66×`**.
   - Establishes a strictly $C^\infty$-continuous 4D Gram-matrix Fisher theory (continuity jump `3.99e-7` at `11.5 fs`; `0.00%` spread across $4\times$ Auger lifetime sweep; extended `6–22 fs` delay scan) showing **`2.56–5.69×`** 2D $(\omega,\tau)$ matched-filter Cramér–Rao multiplex gain across LCLS, Berkeley HHG, ETH HHG, and SXFEL (exact `212.7 fs` FWHM for `90.3 fs` RMS jitter).

4. **Zero-Leakage Blind Isotope Validation (`CH3I -> CD3I`) on Real Zenodo 19776116 Data & No-Go 2C:**
   - Real `PySCF 2.15.0` $\Delta$-SCF(MOM) core-hole parameterization (`0.1275 eV` $\mathrm{CH_3}^*$ $Z+1$ barrier, `-1.573 eV` C–I stretch shift) embedded in a true 2D CI wavepacket grid (`|dP| = 1.85e-4` convergence).
   - On 1,000-pixel 2D maps, dissociation beats static M0 on `CH3I` by $\Delta\chi^2=+26.8$, and dynamical core-hole propagation beats static vertical Voigt on 100% blind `CD3I` by $\Delta\chi^2=+6.1\text{–}6.2$, while true CI (`M4`) vs. adiabatic control (`M2`, $V_{12}=0$) differs by only **`0.60%`** 2D $L^2$ at `36 fs` (`0.26σ` at `SNR=7.5`, requiring `SNR=142.6` for `5σ`), verifying **No-Go 2C** and establishing **simultaneous dual-edge C 1s + I 4d probing** as the minimal witness.

5. **True Adaptive-Threshold CoAIMS-XAS vs. Same-TBF Inc. AIMS, MASH, MR-FSSH & Parallel On-the-Fly `PySCF` $\mathrm{H_2CO}$:**
   - Genuine adaptive-threshold Martínez AIMS achieves **`0/160`** false spawns at $V_{12}=0$ and **`8.88e-16 eV`** spawn energy conservation (`158/160` spawned).
   - **5-Method Apples-to-Apples Competition**: MASH leads in population RMSE (`0.0390`), whereas **CoAIMS-XAS ranks #1 in 2D tr-XAS error both globally (`7.68%`) and inside the active CI window (`8.96%`)**, beating Standard Inc. AIMS on the **exact same TBFs** (`10.63% / 13.98%`), Exact-2D-Static-Voigt (`11.13% / 14.55%`), MR-FSSH-EDC (`12.23% / 16.00%`), and MASH (`12.24% / 16.08%`).
   - Parallel **8-IC live on-the-fly `PySCF` singlet `SA2-CASSCF(6e,5o)/6-31G*` $\mathrm{H_2CO}$** ensemble (`6` internal DOF): selective NAC spawning on `5/8` trajectories (`min_gap = 0.067 eV`, median energy drift `1.50 mHa`).

---

## Repository Structure

```text
XASIdentifiability/
├── README.md                                  # English overview & reproduction guide
├── README.zh-CN.md                            # Chinese overview & reproduction guide
├── SHA256SUMS                                 # Complete cryptographic manifest
├── paper/
│   ├── manuscript.tex                         # Physical Review X (RevTeX 4.2) source
│   └── manuscript.pdf                         # Compiled publication manuscript
├── figures/
│   ├── fig1_symplectic_and_berry_gauge.{pdf,png}
│   ├── fig2_bath_nogo_and_continuous_fisher.{pdf,png}
│   ├── fig3_blind_isotope_and_nogo2c.{pdf,png}
│   └── fig4_adaptive_aims_and_pyscf_ensemble.{pdf,png}
├── src/                                       # All 7 standalone Python scripts (zero missing files)
│   ├── thm1_symplectic_bounds.py              # SymPy proofs + 50,000 adversarial tests
│   ├── thm2_berry_gauge_and_so3.py            # SymPy SO(3) + exact isospectral Mead-Truhlar gauge
│   ├── thm3_bath_nogo_and_fisher.py           # 4D pyrazine bath No-Go 2A + 2D CLS + C^inf Fisher
│   ├── blind_isotope_ch3i_cd3i.py             # PySCF MOM + blind CH3I->CD3I 2D + No-Go 2C
│   ├── adaptive_aims_vs_mash_fssh.py          # Adaptive AIMS vs MASH/FSSH + 8-IC PySCF H2CO
│   ├── generate_figures.py                    # Regenerates all 4 figures (PDF + 300-DPI PNG)
│   └── verify_study.py                        # 24-check automated adversarial verification suite
├── results/                                   # Verified JSON summaries & NPZ numerical arrays
└── data/
    ├── abinitio/                              # PySCF reference parameters
    └── zenodo_ch3i_2026/                      # Open Zenodo 19776116 CH3I/CD3I experimental slices
```

## Complete Reproduction

```bash
# 1. Verify all 24 adversarial checks against cached results (~1 s)
python3 src/verify_study.py

# 2. Verify SHA-256 cryptographic checksums
shasum -a 256 -c SHA256SUMS

# 3. Full from-scratch recomputation (PySCF 2.15 + SymPy + SciPy + NumPy + Matplotlib, ~10 min on 16-core CPU)
python3 src/thm1_symplectic_bounds.py
python3 src/thm2_berry_gauge_and_so3.py
python3 src/thm3_bath_nogo_and_fisher.py
python3 src/blind_isotope_ch3i_cd3i.py
python3 src/adaptive_aims_vs_mash_fssh.py
python3 src/generate_figures.py
python3 src/verify_study.py
```
