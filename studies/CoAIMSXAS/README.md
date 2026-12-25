# CoAIMS-XAS: Coherent *Ab Initio* Multiple Spawning for Time-Resolved Core-Level X-Ray Absorption Spectroscopy

**Paper**: *Coherent Ab Initio Multiple Spawning for Time-Resolved Core-Level X-Ray Absorption Spectroscopy: Nuclear-Overlap-Gated Coherence, Topological Berry-Phase Parity Duality, and Dynamical Core-Hole Lineshapes Across Conical Intersections* ([paper/manuscript.pdf](paper/manuscript.pdf))

## Overview

Time-resolved core-level X-ray absorption spectroscopy (tr-XAS / TR-NEXAFS) at X-ray free-electron lasers (XFELs) and attosecond high-harmonic (HHG) beamlines probes ultrafast valence dynamics across conical intersections (CIs) with atomic-site selectivity. Conventional simulation workflows—multi-reference fewest-switches surface hopping (MR-FSSH-XAS) and incoherent *ab initio* multiple spawning (AIMS-XAS)—compute spectra as incoherent population-weighted sums of static vertical transitions, omitting (i) nuclear-overlap-gated inter-surface electronic coherence, (ii) non-Condon geometric-phase interference across CI branching spaces, and (iii) nuclear wavepacket motion during the finite core-hole Auger lifetime.

**CoAIMS-XAS** unites trajectory-guided coupled frozen-Gaussian nuclear wavepackets with closed-form Heller dynamical core-hole propagation and *ab initio* `PySCF 2.15.0` CVS-RASCI / spin-purified $\Delta$SCF core-level parameterization.

## Headline Quantitative Results

| Verification Benchmark | Metric | CoAIMS-XAS / Exact Oracle | Baseline Comparison |
| :--- | :--- | :--- | :--- |
| **PySCF 2.15.0 Odd-Parity Non-Condon Law** | Pyrazine N 1s $C_0, C_1$ ($\vec\mu_{1C}\!\cdot\!\vec\mu_{2C} = \kappa_C q_{10a}$) | $\varepsilon_{\rm odd} = 1.1\times10^{-8},\;1.8\times10^{-7}$ | Exact zero ($1.6\times10^{-12}$) at $q_{10a}=0$ |
| **Exact 4D DVR Oracle** (`26×28×22×18`) | Gauge invariance & unitarity | $7.86\times10^{-18}$ / $3.91\times10^{-13}$ | $\Delta P_{\rm basis}=1.61\times10^{-3}$, $\Delta P_{\Delta t}=2.80\times10^{-4}$ |
| **Theorem 2: Berry-Phase Parity Duality** | Isotropic CI ($\gamma_{\rm B}=\pi$) vs. AC ($\gamma_{\rm B}=0$) extinction | **$1.34\times10^{13}$** (Oracle) / **$9.23\times10^{5}$** (CoAIMS) | Complementary extinction in $45^\circ$ Condon control |
| **4D Pyrazine N K-Edge 4-Way Benchmark** | Diabatic $P_2(t)$ RMSE ($0\text{--}100\;\mathrm{fs}$) | **0.00495** (`184,275` TBFs) | 0.03430 MR-FSSH-EDC (`6.9×` worse) |
| **4D Inter-Surface Coherence** | $\mathrm{Re}\,\langle\Psi_2|Q_{10a}|\Psi_1\rangle$ relative $L^2$ error | **0.996%** | 12.8% FSSH-EDC (`12.8×`) / 57.1% FSSH-Bare (`57.3×`) |
| **4D 2D tr-XAS Spectral Fidelity** (`0–96 fs`) | Full 2D $L^2$ error (Pearson $r$) | **1.69%** ($r=0.99977$; **0.18%** at $\tau=12\;\mathrm{fs}$) | 14.34% Inc. AIMS (`8.5×`) / 17.09% FSSH-EDC (`10.1×`) |
| **Theorem 3: Dynamical Core-Hole Effect** | Kinetic-energy-compensated reflection error | **14.06%** $L^2$ distortion (5.7 fs N 1s lifetime) | Analytical static-core check matches DVR to 1.54% |
| **Live 12D On-the-Fly $\mathrm{H_2CO}$ CoAIMS** | Singlet `SA2-CASSCF(6e,5o)` + dual-edge C/O 1s | **11.9×** overlap decoherence; **46×** C/O selectivity | Bare FSSH trapped at **13.5×** overcoherence |
| **July 2026 LCLS/XFEL Validation** (`Zenodo 21418163`) | Goldilocks probe window & facility SNR | **27.7%** peak contrast at $\tau_{\rm pr}^{\rm opt}=4.0\;\mathrm{fs}$ | LCLS 50 fs (**1.8σ**, submerged) vs. SXFEL 2 fs (**53.1σ**) |

## Repository Structure

```text
CoAIMSXAS/
├── paper/
│   ├── manuscript.tex                     # RevTeX 4.2 manuscript source
│   └── manuscript.pdf                     # Compiled manuscript PDF
├── src/
│   ├── abinitio_pyscf_xas.py              # PySCF 2.15.0 CVS-RASCI + spin-purified Delta-SCF extraction
│   ├── exact_4d_quantum_oracle.py         # Exact 4D Gauss-Hermite DVR oracle & core-eigenbasis propagator
│   ├── coaims_xas_benchmark.py            # Kronecker Moving-Gaussian CoAIMS-XAS + Inc. AIMS + MR-FSSH
│   ├── onthefly_h2co_coaims_xas.py        # Live 12D on-the-fly PySCF SA2-CASSCF dual-edge H2CO CoAIMS
│   ├── xfel_norrish_2026_validation.py    # July 2026 LCLS Norrish Type-I validation & observability map
│   ├── generate_figures.py                # Reproducible publication figure generator (PDF + 300-DPI PNG)
│   └── verify_study.py                    # 16-check independent verification suite
├── data/
│   ├── abinitio/pyscf_xas_parameters.json # Real PySCF 2.15.0 core-level parameters & scans
│   └── zenodo_xfel/norrish_2026/Figure_data/ # Public LCLS O K-edge TR-NEXAFS arrays (Zenodo 21418163)
├── figures/                               # Four publication figures (vector PDF + 300-DPI PNG)
├── results/                               # Saved oracle, benchmark, H2CO, and XFEL outputs (.npz/.json)
├── reported-output.txt                    # Recorded 16/16 verification output
└── SHA256SUMS                             # File integrity manifest
```

## Quick Reproduction

```bash
# 1. Verify all 16 scientific, numerical, and experimental checks from archived outputs (<2s):
python3 src/verify_study.py

# 2. Regenerate all four publication figures (PDF + 300-DPI PNG):
python3 src/generate_figures.py

# 3. Full end-to-end regeneration from scratch (requires numpy, scipy, pandas, matplotlib, pyscf>=2.15):
python3 src/abinitio_pyscf_xas.py
python3 src/exact_4d_quantum_oracle.py
python3 src/coaims_xas_benchmark.py
python3 src/onthefly_h2co_coaims_xas.py
python3 src/xfel_norrish_2026_validation.py
python3 src/generate_figures.py
python3 src/verify_study.py
```

## Public Data Attribution

Experimental acetophenone O K-edge TR-NEXAFS maps and lineouts are sourced from the openly archived July 2026 dataset by Graßl, Wolf *et al.* (*Chem. Sci.* 2026), [Zenodo Record 21418163](https://zenodo.org/records/21418163).
