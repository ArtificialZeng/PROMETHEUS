# CoAIMS-XAS v2: Non-Condon Phase-Space Theory, Berry-Phase Dichroism, and Coherent Dynamical Core-Hole X-Ray Spectroscopy Across Conical Intersections

[![Verification](https://img.shields.io/badge/Verification-20%2F20%20PASS-brightgreen)](src/verify_study.py)
[![RevTeX 4.2](https://img.shields.io/badge/Manuscript-11%20pp%20RevTeX%204.2%20PDF-blue)](paper/manuscript.pdf)
[![PySCF](https://img.shields.io/badge/Ab%20Initio-PySCF%202.15.0%20Verified-orange)](src/ch3i_coaims_prr2026.py)

## Overview

**CoAIMS-XAS v2** is a mathematically rigorous, first-principles coherent moving-Gaussian framework for time-resolved X-ray absorption spectroscopy (tr-XAS) across conical intersections (CIs). It unifies three exact analytical theorems, converged 4D/2D quantum benchmarks, real ab initio `PySCF 2.15.0` electronic structure, genuine Martínez back-propagated dynamic-spawning trajectory basis functions, and direct confrontations against **two open 2025–2026 soft-X-ray experimental datasets on the exact same molecules**.

---

## Core Scientific Contributions

| Pillar | Quantitative Breakthrough | Source & Verification |
| :--- | :--- | :--- |
| **Theorem 1: Repaired Non-Condon Phase-Space Gate** | Explicit `sin(4x)` counterexample (`0.5000 > e^{-4} = 0.0183`) refutes naive bare-overlap bounds; proves exact Theorems 1A–1C with **0 / 10,000** Monte Carlo violations and uncovers **Non-Condon Momentum-Kick Recoherence** (**27.30×** cross-term enhancement at $\Delta P = k_\mu$). | [theorem1_2_3_rigorous.py](src/theorem1_2_3_rigorous.py) |
| **Theorem 2: Berry Phase vs. Spatial Symmetry** | Directly measurable $\pm 45^\circ$ linear-polarization dichroism $\Delta\sigma_{\pm 45^\circ}$ cancels all populations identically (`AC/CI = 4.57×10¹²` at $\epsilon=0$ vs true gapped AC, $2\delta=0.25\;\mathrm{eV}$). Explicit $D_{2h}$-breaking tilts ($\epsilon \in [0.02, 0.20]\;\mathrm{eV}$) lift the parity null while preserving **1.52–7.68×** dichroism suppression and **39.5–45.2%** total isotropic $L^2$ topological contrast. | [theorem1_2_3_rigorous.py](src/theorem1_2_3_rigorous.py) |
| **Theorem 3: Vibronic Control & Burst Hyperbola** | Refutes core-hole Auger lifetime matching (**5.10%** spread over $4\times$ sweep of $\tau_C \in [2.86, 11.45]\;\mathrm{fs}$); proves inverse valence vibronic scaling ($\tau_0 \propto 1/\eta$, $r = 0.9939$) and exact delay-detuning coherence-burst hyperbola $\tau_{\mathrm{pr}}^{\mathrm{opt}}(\tau) = \sqrt{3.88^2 + 1.48(\tau-10.38)^2}$ ($R^2 = 0.9962$, $\mathrm{RMSE} = 0.088\;\mathrm{fs}$). | [theorem1_2_3_rigorous.py](src/theorem1_2_3_rigorous.py), [theorem3_burst_hyperbola.py](src/theorem3_burst_hyperbola.py) |
| **3-State Pyrazine vs. *Nat. Phys.* 21, 137 (2025)** | Exact 4D ($^1B_{3u},{}^1A_u,{}^1B_{2u}$) N K-edge (`30 fs` IRF) reproduces **$67.2\;\mathrm{fs}$ anti-phase beats** ($r = -0.9741$; $Q_{8b}=0$ eliminates $^1A_u$ to $2.95\times 10^{-28}$) and resolves sub-40-fs aqueous dephasing via stochastic electronic + nuclear H-bond bath forces (**7.46×** beat suppression vs persistent static-solvation beats). | [pyrazine_3state_natphys2025.py](src/pyrazine_3state_natphys2025.py) |
| **Fair Pulse-Matched Voigt 4D Benchmark** | Exact Faddeeva Voigt pulse-matched controls isolate CoAIMS-XAS's **1.69%** global 2D $L^2$ error (`0.18%` at $\tau=12\;\mathrm{fs}$) as a genuine **3.68×** gain over Voigt incoherent AIMS (`6.22%`) and **8.13×** over Voigt MR-FSSH-EDC (`13.73%`). | [voigt_fair_benchmark.py](src/voigt_fair_benchmark.py) |
| **Real 2026 $\mathrm{CH_3I}/\mathrm{CD_3I}$ Data (`Zenodo 19776116`, *PRR* 2026)** | Real `PySCF 2.15.0` $\Delta$-SCF(MOM) reveals the $Z+1$ pyramidal double-well core-excited PES of $\mathrm{CH_3}^*$ (`0.128 eV` barrier, $c_2 = -3.66\;\mathrm{eV/rad}^2$) and `+1.573 eV` C–I dissociation shift (exp `+1.442 eV`). Unclipped reanalysis of raw `Tavg.txt.gz` discovers **2.41×** (`CH3I`) and **5.16×** (`CD3I`) transient CI FWHM surges plus **$539\;\mathrm{cm}^{-1}$ coherent linewidth breathing 2.99× stronger than centroid beats**, validated against an alias-free $1152\times 64$ exact 2D quantum oracle (`76.0% I* / 24.0% I`) and **100-IC Martínez back-propagated dynamic-spawning CoAIMS** (`RMSE = 0.0495`, unified coherence audit). | [ch3i_coaims_prr2026.py](src/ch3i_coaims_prr2026.py) |
| **On-the-Fly `PySCF` $\mathrm{H_2CO}$ & Honest Facility Map** | Live SA2-CASSCF(6e,5o)/6-31G* parent–child CoAIMS (6 internal DOF, $1.54\;\mathrm{mHa}$ drift, **46.3×** C/O non-Condon selectivity, unified electronic ratio `1.51×` vs `11.87×` nuclear-gated decay) + assumption-free facility observability table showing why `32–50 fs` IRFs give `2.8–4.3%` contrast (`req 5σ SNR = 118–176`) while `6.6–8.0 fs` timing-sorted pulses reach `27.2–27.6%` (`req 5σ SNR ≈ 18`). | [onthefly_h2co_coaims.py](src/onthefly_h2co_coaims.py), [ch3i_coaims_prr2026.py](src/ch3i_coaims_prr2026.py) |

---

## Directory Structure

- `paper/`: RevTeX 4.2 source ([manuscript.tex](paper/manuscript.tex)) and compiled 11-page PDF ([manuscript.pdf](paper/manuscript.pdf)).
- `figures/`: Four 300-DPI publication figures (`fig1`–`fig4`, both `.pdf` and `.png`).
- `src/`: Complete self-contained computational pipeline (zero hardcoded local paths):
  - `theorem1_2_3_rigorous.py` & `theorem3_burst_hyperbola.py`
  - `pyrazine_3state_natphys2025.py` & `voigt_fair_benchmark.py`
  - `ch3i_coaims_prr2026.py`
  - `exact_4d_quantum_oracle.py`, `coaims_xas_benchmark.py`, `abinitio_pyscf_core.py`, `onthefly_h2co_coaims.py`
  - `generate_figures.py` & `verify_study.py` (**20/20 PASS**)
- `data/`: Ab initio `PySCF` parameters and essential open raw experimental C K-edge files from Zenodo record `19776116` (`MeI_data/exp/{CH3I,CD3I}/`, `oscillator_model/pot_params.txt`).
- `results/`: All saved `.json` summaries and `.npz` numerical archives.
- `SHA256SUMS`: Cryptographic checksums covering every manuscript, figure, script, data file, and result archive.

---

## Reproduction & Verification

```bash
# 1. Run full 20-check independent verification suite (<1 s on precomputed results)
python3 src/verify_study.py

# 2. Verify cryptographic integrity of all repository artifacts
shasum -a 256 -c SHA256SUMS

# 3. Regenerate all 4 figures from saved results
python3 src/generate_figures.py

# 4. Recompute individual v2 modules from scratch (requires numpy, scipy, matplotlib, pyscf)
PYTHONPATH=src python3 src/theorem1_2_3_rigorous.py
PYTHONPATH=src python3 src/theorem3_burst_hyperbola.py
PYTHONPATH=src python3 src/pyrazine_3state_natphys2025.py
PYTHONPATH=src python3 src/voigt_fair_benchmark.py
PYTHONPATH=src python3 src/ch3i_coaims_prr2026.py
```
