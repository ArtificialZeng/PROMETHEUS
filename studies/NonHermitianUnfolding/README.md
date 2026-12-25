# Does adiabatic Ehrenfest band unfolding miss dissipative collapse in photoexcited 2D TMDs?

[English](README.md) · [简体中文](README.zh-CN.md) · [Physics](../../README.md) · [Full manuscript](manuscript.md) · [Verification script](src/verify_study.py) · [Reported output](reported-output.txt) · [Checksums](SHA256SUMS)

**Empirical scaling law (+5.93σ) plus exact small-cluster and effective-model quantum benchmarks.** Across 32 GB of MD5-verified open 4D XUV time- and angle-resolved photoemission (`tr-ARPES`) and femtosecond electron diffraction (`FED`) datasets spanning five 2D transition-metal dichalcogenides (`2H-MoTe₂`, `Td-MoTe₂`, `1T-TiSe₂`, `Au/WSe₂`, `2H-MoS₂`), strictly post-pump quasiparticle linewidth broadening $\Delta\Gamma = -2\,\Delta\mathrm{Im}\,\Sigma^R$ is not negligible as assumed in adiabatic Ehrenfest `rt-TDDFT` ($\Delta\Gamma \equiv 0$). In `2H-MoTe₂` ($n_{\mathrm{ex}} = 2.7\text{–}7.8\times 10^{13}\,\mathrm{cm}^{-2}$, $[0.4, 1.5]\,\mathrm{ps}$), $|\Delta E(n)| \propto n^{0.475\pm 0.068}$ ($+19.2\sigma$) while $\Delta\Gamma(n) \propto n^{1.502\pm 0.159}$ ($+11.1\sigma$), giving a ratio $\mathcal{D}(n) = \Delta\Gamma/|\Delta E| = (0.192\pm 0.058)\,n^{1.032\pm 0.174}$ ($\chi^2/\nu = 0.64$) that crosses $\mathcal{D} = 1$ at $n_c = 4.95\times 10^{13}\,\mathrm{cm}^{-2}$ ($\beta_\Gamma > \beta_E$ at $+5.93\sigma$) and persists in the ultra-late $[1.5, 4.0]\,\mathrm{ps}$ control window ($+10.2\sigma$).

## Main findings and figures

| Component | Target / Data | Key Quantitative Result |
| --- | --- | --- |
| **5-material raw `tr-ARPES` & `FED` tomography** | `2H-MoTe₂` (20 GB), `Td-MoTe₂` (233 MB), `1T-TiSe₂` (9 GB), `Au/WSe₂` (1 GB), `MoS₂` FED (501 snapshots) | `2H-MoTe₂` $\mathcal{D}(n)$ crosses 1 at $4.95\times 10^{13}\,\mathrm{cm}^{-2}$ ($+5.93\sigma$); `Td-MoTe₂` $\mathcal{D} = 6.9\text{–}36.8\times$ ($+5.4\sigma$); `Au/WSe₂` $\Delta\Gamma = +23.5\text{–}36.7\,\mathrm{meV}$ ($+12.5\sigma$); `1T-TiSe₂` shadow band $-4.01\%$ ($-3.4\sigma$); `MoS₂` FED $10\text{–}14\times$ nonthermal mode spikes and $10.5\times$ early unscreened error. |
| **Exact Krylov vs. Ehrenfest Peierls-SSH** | Identical Hamiltonian ($L=4$, $U=V=0$, $N_{\mathrm{ph}}=56$, $\Delta H = 3.55\times 10^{-15}\,\mathrm{eV}$) | At resonant $A_0 = 0.05$, exact quantum dynamics pushes $55.4\%$ of the nuclear wavepacket to $x_Q < 0$ ($\langle x_Q\rangle/x_0 = +0.303$ vs. local dimer $\mathrm{rms} = 0.810$, ratio $2.68\times$); Ehrenfest stays classically trapped at $+0.563$ ($0\%$ in $x_Q < 0$). |
| **2D $1T' \to 1T$ $\text{WS}_2$ 3-level `TD-G₁-G₂`** | Effective 4-band 2D model ($288$ $k$-points, $\mathrm{tr\_err} < 10^{-14}$) | Non-Hermitian self-energy unfolding ($\mathcal{R}_{\mathrm{NH}} = \Gamma_{\mathrm{neq}}/2\Delta_{\mathrm{coh}} \gtrsim 1$) reverses causal order from Ehrenfest $\tau_{\mathrm{el}} > \tau_{\mathrm{lat}}$ ($+16\text{ to }+40\,\mathrm{fs}$) to $\tau_{\mathrm{el}} < \tau_{\mathrm{lat}}$ ($-16\text{ to }-32\,\mathrm{fs}$), and eliminates Ehrenfest's false stalling at $\hbar\omega_p = 2.30\,\mathrm{eV}$. |
| **Type-II $\text{MoS}_2/\text{WS}_2$ bilayer `TD-G₁-G₂`** | Effective 4-band bilayer with $K/\Sigma$ valley hopping ($\mathrm{tr\_err} < 10^{-13}$) | At moderate pump ($E_0 = 0.12$), collective-dipole Ehrenfest stalls at $1.6\%$ transfer ($\Delta\Gamma = 0$), while spontaneous phonon emission through the $\Sigma$ gateway gives $73.4\%$ transfer in $24\,\mathrm{fs}$ and $+41.8\,\mathrm{meV}$ broadening. |

- [Figure 1 — Experimental dissipative dominance & MoS₂ FED screening](figures/fig1_experimental_dissipative_dominance.png) ([PDF](figures/fig1_experimental_dissipative_dominance.pdf))
- [Figure 2 — Exact quantum Krylov vs. adiabatic Ehrenfest benchmark](figures/fig2_exact_quantum_vs_ehrenfest_peierls.png) ([PDF](figures/fig2_exact_quantum_vs_ehrenfest_peierls.pdf))
- [Figure 3 — Monolayer $1T' \to 1T$ $\text{WS}_2$ 3-level comparison & band-selective stress test](figures/fig3_ws2_1tp_to_1t_3levels.png) ([PDF](figures/fig3_ws2_1tp_to_1t_3levels.pdf))
- [Figure 4 — Type-II $\text{MoS}_2/\text{WS}_2$ transfer & universal $\mathcal{D}(n_{\mathrm{ex}})$ collapse](figures/fig4_vdw_interlayer_and_universal_collapse.png) ([PDF](figures/fig4_vdw_interlayer_and_universal_collapse.pdf))

## Public data provenance

All five open experimental archives are indexed with exact URLs and MD5 checksums in [data/manifest.json](data/manifest.json):
- `2H-MoTe₂`: [10.5281/zenodo.15791674](https://doi.org/10.5281/zenodo.15791674)
- `Td-MoTe₂`: [10.5281/zenodo.4632481](https://doi.org/10.5281/zenodo.4632481)
- `1T-TiSe₂`: [10.5281/zenodo.17813602](https://doi.org/10.5281/zenodo.17813602)
- `Au/WSe₂`: [10.5281/zenodo.7441232](https://doi.org/10.5281/zenodo.7441232)
- `2H-MoS₂` FED: [10.5281/zenodo.14971881](https://doi.org/10.5281/zenodo.14971881)

## Where it could fail (scope and limits)

1. **Effective 2D tight-binding models vs. full plane-wave `TDDFT`:** The 2D $1T' \to 1T$ $\text{WS}_2$ and $\text{MoS}_2/\text{WS}_2$ simulations use ab-initio-parameterized four-band Hamiltonians with cDFPT-calibrated EPC saturation and a three-branch quantum phonon bath, not full plane-wave `Wannier90` + `TD-G₁-G₂`. Exact quantitative thresholds for monolayer $\text{WS}_2$ therefore remain model-dependent until verified with ab-initio Wannier matrix elements.
2. **Finite-chain exact benchmark:** The exact Krylov comparison uses an $L = 4$ Peierls-SSH ring ($N_{\mathrm{ph}} = 56$) so zero approximations enter the dynamics; finite-size discrete level spacing affects absolute pulse absorption, though the wavepacket bifurcation and persistent local dimer mechanism ($|\langle\hat{x}_Q\rangle| \ll \sqrt{\langle\hat{x}_Q^2\rangle}$) is generic to double-well Peierls potentials.
3. **Experimental `tr-ARPES` extraction limits:** Lorentzian EDC fits on `2H-MoTe₂` ($K$-valley edges) suffer lower SNR than $\Gamma_v$ due to momentum-microscope acceptance edges; the $+5.93\sigma$ scaling law is therefore established strictly on the high-SNR deep $\Gamma_v$ valence peak ($-0.772\,\mathrm{eV}$), supported by `Td-MoTe₂`, `Au/WSe₂`, and Fermi-immune MDC controls on `1T-TiSe₂`.

## Reproduction

```sh
# Fast verification (~5 s): checks exact operator identity, conservation laws,
# recomputes power-law regressions & controls from data/*.json, and rebuilds all 4 figures.
python3 src/verify_study.py

# Optional full raw-data re-download (~2.4 GB compressed / ~32 GB unpacked from Zenodo):
python3 src/download_zenodo_data.py
```

Analysis and code verification were performed locally on Apple M3 Max (Python 3.13.5, NumPy 2.4.2, SciPy 1.15.3, h5py 3.12.1, Matplotlib 3.10.0) with all file digests recorded in [SHA256SUMS](SHA256SUMS).
