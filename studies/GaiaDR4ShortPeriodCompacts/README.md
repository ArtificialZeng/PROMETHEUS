# Short-Period Dormant Compact-Object Binaries in Gaia DR4

**Cross-Spacecraft Ellipsoidal Mass Measurements and the Sub-Blaauw Eccentricity Transition Across the Chandrasekhar Boundary**

This study presents an all-sky, raw-epoch-vetted spectroscopic, astrometric, and photometric census of short-period ($P < 100\;\mathrm{d}$) main-sequence binaries hosting dark, compact companions across ESA *Gaia* Data Release 4 (`nss_two_body_orbit`, `nss_two_body_orbit_supp`, and `rvs_two_body_orbit`), jointly analyzed with NASA *TESS* continuous photometry, *Gaia* DR4 `RvsMeanSpectrum` Ca II triplet spectra, 2MASS/AllWISE broadband spectral energy distributions (SEDs), and HEASARC X-ray/radio-pulsar catalogs.

## Manuscript & Figures

- **RevTeX 4.2 Manuscript**: [paper/manuscript.pdf](paper/manuscript.pdf) ([LaTeX source](paper/manuscript.tex))
- **Figure 1**: [Cross-spacecraft phase-locked ellipsoidal & RV showcase](figures/fig1_ellipsoidal_phase_lock_showcase.pdf)
- **Figure 2**: [Keplerian $P^{-2}$ tidal scaling, `vbroad` synchronization, and Bayesian mass posteriors](figures/fig2_tidal_scaling_and_mass_posteriors.pdf)
- **Figure 3**: [Period–eccentricity sub-Blaauw transition and 3D Galactic kinematics across $M_{\rm Ch}$](figures/fig3_period_eccentricity_chandrasekhar_bridge.pdf)
- **Figure 4**: [Multi-instrument impostor exclusion (CMD, SEDs, RVS Ca II spectra, and flagship Group B RVs)](figures/fig4_impostor_exclusion_cmd_sed_rvs.pdf)

## Key Empirical Findings

1. **Raw-Epoch Leave-One-Out (LOO) Vetting Audit (`39` audited $\to$ `34` validated)**:
   - Direct jackknife refitting of raw *Gaia* DR4 `RvsEpochParametersSingle` velocities exposes and eliminates **4/4** high-eccentricity ($e > 0.5$), ultra-short-period ($P < 10\;\mathrm{d}$) catalog `SB1` false positives (`2994821979007417600`, `2073222877489504896`, `5919612377352627328`, `6237603754426999168`) whose catalog mass functions collapse by $>10^2\times$ to $\le 0.0027\,M_\odot$ upon removing a single outlier epoch.
   - All **18** focused systems (**14 novel** unclaimed discoveries + **4 benchmarks**) have `26–55` valid RVS epochs, `0` SB2 flags, `spurious_class = 0`, `sea_num_components = 1`, single-lined RVS Ca II spectra (`SNR = 17–122`), single-MS SEDs ruling out MS+MS impostors ($\Delta\chi^2_{\rm MS} = 5.2\text{--}1018.3$), and zero ROSAT 2RXS / Swift 2SXPS / ATNF pulsar counterparts ($L_X < [1.0\text{--}10.9]\times 10^{30}\;\mathrm{erg\,s^{-1}}$).
2. **Population I — Cross-Spacecraft Phase-Locked Ellipsoidal + RV Binaries ($P = 1.18\text{--}4.95\;\mathrm{d}$)**:
   - **6/6** ultra-short-period systems ($P = 1.18\text{--}3.04\;\mathrm{d}$; 5 novel + benchmark TYC 8418-826-1, all absent from `BhTwoBodyOrbit`, 30 published DR3/DR4 arXiv papers, and the live GAMS triage catalog) show phase-locked ellipsoidal modulation in both *Gaia* $G$ and crowding-corrected *TESS* $T$ ($\max|\Delta\phi_T| = 11.1^\circ$, median $2.8^\circ$, *TESS* $\mathrm{SNR} = 9.6\text{--}246\sigma$) with zero eclipses ($\max$ 50-bin residual $0.83\text{--}3.71\;\mathrm{mmag}$).
   - Ellipsoidal semi-amplitudes follow the Keplerian tidal scaling $A_2 \propto P^{-2}$ independently across two spacecraft (*Gaia* $G$ slope $-2.10$, crowding-corrected *TESS* $T$ slope $-2.38$, Spearman $\rho(A_{2,G}, A_{2,T}) = 0.83$, $p = 0.042$), corroborated by tidal-synchronization agreement between Gaia RVS `vbroad` and $v_{\rm eq} = 2\pi R_1 / P$.
   - Prime novel ultra-short neutron-star candidates: **Gaia DR4 694268892029758080** ($P = 2.462\;\mathrm{d}$, $i = 60.2^\circ$, $M_2 = 1.63_{-0.27}^{+0.53}\,M_\odot$, $P(>1.38\,M_\odot) = 82\%$), **Gaia DR4 2061264039276344064** ($P = 1.434\;\mathrm{d}$, $i = 64.6^\circ$, $M_2 = 1.48_{-0.19}^{+0.43}\,M_\odot$, $66\%$), and **Gaia DR4 1583774486095457664** ($P = 4.951\;\mathrm{d}$, $M_{2,\min} = 1.351\,M_\odot$, $M_2 = 1.65_{-0.30}^{+1.74}\,M_\odot$, $79\%$, $v_{\rm pec} = 69.2\;\mathrm{km\,s^{-1}}$), alongside the edge-on non-eclipsing Chandrasekhar-boundary system **Gaia DR4 6833523216838630016** ($P = 1.181\;\mathrm{d}$, $246\sigma$ *TESS* ellipsoidal wave, $i = 72.2^\circ > i_{\rm ecl,MS} = 64.1^\circ$ with zero eclipses $< 0.85\;\mathrm{mmag}$, $M_2 = 1.31_{-0.10}^{+0.21}\,M_\odot$).
3. **Population II — Intermediate-Period ($P = 10.7\text{--}76.9\;\mathrm{d}$) Rescued Supplementary & Unclaimed Candidates**:
   - **Gaia DR4 5923041483554674048** (rescued from `nss_two_body_orbit_supp`, absent from GAMS): $P = 47.53\;\mathrm{d}$, $i = 50.5^\circ$, $M_2 = 1.47_{-0.16}^{+0.21}\,M_\odot$ ($P(>1.38\,M_\odot) = 70\%$), astrometric flux ratio $0.035$, $\Delta\chi^2_{\rm MS} = 300.9$.
   - **Gaia DR4 3153458619010255360** (`SB1`, absent from GAMS): $P = 76.88\;\mathrm{d}$, $e = 0.388$, $M_{2,\min} = 1.447\,M_\odot$, $M_2 = 1.78_{-0.31}^{+1.81}\,M_\odot$ ($97\%$), $\Delta\chi^2_{\rm MS} = 1018.3$.
   - **Gaia DR4 3970171423716393472** (`SB1`, absent from GAMS): $P = 32.22\;\mathrm{d}$, $e = 0.023$, $M_2 = 1.63_{-0.28}^{+1.64}\,M_\odot$ ($77\%$), $v_{\rm pec} = 60.8\;\mathrm{km\,s^{-1}}$, $Z = +513\;\mathrm{pc}$, sharp single-lined Ca II spectrum ($\mathrm{FWHM} = 87.7\;\mathrm{km\,s^{-1}}$).
4. **The Sub-Blaauw Eccentricity Transition Across the Chandrasekhar Boundary**:
   - Across the 34 LOO-validated short-period dark binaries, in the non-tidally-circularized $15\text{--}55\;\mathrm{d}$ corridor ($N = 17$, $\tau_{\rm circ} \gg t_{\rm Hubble}$), the median eccentricity is $e = 0.037$ and **76.5% (13/17)** lie strictly below the instantaneous neutrino-binding-energy Blaauw floor $e_\nu = \Delta M_\nu / (M_1 + M_2) \approx 0.06\text{--}0.08$, before jumping tenfold to median $e = 0.389$ at $P > 55\;\mathrm{d}$ (**Mann–Whitney $p = 3.34 \times 10^{-4}$**).
   - 3D Galactic peculiar velocities show a higher median above $1.30\,M_\odot$ ($36.8$ vs. $25.6\;\mathrm{km\,s^{-1}}$; Mann–Whitney $p = 0.203$, not statistically significant in the current sample size, with individual kick-heated metal-rich outliers such as `5664610032864516608` and `3970171423716393472`).

## Directory Structure

```text
.
├── README.md
├── SHA256SUMS
├── paper/
│   ├── manuscript.tex
│   └── manuscript.pdf
├── src/
│   ├── run_joint_mcmc_and_physics.py   # Deterministic Bayesian MCMC, SED, tidal & population tests
│   ├── generate_figures.py             # Generates Figs. 1–4 (vector PDF + 300 DPI PNG)
│   └── verify_study.py                 # 16-check independent verification & reproducibility suite
├── results/
│   ├── golden18_mcmc_physical_table.csv
│   ├── population34_short_period_dark.csv
│   └── population_summary.json
├── figures/
│   ├── fig1_ellipsoidal_phase_lock_showcase.{pdf,png}
│   ├── fig2_tidal_scaling_and_mass_posteriors.{pdf,png}
│   ├── fig3_period_eccentricity_chandrasekhar_bridge.{pdf,png}
│   └── fig4_impostor_exclusion_cmd_sed_rvs.{pdf,png}
└── data/
    ├── meta/                           # Gaia DR4 BhTwoBodyOrbit & 30-paper novelty exclusion catalog
    ├── gate2_archive/                  # 73-system clean census & 39-system LOO audit table
    ├── gate3_oracle/                   # 2MASS/AllWISE/TIC/HEASARC/GAMS vetted master tables
    ├── raw_epochs/                     # Cached Gaia DR4 RvsEpochParametersSingle & EpochPhotometry CSVs
    ├── spectra/                        # Cached Gaia DR4 RvsMeanSpectrum (.npz) & XP spectra (.parquet)
    └── tess_lc/                        # Clean non-KSPSAP TESS light curves (tess_clean_*.csv)
```

## Full Local Reproduction

All scripts use portable relative paths (`Path(__file__).resolve().parent.parent`) and require only standard scientific Python (`numpy`, `scipy`, `pandas`, `matplotlib`, `pyarrow`).

```bash
# 1. Verify file integrity
shasum -a 256 -c SHA256SUMS

# 2. Re-run independent 16/16 scientific & numerical verification suite (~2 s)
python3 src/verify_study.py

# 3. Re-run full deterministic joint MCMC + SED + population analysis from cached raw data (~2.5 min)
python3 src/run_joint_mcmc_and_physics.py

# 4. Regenerate all four publication figures (PDF + 300 DPI PNG) (~4 s)
python3 src/generate_figures.py

# 5. Recompile the RevTeX 4.2 manuscript PDF
cd paper && pdflatex manuscript.tex && pdflatex manuscript.tex
```

## Scope & Caveats

- Systems with isotropic inclination priors (`1583774486095457664`, `3153458619010255360`, `3970171423716393472`) retain an upper mass tail above $2\,M_\odot$ pending high-resolution spectroscopy or astrometric orbit recovery, and systems within the $1.18\text{--}1.37\,M_\odot$ Chandrasekhar boundary require UV/optical follow-up to distinguish ultra-massive ONe white dwarfs from low-mass neutron stars.
- Compact inner white-dwarf or neutron-star binaries in hierarchical triples remain dynamically permissible at wider periods ($P > 2\;\mathrm{d}$) where dynamical stability allows $P_{\rm in} \lesssim 0.2 P_{\rm out}$, whereas for the shortest-period systems (`6833523216838630016` at $1.18\;\mathrm{d}$ and `2061264039276344064` at $1.43\;\mathrm{d}$) an inner main-sequence binary is dynamically excluded by the Mardling–Aarseth stability limit.
