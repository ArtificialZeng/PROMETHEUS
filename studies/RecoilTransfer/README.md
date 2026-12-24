# How small could DAMA’s annual signal look in ANAIS?

[English](README.md) · [简体中文](README.zh-CN.md) · [Reported output / 报告日志](reported-output.txt) · [Checksums / 校验](SHA256SUMS)

**A conditional estimate, pending replication.** With the specified light yields and Gaussian responses, Gemini App reports a lower bound of **6.72307** counts per day per tonne per keVee in ANAIS-112. A feasible spectrum with three sodium lines and one iodine line gives 6.72308. The [six-year ANAIS measurement](https://arxiv.org/abs/2502.01542v2) in the 1–6 keVee window is −0.4 ± 2.5. The test threshold of 4.6 adds two quoted errors. These comparisons do not give a joint significance or establish a dark matter signal.

**The code export differs from the reported digest.** The [input](dm02_raw.txt) matches. The [export](dm02_verify.py) parses, but has 29,395 bytes against 29,471 reported. The numerical log and its claims of certification come from Gemini. The interval implementation and numerical bounds have yet to be independently verified.

## What is shared between experiments?

The [earlier test](../AnnualModulation/README.md) shared a signed visible spectrum. Here we share two arbitrary nonnegative nuclear recoil spectra with maxima on June 2. Each detector converts recoil energy to visible energy differently.

1. Use the first ten DAMA half-keVee bins in [Busoni et al., Fig. 2](https://arxiv.org/abs/2510.05216v2), from the [archived vector coordinates](../AnnualModulation/dm01_raw.txt). Keep the figure frame, vertical ticks, DAMA horizontal ticks and DAMA rows 0–9. The midpoint and half-height of each error bar specify its constraints. Require each prediction to fall within two errors.
2. DAMA uses quenching factors 0.30 and 0.09 for sodium and iodine. Restrict its unsmeared visible energy to 1–7 keVee. For ANAIS use the energy-dependent [Pardo et al. calibration](https://arxiv.org/abs/2612.31008v1) with sodium parameters 0.072 and 0.007. The iodine approximation connects 0.04 at 14 keVnr to 0.08 at 80 keVnr, extending linearly below and holding steady above. Some energies require extrapolation.
3. Evaluate Gaussian widths at each detector’s **unsmeared mean** t in keVee. For DAMA use 0.488√t + 0.0091t and for ANAIS use −0.08 + 0.378√t. This proxy differs from the printed kernel evaluated at measured energy. Minimize the transferred 1–6 keVee average. The log gives bin residuals, a four-line spectrum and dual weights checked over subintervals.

## Where it could fail

Widening support to 0.5–10 gives a reported lower bound of 5.540. Combining this with sodium parameters 0.065 and 0.005 lowers it to **4.738**, close to the cutoff. Measured response matrices, tails, signed amplitudes or different phase assumptions could change the result. Any feasible spectrum at or below 4.6 under the original assumptions would refute the claim. ANAIS can test the response assumptions directly.
```sh
# Python 3.11, NumPy 2.1.3, SciPy 1.13.1
python3 dm02_verify.py dm02_raw.txt
```


| dm02_verify.py | SHA-256 |
|---|---|
| Reported / 报告 | `56a7a46f0482e1aff10d4a2f3bc6ec0d88ebdb8833996d2cb85313ec2903f5ae` |
| Export / 导出 | `66202fd78fc06c771d280ee92c1042523f0cff7ad34ea285bc5b40eac3e355b3` |
