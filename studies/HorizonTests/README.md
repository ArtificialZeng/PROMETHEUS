# Stability and falsification of recovery horizons

[简体中文](README.zh-CN.md) · [English paper](manuscript/HorizonTests.pdf) · [中文报告](manuscript/HorizonTests-ZH.pdf) · [Reproduction guide](REPRODUCE.md) · [Project index](../../README.md)

**Research draft.** Can a noisy intervention experiment locate a recovery boundary? A four-dimensional radial model gives a testable constraint on the shape of the response. Trained neural readouts provide counterexamples to treating that constraint as a universal AI law.

## What the evidence establishes

| Question | Result | Evidence |
| --- | --- | --- |
| Which geometric quantities are stable? | Under the stated monotone accretion and calibration assumptions, the sharp uniform radius error has order $\sqrt{\varepsilon}$. The mass has no uniformly consistent estimator without more regularity. | [Proofs, sections 1–4](manuscript/HorizonTests.tex) · [Scaling experiment](results/sharpness.csv) |
| Can a practical fit handle noise? | At a simulated readout noise level of $10^{-6}$, the median maximum relative mass error was 1.26% over 32 matched runs. An alternative gain history raised it to 76.65% before a post hoc correction. | [Matched runs](results/noisetrials.csv) · [Correction](results/rescue.csv) · [Additional histories](results/holdout.csv) |
| Does the radial $5/3$ law hold for neural readouts? | Five digit classifiers and three small character predictors gave 65 channels. All 65 departed from the profile in numerical joint adaptation. For single-bias adaptation, interval arithmetic excludes the pointwise identity for every channel on the saved feature and weight arrays. | [Profile distances](results/distances.csv) · [Scalar derivatives](results/scalar.csv) · [Interval bounds](results/enclosed.csv) |
| Can recovery be decided before the future unfolds? | At a deadline of 8 experiment units, 5 channels guaranteed recovery, 13 admitted either outcome and 47 could never recover in time under the specified disturbance and control bounds. | [Admissible controls](scripts/decision.py) · [Certified times](results/online.csv) |

The channels share models and data. The geometric inversion uses synthetic rays and presupposes the radial profile. The independent neural interventions test that profile on small trained systems. Neither experiment determines whether humanity has crossed a global AI event horizon.

## Check the results

From this directory, use Python 3.12 with the [pinned dependencies](requirements.txt). The replay uses the saved checkpoints and requires no external data.

```bash
sha256sum -c SHA256SUMS
python scripts/verify_all.py
bash replay.sh
```

The last command regenerates results. For a clean comparison run it in a separate working copy. The [reproduction guide](REPRODUCE.md) covers retraining, the earlier baseline and figure generation. Both [English](manuscript/HorizonTests.tex) and [Chinese](manuscript/HorizonTests-ZH.tex) sources are included.
