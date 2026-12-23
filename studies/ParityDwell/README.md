# Can one switching rate explain 324 parity dwell times?

[简体中文](README.zh-CN.md) · [Physics](../../README.md) · [Inputs](mt01_raw.txt) · [Python](mt01_verify.py) · [Reported output](reported-output.txt) · [Checksums](SHA256SUMS)

**A test of a pooled histogram.** [Microsoft Quantum, Fig. 6e](https://arxiv.org/pdf/2606.03884v2#page=8) reports a characteristic lifetime of 22 ± 1 seconds for an InAs–Pb device. Fitting a slope and checking the shape of the whole histogram answer different questions. Here the lifetime can change to give a single exponential its best fit.

Under the assumption of 324 independent, identically distributed, complete intervals, the reported 10-second grouping rejects that model at the 0.01 threshold. **Changing the grouping to 20 seconds changes the decision.** Nine traces were pooled. The timing and boundary labels needed for a per-trace test are unavailable in this figure.

| Analysis | Reported result | Interpretation |
| --- | ---: | --- |
| 10 s, one reconstruction with low deviance | 1,719 of 200,000, p = 0.008595 | The lifetime was refitted in each draw |
| 10 s, across the specified reconstruction and readout cases | 0.009198 | Reported simultaneous 99% upper bound on the simulated tail probabilities |
| 20 s, seven groups | p = 0.020160 | Above the same decision threshold |

## From the plot to the test

1. The [input](mt01_raw.txt) records the source hashes and two masks from the 4,310 × 1,833 embedded raster. Coordinates start at the top left. The crop spans x = 3340–4309 and y = 995–1689. Inclusive runs encode the purple outline and selected black calibration pixels. These are transcribed pixels. The actual 324 event times are unavailable here.
2. The script models the plotted edge spacing as roughly 4.88 s. It considers integer reconstructions consistent with the total, ambiguous bottom bins, the tail and splits where a plotted bin straddles a 10 s boundary. It uses 12 intervals starting at zero plus an overflow group at 120 s.
3. Fit a grouped exponential and compare its deviance to refitted parametric bootstrap samples. Include the two endpoint conventions for a 200 ms geometric readout. The 99% bound concerns Monte Carlo uncertainty under the implemented reconstruction model. It cannot account for every plotting choice, event selection or censoring rule.

## What would settle this?

The diagnostic was selected after seeing the figure. Different constant rates across runs, or unequal holding times in two states, can produce a nonexponential pool even when each state is memoryless. The examples in the log illustrate possible mechanisms. No cause is identified.

A decisive check needs the nine separate traces, state labels, trace boundaries and classification rules. Fit censored intervals and compare the runs separately before combining them. This analysis cannot determine phase coherence, topological protection or whether the device operates as intended.

## Run locally

Run these commands in this directory.

```sh
python3 -m pip install numpy scipy
python3 mt01_verify.py mt01_raw.txt
```

Gemini performed the analysis. Release review covered the files and the scope of the claim. No independent numerical rerun was performed.
