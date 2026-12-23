# Two classical simulations of Willow’s quantum echoes

[English](README.md) · [简体中文](README.zh-CN.md) · [Proof](proof.md) · [Code and inputs](verify_qe01_02.py) · [Reported run](reported-output.txt)

**Two simulations can track the same fluctuations and still disagree about the size of the signal.** For the 50 circuits in Google’s 65-qubit experiment, the two published settings below cannot both be within one third of a common nonzero target on the original scale. Even after removing any five circuits, at least one error exceeds one quarter on the remaining 45.

This result assumes the two teams estimate the same off-diagonal signal in the same units. **Changing the setting matters.** The summaries for a 30-qubit core admit a construction that meets both tolerances. Independently rescaling one prediction can also remove the conflict. The examples are compatible with reported summaries. The authors’ actual per-circuit predictions for that core remain unknown here.

## What was compared

| Published estimate | Evidence used | Role |
|---|---|---|
| [Cárdenes Wuttig et al., Figure 2a](https://arxiv.org/pdf/2612.25068v1#page=4) | Red curve, 43-qubit reduced quantum register (RQR) | Recover an interval for each prediction |
| [Bermejo and Cerezo, Table S3](https://arxiv.org/pdf/2612.17283v1#page=19) | Nested coherent-core simulation (CCS), 24-qubit core | Allow every vector matching the rounded mean, population standard deviation and correlation-based signal-to-noise ratio |
| [Willow measurements](https://doi.org/10.5281/zenodo.15640503) | 50 experimental values, 23 cycles | Check the plot calibration and constrain the correlation with CCS |

The [original experiment](https://doi.org/10.1038/s41586-025-09526-6) probes interference through the off-diagonal part of a second-order out-of-time-order correlator. We treat the two estimates as targeting the same ideal full signal minus the same Pauli-averaged background. Their finite sampling and approximations can differ. A different subtraction convention, circuit order or undocumented change of scale would require a new comparison.

The unknown target can be any nonzero vector on the retained circuits. For each prediction, divide its Euclidean distance from the target by the target’s Euclidean length. The bounds refer to the larger of the **two whole-vector errors**. They say nothing about the fraction of individual circuits in error.

## How the comparison works

For all 50 circuits, the reported moments force the CCS vector to have more than twice the length allowed for the RQR vector. For any 45, the reported correlation also constrains how much of that difference can be concentrated in five entries. [The proof](proof.md) reduces the second check to sorting 50 weights. It allows a different target for each deletion and independent reading uncertainty of 0.00010 per plotted value.

| Retained circuits | Threshold tested | Result reported by Gemini |
|---|---|---|
| All 50 | Larger error above 1/3 | Pass, conservative lower bound about 42.7% |
| Any 45 | Larger error above 1/4 | Pass, also above 26.9% at the primary reading tolerance |

These are lower bounds. The test cannot determine which estimate is closer to the ideal answer. Correlation-based scores deliberately remove offset and scale. This additional comparison leaves the original scores, hardware accuracy and claims about speed or quantum advantage unresolved.

## Reproduction and status

Run `python3 verify_qe01_02.py` offline with Python 3.10 or later. The script contains the inputs and uses the standard library. Compare its sections with the [reported output](reported-output.txt). The two RMSE entries in the CCS paper differ by one last digit. The main tests omit RMSE and check the two alternatives separately.

Gemini produced the analysis, argument, code and run report. Editorial review checked the source arrays, plot coordinates, Python syntax and scope. The numerical results have no independent rerun or external validation here. Release of the original prediction arrays and the exact subtraction conventions would directly test the input assumptions.
