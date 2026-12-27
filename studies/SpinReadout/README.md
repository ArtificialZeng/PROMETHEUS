# Can one readout error rate match 22 spin overlap comparisons?

[English](README.md) · [简体中文](README.zh-CN.md) · [Project index](../../README.md)

**Yes, if the distributions before readout have enough freedom.** Gemini reports that an independent flip probability of 15% per spin can reproduce the central values of both statistics in all 22 comparisons. This counterexample defeats our proposed exclusion test. It cannot establish that such noise occurred on a device.

## What the test allows

[Table II of the Gibbs comparison](https://arxiv.org/abs/2612.04039v1) covers 11 lattice sizes at 7 and 20 nanoseconds. For two replicas, let q be the mean product of corresponding spins. The two summaries compare the second moments before and after readout and the change in the Binder cumulant, U = (3 − E[q⁴] / E[q²]²) / 2.

Each cell gets its own distribution on the possible overlaps, with second moment at least 1/N for N spins. Every bit in both replicas flips independently with the same probability p. The program keeps the finite-size terms that occur when spin indices coincide. The construction allows distributions that may be impossible for two physical replicas of a specific Gibbs system.

| Tolerance on the input summaries | Reported smallest shared p |
|---|---:|
| Printed central values only | 12.94% |
| Baseline intervals | 11.68% |
| Double the full interval widths | 10.27% |

Baseline half-widths use the listed bootstrap error plus 0.005 for the second-moment ratio and 0.045 for the cumulant difference. The most restrictive baseline cell has 432 spins at 20 ns. The intervals are sensitivity tests. They carry no joint confidence level.

## What could change the answer?

The calculation assumes moments are averaged over instances **before** forming the ratio, following the convention tested against the [original spin experiment](https://arxiv.org/abs/2403.00910). The averaging order in the comparison table remains unresolved. A different order requires a separate test.

The most useful external check would combine the actual instance moments and calibrated readout matrices. These relaxed examples cannot explain a physical discrepancy, exclude correlated errors or establish a computational advantage.

## Verification status

Gemini supplied the [Python verifier](verify.py) and [reported output](reported-output.txt). We checked the input records against the frozen task and the source bytes against the reported digest. The code parses. Independent execution and external scientific review are pending. From this directory, run `python3 verify.py` with Python 3.11 or later. Only the Python standard library is needed. [File checksums](SHA256SUMS) cover this directory.
