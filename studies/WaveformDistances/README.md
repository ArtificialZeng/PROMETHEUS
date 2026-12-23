# Do gravitational-wave distance estimates shift consistently?

[简体中文](README.zh-CN.md) · [Physics](../../README.md) · [Inputs](distance-rows.txt) · [Reported output](reported-output.txt) · [Checksums](SHA256SUMS)

**Only O4b reached the required 1% median difference.** The direction was set by O4a. The test required all three observing periods to reach the threshold in that direction.

| LVK release | Paired events | Median difference |
| --- | ---: | ---: |
| [O4a](https://doi.org/10.5281/zenodo.17602505) | 84 | +0.165% |
| [O4b](https://doi.org/10.5281/zenodo.20348005) | 104 | +2.386% |
| [O4c](https://doi.org/10.5281/zenodo.24406113) | 67 | −0.051% |

For each event, pair the analyses at the highest common calibration tag. D0 is the posterior median luminosity distance from IMRPhenomXPHM-SpinTaylor and D1 from SEOBNRv5PHM. Take the unweighted median of `2 × (D1 − D0) / (D1 + D0)` within each period. For O4c the primary pair uses Bilby. Of 171 later pairs, 111 have the initial sign. The sign test alone cannot establish a 1% magnitude.

[Transcribed rows](distance-rows.txt) retain the source row number, event, calibration, analysis code and distance. Codes 0 and 1 denote D0 and D1. Codes 2 and 3 denote ancillary O4c RIFT and DINGO rows. The three LVK releases above are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The log covers the primary comparison. Export damaged the analysis script, so it is omitted.

[Section 3.5 of the catalog paper](https://arxiv.org/pdf/2612.23563v1#page=20) describes configuration differences including omitted mode asymmetries. Isolating a waveform or sampler effect requires matched reanalysis. This comparison establishes no Hubble constant bias.

Gemini performed the analysis. Release review covered the files and the scope of the claim. No independent numerical rerun was performed.
