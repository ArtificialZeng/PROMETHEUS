# How strongly does GW250114 support an increase in horizon area?

[English](README.md) · [简体中文](README.zh-CN.md) · [Project index](../../README.md)

**Even the least favorable pairing puts 99.311% of the probability on a strict increase** in this analysis of fixed empirical distributions. Independent pairing gives 99.992%. Both values refer to a particular selection of posterior samples from [GW250114](https://arxiv.org/abs/2509.08054).

| Final-area samples | Independent pairing | Lowest possible increase |
| --- | ---: | ---: |
| Equal mixture of the two pipelines | 99.9921% | 99.3110% |
| Ringdown alone | 99.9886% | 99.2240% |
| Reweighted pyRing alone | 99.9956% | 99.4942% |

## What the bound permits

Hold both distributions fixed and let probability mass split across pairs. For any threshold, every pair with initial area at or below the threshold and final area above it must increase. Subtracting the final cumulative probability from the initial cumulative probability gives a lower bound. The largest such difference is **103,919 / 104,640** for the mixture. The supplied program constructs a pairing that reaches it. The result clears the prespecified 99% threshold. Requiring each pipeline separately to retain the initial distribution raises the minimum to 99.3591%.

## Reconstructing the inputs

The [LVK release](https://zenodo.org/records/16877102) supplies 8,175 pre-merger samples at −40 M (`area_insp_7`), 4,000 ringdown samples (`220_10.5M`, field `Area_f`) and 2,000 reweighted pyRing samples. Use the file names in the release scripts. Each final pipeline has half the mixture weight irrespective of its sample count. For each initial draw count how many final draws in each pipeline are less than or equal to it, then group identical count pairs. The verifier contains all 45 rank groups and the three source hashes. It starts from those groups. To export a full pairing, supply `--write-atom-witness witness.csv` with a new output path.

This bound tests dependence alone. It does not include alternative waveform models, sampling error or a refit of the public strain. The empirical percentages are neither discovery significances nor probabilities that Hawking’s theorem is true.

## Verification status

Gemini supplied the [Python verifier](verify.py) and [reported output](reported-output.txt). We checked the input records against the frozen task and the source bytes against the reported digest. The code parses. Independent execution and external scientific review are pending. From this directory, run `python3 verify.py` with Python 3.11 or later. Only the Python standard library is needed. [File checksums](SHA256SUMS) cover this directory.
