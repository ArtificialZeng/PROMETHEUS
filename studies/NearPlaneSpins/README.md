# How strong is the preference for prograde spin near the orbital plane?

[简体中文](README.zh-CN.md) · [Physics index](../../README.md) · [Chart data](comparison.csv) · [Reported output](reported-output.txt) · [Two individual mergers](../BlackHoleSpinSigns/README.md)

**Both models favor prograde spin near the orbital plane. Neither gives 95% support to a gap of at least two percentage points.** Even allowing for rounding in the direction most favorable to that claim, support reaches only 87.45% in Default BBH-6 and 91.05% in PixelPop. The hypothesis we set in advance therefore fails.

The [GWTC-6.0 population paper, §6.1 and Figure 6](https://arxiv.org/abs/2612.23189) compares the full prograde and retrograde hemispheres. Here we exclude the polar regions to ask how much of that preference persists close to the plane. Both results can hold at once.

![Support for a positive difference clears 95% in both models. Support for a gap of at least two percentage points stays below 95%.](support.svg)

## What the percentages mean

Measure the spin tilt from the direction of orbital angular momentum. Let **A** be the fraction of all component black holes with tilts from 60° to 90° and **B** the fraction from 90° to 120°. The gap is A − B. Both fractions use the entire population as their denominator.

A model draw describes one possible distribution of spin directions. The table shows how many draws support each statement after allowing for rounding. The two fits use overlapping observations and are evaluated separately.

|Model|Draws|Support for A > B|Support for A − B ≥ 0.02|Draws required for the primary test|
|---|---:|---:|---:|---:|
|Default BBH-6|2,486|97.63–98.79%|2,129–2,174 · 85.64–87.45%|2,362|
|PixelPop|2,000|95.30–95.70%|1,812–1,821 · 90.60–91.05%|1,900|

The median gaps are 4.6 and 7.9 percentage points. The fifth percentiles are only 0.6 and 0.3 points respectively, using linear interpolation of the rounded draws. This lower tail explains why a substantial median can coexist with a failed threshold test. The result leaves room for a true gap above two points.

## Where the hemisphere comparison can mislead

In PixelPop draw 1,689, 56.7% of all spins are prograde. Yet the 60°–90° band holds 29.7% of the population and the 90°–120° band holds 38.4%. This example illustrates how the direction can reverse within the bands. In the Default fit, a single truncated Gaussian plus an isotropic component links the direction of the asymmetry in the two comparisons.

There is also a simple limit on explanations confined to the poles. A mirror-symmetric population can match equal amounts in the two middle bands. A component confined to tilts at or below 60° or at or above 120° contributes nothing to their difference. At the resolution of these four bands, at least |A − B| of the probability must therefore come from outside those two classes. This bound is attainable by pairing the smaller middle-band mass on both sides, putting both polar masses in the polar component and assigning the unmatched middle-band mass to the remainder. This is a geometric decomposition. It does not identify a formation channel.

## Data, checks and limitations

The [LVK population data release](https://doi.org/10.5281/zenodo.25102420) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the two Figure 6 posteriors to [bands.txt](bands.txt). Each nine-digit record stores A, B and the full prograde fraction H, each rounded to the nearest thousandth. The analysis allows ±0.0005 per field and checks feasibility. The ranges in the table cover that rounding only. They do not measure sensitivity to population priors, smoothing, finite sampling or different waveform choices.

Gemini supplied the [analysis program](verify_bands.py) and [output transcript](reported-output.txt). The term “pre-registered” in the transcript refers to the internal protocol set before analysis. There was no public registration. At publication we checked the input and program digests and matched the quoted example rows to the input. We did not independently rerun the analysis.

From this directory, check the archived files and run the standard-library verifier with Python 3.8 or newer.

```sh
shasum -a 256 -c SHA256SUMS
python3 verify_bands.py
```

To reconstruct the input, copy [pack_bands.py](pack_bands.py) into a fresh directory with these two files from the release. Install h5py and NumPy, run `python3 pack_bands.py`, then compare the 40,841-byte result with [SHA256SUMS](SHA256SUMS).

- `DefaultBBHs_Baseline_VarCut1.h5` supplies 2,486 rows of mixture parameters. We read the metadata and the contiguous hyperparameter block starting at byte 73,784 for 696,080 bytes. The script checks the block digest and integrates the truncated Gaussian mixture analytically.
- `PixelPop_at_VarCut1.h5` supplies 2,000 tilt distributions on a 101-point grid. We checked the full file against the release MD5 and integrated the piecewise-linear curves with trapezoids after normalizing each draw.

The most direct follow-up is to repeat the comparison on the original floating-point draws with alternative tilt priors and then fix the same bands for the next catalog.
