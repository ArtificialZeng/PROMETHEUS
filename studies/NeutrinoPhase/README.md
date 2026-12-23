# What would a null CP measurement tell us about neutrino mass ordering?

[简体中文](README.zh-CN.md) · [Physics](../../README.md) · [Inputs](nu01_raw.txt) · [Python](verify_nu01.py) · [Reported output](reported-output.txt) · [Checksums](SHA256SUMS)

**A conditional forecast.** Imagine a future experiment that measures the sine of the CP phase with a central value of zero and a standard deviation of sin(10°). Give it no direct sensitivity to mass ordering. This extra measurement has **not** been made.

The existing inverted-ordering fits prefer phases further from CP conservation. Requiring both orderings to accommodate the same hypothetical observation therefore changes their relative fit.

| Existing profile | Before | With the hypothetical measurement | Reaches 25? |
| --- | ---: | ---: | --- |
| [NuFIT 7.0 with atmospheric tables](https://arxiv.org/abs/2612.27390) | 14.23 | **28.50** | Yes |
| [Bari 2026.a, all data](https://arxiv.org/abs/2612.34662) | 15.35 | **29.02** | Yes |
| NuFIT with its alternative IceCube analysis | 5.00 | **15.37** | No |

Numbers are the minimum χ² for inverted ordering minus the minimum for normal ordering, using the tabulated profiles and linear interpolation. A positive gap favors normal ordering. **25 is a numerical benchmark. No discovery significance has been calibrated.** The groups share experimental data. Their gaps cannot be added.

## How the comparison works

- Take the DCP projections from [NuFIT](http://www.nu-fit.org/node/311) in degrees. Their offsets are already included. In the [Bari release](https://global-nu.org/results.html), convert δ/π to radians and restore the published 15.339022 offset to the inverted profile. The tabulated minimum differs slightly from the continuous minimum.
- Add `((sin δ − y) / s)²` to each curve, with y = 0 and s = sin(10°). Minimize again over the full period, keeping both CP-conserving branches at 0 and π. Spline and shape-preserving interpolation leave the main decisions unchanged.
- At y = 0 the numerical scan puts the common crossing near s = 0.250. Treat that value as a sensitivity estimate. A scan cannot rule out every other crossing.

## When the prediction breaks

A real beam experiment can also depend on the ordering, other mixing parameters and matter effects. One illustrative 295 km model in the log gives gaps near 17 for both fits. A lack of significant CP violation alone does not supply the assumed likelihood. The two groups can test this forecast by applying the same penalty to their full fits, then repeating the analysis with a future joint likelihood stripped of overlapping priors.

## Run locally

Run these commands in this directory.

```sh
python3 -m pip install numpy scipy
python3 verify_nu01.py nu01_raw.txt
```

Gemini performed the analysis. Release review covered the files and the scope of the claim. No independent numerical rerun was performed.
