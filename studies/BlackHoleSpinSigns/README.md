# Does negative effective spin mean both black holes spin retrograde?

[简体中文](README.zh-CN.md) · [Physics index](../../README.md) · [All 18 comparisons](comparison.csv) · [Reported output](reported-output.txt)

**A negative average still leaves room for one positive spin projection.** For the two mergers highlighted in the [LIGO science summary](https://ligo.org/science-summaries/o4c_catalog_omnibus/), 36.82% to 47.15% of posterior samples with negative effective spin have one positive and one negative projection. Two negative projections remain the more common configuration in each fit.

Each projection measures the component of a black hole's spin along the orbital angular momentum. A negative sign means an angle greater than 90° to that axis. The effective spin χₑff averages the two projections with weights proportional to the black holes' masses. One sufficiently negative contribution can outweigh a positive one.

![Among samples with negative effective spin, all 18 reported shares with opposite signs exceed one third and stay below one half.](signs.svg)

## What the two events tell us

The [GWTC-6.0 catalog](https://arxiv.org/abs/2612.23563) reports more than 90% probability of negative effective spin for each of these events. We ask how the individual components share that negative total. The catalog's main fit uses IMRPhenomXPHM-SpinTaylor with the Bilby sampler.

|Merger|Opposite signs at the reference frequency|Opposite signs extrapolated to infinite separation|
|---|---:|---:|
|GW250813_021200|8,964 / 19,693 · 45.52%|9,285 / 19,694 · 47.15%|
|GW250818_020858|6,778 / 16,765 · 40.43%|6,746 / 16,765 · 40.24%|

The denominator in each cell includes only samples with negative χₑff at that stage. We fixed a one-third threshold in advance. Any fit at either stage below that threshold would fail the test. The closest case was the second event with SEOBNRv5PHM and Bilby at infinite separation. It had 6,286 opposite-sign samples among 17,073 with negative χₑff. We kept each of the nine fits separate.

**Similar percentages can hide changes within samples.** In the main fit for GW250813, 2,363 samples moved from two negative projections to opposite signs, while 2,043 moved in the other direction. This comparison uses the 19,693 samples with negative effective spin at both stages. The extrapolation follows [a model of spin evolution](https://arxiv.org/abs/2107.11902). It gives no independent observation of the binary at birth.

The [companion population study](../NearPlaneSpins/README.md) examines the preference for prograde spin near the orbital plane across the catalog.

## How strong is the evidence?

For independent isotropic spin directions with continuous nonzero magnitudes, half the draws with negative effective spin already have opposite signs by symmetry. A simultaneous sign reversal preserves the opposite-sign category and reverses the weighted average. The reported shares fall below this reference value. Clearing one third shows that the alternative retains substantial probability. It gives no positive evidence for that configuration over this prior. At infinite separation the same 50% is a comparison benchmark, as the evolution can change the prior.

These are two events selected for their effective spin. The 164,795 posterior rows represent possible parameter values across several analyses of the same observations. They cannot establish the fraction of all binaries with a particular orientation or identify a formation channel. See also [the GWTC-6.0 population study](https://arxiv.org/abs/2612.23189) and [Spinformation](https://arxiv.org/abs/2610.18973).

## Evidence and reproduction

Gemini supplied the analysis, [verifier](verify_gw05.py) and [output transcript](reported-output.txt). The chart and [CSV](comparison.csv) transcribe the reported rows. We checked the nine source blocks, sample counts, input digest and program digest. We did not independently repeat the scientific calculations. The transcript preserves the report's typography, which can differ from terminal output.

Run these commands from this directory using Python 3.8 or newer. The first command checks the archived files. The verifier uses the standard library.

```sh
shasum -a 256 -c SHA256SUMS
python3 verify_gw05.py signs.txt
```

[signs.txt](signs.txt) records frequencies of six signs per sample, in order `chi_eff`, `spin_1z`, `spin_2z`, then their `_infinity` counterparts. Letters m, p, z and x mean negative, positive, zero and nonfinite. Each sample has equal weight within its fit. The compression retains the pairing across stages but discards magnitudes.

### Rebuild the input

The LIGO, Virgo and KAGRA collaborations released [GWTC-6.0 parameter estimates](https://doi.org/10.5281/zenodo.24406113) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted the fields above from each `C00:…/posterior_samples` dataset. The [range manifest](ranges.txt) records zero-based byte offsets, lengths and SHA-256 digests of the contiguous sample blocks we read. We did not download the full archives.

To reproduce the extraction, put [pack_signs.py](pack_signs.py) in a fresh directory with these two files from the release. Run `python3 pack_signs.py` with h5py installed and compare the resulting 2,163-byte file with the entry for `signs.txt` in [SHA256SUMS](SHA256SUMS).

- `IGWN-GWTC6p0-31a88669f_20-GW250813_021200-combined_PEDataRelease.hdf5`
- `IGWN-GWTC6p0-31a88669f_20-GW250818_020858-combined_PEDataRelease.hdf5`

An independent check can recover the same counts from the full archives, then test how the probabilities change with a different waveform or a population-informed prior.
