# Four square degrees, five minutes after a gravitational wave

[简体中文](README.zh-CN.md) · [Physics index](../../README.md) · [Analysis output](reported-output.txt) · [Verifier](verify_gw03.py)

**For GW250830_102418, which part of the sky would each alert have put first?** Take the highest-density 4 square degrees from each alert and score that region against four later catalog maps. The region chosen from the alert issued about 24 seconds after the event contained **less than 0.21%** of the probability in each later map, in expectation. For the alert issued about five minutes after the event, the range was **67.75% to 89.99%**.

A [follow-up on eight other events](../PairedSkyAlerts/README.md) excluded this case. At 4 deg², six events improved under all four maps, below the required seven.

![Coverage of four later sky maps at a fixed area of 4 square degrees. The first map falls below 1% in expectation. Both subsequent maps exceed 67%.](skymaps.svg)

The [GWTC-6.0 paper](https://arxiv.org/abs/2612.23563) reported a 90% localization area of about 3 square degrees for this event. That describes a later analysis. The replay asks what information was available **at the time of each alert**.

## Three alerts, one area

[GWOSC](https://gwosc.org/eventapi/html/GWTC-6.0/GW250830_102418/v1/) links the event to [S250830bp](https://gracedb.ligo.org/superevents/S250830bp/). The event occurred at about 10:24:18.85 UTC on 30 August 2025. Times below are VOEvent issue times, not local receipt times. Each row uses only that alert for selection. The four rightmost columns show the expected fraction of each later sky posterior in the selected region.

| Alert | Issued UTC | Alert's own mass | XPHM | XPNR | SEOB | RIFT |
|---|---|---:|---:|---:|---:|---:|
| A · AMPLFI | 10:24:43 | 19.59% | 0.0362% | 0.0078% | <0.0001% | 0.2093% |
| B · BAYESTAR | 10:29:21 | 73.02% | 89.07% | 88.90% | 89.99% | 67.75% |
| C · Bilby | 12:51:38 | 91.36% | 88.22% | 88.13% | 89.17% | 67.51% |

The 10:43:41 notice reused B. [GCN 41606](https://gcn.nasa.gov/circulars/41606) identifies both early maps. The approximate area of the ellipse in [GCN 41607](https://gcn.nasa.gov/circulars/41607) motivated the 4 deg² budget. The replay uses the probability maps themselves, without imposing that ellipse, a connected field or a telescope footprint.

XPHM, XPNR and SEOB denote the IMRPhenomXPHM SpinTaylor, IMRPhenomXPNR and SEOBNRv5PHM runs with Bilby. RIFT is a separate SEOBNRv5PHM run. All four use the same event. They are correlated estimates of position. No column identifies the true position, establishes a counterpart, or measures the success of [actual optical observations](https://gcn.nasa.gov/circulars/41741).

## What could overturn this result?

We required A to fall strictly below 50% and B to exceed 50% for **each** of the four catalog solutions at 4 deg². A single failure would reject the claim. C was reserved for comparison.

- **Boundary pixels.** The first map uses coarse pixels. Under equal inclusion probability within the last tied density band, the expected contribution is the band's mass times the fraction of its area used. Counting that whole band for A still gives an upper bound below **1.10%**. Omitting it entirely for B leaves a lower bound above **67.75%**. Both bounds include rounding allowances.
- **Area matters.** Across the 13 tested areas, the minimum expected coverage among the four solutions first crossed 50% between 24 and 32 deg² for A, and between 2 and 3 deg² for B and C. At 2 deg², B covered just 44.81% in the RIFT solution.
- **Selection matters.** This case was chosen for its unusually tight catalog localization. The result cannot establish an average advantage for any algorithm or justify delaying a search. Other events with time-stamped maps provide a separate test.

## Reproduce the replay

From this directory, run `python3 verify_gw03.py` with Python 3.12. This step uses only the standard library and [GW03.txt](GW03.txt). The [reported output](reported-output.txt) includes the four comparisons, the boundary cases and all 13 area limits.

To reconstruct the input from the seven FITS maps, use a scratch directory with Python 3.12 and Astropy 8.0.3. Copy [extract_bands.py](extract_bands.py), [fetch_maps.py](fetch_maps.py) and [the source checksums](source-sha256.txt) into it. The download includes the full catalog sky-map archive, about 248 MB.

```sh
python3 fetch_maps.py
python3 extract_bands.py
```

[GraceDB files](https://gracedb.ligo.org/api/v2/superevents/S250830bp/files/) provide the versioned alert maps and four XML notices. The [LIGO–Virgo–KAGRA parameter estimation release](https://zenodo.org/records/24406113) provides all four C00 maps for this event under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extractor aligns nested HEALPix pixels at order 12, integrates posterior mass in disjoint bands of alert density, and rounds each band to units of one trillionth. Every band containing a tested boundary is preserved. Interpolation at arbitrary new budgets requires rebuilding the bands.

Gemini analysed the compressed table. For publication, we checked the source files, rebuilt the input byte for byte and verified the supplied code digest. We did not independently rerun the reported coverage calculations. [Package checksums](SHA256SUMS)
