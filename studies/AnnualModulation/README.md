# How much opposite-sign modulation would reconcile three NaI experiments?

[中文](README.zh-CN.md) · [30 measurements](bins.csv) · [Example spectrum](spectrum.csv) · [Reported output](reported-output.txt)

DAMA/LIBRA sees an annual variation that ANAIS-112 and COSINE-100 have not reproduced. Could one spectrum look different enough after each instrument blurs it? In a model that gives all three detectors the same spectrum before blurring, Gemini reports that the smallest integrated negative component is **between 0.09717 and 0.09739 counts per kilogram per day**. The test asked whether this minimum exceeded 0.010. The conditional estimate clears that threshold. It has no independent confirmation.

**Source integrity matters here.** The exported code parses, but its length and SHA-256 differ from those in the report. We retained the export and recorded both digests below. No one on the publication side reran the numerical analysis. Treat the interval as a reported estimate pending reproduction.

## What the sign means

Each energy has a fitted amplitude for a one-year cosine peaking on June 2. A negative coefficient contributes in the opposite direction. Its integrated magnitude need not correspond to a separate physical source. It does not identify a nucleus or measure the total event rate.

[Busoni et al., Eq. 3 and Figs. 2–3](https://arxiv.org/pdf/2510.05216v2) found cancellations in fits using selected recoil spectra. This study asks how little cancellation would suffice if the common **visible-energy** spectrum could take any shape, even narrow lines. Common light yield and the chosen response functions are strong assumptions. Different calibrations could invalidate the comparison.

## How the test works

1. Read the black points in the top panels of Fig. 2 over 1–7 keVee. The error-bar midpoints give 12 DAMA, 6 ANAIS and 12 COSINE amplitudes. Treat their half-heights as independent Gaussian standard errors.
2. Let the signed spectrum occupy 0–20 keVee before smearing. For each bin, average a Gaussian centered at the input energy over the measured energy E in the bin. Use widths in keVee of 0.488√E + 0.0091E for DAMA, −0.08 + 0.378√E for ANAIS and √(0.081483E + 0.001885E²) for COSINE. This follows the printed equation. Actual detector pipelines may differ.
3. Accept predictions inside the joint 95% ellipsoid for 30 means, with a sum of squared standardized residuals at most 43.7729718257. Minimize the integral of the negative part. This cutoff defines a compatibility region under those assumptions. It does not give a discovery significance.

| Reported check | Result in counts/(kg day) | Interpretation |
| --- | ---: | --- |
| Linear combination of 30 measurements | ≥ 0.09717240 | Reported lower bound over the continuous energy range |
| Six positive and four negative lines | ≤ 0.09738127 | Example meeting the cutoff at full precision |
| Allow each amplitude and error to move by 0.00001 counts/(keV kg day) | ≥ 0.06998130 | Conservative bound using the original weights |
| All widths decreased or increased by 5% | ≥ 0.13198 or ≥ 0.06828 | Separate response checks |

The weights in [bins.csv](bins.csv) should combine the response kernels into a function between −1 and 0 at **every** input energy. Under that condition, the same weighted sum of observations less the ellipsoid margin bounds the negative mass from below. [The example](spectrum.csv) has a positive line at exactly zero energy. It illustrates the flexibility of the model. The reported residual sum of 43.7729717758 lies very close to the boundary, so rounded table values may not retain feasibility. A physical recoil model would require additional checks.

## Files and independent checks

- [Figure coordinates](dm01_raw.txt) preserve the input used for the study. [The extraction helper](extract_figure.py) uses page 6 from the linked v2 PDF and the SVG path ordering produced by pdftocairo. Inspect paths if your converter differs. The file header contains the PDF digest.
- [Exported Python](dm01_export.py) expects dm01_raw.txt in its working directory. The report lists Python 3.11.8, NumPy 2.1.3 and SciPy 1.13.1. [The output](reported-output.txt) is a transcription from Gemini, separate from the code export.
- The next decisive check would use unrounded bin amplitudes, covariances and detector-specific calibrations from the collaborations. Independent reconstruction of the continuous bound and the near-boundary example is needed. See the [ANAIS results](https://arxiv.org/abs/2502.01542), [COSINE results](https://arxiv.org/abs/2409.13226), [joint analysis](https://arxiv.org/abs/2503.19559) and [ANAIS calibration study](https://arxiv.org/abs/2612.31008).

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| Reported source | 32,523 | `28472d86a1566bfbe65d26608bb03c99486db369a01db2cb6c95dd427ba004c3` |
| Exported source | 32,495 | `877df71e85cf9620c982cc29bfa812a32fe3db86603b8b5f1178ae4dff435fa6` |
| Figure input | 2,365 | `b2ec0be84a7aa580aa287a26d7d5d1b775ed89a45af52bd37cbf524f5fd2e61e` |
