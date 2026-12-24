# How close can four proton models bring the CDF and CMS W masses?

[中文](README.zh-CN.md) · [Inputs](inputs.txt) · [Python](verify.py) · [Reported output](reported-output.txt)

**The smallest reported standardized gap is 3.196**, with all the weight on CT18 and the two parton distribution function (PDF) errors perfectly anticorrelated. That is the most favorable choice for reducing the gap in this particular table model. Allowing correlation in other errors can change the answer.

This is a sensitivity analysis of published summaries. The ratio has no assigned Gaussian tail probability. It cannot replace a collaboration-level joint fit or establish new physics. The exported code differs from the reported checksum and the calculations await independent reproduction.

## The four inputs

All entries are in MeV. Parentheses contain the PDF component already included in each total uncertainty.

| Shared PDF | CDF mass ± total (PDF) | CMS mass ± total (PDF) | Reported gap / SD at PDF correlation −1 |
|---|---:|---:|---:|
| CT18 | 80432.0 ± 16.1 (13.4) | 80361.8 ± 10.0 (4.6) | 3.195898 |
| MSHT20 | 80424.4 ± 12.2 (8.5) | 80361.4 ± 10.0 (4.3) | 3.511180 |
| NNPDF3.1 | 80433.3 ± 10.9 (6.6) | 80359.3 ± 9.5 (3.2) | 4.668050 |
| NNPDF4.0 | 80441.8 ± 11.6 (7.7) | 80355.1 ± 9.3 (2.4) | 5.397602 |

CDF inputs come from the [LHC–Tevatron working group, Tables 4 and 13](https://arxiv.org/pdf/2308.09417v1). The [CMS measurement, Table A.3](https://arxiv.org/pdf/2412.13872v2) supplies the original CMS columns. The CDF reevaluation and CMS profiling use different procedures. Matching PDF names does not harmonize the two experiments' likelihoods.

## Why mixing cannot lower the reported minimum

The two experiments share one model index. For each index *i*, let dᵢ be CDF minus CMS, s the total error and p the PDF error. Define vᵢ = s₁² + s₂² − 2ρᵢp₁p₂. Other cross-experiment errors are taken to be uncorrelated. Setting ρᵢ = −1 maximizes vᵢ wherever the model has positive weight. A zero-weight model's correlation is immaterial.

For nonnegative weights summing to one, the mixture mean is μ = Σwᵢdᵢ and the variance is Σwᵢ(vᵢ + dᵢ²) − μ². This includes the variation between models. The predeclared test asks whether |μ| divided by that standard deviation can ever fall below 3.

The report gives the squared minimum λ = 18252/1787. To check it, minimize the convex expression (1 + λ)μ² − λΣwᵢ(vᵢ + dᵢ²). It vanishes at CT18. The reported directional derivatives toward the remaining vertices, in table order, are +99.458511, +2747.353800 and +1828.688394. A nonnegative derivative in each direction certifies the bound over the whole simplex. The script also checks a subdivision as a weaker lower bound.

## Where the conclusion changes

* Moving all displayed values within ±0.05 MeV gives a reported minimum of 3.177. Using the alternative CMS scaled entries where available gives 3.190, or 3.171 with rounding.
* Under the original columns, an added common correlation below about −0.41025 between the non-PDF residuals can push the ratio below 3 for a CT18–MSHT20 mixture. This is a counterfactual threshold. Whether the experiments have such covariance requires source-by-source information.
* Independent validation would require a combination team to harmonize mass and width conventions, nuisance parameters and cross-experiment covariances, then repeat the fit.

## Reproduction

Run `python3 verify.py` with Python 3.11, standard library only. The four rows and alternatives are embedded. Compare the numerical fields with the [report excerpt](reported-output.txt). List numbering and separators changed during export. The [integrity note](integrity.md) records the one-byte length discrepancy. Gemini supplied the calculation and checks. This release reviewed the table mapping and certificate structure and parsed the source without rerunning the analysis.
