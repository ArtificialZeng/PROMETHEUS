# Could a precise total neutrino mass still leave no guaranteed decay signal?

[English](README.md) · [简体中文](README.zh-CN.md) · [Project index](../../README.md)

**Yes, under the assumptions tested here.** For a total mass from approximately **62.647 to 65.593 meV**, every point in the three oscillation parameter boxes admits phases that cancel the effective Majorana mass. The phases can change from point to point. The result assumes normal ordering, three light Majorana neutrinos and the standard light-neutrino exchange mechanism for neutrinoless double-beta decay.

| Total mass in meV | Cancellation possible at every point | Possible at some point |
| --- | ---: | ---: |
| [Valencia, Table I](https://arxiv.org/abs/2612.18488) | 62.540–65.593 | 60.121–69.495 |
| [NuFIT 7.0, Table 2 upper](https://arxiv.org/abs/2612.27390) | 62.647–65.776 | 60.211–69.709 |
| [NuFIT 7.0, Table 2 lower](https://arxiv.org/abs/2612.27390) | 62.534–65.688 | 60.142–69.563 |
| All three, using the intersection for every point and the union for some point | 62.647–65.593 | 60.121–69.709 |

## Reading the result

At each point, solve for the lightest mass at fixed **total** mass. The three weighted mass terms can sum to zero if their lengths form a triangle, including a degenerate one. The supplied calculation bounds where all three inequalities hold. Expanding the printed endpoints by half a unit of their last digit changes the common interval to about 62.654–65.580 meV.

The illustrative **64.2 meV** comes from a [model-dependent cosmological upper limit](https://arxiv.org/abs/2606.18987). It is a hypothetical input. Each box combines four marginal three-standard-deviation ranges without their correlations. The boxes share data and carry no joint confidence level. Possible cancellation does not predict zero decay or determine the nature of neutrinos. A full likelihood analysis would be a separate test.

## Verification status

Gemini supplied the [Python verifier](verify.py) and [reported output](reported-output.txt). We checked the input records against the frozen task and the source bytes against the reported digest. The code parses. Independent execution and external scientific review are pending. From this directory, run `python3 verify.py` with Python 3.11 or later. Only the Python standard library is needed. [File checksums](SHA256SUMS) cover this directory.
