# Does the DESI low-redshift test clear 5%?

[简体中文](README.zh-CN.md) · [Physics](../../README.md) · [Python](cx01_02_audit_and_verify.py) · [Reported output](reported-output.txt) · [Checksums](SHA256SUMS)

**None of the four omissions cleared 1.05.** The question was whether the rate of growth of the cosmic scale factor increased by more than 5% between two epochs at redshifts from 0 to 1. The claim required a one-sided 95% lower bound strictly above 1.05 after removing any one of four groups.

| Omitted effective redshift | Reported lower bound, approximate |
| --- | ---: |
| None | 1.024 |
| 0.295 | 1.010 |
| 0.510 | 1.028 |
| 0.706 | 1.028 |
| 0.934 | 1.000 |

This analysis assumes flat FLRW geometry, continuous positive expansion, one common acoustic ruler and the compressed Gaussian approximation. It uses [DESI DR2 data at a fixed revision](https://github.com/CobayaSampler/bao_data/tree/bb0c1c9009dc76d1391300e169e8df38fd1096db/desi_bao_dr2). The script embeds the [mean](inputs/mean.txt) and [covariance](inputs/cov.txt).

The numerical search brackets a root on a grid before refining it. It cannot certify the first crossing over the entire continuum. The method was revised after seeing the data. Only the missed threshold is retained. This result places no upper limit on actual acceleration and cannot settle whether expansion is accelerating today.

## Run locally

Run these commands in this directory.

```sh
python3 -m pip install numpy scipy
python3 cx01_02_audit_and_verify.py
```

Gemini performed the analysis. Release review covered the files and the scope of the claim. No independent numerical rerun was performed.
