# Can a micromirror tolerate 500 ns of readout delay?

[English](README.md) · [简体中文](README.zh-CN.md) · [Project index](../../README.md)

**Yes, in an ideal continuous measurement model.** The proposed impossibility fails at a constant measurement strength k = 7/2. With access to the record only through 500 ns ago, Gemini reports a conditional variance of **0.867817** along the unit direction (12/13, −5/13). The ground-state variance is 1.

[Lane et al.](https://arxiv.org/abs/2410.09208v4) motivate the choice of a 113.7 kHz oscillator and 42% efficiency. Their 2 MHz sampling gives a 500 ns interval. The actual feedback latency remains unknown. The paper's postprocessed estimate is separate from this ideal prediction. The main calculation uses the frequency in the text. The output also explores alternative readings of the units in Table C1.

## Where the limit comes from

Use normalized time s = 2π × 113700 t, with t in seconds and [q,p] = 2i. Independent unit Wiener processes W and V drive the system.

```text
dq = p ds
dp = −q ds + 2√k dW
dY = 2√(ηk) q ds + dV
```

Start from the steady filtering covariance. Predict forward through the missing record while the measurement continues to disturb the mirror. Minimize the variance over quadrature direction and constant k. The simple witness above already refutes the claim. The reported minimum at 500 ns and η = 0.42 is 0.865771 at k ≈ 3.565482.

| Efficiency | Reported delay where the minimum reaches 1 |
| ---: | ---: |
| 42% | 586.23–586.25 ns |
| 60% | 721.85–721.87 ns |
| 80% | 870.51–870.53 ns |
| 100% | 1055.75–1055.78 ns |

These are numerical bounds within the model. Its continuous record omits sampling effects, damping, thermal noise and colored forces. A laboratory test needs a measured latency and noise budget, and a causal filter evaluated on real data. The model makes no claim of demonstrated real-time feedback squeezing.

## Verification status

Gemini supplied the [Python verifier](verify.py) and [reported output](reported-output.txt). We checked the input records against the frozen task and the source bytes against the reported digest. The code parses. Independent execution and external scientific review are pending. From this directory, run `python3 verify.py` with Python 3.11 or later. Only the Python standard library is needed. [File checksums](SHA256SUMS) cover this directory.
