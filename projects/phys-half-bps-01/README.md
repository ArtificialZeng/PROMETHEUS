# Coherent overlap near a rectangular half-BPS Young diagram

[English manuscript](paper.pdf) · [XeLaTeX source](manuscript/main.tex) · [Verification script](overlap_check.py) · [Literature comparison](PRIOR_ART.md)

**AI-assisted candidate proof, 18 December 2026.** This package studies the large-N bosonic normalization in Lin and Zeng with exactly M complex coherent parameters for M rows. The number of parameters is part of the problem. The result does not cover arbitrary coherent states or finite gauge-group rank.

## A concrete comparison

For a square with M rows, divide each optimized squared overlap by the original value $4^{-M}$.

| Change to the square | Proposed ratio |
|---|---|
| Add one box to the first row | $\exp(-1+1/(2M)+O(M^{-2}))$ |
| Remove one box from the last row | $\exp(-1+2/M+O(M^{-2}))$ |
| Move one box from the last row to the first | Exactly 1 for $M\ge 30$ |

Section 6 gives the explicit sufficient threshold. The result for a transfer is an equality of optimized probabilities. The two Young states themselves are distinct.

## Where to check the proof

1. Section 1 gives a separate global proof of Lin and Zeng's rectangle value and checks the sign of their arXiv comparison.
2. Sections 2–4 reduce the problem for fixed added and removed shapes to a finite-dimensional displacement matrix element. The low Taylor coefficients in (4) control the error.
3. Section 5 uses the equality case and absence of linear terms for matched shapes to get eventual exact equality. Section 6 derives the one-sided corrections and a direct square example.

## Reproduction

Run in this directory with Python 3.10 or later. The recorded run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and SymPy 1.14.0.

```sh
python -m pip install -r requirements.txt
python overlap_check.py
xelatex -halt-on-error manuscript/main.tex
xelatex -halt-on-error manuscript/main.tex
```

The TeX build uses TeX Live with Latin Modern and unicode-math and produces main.pdf. The supplied manuscript is paper.pdf. See [checks.log](checks.log) for the recorded output. Exact checks cover identities at finite test points. Optimizer output is a floating-point trial and can vary with the software version. No computation establishes the asymptotic estimates or publication priority.
