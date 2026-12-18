# Dissociation of a Peierls bipolaron at finite momentum

[English paper](paper.pdf) · [TeX](manuscript/main.tex) · [Exact sums](shift.py) · [Finite sections and phonon rings](check.py) · [Output](checks.log) · [Literature](PRIOR_ART.md)

**AI-assisted candidate proof, pending independent review.** This calculation uses the optical Peierls chain of Sous et al. The three-dimensional thermal-order comparison in [the companion project](../phys-pair-order-01/README.md) uses independent bond oscillators and is logically separate.

The question is when two electrons can lower their energy below two isolated polarons anywhere in momentum space. In a joint limit with J = g²/Ω fixed and U proportional to Ω, the momentum-π pole can reach this threshold without acquiring a divergent radius. At t/J = √2 and V = 0 the proposed critical repulsion is Ω + 127J/9 + O(J²/Ω).

## Reproduce

Using Python 3.10+ with NumPy, SciPy and SymPy, run

```sh
python shift.py
python check.py
xelatex -halt-on-error manuscript/main.tex
xelatex -halt-on-error manuscript/main.tex
```

The scripts use distinct representations. The first sums vacuum perturbation paths with rational arithmetic and exact algebraic phases. The second tests 10,248 finite sections and builds the electron–phonon Hamiltonian with explicit oscillator configurations. Its checks compare momentum π for two electrons with a one-electron calculation at the leading dispersion minimum. The latter uses a continuous Bloch phase on the relative phonon ring. The minimum shifts at higher order, which affects the energy only beyond the displayed coefficient.

The finite-ring log reports the leading energy on each ring, then subtracts that ring's own leading value to avoid multiplying a fixed size error by Ω. The uncorrected ring bias is visible in the log. The difference column is twice the single-particle correction minus the pair correction. Its limiting prediction is 127/4. The last column repeats the comparison after shifting U by 127/9 in J units. At 28 sites, cutoff three and Ω/J = 8192 these values were 31.713839 and 0.016399. A finite ring cannot certify absence of a shallow state. The locality and half-line arguments on pages 3–4 need particular scrutiny.
