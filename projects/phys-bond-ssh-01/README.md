# Can light bond bipolarons gain energy by clustering?

[English manuscript](paper.pdf) · [LaTeX source](manuscript/main.tex) · [Numerical checks](bond_check.py)

This AI-assisted working note proposes a bound on the energy saved per electron when an arbitrary even number of electrons aggregates instead of separating into pairs. Theorem 1 concerns the instantaneous bond-SSH Hamiltonian. Section 4 treats independent quantum bond oscillators at finite frequency. Section 5 gives a separate equality and packing result for strong on-site repulsion.

## Reading the argument

- Page 1 specifies the Hamiltonian, signs, units and assumptions.
- Pages 2–4 prove the uniform estimate. Pay particular attention to how Section 2 counts a single hop that destroys one isolated edge while creating a different one.
- Page 5 compares the full phonon problem with the instantaneous one at fixed J = g²/Ω. The resulting error is additive and can dominate the quartic width.
- Page 6 treats the square lattice with t = V = 0 and U > 6J. This regime is separate from the small-t estimate.
- Page 7 provides a worked example, limitations and linked references.

## Reproduce the checks

Use Python 3.10 or later with NumPy and SciPy 1.9 or later. The recorded run used Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. In this directory run

```sh
python bond_check.py
```

The output from the original run is in [checks.log](checks.log). Very small floating-point changes are expected. The last packing check uses the integer optimizer in SciPy with a 60 second time limit. The graph tests use nearest-neighbor repulsion. They do not test arbitrary long-range tails. All checks are independent consistency tests. They do not certify the argument or priority.

Build the PDF with a current TeX Live distribution including Latin Modern and unicode-math.

```sh
xelatex -halt-on-error manuscript/main.tex
xelatex -halt-on-error manuscript/main.tex
```

## Research question for discussion

Can the bound be strengthened to exclude any cluster binding at small nonzero bare hopping, or can the four-electron sector produce a strict energy gain? The proposed inequality bounds the size of such a gain and leaves its existence unresolved.
