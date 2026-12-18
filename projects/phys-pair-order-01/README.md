# Identical mobile pairs, opposite thermal order

[English paper](paper.pdf) · [TeX](manuscript/main.tex) · [Checks](check.py) · [Recorded output](checks.log) · [Prior work](PRIOR_ART.md)

**AI-assisted candidate proof.** Independent review is needed. The starting observation is that measuring the full dispersion of a pair on an otherwise empty lattice misses a channel that can control the many-electron equilibrium state.

## A comparison at fixed pair properties

Set the bare electron hopping to zero on a simple cubic lattice. Use the instantaneous bond-phonon interaction and tune a direct spin exchange. In the notation of the paper, take a = 3/4 and a = 5/4. The temperature is common and sufficiently low. Both ensembles have mean density one at zero chemical potential.

| Quantity | a = 3/4 | a = 5/4 |
|---|---|---|
| Single particle energy | −6J | −6J |
| Lowest pair energy | −24J | −24J |
| Inverse pair mass | 4J | 4J |
| Internal radius of lowest pair | 0 | 0 |
| Pair correlations at half filling | Positive macroscopic structure factor | Exponential decay |
| Staggered spin correlations | Exponential decay | Positive macroscopic structure factor |

Some other two-electron levels differ. The dispersing branch is exact even where it ceases to be the lowest state at fixed momentum. The symmetric ensemble at a = 1 has weight in both sectors. The paper also derives a jump in the derivative of the pressure with respect to a.

## What to review

1. Page 3 bounds the gain from inserting a bond into an arbitrary diluted bipartite spin graph.
2. Pages 4–5 combine the domain estimate with a weighted infrared bound. The reflection acts on two local doublets.
3. Pages 6–7 treat winding contours and use a penalty of bounded total size to detect a pressure cusp.
4. Page 8 certifies an integral upper bound with integer arithmetic.

The direct exchange, conserved local parities and order of limits matter. Finite bare hopping, finite oscillator frequency, the dilute transition and magnetic response are open here. Pair ODLRO means a macroscopic eigenvalue of the pair density matrix.

## Replay

Use Python 3.10+ and NumPy. Run the following from this directory.

```sh
python check.py
xelatex -halt-on-error manuscript/main.tex
xelatex -halt-on-error manuscript/main.tex
```

The tests include an exact integral bound and finite graph checks of the operator identity, band, full thermal trace and bond gain. They cannot certify the infinite-volume proof. TeX Live with Latin Modern and unicode-math is sufficient for compilation.
