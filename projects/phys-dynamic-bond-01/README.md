# Pair order from dynamical bond phonons

[Paper](paper.pdf) · [TeX](manuscript/main.tex) · [Detailed review questions](REVIEW.md) · [Prior work](PRIOR_ART.md) · [Recorded tests](checks.log)

**AI-assisted candidate proof. Independent mathematical review is pending.** The proposed result concerns equilibrium electron pairs in a specific lattice model. It supplies neither a material prediction nor a claim of priority.

## Can the ion mass alone change pair order?

Consider a half-filled three-dimensional cubic lattice with a spin-independent single-electron hopping and one harmonic oscillator on each edge. There is no explicit pair hopping, Hubbard interaction or exchange term. Changing the ion mass at fixed force and spring constant varies the frequency Ω while keeping the static scale J = g²/Ω fixed. For nonzero bare hopping the proof uses real signs with π flux on every plaquette and a minus sign around straight winding loops.

Use units 4J = 1. On cubic tori of dyadic side L let N = L³, Δᵢ = cᵢ↓ cᵢ↑, and P = N⁻² Σᵢⱼ ⟨Δᵢ† Δⱼ⟩. The ensemble is grand canonical at chemical potential zero.

| Regime | Proposed conclusion |
|---|---|
| Slow phonons, small positive frequency | Equal-time on-site pair correlations decay exponentially in separation. |
| Fast phonons, large but finite frequency | The thermodynamic lower limit of P is at least 0.003. |
| Sufficiently high temperature | Exponential decay at every positive frequency for the stated small hoppings. |

The slow and fast comparisons hold for any fixed compact inverse-temperature interval inside [2¹⁹, ∞), with sufficiently small bare hopping and frequency windows depending on the interval. The inverse-temperature cutoff is a conservative sufficient condition. No usable numerical hopping range or critical frequency is inferred. The two frequency regimes compare the same hopping, density, temperature and static coupling.

## Reasoning and limitations

The two-time source on pages 4–5 allows the bond oscillators to generate the spatial susceptibility estimate. Pages 6–7 correct the high-frequency sum rule and keep track of the exact zero mode. Pages 8–12 control the full thermal sum over site parities and remove a bounded probe. Pages 13–14 adapt a slow-phonon argument by Davis Rens to this lattice. The earlier [instantaneous comparison](../phys-pair-order-01/README.md) relies on conserved site parity. That conservation fails here.

Pair order means an extensive eigenvalue of the pair density matrix. The symmetric trace also has spin order. Coexistence in a pure state, stiffness, magnetic screening, the zero-flux system with nonzero hopping, monotonicity, a transition temperature and extension to low carrier density all remain open here.

## Reproduce the checks

Use Python 3.10+ with NumPy. From this directory run

```sh
python check.py
python finite.py
xelatex -halt-on-error manuscript/main.tex
xelatex -halt-on-error manuscript/main.tex
```

The first script checks the integral bound in rational arithmetic, flux gauges, the density correction and scalar inequalities. The second tests 1,960 mirror words with a full fermion representation and diagonalizes a three-site chain with two noncommuting hoppings. The finite chain follows t = Ω⁻¹ᐟ² at β = 3 to check convergence of parity-resolved traces. It is not a computation of the claimed macroscopic effect. The PDF requires TeX Live with Latin Modern and unicode-math. The scripts use no network or hosted model.
