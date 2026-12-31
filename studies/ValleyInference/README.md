# Spectral readout and regenerative memory in a driven valley ensemble

[简体中文](README.zh-CN.md) · [Manuscript in Chinese](paper/manuscript.pdf) · [LaTeX source](paper/manuscript.tex) · [Project index](../../README.md)

**Research draft.** Can a material keep updating a probability after its stored phase information has disappeared? This study uses the relative population of two valleys as the state. In the proposed jump model, diagonal pure dephasing leaves the population dynamics unchanged. Valley flips, optical broadening and probe backaction still matter.

## What was tested

| Question | Result | Scope |
| --- | --- | --- |
| How sensitive is optical readout to the electronic structure model? | On fixed-geometry WSe₂, changing the mesh from 9×9 to 12×12 moved the modeled bright peak by about 184 meV. The differential field integral changed by less than 0.1%. | Nine electronic structure runs and seven electron–hole calculations. Absolute exciton energies remain unconverged. |
| Can the population track a changing posterior? | The eight-tone readout gave posterior RMSE **0.03544** over one million symbols, with **0.03558** and **0.03560** in the first and last 100,000. | A two-state hidden Markov model, 256 units, eight reads per symbol, nominal optical calibration and a specified drift. |
| Can a single calibration cover five WSe₂ kernels? | With a weight norm budget of 67.544, the optimal worst-case calibration error was **0.06161** on the joint grid. | Each kernel was recentered on its own bright peak. The estimator uses fixed real weights. |
| Can the same population hold one bit in a separate mode? | The numerical upper estimate for a first crossing within one million time units was **4.11 × 10⁻⁶**. | Five modeled kernels, 233 of 256 initially on the correct side, eight reads per unit, 100,000 incident photons per read, normalized dark rate 0.04. Initial write errors are separate. |

The material calculations use periodic PAW–PBE, spin–orbit postprocessing and a statically screened Bethe–Salpeter model. An occupation perturbation with a frozen interaction kernel supplies the readout curves. The long trajectories use a stochastic population model with assumed pumping rates. The sign controller holds one bit between measurements and requires power. No hardware speedup, measured retention time or general-purpose learning result has been established.

## Reproduce the results

From this directory, use Python 3.12 with the versions in [requirements.txt](requirements.txt). The fast audit reads the saved matrices. It needs NumPy and SciPy.

```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
bash reproduce.sh check
```

The [recorded audit](verification.txt) contains 24 checks. For a full numerical replay from the stored matrices, run `bash reproduce.sh replay` in a disposable copy with a C++17 compiler. This overwrites the generated results. To restart from atomic geometries, install the dependencies in [requirements-material.txt](requirements-material.txt) with PAW datasets, libxc, BLAS and LAPACK. Then use `bash reproduce.sh full` on a POSIX system with serial GPAW and local fork support.

Rebuild the paper with `bash build.sh` using Tectonic, Poppler, Latin Modern and Noto CJK SC fonts. The script writes its log in the ignored runs directory. Check the supplied digests before regenerating any outputs. Floating-point results, degenerate eigenvectors and random streams can vary across builds.

## Evidence and limitations

- [Electronic structure](material.sh), [small-momentum quadrature](cell.py) and [direct cross-check](cross.py) retain the original negative coarse-grid roots and the alternative treatment of the zero-transfer cell. See [spectra](results/optics.json) and [calculation logs](archive_logs/).
- [Optical scattering](scatt.py), [readout design](reader.py), [joint calibration](joint.py) and [photon budget](cost.py) connect the optical matrices to a two-port measurement. The nominal eight-tone design needs about **45.6 million incident photons per read** for a noise standard deviation of 0.01 in an ideal detector. The weak-probe assumption needs experimental testing.
- [Population dynamics](population.py), [one-million-symbol trial](results/stream.json) and [24 repeats](results/repeats.json) test tracking. [Continuous crossing bounds](continuous.py) and [joint margins](results/joint.json) test a different task, retaining one bit. Interpolation truncation has an analytic bound. Floating-point rounding has no formal interval certificate.
- [Quantum X-ray inference](../QuantumXASInference/README.md) addresses a related photon-budget question. [Micromirror delay](../MirrorReadoutDelay/README.md) examines a different feedback system.
