# HorizonTests v2

This archive accompanies the Chinese research report and the English proofs. It supports local inspection, numerical replay from checkpoints and optional retraining. No network access or account is needed once the Python packages and files are present.

## 快速复核

在解压后的 HorizonTests 目录运行以下命令。首行校验原始包。第二行检查现有表格，第三行从保存的特征与权重新算单偏置的区间证书。最后一行会重新生成实验结果，建议在副本中运行。

```bash
sha256sum -c SHA256SUMS
python scripts/verify_all.py
python scripts/enclose.py
bash replay.sh
```

复现环境为 CPython 3.12.16，依赖版本见 requirements.txt。只重放实验不需要重新训练，也不需要下载任何数据。两个 PDF 和源码保存在 manuscript 子目录。表格中误差用小数表示，转为百分数时需乘 100。真实训练与受控干预结果在 data 和 results，合成几何反演使用 input。时间与控制边界是实验设定，不是人类社会的实测值。

## Reproducible workflow

Use CPython 3.12.16 with the versions in requirements.txt. A venv with python -m pip install -r requirements.txt suffices for the Python steps. Limit numerical libraries to one thread as done in replay.sh. The replay regenerates the CSV files and the alternative surfaces from stored inputs. Distinct BLAS implementations or nonlinear solver versions may change the last digits. Archive checksums refer to the delivered files, before any replay. Exact arithmetic in enclose.py starts with the stored binary arrays. Numerical input regenerated with a different runtime is a new experiment.

### Original outputs

- data/digits*.json and data/lm*.json give training metadata, seeds, sizes, metrics and corpus hashes. Files without the _base suffix contain frozen held-out features X with a constant last column, output weights W, labels y and the selected output indices. The _base files store learned model components and, for digits, split indices. Models share evaluation samples across channels.
- scripts/probe.py integrates the readout and its adjoint. results/jets.csv contains the analytic amplitude derivatives calculated with that numerical adjoint. The last nine columns are sampled velocities. The root_surfaces, margin_weights and tolerance tables provide independent root checks, sufficient data for amplitudes, and tighter-solver comparisons.
- scripts/cone.py evaluates all 126 ordered quadruples on the nine equally spaced nodes. Each interval in distances.csv is stored with denominator 10^12. The witness labels left_support and right_support give the nodes controlling smaller and larger shape parameters. scripts/audit.py tests three windows by linear programming and 51 positive controls.
- scripts/decision.py defines the quantized single-bias controller in controller.csv and the certified finite-time intervals in online.csv. The common probability denominator is 2^24. A channel marked both has two admissible disturbances producing opposite recovery labels. The controller experiments do not share the full readout dynamics.
- scripts/exact.py reads controller.csv, constructs exact rational jets and encloses the nine-point distances. In scalar.csv the cleared column is the rational polynomial 3 V2 V4 minus 5 V3 squared. Columns ending in 12 use the denominator 10^12.
- scripts/enclose.py computes outward bounds on the softmax of the stored X and W without trusting floating-point matrix multiplication or exponential functions. See enclosed.csv for rational bounds including each absolute defect error. It depends on the controller and scalar tables. Recreate these with decision.py and exact.py to check the entire chain. The softmax test is exact for the stored readout input arrays. It is not an interval proof for the training process or the joint adjoint.
- scripts/sharpness.py checks finite-width versions of the many-bump and steep-front lower bounds. The level column in sharpness.csv measures the largest displacement of 33 common levels. The smooth mathematical constructions are in the paper. This is a separate numerical diagnostic.
- scripts/physical.py and weakfit.py implement the constrained moment solver. scripts/noise.py creates noisetrials.csv plus three simulated surfaces at fixed alternative histories. The old paired results are input/repeats.csv. scripts/rescue.py reports a post hoc high-frequency correction, results/rescue.csv. scripts/holdout.py generates 32 more simulated histories with independent noise. These panels use a common time coordinate from 0 to 3.5. The scoring mask is abs(2t/3.5-1)<0.9. Neither reference mass nor radius values enter the fitting objective. The true initial gain and noise standard deviation are supplied.
- The v1 files under baseline are included only to regenerate the old benchmark. From the archive root run the following in a copy.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd baseline && python -c 'import verify; verify.radial(2)' && python replicate.py)
cmp baseline/results/pulses.csv input/pulses.csv
cmp baseline/results/curves_D4.csv input/curves_D4.csv
cmp baseline/results/repeats.csv input/repeats.csv
```

### Optional retraining and rendering

Run python scripts/train.py in a working copy to regenerate model files. This uses the scikit-learn optical digits subset and source files from the local CPython standard library listed by module name in the training script. The language training and testing sources are disjoint. Local version or distribution changes can alter file paths or contents. Compare source hashes before treating retraining as matched. Each digit classifier reached its specified iteration cap. The LM is a small next-character predictor on code. No proprietary or production model was tested.

Use python scripts/plots.py to regenerate the three vector figures. In manuscript, compile HorizonTests.tex and HorizonTests-ZH.tex using Tectonic with Latin Modern, xeCJK, Noto Sans CJK SC and Noto Serif CJK SC. The delivered PDFs can be read without the typesetting software.

### Interpretation

The recovery objective is a local mean-probability threshold under a specified pulse for the joint adaptation experiment. The scalar deadline experiment instead requires returning a bias to zero. A threshold surface can depend on terminal information. Neither task is a test of a global human control boundary. The negative findings allow a profile to approximate another mechanism over a small amplitude window. The continuum minimax theorems do not establish a performance guarantee for the fixed finite-dimensional solver. No publication priority or independent review is asserted.
