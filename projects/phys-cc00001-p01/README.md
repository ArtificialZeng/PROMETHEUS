# Triangle-network local models beyond neural-network-conjectured Bell inequalities

This project folder holds explicit, exactly verified triangle-local models for the four-outcome triangle network. They:

- answer the open question of Bäumer, Gitton, Kriváchy, Gisin and Renner
  ([PRA 111, 052453](https://doi.org/10.1103/PhysRevA.111.052453), arXiv:2405.08939): an exactly symmetric local
  distribution with s111 > 1/4 exists;
- violate that paper's conjectured inequalities (9) and (10), and most of the inequalities in its published δ_w tables;
- exceed the local bound 0.0264 of Eq. (14) in Wang *et al.*
  ([PRL 136, 180202](https://doi.org/10.1103/5hhc-rw3t), arXiv:2401.15428).

The note in `paper.pdf` (source in `manuscript/`) has the details. Headline numbers:

| | Value | Conjectured bound |
|---|---|---|
| `cert_S_symmetric.json`: exactly symmetric, s111 | 0.30458 | open question: is s111 > 1/4 possible? |
| `cert_S_symmetric.json`: Eq. (9), s111 − 0.475 Δ1 | 0.30458 | 0.289 |
| `cert_P.json`: Eq. (10), s111 − 5.211 Δ2 | 0.32991 | 0.316 |
| `cert_P.json`: PRL Eq. (14), 0.0922 s111 − 0.9078 Δ2 | 0.03013 | 0.0264 (experiment: 0.03046 ± 0.00077) |

## 中文摘要

- **公开问题。** Bäumer、Gitton、Kriváchy、Gisin、Renner（PRA 111, 052453）在论文中写明：是否存在"完全对称、且三方结果一致概率 s111 > 1/4"的三角网络局域分布，仍是公开问题。
  - `certificates/cert_S_symmetric.json` 给出了这样一个分布：s111 = 0.30458，在精确有理数运算下完全对称。
  - 它同时违反了该文的猜想不等式 (9)。
- **其他不等式。** `cert_P.json` 违反该文的猜想不等式 (10)，也违反 Wang 等（PRL 136, 180202）实验所用的不等式 (14)。
  - (10) 的左边为 0.32991，界是 0.316。
  - (14) 的左边为 0.03013，界是 0.0264。
- **对 PRL 实验的影响。** 用 PRL 补充材料公开的 64 个符合计数（共 3,343 个事件）复算，实验值为 0.03046 ± 0.00077。
  - 相对原来的界，违反 5.3σ，与原文"超过 5 个标准差"一致。
  - 相对新的局域模型，只剩 0.4σ。
- **不涉及的部分。**
  - 本条目不说明实验分布是局域的。
  - 不影响理想 EJM 分布已被证明的非局域性（Gitton & Renner, arXiv:2510.15143）。
  - 不影响 PRL 的神经网络距离证据：本搜索找到的最近局域模型距离为 0.0259，PRL 报告的是 0.0230。
- **核验方式。** 所有数值都可用 `verify_cert.py` 在精确算术下复核，只需要 numpy。搜索与验证代码由 Claude Code（Anthropic）编写。发布时尚未联系原作者，结果需要人工审阅。

## Check the certificates yourself (needs only Python 3 and numpy)

```
python verify_cert.py certificates/cert_S_symmetric.json
python verify_cert.py certificates/cert_P.json
python verify_cert.py certificates/cert_R.json
python prl_counts_check.py 0.0301286
```

Each certificate is a JSON file:

- `n` is the number of values of each source; every value has probability 1/n.
- `A`, `B` and `C` are n × n × 4 tables of integer numerators, stored as strings. `DA`, `DB` and `DC` are their
  denominators.
- `A[beta][gamma][a]/DA` is Alice's probability of outcome a given sources (beta, gamma). Likewise
  `B[gamma][alpha][b]/DB` for Bob and `C[alpha][beta][c]/DC` for Charlie.

`verify_cert.py` checks that every entry is nonnegative and every row sums exactly to its denominator, which makes
the model triangle-local by construction. It then computes p(a,b,c) in exact rational arithmetic and reports s111,
the penalties Δ1 and Δ2, and the three inequalities.

## Reproduce the search

The search scripts live in `search/`. Run them from this project folder with `PYTHONPATH=.`, for example
`PYTHONPATH=. python search/qpsaw.py authors_data/flags_high111.json out.npz 20 9.846`. They need numpy, scipy and
cvxpy (with the Clarabel solver).

| File | Purpose |
|---|---|
| `search/seesaw.py` | Block-exact LP see-saw: maximise s111 under exact symmetry, or s111 − μ Δ1 |
| `search/qpsaw.py` | Block-exact QP see-saw: maximise s111 − λ Δ2 |
| `search/basin.py` | Perturb-and-reoptimise wrapper around `qpsaw.py` |
| `search/certify2.py` | Turns a float model into an exactly symmetric rational certificate (three stages, see the note) |
| `search/certify_plain.py` | Rational certificate without the symmetry requirement |
| `search/dist_saw.py` | Minimises the Euclidean distance from the PRL's experimental distribution to a local model |
| `table_check.py` | Checks certified distributions against the authors' published (w, δ_w) tables in `authors_data/` |
| `prl_data.py`, `prl_counts_check.py` | The 64 coincidence counts from the PRL Supplemental Material (arXiv source, `rawdata.pdf`), and the significance computation |
| `search/make_numbers.py` | Regenerates every number and the figure in the note |

The starting point `authors_data/flags_high111.json` and the rest of `authors_data/` come from the authors' public repository,
github.com/tkrivachy/triangle-nonlocality-symmetric-subspace.

## Scope

These are counterexamples to *conjectured* bounds. They do not show that the experimental distribution of the PRL is
local: its value on Eq. (14) is still above every local value found here. Nor do they bear on the nonlocality of the
ideal Elegant Joint Measurement distribution, which was proved by Gitton and Renner (arXiv:2510.15143).

The search and verification code was written with an AI assistant (Claude, Anthropic). Every result rests on the
exact certificates above.
