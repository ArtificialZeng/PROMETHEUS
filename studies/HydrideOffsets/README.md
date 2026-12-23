# Can one temperature shift align heating and cooling?

[简体中文](README.zh-CN.md) · [Physics](../../README.md) · [Inputs](resistance-rows.txt) · [Reported output](reported-output.txt) · [Checksums](SHA256SUMS)

**Two of four cells missed the 1 K tolerance.** The hypothesis required at least three. The test allowed a different constant shift for each cell in [Song et al., Extended Data Fig. 2](https://doi.org/10.1038/s41586-026-11438-y).

| Cell | Nominal pressure | Smallest worst discrepancy |
| --- | ---: | ---: |
| 1 | 254 GPa | 1.8060 K |
| 3 | 253 GPa | 0 K |
| 4 | 224 GPa | 1.2481 K |
| 5 | 239 GPa | 0 K |

For each sweep, take the median resistance at its five coldest and five hottest points. Use the overlap between the resulting ranges. At 20%, 35%, 50%, 65% and 80% of that interval, retain every pair of adjacent observations bracketing a crossing. Find the single shift that minimizes the largest mismatch across all five levels, allowing the most favorable crossings. A zero means that one choice works at those levels. It says nothing about alignment elsewhere.

[Original data](https://doi.org/10.5281/zenodo.23801813) by Song et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input transcribes four ranges of the workbook with the sheet names and cell coordinates. The log lists 20 crossing tests. The exported script lost its indentation and is omitted. A repeat measurement with a thermometer near the sample could distinguish temperature lag from other effects. This test cannot establish or rule out superconductivity.

Gemini performed the analysis. Release review covered the files and the scope of the claim. No independent numerical rerun was performed.
