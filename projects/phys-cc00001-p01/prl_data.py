"""Experimental six-fold coincidence counts of Wang et al., PRL 136, 180202 (2026), transcribed from the figure
'rawdata.pdf' in the arXiv source of arXiv:2401.15428v2 (Supplemental Material). N[c][a][b]: panel c, row a, column b.
P_exp(a,b,c) = N / sum(N), as stated in the paper."""
import numpy as np

N = np.zeros((4, 4, 4), dtype=np.int64)   # N[a,b,c]
panels = {
    0: [[298, 34, 19, 23], [26, 36, 56, 62], [30, 78, 27, 53], [23, 47, 57, 22]],
    1: [[30, 21, 59, 66], [17, 259, 21, 25], [53, 22, 10, 48], [55, 9, 62, 27]],
    2: [[31, 64, 14, 70], [63, 14, 15, 51], [26, 30, 265, 19], [65, 46, 19, 18]],
    3: [[27, 71, 67, 25], [48, 18, 53, 21], [55, 59, 29, 20], [36, 9, 24, 296]],
}
for c, rows in panels.items():
    for a, row in enumerate(rows):
        for b, v in enumerate(row):
            N[a, b, c] = v
