"""Reformat the two LVK Figure 6 tilt posteriors into fixed-width band masses.
Source: GWTC-6.0 Population Properties, Zenodo 25102420 (CC BY 4.0).
"""
from pathlib import Path
import hashlib
import math
import h5py
import numpy as np

DEFAULT = 'DefaultBBHs_Baseline_VarCut1.h5'
PIXEL = 'PixelPop_at_VarCut1.h5'
SAMPLE_DIGEST = '69ae4c1b7bfc57321d3bdf1a8c7d959947f29a3a4641d32c1d00f1cf83d87280'


def default_rows(path):
    with h5py.File(path, 'r') as f:
        names = list(f.attrs['hyperparameters'].astype(str))
        samples = f['posterior/hyperparameter_samples'][()]
    assert samples.shape == (2486, 35)
    assert hashlib.sha256(samples.tobytes()).hexdigest() == SAMPLE_DIGEST
    ii = [names.index(k) for k in ('xi_spin', 'mu_spin', 'sigma_spin')]
    for xi, mu, sigma in samples[:, ii]:
        def cdf(x):
            return 0.5 * math.erfc((mu-x) / (sigma*math.sqrt(2.0)))
        norm = cdf(1) - cdf(-1)
        def band(a, b):
            return (1-xi)*(b-a)/2 + xi*(cdf(b)-cdf(a))/norm
        yield band(0, .5), band(-.5, 0), band(0, 1)


def pixel_rows(path):
    with h5py.File(path, 'r') as f:
        g = f['posterior/rates_on_grids/cos_tilt']
        x = g['positions'][()].reshape(-1).astype(float)
        rows = g['rates'][()].astype(float)
    assert rows.shape == (2000, 101)
    assert np.allclose(x, np.linspace(-1, 1, 101), atol=1e-12, rtol=0)
    assert np.isfinite(rows).all() and (rows >= 0).all()
    for y in rows:
        masses = (y[:-1]+y[1:])*np.diff(x)/2
        norm = math.fsum(masses)
        yield tuple(math.fsum(masses[i:j])/norm for i,j in [(50,75),(25,50),(50,100)])


def pack(path=DEFAULT):
    lines = []
    for code, seq, n in [('D', default_rows(path), 2486), ('P', pixel_rows(PIXEL), 2000)]:
        records = []
        for row in seq:
            nums = [round(1000*value) for value in row]
            assert all(0 <= k < 1000 for k in nums)
            records.append(''.join(f'{k:03d}' for k in nums))
        assert len(records) == n
        lines.append(f'@ {code} {n}')
        lines.extend(''.join(records[i:i+10]) for i in range(0,n,10))
    data = ('\n'.join(lines)+'\n').encode('ascii')
    Path('bands.txt').write_bytes(data)
    print(len(data),hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    pack()
